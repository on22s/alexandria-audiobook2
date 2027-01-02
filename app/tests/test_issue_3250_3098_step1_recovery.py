"""Regression tests for #3250 (Step 1 cancelled resume) and #3098 (CLI completion boundaries)."""
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import book_state_transaction as books
import bracket_roles as br
import core
import generate_script as gs
import script_selection_binding as binding
import three_pass_generate as worker
from fastapi import HTTPException
from generation_completion import get_generation_completion_error
from pass_quality import analyze_outer_quote_regions, split_outer_quote_regions
from routers import script
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from utils import atomic_json_write
import ruijerd_script_recovery_admission
import ruijerd_skip_source_check
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY
import badigadi_artifacts
import badigadi_llm
import generate_script


PARA_A = (
    "Mira walked along the narrow stone path beside the harbor, watching the brass lanterns sway in the evening breeze. "
    "She paused beside the wooden gate, adjusted her heavy wool cloak, and listened carefully for footsteps on the gravel lane. "
    "Farther down the quay a lone bell rang once across the dark water, echoing off the granite breakwater."
)
PARA_B = (
    "Dana came through the wooden gate carrying a tin lantern, a brass compass, and a folded harbor chart under one arm. "
    "She checked the iron latch twice, brushed the sea mist from her sleeves, and stepped onto the wet cobblestones. "
    "Neither of them spoke until the footsteps on the upper road faded completely into the steady sound of the surf."
)
PARA_C = (
    "At the foot of the stairs Mira pointed toward the low timber shed where the oars, spare coils of rope, and lanterns were kept. "
    "The padlock hung open on its iron hasp, damp with salt spray, though the heavy oak door had been pushed nearly shut. "
    "Inside the narrow room a single candle flickered beside the weathered pine workbench."
)
PARA_D = (
    "Tomas lifted the wooden lid of the chest and examined the wax seal, the brass key, and the folded harbor ledger inside. "
    "He set the lantern on the timber bench, listened for any sound along the stone quay, and closed the shuttered window. "
    "Outside the rain tapped steadily against the slate roof while the evening tide rose along the breakwater."
)
CHUNK1_QUOTED = (
    "Mira stopped at the wooden gate, watching the brass lanterns sway in the evening breeze. "
    "“Where did Tomas leave the brass key?” she asked quietly. "
    "“Beside the cellar door,” Dana answered, folding the old harbor map and tucking it into her wool coat pocket. "
    "They walked along the narrow stone path beside the harbor, counting the moored skiffs swaying against the pilings below. "
    "Farther down the quay a lone bell rang once across the dark water, echoing off the granite breakwater while rain began to fall."
)
CHUNK1_SINGLE = (
    "Mira stopped at the wooden gate, watching the brass lanterns sway in the evening breeze. "
    "‘Where did Tomas leave the brass key?’ she asked quietly. "
    "‘Beside the cellar door,’ Dana answered, folding the old harbor map and tucking it into her wool coat pocket. "
    "They walked along the narrow stone path beside the harbor, counting the moored skiffs swaying against the pilings below. "
    "Farther down the quay a lone bell rang once across the dark water, echoing off the granite breakwater while rain began to fall."
)
CHUNK2 = (
    "Dana lit a fresh candle inside the boathouse, spreading the harbor chart across the weathered pine table. "
    "“The tide turns before midnight,” she warned. "
    "Mira traced the channel markers with one finger while rain tapped steadily against the narrow shuttered window. "
    "Tomas checked the coiled ropes beside the timber door, lifted the tin lantern from its hook, and waited for the signal bell."
)
RELOC_SOURCE = (
    "The brass plaque on the stone wall displayed the name of the Rev. Alder in crisp dark letters. "
    + PARA_A + " " + PARA_B + " They paused outside the gate beside the Rev. Alder. "
    + PARA_C + "\n\n" + CHUNK2
)


_QUOTED_OFF = {"segmentation": "auto", "quoted_must_be_spoken": False,
               "unquoted_must_be_narrator": True, "auto_quote_roles": False}


class _CancelRun(BaseException):
    pass


def _exact_regions(chunk):
    rows = [
        {"type": row["type"], "text": row["text"]}
        for row in split_outer_quote_regions(chunk)
        if row.get("text", "").strip()
    ]
    return rows or [{"type": "NARRATOR", "text": chunk}]


def _drop_comma(chunk):
    rows = _exact_regions(chunk)
    for row in rows:
        if "," in row["text"]:
            row["text"] = row["text"].replace(",", "", 1)
            break
    return rows


def _drop_one_word(chunk):
    rows = _exact_regions(chunk)
    words = rows[-1]["text"].split()
    rows[-1]["text"] = " ".join(words[:-1])
    return rows


def _punct_change(chunk):
    rows = _exact_regions(chunk)
    rows[0]["text"] = rows[0]["text"].replace("breeze.", "breeze...")
    return rows


def _strip_single_quotes(_chunk):
    return [
        {"type": "NARRATOR", "text": "Mira stopped at the wooden gate, watching the brass lanterns sway in the evening breeze."},
        {"type": "SPOKEN", "text": "Where did Tomas leave the brass key?"},
        {"type": "NARRATOR", "text": "she asked quietly."},
        {"type": "SPOKEN", "text": "Beside the cellar door,"},
        {"type": "NARRATOR", "text": "Dana answered, folding the old harbor map and tucking it into her wool coat pocket. "
         "They walked along the narrow stone path beside the harbor, counting the moored skiffs swaying against the pilings below. "
         "Farther down the quay a lone bell rang once across the dark water, echoing off the granite breakwater while rain began to fall."},
    ]


def _near_miss_missing_run(chunk):
    words = chunk.split()
    kept = words[:15] + words[20:]
    return [{"type": "NARRATOR", "text": " ".join(kept)}]


def _adaptive_split_drop_comma(chunk):
    if len(chunk) > 700:
        return [{"type": "NARRATOR", "text": "short"}]
    return _drop_comma(chunk)


def _adaptive_split_recomb_near_miss(chunk):
    if len(chunk) > 700:
        return [{"type": "NARRATOR", "text": "short"}]
    if "wooden gate carrying" in chunk:
        words = chunk.split()
        kept = words[:12] + words[17:]
        return [{"type": "NARRATOR", "text": " ".join(kept)}]
    return _exact_regions(chunk)


_SYSTEM_BRACKET_PARA = "[Status: the northern gate stands open until the harbor bell rings.]"
_SYSTEM_BRACKET_SOURCE = "\n\n".join([
    "Mira carried the brass lantern slowly along the harbor road before the evening bell rang, "
    "and she checked the iron gate twice while the cold wind moved across the dark water.",
    _SYSTEM_BRACKET_PARA,
    "The keeper marked the tide table and checked the lantern oil before the wind turned cold. "
    "He walked along the stone quay, counted the moored skiffs, and locked the wooden shed beside the pier.",
    "The harbor clerk locked the wooden shed and walked along the quay toward the upper town, "
    "watching the gray clouds gather over the northern ridge while the tide rose.",
])
_SYSTEM_BRACKET_STATE = {"three_pass_bracket_roles": {"square": "system"}, "model_system": True}
_MILL_INTRO = (
    "Mira climbed the stone stairs of the old mill while the lantern swung beside her and the wind "
    "pressed against the shutters of the narrow window."
)
_NOTICE_SOURCE = "\n\n".join([
    _MILL_INTRO, "[Quest updated.]", "Notice: “The dungeon gate opens at dawn.”",
    "She smiled at the map.", PARA_B, PARA_C,
])
_NOTICE_CONTROLS = {"three_pass_unquoted_must_be_narrator": False}


def _merged_notice_rows(chunk):
    """The comma forces the gate path. The bracket and the label share one SPOKEN row."""
    return [
        {"type": "NARRATOR", "text": _MILL_INTRO.replace("Mira climbed", "Mira, climbed")},
        {"type": "SPOKEN", "text": "[Quest updated.] Notice:"},
        {"type": "SPOKEN", "text": "The dungeon gate opens at dawn."},
        {"type": "NARRATOR", "text": "She smiled at the map."},
        *_exact_paragraph_rows(chunk.split("She smiled at the map.", 1)[1]),
    ]


def _system_bracket_one_word_rows(chunk):
    """Paragraph rows for a System bracket chunk, with one narration word changed."""
    rows = []
    for part in (part.strip() for part in chunk.split("\n\n")):
        if not part:
            continue
        rows.append({"type": "NARRATOR",
                     "text": part if part.startswith("[") else part.replace("slowly", "gently", 1)})
    return rows


def _exact_paragraph_rows(chunk):
    """One row per paragraph, with quoted speech split as the quote marks split it."""
    rows = []
    for part in (part.strip() for part in chunk.split("\n\n")):
        if part:
            rows.extend(_exact_regions(part))
    return rows


def _sixteen_system_bracket_holders_chunk():
    """A chunk with 16 whole System bracket paragraphs and a dropped six-word tail run."""
    names = ("Strength", "Agility", "Vitality", "Wisdom", "Luck", "Focus",
             "Stamina", "Insight", "Resolve", "Charm", "Grit", "Speed")
    paragraphs, rows = [], []
    for index in range(16):
        narration = (f"Mira read the next line of the window slowly while the lantern hissed beside "
                     f"the cold stone wall of the old mill number {index}.")
        bracket = f"[{names[index % len(names)]} increased by one point, level {index}.]"
        paragraphs.extend((narration, bracket))
        rows.extend((
            {"type": "NARRATOR", "text": narration},
            {"type": "NARRATOR", "text": bracket, "bracket_role": "system"},
        ))
    tail = "She closed the window and walked back toward the village before the evening bell rang twice."
    paragraphs.append(tail)
    words = tail.split()
    rows.append({"type": "NARRATOR", "text": " ".join(words[:3] + words[9:])})
    return "\n\n".join(paragraphs), rows


class _Step1CancelHarness:
    """Drive real admission -> three_pass_generate.main(client_factory=...) -> cancel -> recovery."""

    def __init__(self, source_text, *, config_overrides=None, chunk_size=550, request=None,
                 state_extra=None):
        self.request = request
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "book.txt"
        self.source.write_text(source_text, encoding="utf-8")
        self.script_path = self.root / "annotated_script.json"
        atomic_json_write({"input_file_path": str(self.source), **(state_extra or {})},
                          self.root / "state.json")
        self.config = {
            "llm_mode": "local",
            "llm": {
                "model_name": "synthetic-local",
                "base_url": "http://localhost:1234/v1",
                "context_length": 32768,
                "max_output_tokens": 4096,
                "retry_initial_delay_seconds": 0,
                "retry_multiplier": 1,
                "retry_max_delay_seconds": 0.01,
                "retry_jitter": 0,
            },
            "generation": {
                "three_pass_segmentation": "auto",
                "three_pass_chunk_size": chunk_size,
                "three_pass_attribute_context_chars": 0,
                "three_pass_attribute_prompt_variant": "default",
                "three_pass_delivery_direction": "off",
                "temperature": 0.3,
                **(config_overrides or {}),
            },
        }
        atomic_json_write(self.config, self.root / "config.json")
        self.states = {
            "script": {"running": False, "logs": [], "cancel": False},
            "review": {"running": False, "logs": [], "cancel": False},
        }
        self.scheduled = []

        def reserve(*_args, **_kwargs):
            core._task_claims["script"] = {"id": "a" * 32, "phase": "pending"}
            return "a" * 32

        def register(*args, **_kwargs):
            self.scheduled.append(args)
            claim = core._task_claims.get("script")
            if isinstance(claim, dict):
                claim["phase"] = "done"

        self.patches = [
            patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(self.root)),
            patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(self.script_path)),
            patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(self.root / "config.json")),
            patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"),
            patch_family(SCRIPT_ROUTER_FAMILY, "get_active_reasoning_effort", return_value=None),
            patch_family(SCRIPT_ROUTER_FAMILY, "reserve_background_task", side_effect=reserve),
            patch_family(SCRIPT_ROUTER_FAMILY, "register_claimed_background_task", side_effect=register),
            patch.object(core, "process_state", self.states),
            patch_family(SCRIPT_ROUTER_FAMILY, "process_state", self.states),
            patch.object(core, "_task_claims", {}),
            patch.object(core, "_gpu_leases", {}),
            patch.object(core, "acquire_gpu_lock", return_value=None),
            patch_family(THREE_PASS_FAMILY, "get_runtime_data_dir", return_value=str(self.root)),
        ]
        for item in self.patches:
            item.__enter__()

    def close(self):
        for item in reversed(self.patches):
            item.__exit__(None, None, None)
        self.tmp.cleanup()

    def run_and_cancel(self, responder, *, cancel_after_chunks=1):
        script.start_script_generation(script.BackgroundTasks(), str(self.source), self.request)
        command = self.scheduled[-1][4]
        receipt_path = command[command.index("--run-spec-receipt") + 1]
        receipt = script.run_spec_receipt.load_receipt_file(receipt_path)
        cp_path = worker.three_pass_checkpoint_path(str(self.script_path))

        def create(**kwargs):
            messages = kwargs.get("messages", [])
            text = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
            match = re.search(r"SOURCE TEXT:\s*(.*)", text, re.DOTALL)
            chunk = match.group(1).strip() if match else text
            if Path(cp_path).exists():
                saved = worker.load_generation_delta_checkpoint(cp_path)
                if saved and saved.get("chunks_done", 0) >= cancel_after_chunks:
                    raise _CancelRun("cancelled during next chunk")
            payload = responder(chunk)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)), finish_reason="stop")],
                usage=None,
            )

        def factory(*_args, **_kwargs):
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        cancelled = False
        with patch.object(sys, "argv", [command[0]] + list(command[3:])), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                worker.main(client_factory=factory)
            except _CancelRun:
                cancelled = True

        # Revoke active run ownership just as cancel_script_generation does.
        state = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        run_id = state.pop("script_generation_run_id", None)
        if run_id:
            state["script_generation_cancel_requested_run_id"] = run_id
        atomic_json_write(state, self.root / "state.json")
        checkpoint = worker.load_generation_delta_checkpoint(cp_path)
        return receipt, checkpoint, cancelled


class Step1CancelledRecoveryTests(unittest.TestCase):
    """#3250: worker acceptance and recovery prefix checks share one decision."""

    def test_cancelled_step1_with_auto_classifier_off_resumes_for_each_worker_accepted_variation(self):
        cases = (
            ("drop_comma", CHUNK1_QUOTED + "\n\n" + CHUNK2, 550, _drop_comma, "clean"),
            ("drop_one_word", CHUNK1_QUOTED + "\n\n" + CHUNK2, 550, _drop_one_word, "clean"),
            ("punct_change", CHUNK1_QUOTED + "\n\n" + CHUNK2, 550, _punct_change, "clean"),
            ("strip_single_quotes", CHUNK1_SINGLE + "\n\n" + CHUNK2, 550, _strip_single_quotes, "clean"),
        )
        for label, source_text, chunk_size, responder, expected_res in cases:
            with self.subTest(case=label):
                harness = _Step1CancelHarness(
                    source_text,
                    config_overrides={"three_pass_quoted_must_be_spoken": False},
                    chunk_size=chunk_size,
                )
                self.addCleanup(harness.close)
                receipt, checkpoint, cancelled = harness.run_and_cancel(responder, cancel_after_chunks=1)
                self.assertEqual(2, receipt["chunk_count"])
                self.assertFalse(ruijerd_script_recovery_admission.get_spec_auto_quote_policy(receipt["spec"]))
                self.assertTrue(cancelled)
                self.assertEqual(1, checkpoint["chunks_done"])
                self.assertEqual([expected_res], checkpoint["resolutions"])
                self.assertEqual([len(checkpoint["segmented"])], checkpoint.get("segment_chunk_counts"))
                response = script.ensure_script_recovery_response()
                self.assertTrue(response["recoverable"])
                self.assertEqual("incomplete", response["status"])

    def test_cancelled_step1_source_cut_relocation_and_classifier_on_controls(self):
        cases = (
            ("reloc_classifier_off", RELOC_SOURCE, {"three_pass_quoted_must_be_spoken": False}, 700, 1),
            ("classifier_on_plain_chunk", PARA_A + "\n\n" + PARA_B + "\n\n" + CHUNK2, {}, 750, 1),
        )
        for label, source_text, overrides, chunk_size, cancel_after in cases:
            with self.subTest(case=label):
                harness = _Step1CancelHarness(
                    source_text, config_overrides=overrides, chunk_size=chunk_size,
                )
                self.addCleanup(harness.close)
                receipt, checkpoint, cancelled = harness.run_and_cancel(
                    _drop_comma, cancel_after_chunks=cancel_after,
                )
                self.assertGreaterEqual(receipt["chunk_count"], 2)
                self.assertTrue(cancelled)
                self.assertGreaterEqual(checkpoint["chunks_done"], 1)
                response = script.ensure_script_recovery_response()
                self.assertTrue(response["recoverable"])
                self.assertEqual("incomplete", response["status"])

    def test_cancelled_step1_after_adaptive_split_resumes(self):
        split_book = (PARA_A + " " + PARA_B) + "\n\n" + (PARA_C + " " + PARA_D) + "\n\n" + CHUNK2
        for label, responder, expected_res in (
            ("adaptive_split", _adaptive_split_drop_comma, "adaptive_split"),
        ):
            with self.subTest(case=label):
                harness = _Step1CancelHarness(
                    split_book,
                    config_overrides={"three_pass_quoted_must_be_spoken": False},
                    chunk_size=1500,
                )
                self.addCleanup(harness.close)
                receipt, checkpoint, cancelled = harness.run_and_cancel(responder, cancel_after_chunks=1)
                self.assertEqual(2, receipt["chunk_count"])
                self.assertTrue(cancelled)
                self.assertEqual(1, checkpoint["chunks_done"])
                self.assertEqual([expected_res], checkpoint["resolutions"])
                self.assertEqual([len(checkpoint["segmented"])], checkpoint.get("segment_chunk_counts"))
                response = script.ensure_script_recovery_response()
                self.assertTrue(response["recoverable"])
                self.assertEqual("incomplete", response["status"])

    def test_cancelled_step1_with_system_bracket_paragraph_and_changed_narration_word_resumes(self):
        # Proves: with model_system on and the square bracket shape set to
        # system, a cancelled run whose reply changed one narration word in a
        # chunk holding a whole System bracket paragraph is offered resume. The
        # worker gated the paragraph row as the NARRATOR the marks split made;
        # recovery must not refuse it by retyping the saved row to SYSTEM and
        # applying the exact-text check (M1).
        harness = _Step1CancelHarness(
            _SYSTEM_BRACKET_SOURCE, chunk_size=550, state_extra=_SYSTEM_BRACKET_STATE)
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(
            _system_bracket_one_word_rows, cancel_after_chunks=1)
        self.assertGreaterEqual(receipt["chunk_count"], 2)
        self.assertTrue(cancelled)
        self.assertEqual(1, checkpoint["chunks_done"])
        self.assertEqual(["clean"], checkpoint["resolutions"])
        self.assertTrue(any(row.get("bracket_role") == "system" for row in checkpoint["segmented"]))
        response = script.ensure_script_recovery_response()
        self.assertTrue(response["recoverable"])
        self.assertEqual("incomplete", response["status"])

    def test_prefixed_multichunk_checkpoint_without_segment_chunk_counts_still_resumes(self):
        three_chunk_book = CHUNK1_QUOTED + "\n\n" + PARA_A + " " + PARA_B + "\n\n" + CHUNK2
        harness = _Step1CancelHarness(
            three_chunk_book,
            config_overrides={"three_pass_quoted_must_be_spoken": False},
            chunk_size=550,
        )
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(_drop_comma, cancel_after_chunks=2)
        self.assertGreaterEqual(receipt["chunk_count"], 3)
        self.assertTrue(cancelled)
        self.assertEqual(2, checkpoint["chunks_done"])
        # Simulate a checkpoint saved before segment_chunk_counts existed.
        cp_path = worker.three_pass_checkpoint_path(str(harness.script_path))
        legacy_checkpoint = dict(checkpoint)
        legacy_checkpoint.pop("segment_chunk_counts", None)
        atomic_json_write(legacy_checkpoint, cp_path, allow_nonatomic_fallback=False)
        response = script.ensure_script_recovery_response()
        self.assertTrue(response["recoverable"])
        self.assertEqual("incomplete", response["status"])

    def test_tampered_checkpoint_is_still_refused_with_clear_non_malformed_wording(self):
        harness = _Step1CancelHarness(
            CHUNK1_QUOTED + "\n\n" + CHUNK2,
            config_overrides={"three_pass_quoted_must_be_spoken": False},
            chunk_size=550,
        )
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(_drop_comma, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        cp_path = worker.three_pass_checkpoint_path(str(harness.script_path))

        def mutate_and_assert_refused(mutator):
            mutated = json.loads(json.dumps(checkpoint))
            mutator(mutated)
            atomic_json_write(mutated, cp_path, allow_nonatomic_fallback=False)
            refusals = []
            real_record = script.record_recovery_refusal

            def spy(kind, field, expected=ruijerd_skip_source_check._NOT_COMPARED, found=ruijerd_skip_source_check._NOT_COMPARED):
                refusals.append((kind, field))
                return real_record(kind, field, expected, found)

            with patch_family(SCRIPT_ROUTER_FAMILY, "record_recovery_refusal", side_effect=spy):
                with self.assertRaises(HTTPException) as caught:
                    script.ensure_script_recovery_response()
            self.assertEqual(409, caught.exception.status_code)
            self.assertNotIn("malformed", caught.exception.detail.lower())
            self.assertNotIn("failed batch", caught.exception.detail.lower())
            self.assertIn("could not be verified for resume", caught.exception.detail.lower())
            self.assertIn("start over discards the saved progress", caught.exception.detail.lower())
            self.assertEqual([("evidence", "checkpoint.segmented")], refusals)

        with self.subTest(tamper="replaced_text"):
            mutate_and_assert_refused(
                lambda cp: cp.update(
                    segmented=[{"type": "NARRATOR", "text": "Unrelated fabricated prose."}],
                    segment_chunk_counts=[1],
                )
            )
        with self.subTest(tamper="truncated_rows"):
            mutate_and_assert_refused(
                lambda cp: cp.update(segmented=cp["segmented"][:1], segment_chunk_counts=[1])
            )
        with self.subTest(tamper="deterministic_resolution_with_altered_text"):
            mutate_and_assert_refused(
                lambda cp: cp.update(resolutions=["quote_presegmented"])
            )
        with self.subTest(tamper="tampered_chunk_counts"):
            mutated = json.loads(json.dumps(checkpoint))
            mutated["segment_chunk_counts"] = [len(mutated["segmented"]) + 1]
            atomic_json_write(mutated, cp_path, allow_nonatomic_fallback=False)
            with self.assertRaises(HTTPException) as caught:
                script.ensure_script_recovery_response()
            self.assertEqual(409, caught.exception.status_code)
            exact_rows = _exact_regions(CHUNK1_QUOTED)
            self.assertFalse(worker.is_completed_prefix_matching(
                exact_rows, [CHUNK1_QUOTED, CHUNK2], 1,
                segment_controls=_QUOTED_OFF, quote_resolutions=[None], resolutions=["clean"],
                segment_chunk_counts=[len(exact_rows) + 1],
            ))
        with self.subTest(tamper="mixed_deterministic_chunk_altered_beside_model_chunk"):
            # With the default controls the quote marks settle CHUNK1_QUOTED.
            controls = dict(_QUOTED_OFF, quoted_must_be_spoken=True)
            self.assertEqual(["quote_presegmented", None],
                             worker.get_step1_quote_resolutions([CHUNK1_QUOTED, PARA_B], controls))
            chunk0_altered = _drop_comma(CHUNK1_QUOTED)
            chunk1_model = _drop_comma(PARA_B)
            self.assertFalse(worker.is_completed_prefix_matching(
                chunk0_altered + chunk1_model, [CHUNK1_QUOTED, PARA_B], 2,
                segment_controls=controls, quote_resolutions=["quote_presegmented", None],
                resolutions=["quote_presegmented", "clean"],
                segment_chunk_counts=[len(chunk0_altered), len(chunk1_model)],
            ))


_KEEPER_NOUNS = ("lantern", "barrel", "ledger", "rope", "anchor", "compass", "kettle", "satchel")
_KEEPER_PLACES = ("quay", "stair", "gate", "shed", "bridge", "well")
_KEEPER_COUNTS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def _keeper_paragraph(index, sentences=5):
    """A synthetic narration paragraph; every sentence is unique in the book."""
    return " ".join(
        f"The keeper carried {_KEEPER_COUNTS[(index + line) % 10]} {_KEEPER_NOUNS[(index * 3 + line) % 8]}s "
        f"past the {_KEEPER_PLACES[(index + 2 * line) % 6]} while the tide turned slowly in watch {index} line {line}."
        for line in range(sentences))


def _sentence_rows_one_word_changed(chunk):
    """One row per sentence, with one word replaced: a reply the Step 1 gate accepts."""
    rows = [{"type": "NARRATOR", "text": part if part.endswith(".") else part + "."}
            for part in chunk.split(". ") if part.strip()]
    middle = rows[len(rows) // 2]
    middle["text"] = middle["text"].replace("slowly", "gently", 1)
    return rows


_LEDGER_PLACES = ("harbor", "orchard", "bridge", "mill", "chapel", "market")


def _ledger_paragraph(index, sentences=8):
    """A synthetic narration paragraph whose every six-word run is unique in the book."""
    return " ".join(
        f"In watch {index} line {line} the keeper moved slowly past the "
        f"{_LEDGER_PLACES[(index + line) % 6]} at {index} {line}." for line in range(sentences))


def _word_rows_one_word_changed(chunk):
    """One row per word, with one word replaced: a reply the Step 1 gate accepts."""
    rows = [{"type": "NARRATOR", "text": word} for word in chunk.split()]
    changed = next(row for row in rows if row["text"] == "slowly")
    changed["text"] = "gently"
    return rows


def _refusal_fields(harness, checkpoint):
    """Write `checkpoint`, ask recovery, and return the refusal fields it logged (empty when offered)."""
    atomic_json_write(checkpoint, worker.three_pass_checkpoint_path(str(harness.script_path)),
                      allow_nonatomic_fallback=False)
    refusals = []
    real_record = script.record_recovery_refusal

    def spy(kind, field, expected=ruijerd_skip_source_check._NOT_COMPARED, found=ruijerd_skip_source_check._NOT_COMPARED):
        refusals.append(field)
        return real_record(kind, field, expected, found)

    with patch_family(SCRIPT_ROUTER_FAMILY, "record_recovery_refusal", side_effect=spy):
        try:
            response = script.ensure_script_recovery_response()
        except HTTPException as error:
            return refusals or [error.detail]
    assert response["recoverable"] and response["status"] == "incomplete", response
    return []


def _drop_words(text, start, stop):
    words = text.split()
    return " ".join(words[:start] + words[stop:])


class Step1RecoveryEvidenceTests(unittest.TestCase):
    """#3250 L1: recovery decides its own check from the source, never from the checkpoint's labels."""

    def _harness(self, source_text, overrides=None, chunk_size=550, request=None):
        harness = _Step1CancelHarness(source_text, config_overrides=overrides or {},
                                      chunk_size=chunk_size, request=request)
        self.addCleanup(harness.close)
        return harness

    def test_quote_mark_chunk_is_checked_exactly_whatever_resolutions_say(self):
        # Proves: a chunk the quote marks settled is compared exactly even when
        # the checkpoint relabels it as a model chunk or drops its label.
        harness = self._harness(CHUNK1_QUOTED + "\n\n" + PARA_B)
        _, checkpoint, cancelled = harness.run_and_cancel(_exact_regions, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        self.assertEqual(["quote_presegmented"], checkpoint["resolutions"])
        self.assertEqual([], _refusal_fields(harness, checkpoint))

        def drop_comma(saved):
            edited = json.loads(json.dumps(saved))
            narration = [row for row in edited["segmented"] if row["type"] == "NARRATOR" and "," in row["text"]]
            narration[-1]["text"] = narration[-1]["text"].replace(",", "", 1)
            return edited

        for label, edit in (
            ("label kept", lambda cp: cp),
            ("forged clean", lambda cp: dict(cp, resolutions=["clean"])),
            ("forged adaptive_split", lambda cp: dict(cp, resolutions=["adaptive_split"])),
            ("label removed", lambda cp: {k: v for k, v in cp.items() if k != "resolutions"}),
            ("labels emptied", lambda cp: dict(cp, resolutions=[])),
        ):
            with self.subTest(case=label):
                self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, edit(drop_comma(checkpoint))))

    def test_forged_near_miss_label_cannot_admit_a_dropped_run(self):
        # Proves: relabelling a model chunk as a near miss or manual does not
        # let a dropped six-word clause through, alone or on both sides of a
        # cut. The paste that would write `manual` is refused before saving too
        # (ManualRecoveryAgreementTests), so the two verdicts agree.
        harness = self._harness(PARA_A + "\n\n" + PARA_B + "\n\n" + PARA_C + "\n\n" + PARA_D, chunk_size=750)
        _, checkpoint, _ = harness.run_and_cancel(_exact_regions, cancel_after_chunks=1)
        self.assertEqual(["clean"], checkpoint["resolutions"])
        clause = json.loads(json.dumps(checkpoint))
        clause["segmented"][-1]["text"] = _drop_words(clause["segmented"][-1]["text"], 20, 26)
        for resolutions in (["clean"], ["near_miss"], ["recombination_near_miss"],
                            ["context_rescue_near_miss"], ["manual"]):
            with self.subTest(resolutions=resolutions):
                self.assertEqual(["checkpoint.segmented"],
                                 _refusal_fields(harness, dict(clause, resolutions=resolutions)))

        three = self._harness(CHUNK1_QUOTED + "\n\n" + PARA_A + "\n\n" + PARA_B + "\n\n" + PARA_C, chunk_size=550)
        _, saved, _ = three.run_and_cancel(_exact_regions, cancel_after_chunks=2)
        self.assertEqual(2, saved["chunks_done"])
        first = saved["segment_chunk_counts"][0]
        cut = json.loads(json.dumps(saved))
        cut["segmented"][first - 1]["text"] = " ".join(cut["segmented"][first - 1]["text"].split()[:-5])
        cut["segmented"][first]["text"] = " ".join(cut["segmented"][first]["text"].split()[5:])
        for resolutions in (saved["resolutions"], ["near_miss", "near_miss"]):
            with self.subTest(cut=resolutions):
                self.assertEqual(["checkpoint.segmented"],
                                 _refusal_fields(three, dict(cut, resolutions=resolutions)))

    def test_quote_settled_chunk_relabelled_clean_is_refused(self):
        # Proves: on the gate path (a settled chunk beside a model chunk whose
        # reply drops a comma), the saved label must equal the recomputed
        # resolution: relabelling the settled chunk clean or quote_forced is
        # refused (MS14, N2).
        harness = self._harness(CHUNK1_QUOTED + "\n\n" + PARA_A + "\n\n" + PARA_B)
        _, checkpoint, _ = harness.run_and_cancel(_drop_comma, cancel_after_chunks=2)
        self.assertEqual(["quote_presegmented", "clean"], checkpoint["resolutions"])
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        for label in ("clean", "quote_forced"):
            with self.subTest(label=label):
                self.assertEqual(
                    ["checkpoint.segmented"],
                    _refusal_fields(harness, dict(checkpoint, resolutions=[label, "clean"])))

    def test_old_code_checkpoint_with_stale_clean_label_on_quote_settled_chunk_offers_resume(self):
        # Proves: an old build that left a quoted chunk to the model (the Auto
        # abstention) saved exact rows labelled clean; after an upgrade settles
        # that chunk by its quote marks, the exact-row path ignores the stale
        # labels and offers resume (#3250 L2, p10 drift reverse).
        import pass_quality
        source = "\n\n".join((PARA_A, CHUNK1_QUOTED, PARA_B, CHUNK2))
        harness = self._harness(source, chunk_size=520)
        real_reading = pass_quality._get_auto_quote_reading

        def old_reading(*args, **kwargs):
            out = dict(real_reading(*args, **kwargs))
            out["auto_quote_unverified"] = True
            return out

        with patch_family(PASS_QUALITY_FAMILY, "_get_auto_quote_reading", side_effect=old_reading):
            receipt, checkpoint, cancelled = harness.run_and_cancel(_exact_regions, cancel_after_chunks=3)
        self.assertTrue(cancelled)
        self.assertEqual(3, checkpoint["chunks_done"])
        self.assertEqual(["clean", "clean", "clean"], checkpoint["resolutions"])
        state = json.loads((harness.root / "state.json").read_text(encoding="utf-8"))
        prepared, _ = script.get_prepared_source(
            str(harness.source), (state.get("script_generation_options") or {}).get("strip_front_matter"),
            owning_root=str(harness.root))
        chunk_texts = ruijerd_script_recovery_admission._admitted_chunk_texts(prepared, receipt["spec"])
        expected = worker.get_step1_quote_resolutions(
            chunk_texts, ruijerd_script_recovery_admission.get_spec_segment_controls(receipt["spec"]), checkpoint["chunks_done"])
        self.assertEqual([None, "quote_presegmented", None], expected)
        self.assertEqual([], _refusal_fields(harness, checkpoint))

    def test_exact_rows_ignore_saved_resolution_labels(self):
        # Proves: exact rows are the quote marks' own split, so labels on the
        # exact-row path cannot refuse: a settled chunk labelled resumed or
        # manual, and a resolutions list shorter than chunks_done, all resume
        # as base and round 2 offered (#3250 L2).
        harness = self._harness(CHUNK1_QUOTED + "\n\n" + PARA_A + "\n\n" + PARA_B)
        _, checkpoint, _ = harness.run_and_cancel(_exact_regions, cancel_after_chunks=2)
        self.assertEqual(["quote_presegmented", "clean"], checkpoint["resolutions"])
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        for label, edit in (
            ("settled chunk labelled resumed", lambda cp: dict(cp, resolutions=["resumed", "clean"])),
            ("settled chunk labelled manual", lambda cp: dict(cp, resolutions=["manual", "clean"])),
            ("resolutions shorter than chunks_done",
             lambda cp: dict(cp, resolutions=cp["resolutions"][:1])),
        ):
            with self.subTest(case=label):
                self.assertEqual([], _refusal_fields(harness, edit(checkpoint)))

    def test_saved_resolutions_can_only_refuse(self):
        # Proves: on a gate-accepted model chunk a label that disagrees with the
        # recomputed quote decision, or a missing label, refuses; exact rows
        # still resume without labels, as before #3250.
        harness = self._harness(CHUNK1_QUOTED + "\n\n" + CHUNK2, {"three_pass_quoted_must_be_spoken": False})
        _, checkpoint, _ = harness.run_and_cancel(_drop_comma, cancel_after_chunks=1)
        self.assertEqual(["clean"], checkpoint["resolutions"])
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        for label, edit in (
            ("quote label on a model chunk", lambda cp: dict(cp, resolutions=["quote_presegmented"])),
            ("forced label on a model chunk", lambda cp: dict(cp, resolutions=["quote_forced"])),
            ("fail label on a completed chunk", lambda cp: dict(cp, resolutions=["fail"])),
            ("label removed", lambda cp: {k: v for k, v in cp.items() if k != "resolutions"}),
            ("labels emptied", lambda cp: dict(cp, resolutions=[])),
        ):
            with self.subTest(case=label):
                self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, edit(checkpoint)))
        exact = self._harness(CHUNK1_QUOTED + "\n\n" + CHUNK2, {"three_pass_quoted_must_be_spoken": False})
        _, exact_checkpoint, _ = exact.run_and_cancel(_exact_regions, cancel_after_chunks=1)
        exact_checkpoint.pop("resolutions")
        self.assertEqual([], _refusal_fields(exact, exact_checkpoint))

    def test_near_miss_chunks_are_refused_on_resume(self):
        # Proves the chosen trade-off: the worker accepts a near miss only after
        # retries it does not record, so recovery cannot tell a real near miss
        # from a forged label and refuses both, as before #3250.
        for label, source_text, chunk_size, responder, expected in (
            ("exhaustion near miss", PARA_A + "\n\n" + PARA_B + "\n\n" + CHUNK2, 750,
             _near_miss_missing_run, "near_miss"),
            ("recombination near miss", (PARA_A + " " + PARA_B) + "\n\n" + (PARA_C + " " + PARA_D) + "\n\n" + CHUNK2,
             1500, _adaptive_split_recomb_near_miss, "recombination_near_miss"),
        ):
            with self.subTest(case=label):
                harness = self._harness(source_text, {"three_pass_quoted_must_be_spoken": False}, chunk_size)
                _, checkpoint, cancelled = harness.run_and_cancel(responder, cancel_after_chunks=1)
                self.assertTrue(cancelled)
                self.assertEqual([expected], checkpoint["resolutions"])
                self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, checkpoint))

    def test_literal_run_is_checked_with_the_literal_audit(self):
        # Proves: recovery applies the admitted run's literal word audit, so a
        # dropped word the ordinary gate would accept is refused.
        harness = self._harness(PARA_A + "\n\n" + PARA_B + "\n\n" + CHUNK2,
                                {"three_pass_quoted_must_be_spoken": False}, 750,
                                script.GenerateScriptRequest(literal_source_preserving=True))
        receipt, checkpoint, _ = harness.run_and_cancel(_drop_comma, cancel_after_chunks=1)
        self.assertTrue(worker.is_spec_literal_source_preserving(receipt["spec"]))
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        dropped = json.loads(json.dumps(checkpoint))
        dropped["segmented"][-1]["text"] = _drop_words(dropped["segmented"][-1]["text"], 5, 6)
        self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, dropped))
        self.assertEqual({"literal_source_preserving": True},
                         {key: value for key, value in ruijerd_script_recovery_admission.get_spec_segment_controls(receipt["spec"]).items()
                          if key == "literal_source_preserving"})
        # The run's options decide, as they do for the resumed worker, even
        # where the spec's params record the other value.
        for in_params, in_options in ((False, True), (True, False)):
            with self.subTest(params=in_params, options=in_options):
                spec = json.loads(json.dumps(receipt["spec"]))
                spec["params"]["literal_source_preserving"] = in_params
                spec["options"]["literal_source_preserving"] = in_options
                self.assertIs(in_options, worker.is_spec_literal_source_preserving(spec))
                self.assertIs(in_options, ruijerd_script_recovery_admission.get_spec_segment_controls(spec)["literal_source_preserving"])

    def test_without_a_recomputed_quote_decision_only_exact_rows_match(self):
        # Proves: the gate path needs the caller's per-chunk quote decision. A
        # missing, short or non-boolean decision list falls back to the exact
        # comparison, so gate-accepted rows are refused and exact rows still match.
        import pass_quality
        chunks = [PARA_A, PARA_B]
        rows = _drop_comma(PARA_A)
        self.assertNotEqual(_exact_regions(PARA_A), rows)

        def matches(segmented, quote_resolutions):
            return pass_quality.is_completed_prefix_matching(
                segmented, chunks, 1, segment_controls=dict(_QUOTED_OFF),
                quote_resolutions=quote_resolutions, resolutions=["clean"])

        self.assertTrue(matches(rows, [None]))
        for label, decision in (("missing", None), ("short", []), ("not a resolution", [0]),
                                ("model label as decision", ["clean"]), ("text", ["False"])):
            with self.subTest(decision=label):
                self.assertFalse(matches(rows, decision))
                self.assertTrue(matches(_exact_regions(PARA_A), decision))


class Step1RecoveryBranchTests(unittest.TestCase):
    """#3250 L3: each refusal branch of the per-chunk check has a test."""

    def test_chunk_counts_must_be_positive_even_for_exact_rows(self):
        # Proves: a zero chunk count is refused before the exact comparison,
        # both when every row is exact (the exact path would otherwise offer
        # it) and when a chunk differs, and an extra row after a quote-settled
        # chunk's last row is refused.
        exact = _Step1CancelHarness(PARA_A + "\n\n" + PARA_B + "\n\n" + PARA_C)
        self.addCleanup(exact.close)
        _, checkpoint, _ = exact.run_and_cancel(_exact_regions, cancel_after_chunks=2)
        self.assertEqual([], _refusal_fields(exact, checkpoint))
        total = len(checkpoint["segmented"])
        self.assertEqual(["checkpoint.segmented"],
                         _refusal_fields(exact, dict(checkpoint, segment_chunk_counts=[0, total])))
        harness = _Step1CancelHarness(CHUNK1_QUOTED + "\n\n" + PARA_A + "\n\n" + PARA_B)
        self.addCleanup(harness.close)
        _, checkpoint, _ = harness.run_and_cancel(_drop_comma, cancel_after_chunks=2)
        self.assertEqual(["quote_presegmented", "clean"], checkpoint["resolutions"])
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        total = len(checkpoint["segmented"])
        self.assertEqual(["checkpoint.segmented"],
                         _refusal_fields(harness, dict(checkpoint, segment_chunk_counts=[0, total])))
        first = checkpoint["segment_chunk_counts"][0]
        extra = json.loads(json.dumps(checkpoint))
        extra["segmented"].insert(first, {"type": "NARRATOR", "text": "Nobody wrote this line."})
        extra["segment_chunk_counts"] = [first + 1, total - first]
        self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, extra))

    def test_legacy_quote_settled_chunk_before_a_model_chunk_is_checked_exactly(self):
        # Proves: without chunk counts, a quote-settled chunk that is not the
        # last must still match its quote marks exactly; the search does not
        # skip it when no exact end exists.
        harness = _Step1CancelHarness(CHUNK1_QUOTED + "\n\n" + PARA_A + "\n\n" + PARA_B)
        self.addCleanup(harness.close)
        _, checkpoint, _ = harness.run_and_cancel(_drop_comma, cancel_after_chunks=2)
        self.assertEqual(["quote_presegmented", "clean"], checkpoint["resolutions"])
        first = checkpoint.pop("segment_chunk_counts")[0]
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        altered = json.loads(json.dumps(checkpoint))
        narration = [row for row in altered["segmented"][:first] if row["type"] == "NARRATOR" and "," in row["text"]]
        narration[0]["text"] = narration[0]["text"].replace(",", "", 1)
        self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, altered))

    def test_model_system_runs_settle_no_chunk_by_quote_marks(self):
        # Proves: the worker and recovery share one quote decision, and a run
        # that lets the model find system messages sends every chunk to the
        # model, so recovery never applies the exact check to it.
        controls = dict(_QUOTED_OFF, quoted_must_be_spoken=True)
        self.assertEqual(["quote_presegmented", None],
                         worker.get_step1_quote_resolutions([CHUNK1_QUOTED, PARA_B], controls))
        controls["model_system"] = True
        self.assertEqual([None, None], worker.get_step1_quote_resolutions([CHUNK1_QUOTED, PARA_B], controls))
        self.assertEqual(["model_system", "model_system"],
                         [reason for _, _, reason in worker.get_step1_quote_decisions(
                             [CHUNK1_QUOTED, PARA_B], SimpleNamespace(**controls))])

    def test_lexical_model_chunk_is_read_with_the_lexical_classification(self):
        # Proves: in "lexical" mode recovery reads a model chunk's quoted term
        # as narration, as segment_chunk's gate does, so the same rows pass both.
        chunk = ("The old warehouse by the quay was known as “the Lantern House” among the sailors, though "
                 "nobody remembered why, and the brass lantern above its door had long since gone dark.")
        params = SimpleNamespace(segmentation="lexical", quoted_must_be_spoken=True, unquoted_must_be_narrator=True,
                                 auto_quote_roles=False, bracket_roles=None, model_system=False,
                                 literal_source_preserving=False)
        analysis = worker.classify_lexical_quote_regions(chunk, worker.analyze_outer_quote_regions(chunk))
        rows = [{"type": "NARRATOR", "text": region["text"]} for region in analysis["regions"]]
        rows[-1]["text"] = rows[-1]["text"].replace(",", "", 1)
        self.assertEqual("LEXICAL_QUOTE", analysis["regions"][1].get("quote_role"))
        self.assertTrue(worker.validate_segment_for_params(chunk, rows, params, analysis)["passed"])
        controls = vars(params)
        for mode, expected in (("lexical", True), ("auto", False)):
            with self.subTest(segmentation=mode):
                self.assertIs(expected, worker.is_completed_prefix_matching(
                    rows, [chunk, CHUNK2], 1, segment_controls=dict(controls, segmentation=mode),
                    quote_resolutions=[None], resolutions=["clean"], segment_chunk_counts=[len(rows)]))

    def test_resumed_legacy_checkpoint_stays_legacy_and_offers_resume(self):
        # Proves: a checkpoint saved before segment_chunk_counts existed can be
        # resumed and cancelled again; it keeps no counts list and recovery
        # still offers resume (MS1).
        source = "\n\n".join(_ledger_paragraph(index) for index in range(8))
        harness = _Step1CancelHarness(source, chunk_size=600)
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(
            _sentence_rows_one_word_changed, cancel_after_chunks=2)
        self.assertTrue(cancelled)
        self.assertGreaterEqual(receipt["chunk_count"], 5)
        self.assertEqual(2, checkpoint["chunks_done"])
        cp_path = worker.three_pass_checkpoint_path(str(harness.script_path))
        legacy = dict(checkpoint)
        legacy.pop("segment_chunk_counts", None)
        atomic_json_write(legacy, cp_path, allow_nonatomic_fallback=False)
        _, resumed, cancelled_again = harness.run_and_cancel(
            _sentence_rows_one_word_changed, cancel_after_chunks=4)
        self.assertTrue(cancelled_again)
        self.assertEqual(4, resumed["chunks_done"])
        self.assertNotIn("segment_chunk_counts", resumed)
        self.assertEqual([], _refusal_fields(harness, resumed))

    def test_legacy_checkpoint_with_source_label_rows_offers_resume(self):
        # Proves: a legacy checkpoint (no chunk counts) whose model rows carry
        # source_label and drop printed speaker labels is offered; the legacy
        # search leaves out the token band for a source the quote analysis
        # marks with labels (MS5).
        import pass_quality

        def labelled_paragraph(index):
            first, second = ("Beatrice", "Anne") if index % 2 == 0 else ("Tomas", "Mira")
            place = ("bridge", "harbor", "chapel", "market")[index % 4]
            return (first + ' “Did you see the ' + place + '?” ' + second + ' “I passed it at dusk.” '
                    + first + ' “Wait for me there.” ' + second + ' “I will go now, watch '
                    + str(index) + '.”')

        def labelled_rows(chunk):
            rows = []
            for region in pass_quality.split_outer_quote_regions(chunk):
                if not region.get("text", "").strip():
                    continue
                row = {"type": region["type"], "text": region["text"]}
                if region.get("source_label"):
                    row["source_label"] = region["source_label"]
                rows.append(row)
            return rows

        source = "\n\n".join(labelled_paragraph(index) for index in range(12))
        harness = _Step1CancelHarness(
            source,
            config_overrides={"three_pass_segmentation": "llm", "three_pass_quoted_must_be_spoken": True},
            chunk_size=520)
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(labelled_rows, cancel_after_chunks=2)
        self.assertTrue(cancelled)
        self.assertEqual(2, checkpoint["chunks_done"])
        self.assertEqual(["clean", "clean"], checkpoint["resolutions"])
        self.assertTrue(any(row.get("source_label") for row in checkpoint["segmented"]))
        checkpoint.pop("segment_chunk_counts")
        self.assertEqual([], _refusal_fields(harness, checkpoint))

    def test_checkpoint_validator_refuses_segment_chunk_counts_of_wrong_length(self):
        # Proves: validate_three_pass_checkpoint refuses a counts list whose
        # length is not chunks_done, even when its sum equals len(segmented) (MS12).
        checkpoint = {
            "stage": "segment", "chunks_done": 2,
            "segmented": [{"type": "NARRATOR", "text": "Alpha."},
                          {"type": "NARRATOR", "text": "Beta."}],
            "named": [None, None], "annotated": [None, None],
            "resolutions": ["clean", "clean"], "elapsed_s": {}, "diagnostic_failures": [],
        }
        worker.validate_three_pass_checkpoint(dict(checkpoint, segment_chunk_counts=[1, 1]))
        with self.assertRaisesRegex(ValueError, "segment_chunk_counts"):
            worker.validate_three_pass_checkpoint(dict(checkpoint, segment_chunk_counts=[2]))

    def test_interrupted_cut_trims_chunk_counts_to_the_diagnostic_prefix(self):
        # Proves: the worker's own resume check reads the chunk counts and labels
        # only for the chunks it keeps when a diagnostic run failed a later chunk.
        rows = _exact_regions(PARA_A)
        checkpoint = {
            "chunks_done": 2, "stage": "segment", "segmented": rows,
            "resolutions": ["clean", "fail"], "segment_chunk_counts": [len(rows), 0],
            "diagnostic_failures": [{"pass": "segment", "chunk": 2}],
            "diagnostic_segment_resume": {"chunks_done": 1, "segmented_entries": len(rows)},
        }
        records = [{"text": text} for text in (PARA_A, PARA_B, CHUNK2)]
        cut = {"code": "held", "message": "held"}
        with patch_family(THREE_PASS_FAMILY, "get_checkpoint_segment_cut", return_value=cut):
            self.assertIs(cut, worker.get_interrupted_checkpoint_cut(records, checkpoint, dict(_QUOTED_OFF)))
            with self.assertRaises(ValueError):
                worker.get_interrupted_checkpoint_cut(records, dict(checkpoint, segmented=rows[:-1] + [
                    {"type": "NARRATOR", "text": "Nobody wrote this line."}]), dict(_QUOTED_OFF))

    def test_diagnostic_resume_trims_chunk_counts_before_appending(self):
        # Proves: after a diagnostic run, the retry keeps one chunk count per
        # kept chunk, so the saved counts still add up to the saved rows.
        from tests.test_three_pass_checkpoint_recovery import delivery_client
        from generate_script import LLMGenParams
        source = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunks = [record["text"] for record in worker.split_into_chunk_records(source, max_size=18)]
        self.assertEqual(3, len(chunks))
        params = LLMGenParams(max_tokens=500, segmentation="llm", structured_output="off")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = str(Path(tmp) / "book.json")

            def first(client, model, chunk, params, **kwargs):
                if chunk == chunks[1]:
                    kwargs["failure_sink"].append({"low_source_token_recall"})
                    return []
                return [{"type": "NARRATOR", "text": chunk}]

            with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively", side_effect=first):
                worker.run_three_pass(delivery_client(), "fixture", source, params, 18,
                                      output_path=path, collect_all_failures=True)
            checkpoint_path = Path(worker.three_pass_checkpoint_path(path))
            self.assertEqual([1, 0, 1], json.loads(checkpoint_path.read_text())["segment_chunk_counts"])
            with patch_family(THREE_PASS_FAMILY, "segment_chunk_adaptively",
                              side_effect=lambda client, model, chunk, params, **kwargs: [
                                  {"type": "NARRATOR", "text": chunk}]):
                worker.run_three_pass(delivery_client(), "fixture", source, params, 18,
                                      output_path=path, collect_all_failures=True)
            final = json.loads(checkpoint_path.read_text())
        self.assertEqual([1, 1, 1], final["segment_chunk_counts"])
        worker.validate_three_pass_checkpoint(final)


class Step1SystemBracketHolderGateTests(unittest.TestCase):
    """Round 6: the recovery gate path bounds holder typings and refuses holder-path misses."""

    def _assert_refused_409(self, harness, checkpoint):
        atomic_json_write(checkpoint, worker.three_pass_checkpoint_path(str(harness.script_path)),
                          allow_nonatomic_fallback=False)
        refusals = []
        real_record = script.record_recovery_refusal

        def spy(kind, field, expected=ruijerd_skip_source_check._NOT_COMPARED, found=ruijerd_skip_source_check._NOT_COMPARED):
            refusals.append(field)
            return real_record(kind, field, expected, found)

        with patch_family(SCRIPT_ROUTER_FAMILY, "record_recovery_refusal", side_effect=spy):
            with self.assertRaises(HTTPException) as caught:
                script.ensure_script_recovery_response()
        self.assertEqual(409, caught.exception.status_code)
        self.assertEqual(["checkpoint.segmented"], refusals)

    def test_refused_chunk_with_sixteen_system_bracket_holders_calls_gate_at_most_twice(self):
        # Proves: a refused chunk with 16 whole System bracket paragraphs
        # reaches validate_segment_for_controls at most twice. Round 5 tried
        # 2^16 SYSTEM/NARRATOR mixes under the book journal lock (M1).
        import bracket_roles
        import pass_quality
        chunk, rows = _sixteen_system_bracket_holders_chunk()
        roles = bracket_roles.get_bracket_roles({"square": "system"})
        controls = {
            "segmentation": "auto",
            "quoted_must_be_spoken": True,
            "unquoted_must_be_narrator": True,
            "auto_quote_roles": False,
            "bracket_roles": roles,
            "model_system": True,
            "literal_source_preserving": False,
        }
        chunks = [chunk, "The end came quietly after that night."]
        analysis = next(pass_quality.iter_chunk_quote_analyses(
            chunks, auto_quote_roles=False, bracket_roles=roles))
        self.assertEqual(16, len(bracket_roles.get_system_bracket_holders(
            chunk, rows, analysis, roles, auto_quote_roles=False)))
        quote_resolutions = worker.get_step1_quote_resolutions(chunks, controls, 1)
        calls = [0]
        real_gate = pass_quality.validate_segment_for_controls

        def counting_gate(*args, **kwargs):
            calls[0] += 1
            if calls[0] > 2:
                raise AssertionError(
                    f"validate_segment_for_controls called {calls[0]} times for one refused chunk")
            return real_gate(*args, **kwargs)

        with patch_family(PASS_QUALITY_FAMILY, "validate_segment_for_controls", side_effect=counting_gate):
            offered = pass_quality.is_completed_prefix_matching(
                rows, chunks, 1, auto_quote_roles=False, bracket_roles=roles, model_system=True,
                segment_controls=controls, quote_resolutions=quote_resolutions,
                resolutions=["near_miss"], segment_chunk_counts=[len(rows)])
        self.assertFalse(offered)
        self.assertLessEqual(calls[0], 2)

    def test_cancelled_step1_near_miss_with_system_bracket_paragraph_is_refused(self):
        # Proves: a cancelled run whose chunk holds one whole System bracket
        # paragraph and a dropped six-word run (resolution near_miss) is
        # refused with 409 checkpoint.segmented on the holder path, not offered.
        first = "\n\n".join([
            "Mira read the next line of the window slowly while the lantern hissed beside the cold stone wall "
            "of the old mill, and she marked the hour before the evening bell rang across the quiet harbor.",
            "[Strength increased by one point, level 0.]",
            "She closed the shutters and walked toward the village square while the tide slipped away from the stone quay.",
        ])
        rest = "\n\n".join(
            f"The road home was long and quiet, and the snow kept falling on the pines in hour {hour}."
            for hour in range(10))

        def responder(chunk):
            rows = []
            for part in (part.strip() for part in chunk.split("\n\n")):
                if not part:
                    continue
                if part.startswith("She closed the shutters"):
                    words = part.split()
                    part = " ".join(words[:3] + words[9:])
                rows.append({"type": "NARRATOR", "text": part})
            return rows

        harness = _Step1CancelHarness(first + "\n\n" + rest, chunk_size=max(500, len(first) + 40),
                                      state_extra=_SYSTEM_BRACKET_STATE)
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(responder, cancel_after_chunks=1)
        self.assertGreaterEqual(receipt["chunk_count"], 2)
        self.assertTrue(cancelled)
        self.assertEqual(1, checkpoint["chunks_done"])
        self.assertEqual(["near_miss"], checkpoint["resolutions"])
        self.assertTrue(any(row.get("bracket_role") == "system" for row in checkpoint["segmented"]))
        self._assert_refused_409(harness, checkpoint)

    def test_tampered_checkpoint_with_system_bracket_paragraph_and_dropped_run_is_refused(self):
        # Proves: a tampered checkpoint whose chunk holds a whole System bracket
        # paragraph and a dropped six-word narration run is refused with 409
        # checkpoint.segmented on the holder path.
        harness = _Step1CancelHarness(
            _SYSTEM_BRACKET_SOURCE, chunk_size=550, state_extra=_SYSTEM_BRACKET_STATE)
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(
            _system_bracket_one_word_rows, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        self.assertTrue(any(row.get("bracket_role") == "system" for row in checkpoint["segmented"]))
        tampered = json.loads(json.dumps(checkpoint))
        narration = next(row for row in tampered["segmented"]
                         if row.get("bracket_role") != "system" and len(row["text"].split()) >= 12)
        words = narration["text"].split()
        narration["text"] = " ".join(words[:2] + words[8:])
        self._assert_refused_409(harness, tampered)

    def test_checkpoint_with_system_bracket_holder_typed_spoken_is_refused_when_model_system_off(self):
        # Proves: the holder retype runs only when model_system is on (S5C).
        # With model_system off, a tampered SPOKEN row holding a whole System
        # bracket paragraph in a quoted chunk is still refused, not retyped
        # NARRATOR and accepted.
        source = "\n\n".join([CHUNK1_QUOTED, _SYSTEM_BRACKET_PARA, PARA_B])
        harness = _Step1CancelHarness(
            source,
            config_overrides={"three_pass_quoted_must_be_spoken": False},
            chunk_size=600,
            state_extra={"three_pass_bracket_roles": {"square": "system"}},
        )
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(_exact_paragraph_rows, cancel_after_chunks=1)
        self.assertTrue(cancelled)
        holder = next(row for row in checkpoint["segmented"] if row.get("bracket_role") == "system")
        holder["type"] = "SPOKEN"
        narration = next(row for row in checkpoint["segmented"]
                         if row.get("bracket_role") is None and row["type"] == "NARRATOR")
        narration["text"] = narration["text"].replace("Mira stopped", "Mira paused", 1)
        self.assertNotEqual(CHUNK1_QUOTED, narration["text"])
        self._assert_refused_409(harness, checkpoint)

    def test_cancelled_step1_with_merged_spoken_notice_resumes(self):
        # The worker keeps the label with the bracket. Recovery must gate it as speech.
        harness = _Step1CancelHarness(
            _NOTICE_SOURCE, config_overrides=_NOTICE_CONTROLS, chunk_size=500,
            state_extra=_SYSTEM_BRACKET_STATE)
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(_merged_notice_rows)
        self.assertTrue(cancelled)
        self.assertEqual(1, checkpoint["chunks_done"])
        self.assertEqual(["clean"], checkpoint["resolutions"])
        self.assertEqual({"type": "SPOKEN", "text": "[Quest updated.] Notice:"},
                         checkpoint["segmented"][1])
        response = script.ensure_script_recovery_response()
        self.assertTrue(response["recoverable"])
        self.assertEqual("incomplete", response["status"])

    def test_merged_system_row_still_requires_exact_narration_words(self):
        # A merged SYSTEM row survives storage intact. Changing one word in
        # another row must fail the same exact-word check as a model reply.
        source = "\n\n".join([_MILL_INTRO, "She smiled at the map.", "[Quest updated.]", PARA_B, PARA_C])

        def responder(chunk):
            return [
                {"type": "NARRATOR", "text": _MILL_INTRO},
                {"type": "SYSTEM", "text": "She smiled at the map. [Quest updated.]"},
                *_exact_paragraph_rows(chunk.split("[Quest updated.]", 1)[1]),
            ]

        harness = _Step1CancelHarness(source, chunk_size=500, state_extra=_SYSTEM_BRACKET_STATE)
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(responder)
        self.assertTrue(cancelled)
        self.assertEqual(["clean"], checkpoint["resolutions"])
        self.assertEqual({"type": "NARRATOR", "bracket_role": "system",
                          "text": "She smiled at the map. [Quest updated.]"}, checkpoint["segmented"][1])
        self.assertTrue(script.ensure_script_recovery_response()["recoverable"])
        checkpoint["segmented"][0]["text"] = _MILL_INTRO.replace("old mill", "grey mill")
        self._assert_refused_409(harness, checkpoint)

    def _cancel_with_merged_row(self, kind, text):
        """-> a cancelled run whose model gave the System paragraph and the line before it one row."""
        source = "\n\n".join([_MILL_INTRO, "She smiled at the map.", "[Quest updated.]", PARA_B, PARA_C])
        harness = _Step1CancelHarness(source, chunk_size=500, state_extra=_SYSTEM_BRACKET_STATE)
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(lambda chunk: [
            {"type": "NARRATOR", "text": _MILL_INTRO}, {"type": kind, "text": text},
            *_exact_paragraph_rows(chunk.split("[Quest updated.]", 1)[1])])
        self.assertTrue(cancelled)
        self.assertEqual(["clean"], checkpoint["resolutions"])
        self.assertTrue(script.ensure_script_recovery_response()["recoverable"])
        return harness, checkpoint

    def test_merged_system_row_without_its_marker_is_refused(self):
        # #3272: the worker splits narration at a System paragraph, so it cannot have saved this row as NARRATOR.
        for counted in (True, False):
            with self.subTest(counted=counted):
                harness, checkpoint = self._cancel_with_merged_row("SYSTEM", "She smiled at the map. [Quest updated.]")
                if not counted:
                    del checkpoint["segment_chunk_counts"]
                del checkpoint["segmented"][1]["bracket_role"]
                self._assert_refused_409(harness, checkpoint)
                checkpoint["segmented"][0]["text"] = _MILL_INTRO.replace("old mill", "grey mill")
                self._assert_refused_409(harness, checkpoint)

    def test_worker_splits_a_narrated_system_paragraph_and_resumes_it(self):
        _, checkpoint = self._cancel_with_merged_row("NARRATOR", "She smiled at the map. [Quest updated.]")
        self.assertEqual([{"type": "NARRATOR", "text": "She smiled at the map."},
                          {"type": "NARRATOR", "bracket_role": "system", "text": "[Quest updated.]"}],
                         checkpoint["segmented"][1:3])

    def test_narrated_row_that_the_worker_could_not_split_resumes(self):
        # The gate takes one changed word, and then the worker cannot find the paragraph in the row. It saves the row whole.
        text = "She grinned at the map. [Quest updated.]"
        _, checkpoint = self._cancel_with_merged_row("NARRATOR", text)
        self.assertEqual({"type": "NARRATOR", "text": text}, checkpoint["segmented"][1])

    def test_only_a_paragraph_that_the_worker_splits_shows_an_unsplit_row(self):
        chunk = "‘Wait…’\n\n[Hello?]\n\n“Go home,” he said."
        merged = {"type": "NARRATOR", "text": "‘Wait…’ [Hello?]"}
        rest = _exact_paragraph_rows("“Go home,” he said.")
        # A SYSTEM row with one half of a quotation: the worker then reads the paragraph as speech and leaves the row whole.
        half = [{"type": "SYSTEM", "text": "“Go"}, {"type": "NARRATOR", "text": "home,” he said."}]
        for role, rows, unsplit in (("system", [merged, *rest], True), ("system", [merged, *half], False),
                                    ("speech", [merged, *rest], False)):
            with self.subTest(role=role, rows=rows):
                analysis, roles = analyze_outer_quote_regions(chunk), {"square": role, "angle": "system"}
                paragraphs = br.get_bracket_paragraphs(chunk, analysis, roles, system_rows=rows)
                self.assertEqual(rows[1:] == rest, br.get_bracket_role_rows(chunk, rows, paragraphs)[0] != rows)
                self.assertEqual(unsplit, br.has_unsplit_system_paragraph(chunk, rows, analysis, roles))

    def test_model_system_override_of_speech_paragraph_requires_exact_narration_words(self):
        # The book would store a Speech row. Only the model can have saved
        # this exact paragraph as System, so its exact-word check still applies.
        def responder(chunk):
            rows = _exact_paragraph_rows(chunk)
            for row in rows:
                if row["text"] == _SYSTEM_BRACKET_PARA:
                    row["type"] = "SYSTEM"
            return rows

        harness = _Step1CancelHarness(
            _SYSTEM_BRACKET_SOURCE, chunk_size=550,
            state_extra={"three_pass_bracket_roles": {"square": "speech"}, "model_system": True})
        self.addCleanup(harness.close)
        _, checkpoint, cancelled = harness.run_and_cancel(responder)
        self.assertTrue(cancelled)
        self.assertEqual(["clean"], checkpoint["resolutions"])
        self.assertEqual({"type": "NARRATOR", "bracket_role": "system", "text": _SYSTEM_BRACKET_PARA},
                         checkpoint["segmented"][1])
        self.assertTrue(script.ensure_script_recovery_response()["recoverable"])
        narration = checkpoint["segmented"][0]
        self.assertIn("slowly", narration["text"])
        narration["text"] = narration["text"].replace("slowly", "gently", 1)
        self._assert_refused_409(harness, checkpoint)

    def test_exact_spoken_system_paragraph_is_narration_only_in_the_gate_view(self):
        # An exact paragraph gets the source type even when supplied as SPOKEN.
        import bracket_roles
        import pass_quality
        chunk = "\n\n".join([_MILL_INTRO, "[Quest updated.]", "“The gate opens at dawn.”"])
        roles = bracket_roles.get_bracket_roles({"square": "system"})
        analysis = next(pass_quality.iter_chunk_quote_analyses([chunk], bracket_roles=roles))
        rows = _exact_paragraph_rows(chunk)
        rows[1]["type"] = "SPOKEN"
        with patch_family(PASS_QUALITY_FAMILY, "get_segment_chunk_quality",
                          wraps=pass_quality.get_segment_chunk_quality) as gate:
            self.assertTrue(pass_quality._matches_accepted_segment_chunk(
                rows, chunk, analysis, quote_settled=False, bracket_roles=roles, model_system=True))
        gate.assert_called_once()
        self.assertEqual("NARRATOR", gate.call_args.args[1][1]["type"])
        self.assertEqual("SPOKEN", rows[1]["type"])

    def test_cancelled_step1_with_split_system_bracket_paragraph_and_changed_narration_word_resumes(self):
        # Proves: rows that together cover a whole System bracket paragraph are
        # holder rows too. The worker gate accepted the split reply with one
        # narration word changed; recovery must offer resume instead of
        # retyping the split rows SYSTEM and refusing the changed word.
        def responder(chunk):
            rows = []
            for part in (part.strip() for part in chunk.split("\n\n")):
                if not part:
                    continue
                if part.startswith("[") and part.endswith("]"):
                    words = part.split()
                    middle = len(words) // 2
                    rows.append({"type": "NARRATOR", "text": " ".join(words[:middle])})
                    rows.append({"type": "NARRATOR", "text": " ".join(words[middle:])})
                else:
                    rows.append({"type": "NARRATOR", "text": part.replace("slowly", "gently", 1)})
            return rows

        harness = _Step1CancelHarness(
            _SYSTEM_BRACKET_SOURCE, chunk_size=550, state_extra=_SYSTEM_BRACKET_STATE)
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(responder, cancel_after_chunks=1)
        self.assertGreaterEqual(receipt["chunk_count"], 2)
        self.assertTrue(cancelled)
        self.assertEqual(1, checkpoint["chunks_done"])
        self.assertEqual(["clean"], checkpoint["resolutions"])
        self.assertEqual(2, sum(1 for row in checkpoint["segmented"]
                                if row.get("bracket_role") == "system"))
        response = script.ensure_script_recovery_response()
        self.assertTrue(response["recoverable"])
        self.assertEqual("incomplete", response["status"])


class ManualRecoveryAgreementTests(unittest.TestCase):
    """A pasted Step 1 reply gets the same verdict from manual recovery and the next recovery check."""

    def _failed_segment(self, source_text):
        from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads
        case = {"case": "issue-3250-manual", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        harness = _Harness(case, config=_config(force_segment_llm=True, custom_chunk=600),
                           source_text=source_text)
        self.addCleanup(harness.close)
        command, _receipt_path, _digest, _receipt = harness.admit()
        harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail")
        checkpoint_path = Path(worker.three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(checkpoint_path.read_text())
        return checkpoint_path, script.get_script_recovery_token(checkpoint), checkpoint["failed"]["source"]

    def test_pasted_reply_whose_only_finding_is_a_dropped_run_is_refused_with_the_gate_report(self):
        # Proves: apply_manual_recovery refuses a pasted reply whose only gate
        # finding is missing_source_run and returns that gate report, so the
        # paste can be fixed on the same page; the checkpoint stays on the
        # failed chunk.
        import pass_quality
        checkpoint_path, token, chunk = self._failed_segment(_ledger_paragraph(0))
        dropped_run = [{"type": "NARRATOR", "text": _drop_words(chunk, 20, 26)}]
        report = pass_quality.validate_segment_for_controls(chunk, dropped_run)
        self.assertEqual({"missing_source_run"}, {finding["code"] for finding in report["findings"]})
        refused = script.apply_manual_recovery(dropped_run, "manual", expected_checkpoint_token=token)
        self.assertFalse(refused["accepted"], refused)
        self.assertFalse(refused["report"]["passed"])
        self.assertEqual({"missing_source_run"},
                         {finding["code"] for finding in refused["report"]["findings"]})
        saved = json.loads(checkpoint_path.read_text())
        self.assertEqual(("segment_failed", 0), (saved["stage"], saved["chunks_done"]))

    def test_diagnostic_collected_zero_count_is_replaced_by_manual_paste(self):
        # Proves: after a run collects a chunk failure, the checkpoint has
        # chunks_done advanced past the failed chunk and a 0 count at its
        # index. A manual paste replaces that 0 rather than appending, so the
        # next recovery check offers resume (MS10).
        from tests.test_recovery_validation_matrix import _Harness, _config
        source = "\n\n".join(_ledger_paragraph(index) for index in range(3))
        case = {"case": "issue-3250-diagnostic", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        harness = _Harness(case, config=_config(force_segment_llm=True, custom_chunk=600),
                           source_text=source)
        self.addCleanup(harness.close)
        command, _receipt_path, _digest, _receipt = harness.admit()

        def create(**kwargs):
            text = "\n".join(str(message.get("content", "")) for message in kwargs.get("messages", [])
                             if isinstance(message, dict))
            match = re.search(r"SOURCE TEXT:\s*(.*)", text, re.DOTALL)
            chunk = match.group(1).strip() if match else text
            if "watch 1 line" in chunk:
                raise RuntimeError("synthetic segment failure on the second paragraph")
            rows = [{"type": "NARRATOR", "text": part.strip()}
                    for part in re.split(r"(?<=[.!?])\s+", chunk) if part.strip()]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(rows)),
                                         finish_reason="stop")],
                usage=None)

        def factory(*_args, **_kwargs):
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        harness.worker(command, factory, policy="fail")
        checkpoint_path = Path(worker.three_pass_checkpoint_path(str(harness.script_path)))
        original = json.loads(checkpoint_path.read_text())
        failed_chunk = original["failed"]["chunk"]
        self.assertEqual(failed_chunk - 1, original["chunks_done"])
        self.assertEqual(failed_chunk - 1, len(original["segment_chunk_counts"]))
        collected = json.loads(json.dumps(original))
        collected["chunks_done"] = failed_chunk
        collected["segment_chunk_counts"] = [*original["segment_chunk_counts"], 0]
        rows = [{"type": "NARRATOR", "text": original["failed"]["source"]}]
        token = script.get_script_recovery_token(collected)
        real_pair = script.ensure_recovery_identity_pair
        with patch_family(SCRIPT_ROUTER_FAMILY, "_load_failed_checkpoint", return_value=collected), \
                patch_family(SCRIPT_ROUTER_FAMILY, "ensure_recovery_identity_pair",
                             side_effect=lambda *_args, **kwargs: real_pair(
                                 original, *(_args[1:]), **kwargs)):
            result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
        self.assertTrue(result["accepted"], result)
        saved = json.loads(checkpoint_path.read_text())
        self.assertEqual(failed_chunk, saved["chunks_done"])
        self.assertEqual([*original["segment_chunk_counts"], len(rows)],
                         saved["segment_chunk_counts"])
        response = script.ensure_script_recovery_response()
        self.assertTrue(response["recoverable"])
        self.assertEqual("incomplete", response["status"])
        self.assertIsNone(response.get("failed_pass"))

    def _failed_step1_in_control(self, source_text, marker, *, overrides=None,
                                 state_extra=None, request=None, chunk_size=600):
        harness = _Step1CancelHarness(source_text, config_overrides=overrides or {},
                                      chunk_size=chunk_size, request=request)
        if state_extra:
            state = json.loads((harness.root / "state.json").read_text(encoding="utf-8"))
            state.update(state_extra)
            atomic_json_write(state, harness.root / "state.json")
        script.start_script_generation(script.BackgroundTasks(), str(harness.source), request)
        command = harness.scheduled[-1][4]

        def create(**kwargs):
            text = "\n".join(str(message.get("content", "")) for message in kwargs.get("messages", [])
                             if isinstance(message, dict))
            match = re.search(r"SOURCE TEXT:\s*(.*)", text, re.DOTALL)
            chunk = match.group(1).strip() if match else text
            payload = ([{"type": "NARRATOR", "text": "quill vapor nimbus static"}]
                       if marker in chunk else _exact_regions(chunk))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)),
                                         finish_reason="stop")],
                usage=None)

        def factory(*_args, **_kwargs):
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        with patch.object(sys, "argv", [command[0]] + list(command[3:])), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                worker.main(client_factory=factory)
            except SystemExit:
                pass
        checkpoint_path = worker.three_pass_checkpoint_path(str(harness.script_path))
        checkpoint = worker.load_generation_delta_checkpoint(checkpoint_path)
        self.assertIsNotNone(checkpoint)
        self.assertTrue(checkpoint.get("failed"), checkpoint.get("stage"))
        self.assertIn(marker, checkpoint["failed"]["source"])
        return harness, checkpoint_path, script.get_script_recovery_token(checkpoint), checkpoint

    def test_manual_paste_verdict_matches_recovery_for_each_reply(self):
        # Proves: across all 9 Step 1 control sets, a pasted reply
        # apply_manual_recovery accepts is offered by
        # ensure_script_recovery_response, and one it refuses leaves the failed
        # chunk waiting with the gate report while recovery still offers the
        # failed unit (no dead end). The target chunk holds a whole bracket
        # paragraph and a single-quoted term, so model_system, bracket_speech
        # and bracket_system reach their own gate branches; literal mode
        # refuses a changed word with literal_source_word_mismatch (#3250 L1).
        body = (
            "In watch 0 line the keeper carried the brass lantern slowly along the narrow harbor road, "
            "passed the old warehouse known as ‘Harbor Star’, and checked the iron gate before the evening bell rang. "
            "He walked back along the stone quay, counted the moored skiffs, and watched the cold wind move across the dark water."
        )
        bracket_para = "[Status: the harbor lantern still burns at the northern gate.]"
        source = "\n\n".join([body, bracket_para, _ledger_paragraph(1), _ledger_paragraph(2)])
        controls = (
            ("default", {}, {}),
            ("quoted_off", {"three_pass_quoted_must_be_spoken": False}, {}),
            ("unquoted_off", {"three_pass_unquoted_must_be_narrator": False}, {}),
            ("llm", {"three_pass_segmentation": "llm"}, {}),
            ("lexical", {"three_pass_segmentation": "lexical"}, {}),
            ("model_system", {}, {"model_system": True}),
            ("bracket_speech", {}, {"three_pass_bracket_roles": {"square": "speech"}}),
            ("bracket_system", {}, {"three_pass_bracket_roles": {"square": "system"},
                                    "model_system": True}),
            ("literal", {}, {}),
        )
        names = {name for name, _, _ in controls}
        accepting = {
            "exact": names,
            "one word changed": {"quoted_off", "unquoted_off", "llm", "lexical"},
            "dropped six-word run": set(),
            "system typed bracket paragraph": {"model_system", "bracket_system"},
            "speech typed bracket paragraph": {
                "quoted_off", "unquoted_off", "llm", "lexical", "bracket_speech"},
        }

        def build_rows(chunk, label):
            rows = []
            for part in (part.strip() for part in chunk.split("\n\n")):
                if not part:
                    continue
                if part.startswith("[") and part.endswith("]"):
                    kind = {"system typed bracket paragraph": "SYSTEM",
                            "speech typed bracket paragraph": "SPOKEN"}.get(label, "NARRATOR")
                    rows.append({"type": kind, "text": part})
                elif label == "one word changed":
                    rows.append({"type": "NARRATOR", "text": part.replace("keeper", "gardener", 1)})
                elif label == "dropped six-word run":
                    words = part.split()
                    rows.append({"type": "NARRATOR", "text": " ".join(words[:2] + words[8:])})
                else:
                    rows.append({"type": "NARRATOR", "text": part})
            return rows

        for name, overrides, state_extra in controls:
            request = (script.GenerateScriptRequest(literal_source_preserving=True)
                       if name == "literal" else None)
            for label in accepting:
                expected = name in accepting[label]
                with self.subTest(control=name, case=label):
                    harness, checkpoint_path, token, checkpoint = self._failed_step1_in_control(
                        source, "watch 0 line", overrides=overrides, state_extra=state_extra,
                        request=request, chunk_size=600)
                    try:
                        chunk = checkpoint["failed"]["source"]
                        self.assertIn(bracket_para, chunk)
                        self.assertIn("‘Harbor Star’", chunk)
                        rows = build_rows(chunk, label)
                        if label == "one word changed":
                            changed = " ".join(row["text"] for row in rows)
                            self.assertNotEqual(chunk, changed)
                            self.assertEqual(1, sum(a != b for a, b in zip(
                                chunk.split(), changed.split(), strict=True)))
                        result = script.apply_manual_recovery(
                            rows, "manual", expected_checkpoint_token=token)
                        self.assertIs(expected, result["accepted"], result)
                        response = script.ensure_script_recovery_response()
                        self.assertTrue(response["recoverable"])
                        saved = json.loads(Path(checkpoint_path).read_text())
                        if expected:
                            self.assertEqual("incomplete", response["status"])
                            self.assertIsNone(response.get("failed_pass"))
                            self.assertEqual(1, saved["chunks_done"])
                            self.assertEqual([len(saved["segmented"])], saved["segment_chunk_counts"])
                            self.assertEqual(["manual"], saved["resolutions"])
                        else:
                            self.assertEqual((0, "segment_failed"),
                                             (saved["chunks_done"], saved["stage"]))
                            codes = {finding["code"] for finding in result["report"]["findings"]}
                            if label == "dropped six-word run":
                                self.assertIn("missing_source_run", codes)
                            elif name == "literal" and label == "one word changed":
                                self.assertIn("literal_source_word_mismatch", codes)
                            elif label == "system typed bracket paragraph":
                                self.assertIn("invalid_type", codes)
                            else:
                                self.assertIn("quote_region_misclassified", codes)
                            self.assertEqual("failed", response["status"])
                            self.assertEqual(("segment", 1),
                                             (response.get("failed_pass"), response.get("failed_chunk")))
                    finally:
                        harness.close()

    def test_manual_paste_with_merged_spoken_notice_is_offered(self):
        # The next recovery check must accept the merged row that the paste saved.
        harness, checkpoint_path, token, checkpoint = self._failed_step1_in_control(
            _NOTICE_SOURCE, "[Quest updated.]", overrides=_NOTICE_CONTROLS,
            state_extra=_SYSTEM_BRACKET_STATE, chunk_size=500)
        self.addCleanup(harness.close)
        rows = _merged_notice_rows(checkpoint["failed"]["source"])
        result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
        self.assertTrue(result["accepted"], result)
        saved = worker.load_generation_delta_checkpoint(checkpoint_path)
        self.assertEqual(["manual"], saved["resolutions"])
        self.assertEqual({"type": "SPOKEN", "text": "[Quest updated.] Notice:"}, saved["segmented"][1])
        response = script.ensure_script_recovery_response()
        self.assertTrue(response["recoverable"])
        self.assertEqual("incomplete", response["status"])

    def test_manual_paste_with_system_bracket_paragraph_and_changed_narration_word_is_offered(self):
        # Proves: a paste with one narration word changed in a chunk holding a
        # whole System bracket paragraph is accepted by manual recovery and
        # then offered by recovery, the same verdict the worker's own gate
        # gave the reply (M1).
        harness, checkpoint_path, token, checkpoint = self._failed_step1_in_control(
            _SYSTEM_BRACKET_SOURCE, "harbor road", state_extra=_SYSTEM_BRACKET_STATE,
            chunk_size=600)
        try:
            chunk = checkpoint["failed"]["source"]
            self.assertIn(_SYSTEM_BRACKET_PARA, chunk)
            self.assertNotIn("“", chunk)
            rows = _system_bracket_one_word_rows(chunk)
            changed = " ".join(row["text"] for row in rows)
            self.assertNotEqual(chunk, changed)
            self.assertIn("gently", changed)
            self.assertNotIn("slowly", changed)
            self.assertEqual(1, sum(a != b for a, b in zip(
                chunk.split(), changed.split(), strict=True)))
            result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
            self.assertTrue(result["accepted"], result)
            response = script.ensure_script_recovery_response()
            self.assertTrue(response["recoverable"])
            self.assertEqual("incomplete", response["status"])
            saved = json.loads(Path(checkpoint_path).read_text())
            self.assertEqual(1, saved["chunks_done"])
            self.assertEqual(["manual"], saved["resolutions"])
            self.assertTrue(any(row.get("bracket_role") == "system" for row in saved["segmented"]))
        finally:
            harness.close()

    def test_manual_paste_in_lexical_mode_uses_lexical_classification(self):
        # Proves: in lexical mode manual recovery classifies a model chunk's
        # quoted term as narration through the same gate recovery applies, so
        # the model's classified rows are accepted and the run can resume.
        import pass_quality
        source = ("‘She told me “run” and I ran,’ said Anna. "
                  "The old warehouse down the lane was known as “the Lantern House” among the sailors.")
        harness, checkpoint_path, token, checkpoint = self._failed_step1_in_control(
            source, "the Lantern House", overrides={"three_pass_segmentation": "lexical"},
            chunk_size=600)
        try:
            command = harness.scheduled[-1][4]
            receipt = script.run_spec_receipt.load_receipt_file(
                command[command.index("--run-spec-receipt") + 1])
            controls = ruijerd_script_recovery_admission.get_spec_segment_controls(receipt["spec"])
            chunk = checkpoint["failed"]["source"]
            self.assertEqual([None], worker.get_step1_quote_resolutions([chunk], controls))
            analysis = pass_quality.classify_lexical_quote_regions(
                chunk, pass_quality.analyze_outer_quote_regions(chunk, auto_quote_roles=False))
            self.assertEqual("LEXICAL_QUOTE", analysis["regions"][2].get("quote_role"))
            rows = [{"type": region["type"], "text": region["text"].strip()}
                    for region in analysis["regions"] if region["text"].strip()]
            result = script.apply_manual_recovery(rows, "manual", expected_checkpoint_token=token)
            self.assertTrue(result["accepted"], result)
            response = script.ensure_script_recovery_response()
            self.assertTrue(response["recoverable"])
            self.assertEqual("incomplete", response["status"])
            self.assertIsNone(response.get("failed_pass"))
            saved = json.loads(Path(checkpoint_path).read_text())
            self.assertEqual(1, saved["chunks_done"])
            self.assertEqual(["manual"], saved["resolutions"])
        finally:
            harness.close()


class ManualRecoveryLegacyGateTests(unittest.TestCase):
    """Round 5 L1: each older-checkpoint branch of apply_manual_recovery's Step 1 gate."""

    SOURCE = ('"Where is he?" asked Holmes. "Gone," said I. Sherlock Holmes frowned and '
              'looked at the door for a long moment before he spoke again.')

    def _legacy(self, source, *, generation=None, edit_checkpoint=None):
        from tests import test_script_recovery as recovery
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        with patch.object(recovery, "SOURCE", source):
            script_path = recovery._write_first_chunk_failed_run(str(root))
        config_path = root / "config.json"
        if generation:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["generation"].update(generation)
            atomic_json_write(config, config_path)
        if edit_checkpoint is not None:
            checkpoint_path = Path(worker.three_pass_checkpoint_path(script_path))
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            edit_checkpoint(checkpoint)
            atomic_json_write(checkpoint, checkpoint_path, allow_nonatomic_fallback=False)
        return root, script_path

    def _apply(self, root, script_path, rows, *, extra_patches=()):
        with patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", script_path), \
                patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                patch.dict(script.process_state["script"], {"running": False}):
            for item in extra_patches:
                item.__enter__()
            try:
                return script.apply_manual_recovery(rows, "manual")
            finally:
                for item in reversed(extra_patches):
                    item.__exit__(None, None, None)

    def test_older_lexical_checkpoint_uses_lexical_classification(self):
        # Proves: an older checkpoint failed on chunk 1 in lexical mode is
        # gated after lexical classification, so a paste it accepts advances
        # instead of passing None to the classifier (S4C, no 500).
        source = "The old warehouse by the quay was known as “the Lantern House” among the sailors."
        rows = [
            {"type": "NARRATOR", "text": "The old warehouse by the quay was known as"},
            {"type": "NARRATOR", "text": "the Lantern House"},
            {"type": "NARRATOR", "text": "among the sailors."},
        ]
        root, script_path = self._legacy(
            source, generation={"three_pass_segmentation": "lexical"})
        try:
            result = self._apply(root, script_path, rows)
        except (AttributeError, TypeError) as error:
            self.fail(f"older lexical checkpoint gate raised {type(error).__name__}")
        self.assertTrue(result["accepted"], result)
        saved = json.loads(Path(worker.three_pass_checkpoint_path(script_path)).read_text(
            encoding="utf-8"))
        self.assertEqual((1, "segment"), (saved["chunks_done"], saved["stage"]))

    def test_older_auto_checkpoint_turns_auto_quote_roles_off(self):
        # Proves: an older checkpoint failed on chunk 1 in Auto mode is gated
        # without Auto quote roles even when the run's controls carry the Auto
        # policy, so a quote-marks paste it accepts advances (S4D).
        source = ("The old warehouse down the lane was known as “the Lantern House” "
                  "among the sailors before it closed.")
        rows = [
            {"type": "NARRATOR", "text": "The old warehouse down the lane was known as"},
            {"type": "SPOKEN", "text": "the Lantern House"},
            {"type": "NARRATOR", "text": "among the sailors before it closed."},
        ]
        root, script_path = self._legacy(source)
        result = self._apply(root, script_path, rows, extra_patches=[
            patch.object(ruijerd_script_recovery_admission, "get_spec_auto_quote_policy", return_value=True)])
        self.assertTrue(result["accepted"], result)

    def test_receiptless_failed_unit_unquoted_control_is_used(self):
        # Proves: a receipt-less checkpoint whose failed unit records
        # unquoted_must_be_narrator: false keeps that control in its gate, so
        # a pasted row with unquoted text as SPOKEN advances (S4H).
        source = self.SOURCE
        root, script_path = self._legacy(
            source,
            edit_checkpoint=lambda cp: cp["failed"].update(unquoted_must_be_narrator=False))
        result = self._apply(root, script_path, [{"type": "SPOKEN", "text": source}])
        self.assertTrue(result["accepted"], result)
        saved = json.loads(Path(worker.three_pass_checkpoint_path(script_path)).read_text(
            encoding="utf-8"))
        self.assertEqual((1, "segment"), (saved["chunks_done"], saved["stage"]))
        self.assertEqual(["SPOKEN"], [row["type"] for row in saved["segmented"]])

    def test_failed_chunk_with_unresolved_source_cut_refuses_paste_with_cut_finding(self):
        # Proves: a failed chunk whose saved boundary has an unresolved source
        # cut refuses a pasted split with the cut finding and leaves the
        # checkpoint unchanged, through the shared gate (S4E/P4F).
        from tests.test_recovery_validation_matrix import (
            AdmittedSegmentCutTests, _Harness, _config, _factory, _payloads)
        source = (AdmittedSegmentCutTests.PREFIX
                  + "stopped. The badge read the Rev. Green. They dashed past the Rev.")
        book = source + " Green."
        harness = _Harness({}, config=_config(custom_chunk=len(source), force_segment_llm=True),
                           source_text=book)
        self.addCleanup(harness.close)
        canonical = script.three_pass_run_spec.canonical_spec
        with patch.object(script.three_pass_run_spec, "canonical_spec",
                          side_effect=lambda **kwargs: canonical(
                              **dict(kwargs, relocate_source_cuts=False))):
            command, _, _, receipt = harness.admit()
        self.assertNotIn("relocate_source_cuts", receipt["spec"])
        self.assertNotEqual(0, harness.worker(command, _factory(_payloads(), fail=("segment",))))
        checkpoint_path = Path(worker.three_pass_checkpoint_path(str(harness.script_path)))
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        self.assertEqual(["unresolved_source_cut"], checkpoint["failed"]["failure_codes"])
        before = checkpoint_path.read_bytes()
        result = script.apply_manual_recovery(
            split_outer_quote_regions(checkpoint["failed"]["source"]), "manual",
            expected_checkpoint_token=script.get_script_recovery_token(checkpoint))
        self.assertFalse(result["accepted"], result)
        self.assertIn("unresolved_source_cut",
                      {finding["code"] for finding in result["report"]["findings"]})
        self.assertEqual(before, checkpoint_path.read_bytes())


class LegacyPartitionTests(unittest.TestCase):
    """#3250 L2: checkpoints without `segment_chunk_counts` are partitioned in linear time."""

    def _legacy_checkpoint(self, chunk_total, paragraph=_keeper_paragraph, rows=None):
        book = "\n\n".join(paragraph(index) for index in range(chunk_total + 1))
        harness = _Step1CancelHarness(book, chunk_size=600)
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(
            rows or _sentence_rows_one_word_changed, cancel_after_chunks=chunk_total)
        self.assertTrue(cancelled)
        self.assertEqual(chunk_total + 1, receipt["chunk_count"])
        self.assertEqual(chunk_total, checkpoint["chunks_done"])
        counts = checkpoint.pop("segment_chunk_counts")
        return harness, checkpoint, counts

    def _gate_calls(self, harness, checkpoint):
        import pass_quality
        real_gate = pass_quality.validate_segment_for_controls
        calls = []

        def counting(*args, **kwargs):
            calls.append(1)
            return real_gate(*args, **kwargs)

        with patch_family(PASS_QUALITY_FAMILY, "validate_segment_for_controls", side_effect=counting):
            fields = _refusal_fields(harness, checkpoint)
        return fields, len(calls)

    def test_legacy_search_checks_each_chunk_about_once(self):
        # Proves: with no chunk counts, both resuming and refusing (the last
        # chunk replaced) run the Step 1 gate at most once per chunk plus one,
        # at 10 and at 40 chunks: the search grows linearly, not by candidates.
        for chunk_total in (10, 40):
            with self.subTest(chunks=chunk_total):
                harness, checkpoint, counts = self._legacy_checkpoint(chunk_total)
                fields, valid_calls = self._gate_calls(harness, checkpoint)
                self.assertEqual([], fields)
                tampered = json.loads(json.dumps(checkpoint))
                tampered["segmented"] = tampered["segmented"][:-counts[-1]] + [
                    {"type": "NARRATOR", "text": "Something else entirely happened here at the end of it."}]
                fields, refused_calls = self._gate_calls(harness, tampered)
                self.assertEqual(["checkpoint.segmented"], fields)
                self.assertLessEqual(valid_calls, chunk_total + 1)
                self.assertLessEqual(refused_calls, chunk_total + 1)

    def _refused_last_chunk(self, checkpoint, counts):
        tampered = json.loads(json.dumps(checkpoint))
        tampered["segmented"] = tampered["segmented"][:-counts[-1]] + [
            {"type": "NARRATOR", "text": word}
            for word in "Something else entirely happened here at the end of it".split()]
        return tampered

    def test_one_word_rows_are_placed_by_runs_read_across_rows(self):
        # Proves: rows too short to place on their own are placed by six-token
        # runs read across row breaks. Resuming and refusing each cost at most
        # one gate call per chunk plus one, at 10 and at 40 chunks. Whole-row
        # anchors place none of these rows, and refusing then took 2,987 gate
        # calls at 40 chunks.
        for chunk_total in (10, 40):
            with self.subTest(chunks=chunk_total):
                harness, checkpoint, counts = self._legacy_checkpoint(
                    chunk_total, _ledger_paragraph, _word_rows_one_word_changed)
                self.assertEqual(["clean"] * chunk_total, checkpoint["resolutions"])
                fields, valid_calls = self._gate_calls(harness, checkpoint)
                self.assertEqual([], fields)
                self.assertLessEqual(valid_calls, chunk_total + 1)
                fields, refused_calls = self._gate_calls(harness, self._refused_last_chunk(checkpoint, counts))
                self.assertEqual(["checkpoint.segmented"], fields)
                self.assertLessEqual(refused_calls, chunk_total + 1)

    def test_a_run_repeated_from_another_chunk_does_not_place_rows(self):
        # Proves: a reply that repeats six words of an earlier chunk passes the
        # Step 1 gate, and its legacy checkpoint still resumes. The repeated
        # run occurs twice in the saved rows, so it places no row; placing the
        # copy in chunk 1 made the chunk ends cross and refused the checkpoint.
        paragraphs = [_ledger_paragraph(index) for index in range(4)]
        copied = " ".join(paragraphs[0].split()[1:7]) + "."
        # Supply two words locally. The copy still spans six tokens, but
        # only four are extra. A six-word insertion now fails #3723.
        paragraphs[1] = paragraphs[1].replace("In watch 1 line 3", "watch 0. In watch 1 line 3")

        def reply(chunk):
            rows = _sentence_rows_one_word_changed(chunk)
            if chunk == paragraphs[1]:
                self.assertEqual("watch 0.", rows[3]["text"])
                rows[3]["text"] = copied
            return rows

        harness = _Step1CancelHarness("\n\n".join(paragraphs), chunk_size=600)
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(reply, cancel_after_chunks=3)
        self.assertTrue(cancelled)
        self.assertEqual(4, receipt["chunk_count"])
        self.assertEqual(["clean"] * 3, checkpoint["resolutions"])
        self.assertIn(copied, [row["text"] for row in checkpoint["segmented"]])
        for counts in (True, False):
            if not counts:
                checkpoint.pop("segment_chunk_counts")
            self.assertEqual([], _refusal_fields(harness, checkpoint))
            # An older release accepted the six-word insertion, so its saved rows still resume.
            older = json.loads(json.dumps(checkpoint))
            row = next(row for row in older["segmented"] if row["text"] == copied)
            row["text"] = copied + " watch 0."
            self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, older))
            older.pop("step1_reading")
            self.assertEqual([], _refusal_fields(harness, older))

    def test_repeated_paragraphs_are_bounded_by_the_gate_length_band(self):
        # Proves: when no row can be placed (every paragraph is the same text),
        # the gate's length band still limits each chunk to the ends it could
        # pass, and the end nearest the chunk's token count is tried first.
        # With sentence rows, resuming and refusing each cost at most one gate
        # call per chunk plus one, at 10 and at 40 chunks. With one-word rows a
        # valid checkpoint resumes with one call per chunk; refusing 6 chunks
        # costs 60 calls, against 1,412 when each chunk is checked before the
        # chunks after it.
        def same(_index):
            return _keeper_paragraph(0)

        for chunk_total in (10, 40):
            with self.subTest(chunks=chunk_total):
                harness, checkpoint, counts = self._legacy_checkpoint(chunk_total, same)
                fields, valid_calls = self._gate_calls(harness, checkpoint)
                self.assertEqual([], fields)
                self.assertLessEqual(valid_calls, chunk_total + 1)
                fields, refused_calls = self._gate_calls(harness, self._refused_last_chunk(checkpoint, counts))
                self.assertEqual(["checkpoint.segmented"], fields)
                self.assertLessEqual(refused_calls, chunk_total + 1)
        harness, checkpoint, counts = self._legacy_checkpoint(6, same, _word_rows_one_word_changed)
        fields, valid_calls = self._gate_calls(harness, checkpoint)
        self.assertEqual([], fields)
        self.assertLessEqual(valid_calls, 7)
        fields, refused_calls = self._gate_calls(harness, self._refused_last_chunk(checkpoint, counts))
        self.assertEqual(["checkpoint.segmented"], fields)
        self.assertLessEqual(refused_calls, 12 * 7)

    def test_forged_source_label_does_not_turn_off_the_length_band(self):
        # Proves: a row's own source_label cannot disable the legacy search's
        # token band (N1). On repeated paragraphs, adding one forged
        # source_label leaves refusal at the bounded n+1 gate calls.
        def same(_index):
            return _keeper_paragraph(0)
        harness, checkpoint, counts = self._legacy_checkpoint(10, same)
        tampered = self._refused_last_chunk(checkpoint, counts)
        tampered["segmented"][0]["source_label"] = "Mira"
        fields, calls = self._gate_calls(harness, tampered)
        self.assertEqual(["checkpoint.segmented"], fields)
        self.assertLessEqual(calls, 11)

    def test_chunk_ending_far_from_its_token_target_still_resumes(self):
        # Proves: a valid legacy checkpoint whose first chunk ends 14 one-word
        # rows past its source length is found; a fixed cap of 12 nearest ends missed it.
        extra = ("indeed", "quietly", "again", "slowly", "outside", "together", "briefly", "softly",
                 "nearby", "carefully", "finally", "later", "still", "once")
        long_one, short_two, long_three = (
            " ".join(_keeper_paragraph(3, sentences=8).split()[:150]) + ".",
            "Dana nodded at the door and lit the small lamp beside the narrow window before the storm.",
            " ".join(_keeper_paragraph(9, sentences=8).split()[:150]) + ".")

        def one_word_rows(chunk):
            if chunk.startswith("Dana"):
                return [{"type": "NARRATOR", "text": chunk}]
            words = [{"type": "NARRATOR", "text": word} for word in chunk.split()]
            if chunk == long_one:
                # Keep all 14 extra rows beyond the last six-word anchor,
                # with a source word between runs of at most four (#3723).
                for index in range(4):
                    group = extra[index * 4:index * 4 + 4]
                    at = len(words) - 3 + index
                    words[at:at] = [{"type": "NARRATOR", "text": word} for word in group]
            return words

        chunk_size = max(len(long_one), len(long_three)) + 10
        self.assertGreater(len(long_one) + len(short_two), chunk_size)
        harness = _Step1CancelHarness("\n\n".join((long_one, short_two, long_three)), chunk_size=chunk_size)
        self.addCleanup(harness.close)
        receipt, checkpoint, cancelled = harness.run_and_cancel(one_word_rows, cancel_after_chunks=2)
        self.assertTrue(cancelled)
        self.assertEqual(3, receipt["chunk_count"])
        self.assertEqual(["clean", "clean"], checkpoint["resolutions"])
        count = checkpoint["segment_chunk_counts"][0]
        self.assertEqual(len(long_one.split()) + len(extra), count)
        checkpoint.pop("segment_chunk_counts")
        self.assertEqual([], _refusal_fields(harness, checkpoint))
        # An older release accepted all 14 words in one run. Those saved rows still resume.
        checkpoint["segmented"][:count] = [
            {"type": "NARRATOR", "text": word} for word in (*long_one.split(), *extra)]
        self.assertEqual(["checkpoint.segmented"], _refusal_fields(harness, checkpoint))
        checkpoint.pop("step1_reading")
        self.assertEqual([], _refusal_fields(harness, checkpoint))


class CliCompletionBoundaryTests(unittest.TestCase):
    """#3098: interrupting CLI runs between writes never reports completion for the wrong script."""

    OLD_SCRIPT = [{"speaker": "NARRATOR", "text": "Old active script line.", "instruct": "Calm."}]
    NEW_SCRIPT = [{"speaker": "NARRATOR", "text": "New generated script line.", "instruct": "Calm."}]
    CONFIG = {
        "llm_mode": "local",
        "llm_local": {"model_name": "synthetic-local", "base_url": "http://localhost:1234/v1"},
        "generation": {"max_tokens": 4096},
    }

    def _seed_active_book(self, root):
        source = root / "book.txt"
        source.write_text("New generated script line.", encoding="utf-8")
        active = root / "annotated_script.json"
        old_bytes = json.dumps(self.OLD_SCRIPT, ensure_ascii=False, indent=2).encode("utf-8")
        active.write_bytes(old_bytes)
        (root / "chunks.json").write_text('[{"id": 0, "text": "Old active script line."}]', encoding="utf-8")
        atomic_json_write({"active_book_id": "synthetic", "book_generation": "gen-1",
                           "input_file_path": str(source)}, root / "state.json")
        return source, active, old_bytes

    def _run_three_pass_interrupt_case(self, label, batch_backup, fail_at):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, active, old_bytes = self._seed_active_book(root)
            new_bytes = json.dumps(self.NEW_SCRIPT, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
            manifest_path = Path(worker.three_pass_manifest_path(str(active)))

            def fake_run_three_pass(client, model, text, params, chunk_size, **kwargs):
                status = "publishing" if kwargs.get("defer_final_publication") else "complete"
                manifest = {
                    "status": status,
                    "run_id": kwargs["run_id"],
                    "passes": {},
                    "diagnostic_failures": [],
                    "completion": {
                        "status": status,
                        "run_id": kwargs["run_id"],
                        "script_sha256": hashlib.sha256(new_bytes).hexdigest(),
                        "entries": len(self.NEW_SCRIPT),
                    },
                }
                atomic_json_write(manifest, str(manifest_path), allow_nonatomic_fallback=False)
                return list(self.NEW_SCRIPT)

            argv = ["three_pass_generate", str(source), "--output", str(active)]
            if batch_backup:
                snapshot = root / "captured.txt"
                snapshot.write_bytes(source.read_bytes())
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                argv += ["--batch-source-snapshot", str(snapshot), digest, "--batch-backup-output"]

            real_publish = binding.publish_active_cli_generation
            real_backup = worker.backup_file_with_timestamp
            real_apply = books.apply_book_state_locked

            def patched_backup(path):
                if fail_at == "backup":
                    raise RuntimeError("interrupted before backup")
                return real_backup(path)

            def patched_publish(*args, **kwargs):
                if fail_at == "publish":
                    raise RuntimeError("interrupted before publish")
                if fail_at == "before_replace":
                    kwargs = dict(kwargs, before_replace=lambda: (_ for _ in ()).throw(
                        RuntimeError("interrupted before journal commit")))
                return real_publish(*args, **kwargs)

            def patched_apply(*args, **kwargs):
                real_apply(*args, **kwargs)
                if fail_at == "post_commit":
                    raise RuntimeError("interrupted after journal commit")

            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                    patch.object(sys, "argv", argv), \
                    patch.object(worker, "load_app_config", return_value=self.CONFIG), \
                    patch.object(worker, "ensure_ideal_settings",
                                 return_value=(None, {"context_length": 32768}, "fixture")), \
                    patch.object(worker, "make_run_client", return_value=object()), \
                    patch.object(worker, "run_three_pass", side_effect=fake_run_three_pass), \
                    patch.object(worker, "backup_file_with_timestamp", side_effect=patched_backup), \
                    patch.object(binding, "publish_active_cli_generation", side_effect=patched_publish), \
                    patch.object(books, "apply_book_state_locked", side_effect=patched_apply), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    worker.main()

            with books.ensure_book_state(str(root)):
                active_now = active.read_bytes()
                manifest_now = json.loads(manifest_path.read_text(encoding="utf-8"))

            if fail_at == "post_commit":
                self.assertEqual(new_bytes, active_now)
                self.assertEqual("complete", manifest_now["status"])
                self.assertEqual("complete", manifest_now["completion"]["status"])
                self.assertEqual(hashlib.sha256(active_now).hexdigest(),
                                 manifest_now["publication"]["script_sha256"])
                self.assertEqual(hashlib.sha256(active_now).hexdigest(),
                                 manifest_now["completion"]["script_sha256"])
            else:
                self.assertEqual(old_bytes, active_now)
                self.assertNotEqual(
                    "complete", manifest_now["status"],
                    f"manifest must not report complete while old script is still active ({label})",
                )
                self.assertEqual("publishing", manifest_now["status"])

    def test_three_pass_cli_interrupted_between_each_write_never_reports_wrong_completion(self):
        for label, batch_backup, fail_at in (
            ("no_backup_before_publish", False, "publish"),
            ("backup_before_backup", True, "backup"),
            ("backup_after_backup_before_publish", True, "publish"),
            ("before_journal_commit", False, "before_replace"),
            ("after_journal_commit_replay", True, "post_commit"),
        ):
            with self.subTest(case=label):
                self._run_three_pass_interrupt_case(label, batch_backup, fail_at)

    def _run_single_pass_interrupt_case(self, fail_at):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, active, old_bytes = self._seed_active_book(root)
            new_bytes = json.dumps(self.NEW_SCRIPT, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
            quality_path = Path(gs.get_generation_quality_path(str(active)))
            checkpoint_path = Path(gs.get_generation_checkpoint_path(str(active)))

            real_publish = binding.publish_active_cli_generation
            real_save_quality = gs.save_generation_quality_manifest
            real_clear_cp = gs.clear_generation_checkpoint
            real_apply = books.apply_book_state_locked

            def patched_save_quality(output_path, manifest):
                if fail_at == "complete_manifest_write" and manifest.get("status") == "complete":
                    raise RuntimeError("interrupted before unjournaled complete quality manifest write")
                return real_save_quality(output_path, manifest)

            published = []

            def patched_publish(*args, **kwargs):
                published.append(kwargs)
                if fail_at == "publish":
                    raise RuntimeError("interrupted before active publish")
                if fail_at == "before_replace":
                    kwargs = dict(kwargs, before_replace=lambda: (_ for _ in ()).throw(
                        RuntimeError("interrupted before journal commit")))
                return real_publish(*args, **kwargs)

            def patched_clear_cp(output_path):
                if fail_at == "clear_checkpoint":
                    raise RuntimeError("interrupted before clear_generation_checkpoint")
                return real_clear_cp(output_path)

            def patched_apply(*args, **kwargs):
                real_apply(*args, **kwargs)
                if fail_at == "post_commit":
                    raise RuntimeError("interrupted after journal commit")

            argv = ["generate_script.py", str(source), "--output", str(active)]
            with patch.dict(os.environ, {"ALEXANDRIA_DATA_DIR": str(root)}), \
                    patch.object(sys, "argv", argv), \
                    patch.object(gs, "load_app_config", return_value=self.CONFIG), \
                    patch.object(gs, "ensure_ideal_settings",
                                 return_value=(False, {"context_length": 32768, "parallel": 1}, "fixture")), \
                    patch("llm_provider.make_llm_client", return_value=SimpleNamespace()), \
                    patch_family((badigadi_llm, generate_script), 'process_chunk_adaptively', return_value=(list(self.NEW_SCRIPT), False)), \
                    patch_family((badigadi_llm, generate_script), 'validate_chunk_quality', return_value={"passed": True}), \
                    patch.object(gs, "build_final_generation_repair",
                                 return_value={"entries": list(self.NEW_SCRIPT), "unresolved": [], "changes": []}), \
                    patch.object(gs, "apply_dialogue_map",
                                 return_value={"entries": list(self.NEW_SCRIPT), "convention": None}), \
                    patch.object(gs, "passes_final_generation_gate", return_value=True), \
                    patch_family((badigadi_artifacts, generate_script), 'save_generation_quality_manifest', side_effect=patched_save_quality), \
                    patch.object(binding, "publish_active_cli_generation", side_effect=patched_publish), \
                    patch.object(gs, "clear_generation_checkpoint", side_effect=patched_clear_cp), \
                    patch.object(books, "apply_book_state_locked", side_effect=patched_apply), \
                    contextlib.redirect_stdout(io.StringIO()):
                if fail_at == "complete_manifest_write":
                    gs.main()
                else:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        gs.main()

            with books.ensure_book_state(str(root)):
                active_now = active.read_bytes()
                quality_now = json.loads(quality_path.read_text(encoding="utf-8"))
                completion_error = get_generation_completion_error(str(active), str(source))
                checkpoint_exists = checkpoint_path.exists()
                shard_dirs = list(root.glob(checkpoint_path.name + ".parts-*"))

            # The checkpoint it removes is locked for the whole publication.
            self.assertEqual(1, len(published))
            self.assertIn(os.path.abspath(checkpoint_path),
                          [os.path.abspath(path) for path in published[0]["extra_locks"]])
            if fail_at in ("clear_checkpoint", "complete_manifest_write", "post_commit"):
                self.assertEqual(new_bytes, active_now)
                self.assertEqual("complete", quality_now["status"])
                self.assertIsNone(completion_error)
                self.assertEqual(hashlib.sha256(active_now).hexdigest(),
                                 quality_now["completion_artifact"]["output_sha256"])
                self.assertFalse(checkpoint_exists, "checkpoint header must be retired with publication")
                self.assertEqual([], shard_dirs, "checkpoint shard dirs must be retired with publication")
            else:
                self.assertEqual(old_bytes, active_now)
                self.assertEqual("verified", quality_now["status"])
                self.assertIsNotNone(completion_error)
                self.assertTrue(checkpoint_exists, "interrupted run before publish must preserve checkpoint")

    def test_active_cli_publication_locks_and_journals_its_extras(self):
        # Proves: publish_active_cli_generation locks the book files and every
        # extra path, writes the extra file and removes the extra removals in
        # the same transaction, and refuses an extra that would replace the script.
        import utils
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, active, old_bytes = self._seed_active_book(root)
            source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
            new_bytes = json.dumps(self.NEW_SCRIPT, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
            (root / "stale.checkpoint.json").write_text("{}", encoding="utf-8")
            real_lock = utils.file_lock
            locked = []

            def recording_lock(path, *args, **kwargs):
                locked.append(os.path.abspath(path))
                return real_lock(path, *args, **kwargs)

            def publish(**extras):
                binding.publish_active_cli_generation(
                    str(root), new_bytes, str(source), source_sha,
                    expected_token=books.get_book_operation_token(str(root)),
                    before_replace=lambda: None, **extras)

            with self.assertRaisesRegex(ValueError, "cannot overwrite annotated_script.json"):
                publish(extra_replacements={"annotated_script.json": b"[]"})
            self.assertEqual(old_bytes, active.read_bytes())
            with patch.object(utils, "file_lock", side_effect=recording_lock):
                publish(extra_replacements={"extra.manifest.json": b'{"status": "complete"}'},
                        extra_removals=["stale.checkpoint.json"],
                        extra_locks=[str(root / "stale.checkpoint.json")])
            with books.ensure_book_state(str(root)):
                self.assertEqual(new_bytes, active.read_bytes())
                self.assertEqual({"status": "complete"},
                                 json.loads((root / "extra.manifest.json").read_text(encoding="utf-8")))
                self.assertFalse((root / "stale.checkpoint.json").exists())
            for name in ("state.json", "annotated_script.json", "chunks.json", binding.BINDING_NAME,
                         "voice_config.json", "stale.checkpoint.json", "extra.manifest.json"):
                self.assertIn(os.path.abspath(root / name), locked, name)

    def test_single_pass_cli_interrupted_between_each_write_never_reports_wrong_completion(self):
        for label, fail_at in (
            ("after_verified_manifest_before_publish", "publish"),
            ("before_journal_commit", "before_replace"),
            ("after_publish_before_checkpoint_cleanup", "clear_checkpoint"),
            ("separate_complete_quality_write_blocked", "complete_manifest_write"),
            ("after_journal_commit_replay", "post_commit"),
        ):
            with self.subTest(case=label):
                self._run_single_pass_interrupt_case(fail_at)


if __name__ == "__main__":
    unittest.main()
