"""Regression tests for #4328: Skip preserves trusted source_label while manual paste strips it."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import generate_script as gs
import pass_quality as pq
from routers import script
import three_pass_generate as tpg
from tests.refactor_patch_helpers import patch_family
from tests.test_recovery_validation_matrix import _Harness, _config
from tests.three_pass_family import THREE_PASS_FAMILY


_CARRIED_OPEN = (
    "“Stay out along the northern road until the lanterns dim beside the old stone gate "
    "and wait where the timber carts turn past the narrow river bridge before the night "
    "watch walks back down the hill toward the quiet market square where the bakers keep "
    "their shutters bolted until the bell rings at dawn across the rooftops and the mist "
    "drifts over the courtyard wall toward the empty cellar steps while the wind shakes "
    "the dry ivy leaves beside the lane where nobody travels after dark without a lamp "
    "and a heavy cloak wrapped tightly around the shoulders against the sudden autumn chill outside"
)
_CARRIED_CLOSE_WITH_LABEL = "“And wait.”\n\nMIRA: “Go home.”"
_CARRIED_SOURCE = _CARRIED_OPEN + "\n\n" + _CARRIED_CLOSE_WITH_LABEL

_NON_CARRIED_OPEN = (
    "The northern road lay quiet beneath the mist beside the old stone gate where the "
    "timber carts turned past the narrow river bridge before the night watch walked back "
    "down the hill toward the empty market square and the bakers kept their shutters "
    "bolted until the bell rang at dawn across the slate rooftops while the wind shook "
    "the dry ivy leaves along the courtyard wall beside the empty cellar steps where "
    "nobody travelled after dark without a brass lamp and a heavy wool cloak wrapped "
    "tightly around the shoulders against the sudden cold autumn chill settling on the quiet lane "
    "past the old orchard fence."
)
_NON_CARRIED_LABEL = "MIRA: “Go home.”"
_NON_CARRIED_SOURCE = _NON_CARRIED_OPEN + "\n\n" + _NON_CARRIED_LABEL

_UNLABELED_SECOND = "“And wait here.”"
_UNLABELED_SOURCE = _CARRIED_OPEN + "\n\n" + _UNLABELED_SECOND

_STRAIGHT_SOURCE = (
    _CARRIED_OPEN.replace("“", '"') + "\n\n" + '"And wait."\n\nMIRA: "Go home."'
)


def _make_app():
    app = FastAPI()
    app.include_router(script.router)
    return app


def _fail_on_chunk_factory(chunk0_rows, fail_substring):
    """Return valid JSON for chunk 0 and invalid JSON for chunk 1 (matched by content)."""
    def create(**kwargs):
        messages = kwargs.get("messages") or []
        prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
        content = "not valid json" if fail_substring in prompt_text else json.dumps(chunk0_rows)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
            usage=None,
        )

    def factory(*_args, **_kwargs):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return factory


def _fail_first_chunk_factory():
    def create(**_kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="not valid json"), finish_reason="stop")],
            usage=None,
        )

    def factory(*_args, **_kwargs):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    return factory


def _mode_config(mode, *, chunk_size=600, quotation_style=None):
    config = _config(custom_chunk=chunk_size)
    config["generation"]["three_pass_segmentation"] = mode
    if quotation_style is not None:
        config["generation"]["three_pass_quotation_style"] = quotation_style
    return config


def _prepare_failed_chunk2(test_case, mode, source_text, *, chunk_size=600, quotation_style=None):
    config = _mode_config(mode, chunk_size=chunk_size, quotation_style=quotation_style)
    chunks = gs.split_into_chunks(source_text, chunk_size)
    test_case.assertEqual(2, len(chunks), f"expected 2 chunks, got {len(chunks)}")
    params = gs.LLMGenParams(segmentation=mode)
    policy = tpg.get_segment_auto_quote_policy(params)
    analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))
    chunk0_rows = ([{"type": row["type"], "text": row["text"]} for row in analyses[0]["regions"]]
                   or [{"type": "NARRATOR", "text": chunks[0]}])
    fail_marker = "And wait here." if source_text == _UNLABELED_SOURCE else "Go home."

    case = {"case": f"issue-4328-{mode}", "inputs": {}, "order": [], "expected": {},
            "observed": {}, "artifacts": {}, "comparison": {}}
    harness = _Harness(case, config=config, source_text=source_text)
    test_case.addCleanup(harness.close)
    command, _receipt_path, _digest, _receipt = harness.admit()
    real_decision = tpg.quote_regions_decision

    def defer_chunk2(segmentation, chunk, *args, **kwargs):
        if fail_marker in chunk:
            return (None, None, "test_forced_model") if kwargs.get("with_reason") else (None, None)
        return real_decision(segmentation, chunk, *args, **kwargs)

    # Suppress only the worker's marks fallback during worker() so the REAL worker
    # publishes a journal-valid segment_failed checkpoint on chunk 2. Skip, Inject,
    # and Retry then run against 100% unpatched production code.
    with patch_family(THREE_PASS_FAMILY, "quote_regions_decision", side_effect=defer_chunk2), \
            patch_family(THREE_PASS_FAMILY, "_get_marks_split", return_value=[]), \
            patch_family(THREE_PASS_FAMILY, "_get_unasked_marks_split", return_value=[]):
        harness.worker(command, _fail_on_chunk_factory(chunk0_rows, fail_marker), policy="fail")
    checkpoint_path = Path(script.three_pass_checkpoint_path(str(harness.script_path)))
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    test_case.assertEqual("segment_failed", checkpoint["stage"])
    test_case.assertEqual(2, checkpoint["failed"]["chunk"])
    return harness, chunks, checkpoint_path, checkpoint


class Issue4328SkipSourceLabelTests(unittest.TestCase):
    def test_carried_label_skip_preserves_source_label_and_resumes_all_modes(self):
        # Proves: Skip keeps source_label from the internal marks split across all four
        # segmentation modes, and Retry resumes cleanly instead of failing with HTTP 409.
        for mode in ("auto", "llm", "lexical", "quotes"):
            with self.subTest(mode=mode):
                harness, chunks, checkpoint_path, _ = _prepare_failed_chunk2(self, mode, _CARRIED_SOURCE)
                policy = tpg.get_segment_auto_quote_policy(gs.LLMGenParams(segmentation=mode))
                analyses = list(pq.iter_chunk_quote_analyses(chunks, auto_quote_roles=policy))
                self.assertEqual(1, analyses[1]["initial_depth"])

                with TestClient(_make_app()) as client:
                    skip_resp = client.post("/api/generate_script/skip", json={"chunk": 2})
                    self.assertEqual(200, skip_resp.status_code, skip_resp.text)
                    self.assertTrue(skip_resp.json()["accepted"])

                    saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                    self.assertEqual(2, saved["chunks_done"])
                    labeled = [row for row in saved["segmented"] if row.get("source_label") == "MIRA"]
                    self.assertEqual([{"type": "SPOKEN", "text": "Go home.", "source_label": "MIRA"}], labeled)

                    # Pass 2 deterministic attribution resolves the saved Skip label cleanly.
                    named = tpg.get_deterministic_named_entry(labeled[0])
                    self.assertIsNotNone(named)
                    self.assertEqual("MIRA", named["speaker"])

                    # Resume check accepts the saved checkpoint with and without row counts.
                    params = gs.LLMGenParams(segmentation=mode)
                    quote_resolutions = tpg.get_step1_quote_resolutions(chunks, params, 2)
                    for counts in (saved.get("segment_chunk_counts"), None):
                        self.assertTrue(
                            pq.is_completed_prefix_matching(
                                saved["segmented"], chunks, 2,
                                auto_quote_roles=policy,
                                segment_controls=params,
                                quote_resolutions=quote_resolutions,
                                resolutions=saved["resolutions"],
                                segment_chunk_counts=counts,
                            ),
                            f"{mode} failed resume with counts={counts}",
                        )

                    # Confirm the test discriminates #4328: stripping source_label breaks auto and llm.
                    stripped = [{"type": row["type"], "text": row["text"]} for row in saved["segmented"]]
                    stripped_ok = pq.is_completed_prefix_matching(
                        stripped, chunks, 2,
                        auto_quote_roles=policy,
                        segment_controls=params,
                        quote_resolutions=quote_resolutions,
                        resolutions=saved["resolutions"],
                        segment_chunk_counts=saved.get("segment_chunk_counts"),
                    )
                    if mode in ("auto", "llm"):
                        self.assertFalse(stripped_ok, f"{mode} should fail when source_label is stripped")

                    # Real Retry endpoint accepts the Skip checkpoint and schedules the resumed worker.
                    retry_resp = client.post("/api/generate_script/retry")
                    self.assertEqual(200, retry_resp.status_code, retry_resp.text)
                    self.assertEqual(1, len(harness.scheduled) - 1)

    def test_carried_straight_quote_label_skip_preserves_source_label(self):
        # Proves: Skip keeps source_label for straight-quoted carried speech as well.
        harness, chunks, checkpoint_path, _ = _prepare_failed_chunk2(self, "auto", _STRAIGHT_SOURCE)
        with TestClient(_make_app()) as client:
            skip_resp = client.post("/api/generate_script/skip", json={"chunk": 2})
            self.assertEqual(200, skip_resp.status_code, skip_resp.text)
            saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            self.assertIn({"type": "SPOKEN", "text": "Go home.", "source_label": "MIRA"}, saved["segmented"])
            retry_resp = client.post("/api/generate_script/retry")
            self.assertEqual(200, retry_resp.status_code, retry_resp.text)
            self.assertEqual(1, len(harness.scheduled) - 1)

    def test_non_carried_label_skip_preserves_source_label_and_resumes(self):
        # Proves: Skip on a non-carried chunk with a printed speaker label keeps source_label
        # and resumes cleanly in auto and llm modes.
        for mode in ("auto", "llm"):
            with self.subTest(mode=mode):
                _harness, chunks, checkpoint_path, _ = _prepare_failed_chunk2(
                    self, mode, _NON_CARRIED_SOURCE, chunk_size=620)
                with TestClient(_make_app()) as client:
                    skip_resp = client.post("/api/generate_script/skip", json={"chunk": 2})
                    self.assertEqual(200, skip_resp.status_code, skip_resp.text)
                    saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                    self.assertIn({"type": "SPOKEN", "text": "Go home.", "source_label": "MIRA"}, saved["segmented"])
                    retry_resp = client.post("/api/generate_script/retry")
                    self.assertEqual(200, retry_resp.status_code, retry_resp.text)

    def test_skip_ignores_caller_supplied_forged_source_label(self):
        # Proves: pass_fallback=True always rebuilds entries from internal marks analysis
        # and ignores any source_label supplied by the caller.
        _harness, _chunks, checkpoint_path, checkpoint = _prepare_failed_chunk2(self, "auto", _CARRIED_SOURCE)
        token = script.get_script_recovery_token(checkpoint)
        forged = [
            {"type": "SPOKEN", "text": "And wait.", "source_label": "FORGED"},
            {"type": "SPOKEN", "text": "Go home.", "source_label": "FORGED"},
        ]
        result = script.apply_manual_recovery(forged, "narrated_as_is", token, pass_fallback=True)
        self.assertTrue(result["accepted"], result)
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        self.assertFalse(any(row.get("source_label") == "FORGED" for row in saved["segmented"]))
        self.assertIn({"type": "SPOKEN", "text": "Go home.", "source_label": "MIRA"}, saved["segmented"])

    def test_http_inject_strips_untrusted_source_label_and_rejects_omitted_label_text(self):
        # Proves: HTTP manual paste never accepts or persists untrusted source_label metadata,
        # whether matching the source's printed label or forged on an unlabeled chunk.
        _harness, _chunks, checkpoint_path, _ = _prepare_failed_chunk2(self, "auto", _CARRIED_SOURCE)
        with TestClient(_make_app()) as client:
            resp = client.post(
                "/api/generate_script/inject",
                json={
                    "chunk": 2,
                    "entries": [
                        {"type": "SPOKEN", "text": "And wait."},
                        {"type": "SPOKEN", "text": "Go home.", "source_label": "MIRA"},
                    ],
                },
            )
            self.assertEqual(422, resp.status_code, resp.text)
            saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual("segment_failed", saved["stage"])

        _harness2, _chunks2, checkpoint_path2, _ = _prepare_failed_chunk2(self, "auto", _UNLABELED_SOURCE)
        with TestClient(_make_app()) as client:
            resp = client.post(
                "/api/generate_script/inject",
                json={
                    "chunk": 2,
                    "entries": [{"type": "SPOKEN", "text": "And wait here.", "source_label": "FORGED"}],
                },
            )
            self.assertEqual(200, resp.status_code, resp.text)
            saved2 = json.loads(checkpoint_path2.read_text(encoding="utf-8"))
            self.assertFalse(any("source_label" in row for row in saved2["segmented"]))

    def test_direct_manual_recovery_strips_untrusted_source_label_before_gate_and_save(self):
        # Proves: direct apply_manual_recovery(..., pass_fallback=False) rejects a pasted row
        # relying on a caller-supplied source_label (even matching the printed label) and never
        # persists an injected source_label on an unlabeled chunk.
        _harness, _chunks, checkpoint_path, checkpoint = _prepare_failed_chunk2(self, "auto", _CARRIED_SOURCE)
        token = script.get_script_recovery_token(checkpoint)
        caller_entries = [
            {"type": "SPOKEN", "text": "And wait."},
            {"type": "SPOKEN", "text": "Go home.", "source_label": "MIRA"},
        ]
        refused = script.apply_manual_recovery(caller_entries, "manual", token, pass_fallback=False)
        self.assertFalse(refused["accepted"], refused)
        # Rule 17: caller's input dicts must not be mutated in place.
        self.assertEqual("MIRA", caller_entries[1]["source_label"])
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        self.assertEqual("segment_failed", saved["stage"])

        _harness2, _chunks2, checkpoint_path2, checkpoint2 = _prepare_failed_chunk2(self, "auto", _UNLABELED_SOURCE)
        token2 = script.get_script_recovery_token(checkpoint2)
        unlabeled_entries = [{"type": "SPOKEN", "text": "And wait here.", "source_label": "FORGED"}]
        accepted = script.apply_manual_recovery(unlabeled_entries, "manual", token2, pass_fallback=False)
        self.assertTrue(accepted["accepted"], accepted)
        saved2 = json.loads(checkpoint_path2.read_text(encoding="utf-8"))
        self.assertFalse(any("source_label" in row for row in saved2["segmented"]))

    def test_carried_chunk_fail_on_chunk1_with_label_skip_and_retry(self):
        # Proves: chunk 1 with a printed speaker label via Skip keeps source_label and resumes.
        source_text = _NON_CARRIED_LABEL + "\n\n" + _NON_CARRIED_OPEN
        case = {"case": "issue-4328-chunk1", "inputs": {}, "order": [], "expected": {},
                "observed": {}, "artifacts": {}, "comparison": {}}
        harness = _Harness(case, config=_mode_config("llm", chunk_size=620), source_text=source_text)
        self.addCleanup(harness.close)
        command, _receipt_path, _digest, _receipt = harness.admit()
        harness.worker(command, _fail_first_chunk_factory(), policy="fail")
        checkpoint_path = Path(script.three_pass_checkpoint_path(str(harness.script_path)))
        with TestClient(_make_app()) as client:
            skip_resp = client.post("/api/generate_script/skip", json={"chunk": 1})
            self.assertEqual(200, skip_resp.status_code, skip_resp.text)
            saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            self.assertIn({"type": "SPOKEN", "text": "Go home.", "source_label": "MIRA"}, saved["segmented"])
            retry_resp = client.post("/api/generate_script/retry")
            self.assertEqual(200, retry_resp.status_code, retry_resp.text)


if __name__ == "__main__":
    unittest.main()
