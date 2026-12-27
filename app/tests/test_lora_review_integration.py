"""Phase 6 — router↔module integration for human evaluation review.

Builds a real evidence-valid production+candidate adapter (mirroring
test_lora_evaluation.py's fixture shape) and drives the actual comparison loader
used by the review endpoints, so the evidence-binding seam is exercised end to
end without a live server or GPU.
"""

import json
import os
import tempfile
import unittest

import evaluation_reviews as er
from lora_evidence import (EVALUATION_EVIDENCE_VERSION, get_adapter_generation_sha256,
                          get_file_sha256, get_evaluation_spec_sha256, get_tts_model_settings)
from routers import lora
import pursena_lora_catalog
import pursena_lora_promotion
import pursena_lora_review
import pursena_lora_serving
from tests.refactor_patch_helpers import patch_family
from tests.test_support import write_test_serving_adapter


def _write(path, data):
    with open(path, "wb") as fh:
        fh.write(data)


def _evaluation_json(checkpoint_dir, spec):
    """A current full-generation result whose hashes match native serving files."""
    write_test_serving_adapter(checkpoint_dir, 1 if spec == 'prod' else 2)
    _write(os.path.join(checkpoint_dir, "probe_0.wav"), f"probe-{spec}".encode())
    return {
        "version": EVALUATION_EVIDENCE_VERSION,
        "synthesis_settings": get_tts_model_settings({}),
        "thresholds": {},
        "probes": [{
            "id": "probe_0", "audio_file": "probe_0.wav",
            "audio_sha256": get_file_sha256(os.path.join(checkpoint_dir, "probe_0.wav")),
            "text": "the quick brown fox", "seed": 1, "metrics": {}, "warnings": [],
        }],
        "evidence": {
            "adapter_generation_sha256": get_adapter_generation_sha256(checkpoint_dir),
            "checkpoint_sha256": get_file_sha256(
                os.path.join(checkpoint_dir, "adapter_model.safetensors")),
            "reference_audio_sha256": get_file_sha256(
                os.path.join(checkpoint_dir, "ref_sample.wav")),
            "evaluation_spec_sha256": get_evaluation_spec_sha256(
                (("probe_0", "the quick brown fox"),), 1, {}),
        },
        "candidate_recommendation": {"reason": "candidate ranked higher", "ranking": []},
    }


def _build_evaluated_adapter(models_dir):
    adapter_dir = os.path.join(models_dir, "voice")
    candidate_dir = os.path.join(adapter_dir, "candidates", "cand1")
    os.makedirs(candidate_dir)
    with open(os.path.join(adapter_dir, "evaluation.json"), "w", encoding="utf-8") as fh:
        json.dump(_evaluation_json(adapter_dir, "prod"), fh)
    with open(os.path.join(candidate_dir, "evaluation.json"), "w", encoding="utf-8") as fh:
        json.dump(_evaluation_json(candidate_dir, "cand"), fh)
    manifest_path = os.path.join(models_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump([{
            "id": "voice",
            "evaluation": {"recommended_candidate": "cand1", "status": "pass"},
            "evaluation_candidates": [{"id": "cand1"}],
        }], fh)
    return adapter_dir, candidate_dir, manifest_path


class ReviewIntegrationTests(unittest.TestCase):
    def test_full_blind_review_flow_over_real_evidence(self):
        with tempfile.TemporaryDirectory() as models, tempfile.TemporaryDirectory() as reviews:
            _adapter, _candidate, manifest_path = _build_evaluated_adapter(models)
            with open(manifest_path, encoding="utf-8") as handle:
                manifest_before = handle.read()

            comparison, prod, cand = pursena_lora_promotion._load_candidate_comparison_full(
                "voice", models, manifest_path)
            fingerprint = er.evidence_fingerprint(prod, cand)
            audio_by_role = {
                "production": pursena_lora_review._role_audio_paths(prod, os.path.join(models, "voice")),
                "candidate": pursena_lora_review._role_audio_paths(
                    cand, os.path.join(models, "voice", "candidates", "cand1")),
            }

            session = er.create_session(reviews, "voice", comparison["candidate_id"],
                                        fingerprint, comparison["probe_pairs"], audio_by_role,
                                        automated_recommended=comparison["candidate_id"])
            # No identity — and no filesystem path — leaks into the client payload.
            self.assertNotIn("production", json.dumps(session))
            self.assertNotIn("candidate", json.dumps(session))
            self.assertNotIn(".wav", json.dumps(session))
            # But the server can still resolve each blind label to a real file.
            self.assertTrue(os.path.isfile(
                er.get_session_audio_path(reviews, session["session_id"], "A", "probe_0")))

            result = er.submit(reviews, "voice", session["session_id"], "A", fingerprint,
                               rating=4, notes="A was cleaner")
            self.assertIn(result["revealed"]["choice_role"], ("production", "candidate"))
            self.assertEqual("cand1", result["automated"]["recommended_candidate"])

            # Human feedback must not have touched the manifest/promotion state.
            with open(manifest_path, encoding="utf-8") as handle:
                manifest_after = handle.read()
            self.assertEqual(manifest_before, manifest_after)

    def test_mutated_checkpoint_rejects_a_stale_submission(self):
        with tempfile.TemporaryDirectory() as models, tempfile.TemporaryDirectory() as reviews:
            adapter_dir, _candidate, manifest_path = _build_evaluated_adapter(models)

            comparison, prod, cand = pursena_lora_promotion._load_candidate_comparison_full(
                "voice", models, manifest_path)
            opened_fingerprint = er.evidence_fingerprint(prod, cand)
            audio_by_role = {
                "production": pursena_lora_review._role_audio_paths(prod, os.path.join(models, "voice")),
                "candidate": pursena_lora_review._role_audio_paths(
                    cand, os.path.join(models, "voice", "candidates", "cand1")),
            }
            session = er.create_session(reviews, "voice", comparison["candidate_id"],
                                        opened_fingerprint, comparison["probe_pairs"],
                                        audio_by_role)

            # Retrain production: its checkpoint bytes change, so the recorded
            # evidence hash no longer matches. The comparison loader (used to
            # recompute the current fingerprint at submit time) now 409s.
            _write(os.path.join(adapter_dir, "adapter_model.safetensors"), b"RETRAINED")
            from fastapi import HTTPException
            with self.assertRaises(HTTPException):
                pursena_lora_promotion._load_candidate_comparison_full("voice", models, manifest_path)

            # Even if it had loaded, the fresh fingerprint differs from the one
            # captured at session open, so the module rejects the submission and
            # writes no record.
            changed = dict(opened_fingerprint, production_checkpoint_sha256="mutated")
            with self.assertRaises(er.ReviewError):
                er.submit(reviews, "voice", session["session_id"], "A", changed)
            self.assertEqual([], er.list_reviews(reviews, "voice"))


class ReviewAudioProxyTests(unittest.TestCase):
    def test_review_playback_checks_the_recording_limit_even_for_a_weight_suffix(self):
        from unittest import mock
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory() as models, tempfile.TemporaryDirectory() as reviews:
            recording = os.path.join(models, "sample.bin")
            _write(recording, b"RIFF")
            paths = {role: {"probe_0": recording} for role in ("production", "candidate")}
            session = er.create_session(reviews, "voice", "cand1", "a" * 64,
                                        [{"id": "probe_0", "text": "Test.", "seed": 1}], paths)
            with patch_family((lora, pursena_lora_review), "EVALUATION_REVIEWS_DIR", reviews), \
                    patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_DIR", models):
                with mock.patch("voice_manifest.MAX_VOICE_ASSET_BYTES", 3), self.assertRaises(HTTPException) as error:
                    lora._serve_review_audio("voice", session["session_id"], "A", "probe_0")
                self.assertEqual(404, error.exception.status_code)
                with mock.patch("voice_manifest.MAX_VOICE_ASSET_BYTES", 4):
                    response = lora._serve_review_audio("voice", session["session_id"], "A", "probe_0")
                self.addCleanup(os.remove, response.path)
                with open(response.path, "rb") as snapshot:
                    self.assertEqual(b"RIFF", snapshot.read())

    def test_proxy_streams_in_range_file_and_blocks_escapes(self):
        from unittest import mock
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory() as models, tempfile.TemporaryDirectory() as reviews:
            _build_evaluated_adapter(models)
            comparison, prod, cand = pursena_lora_promotion._load_candidate_comparison_full(
                "voice", models, manifest_path=os.path.join(models, "manifest.json"))
            audio_by_role = {
                "production": pursena_lora_review._role_audio_paths(prod, os.path.join(models, "voice")),
                "candidate": pursena_lora_review._role_audio_paths(
                    cand, os.path.join(models, "voice", "candidates", "cand1")),
            }
            with patch_family((lora, pursena_lora_review), "EVALUATION_REVIEWS_DIR", reviews), \
                 patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_DIR", models):
                sess = er.create_session(reviews, "voice", "cand1",
                                         er.evidence_fingerprint(prod, cand),
                                         comparison["probe_pairs"], audio_by_role)
                sid = sess["session_id"]
                # Only an in-family source may be captured, then streamed exactly.
                source = er.get_session_audio_path(reviews, sid, "A", "probe_0", adapter_id="voice")
                self.assertTrue(lora.is_path_inside(source, models))
                response = lora._serve_review_audio("voice", sid, "A", "probe_0")
                import asyncio
                messages = []
                async def send(message):
                    messages.append(message)
                async def receive():
                    # A connected client sends nothing. Starlette 1.11 stops the
                    # download as soon as the client reports that it has left.
                    await asyncio.Event().wait()
                asyncio.run(response({"type": "http", "method": "GET", "headers": []}, receive, send))
                with open(source, "rb") as handle:
                    self.assertEqual(handle.read(), b"".join(message.get("body", b"") for message in messages))
                self.assertFalse(os.path.exists(response.path))
                # An unknown label / probe is a 404, not a leak.
                with self.assertRaises(HTTPException):
                    lora._serve_review_audio("voice", sid, "C", "probe_0")
                with self.assertRaises(HTTPException):
                    lora._serve_review_audio("voice", sid, "A", "nope")

            # A session whose stored path escapes the models dir is refused.
            outside = os.path.join(reviews, "secret.txt")
            _write(outside, b"secret")
            evil = er.create_session(
                reviews, "voice", "cand1", er.evidence_fingerprint(prod, cand),
                comparison["probe_pairs"],
                {"production": {"probe_0": outside}, "candidate": {"probe_0": outside}},
                blind=False)
            with patch_family((lora, pursena_lora_review), "EVALUATION_REVIEWS_DIR", reviews), \
                 patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_DIR", models):
                with self.assertRaises(HTTPException):
                    lora._serve_review_audio("voice", evil["session_id"], "A", "probe_0")

    def test_proxy_serves_distinct_blind_samples_over_http(self):
        from unittest import mock
        from fastapi.testclient import TestClient
        import app as app_module
        with tempfile.TemporaryDirectory() as models, tempfile.TemporaryDirectory() as reviews:
            _build_evaluated_adapter(models)
            comparison, prod, cand = pursena_lora_promotion._load_candidate_comparison_full(
                "voice", models, manifest_path=os.path.join(models, "manifest.json"))
            audio_by_role = {
                "production": pursena_lora_review._role_audio_paths(prod, os.path.join(models, "voice")),
                "candidate": pursena_lora_review._role_audio_paths(
                    cand, os.path.join(models, "voice", "candidates", "cand1")),
            }
            with patch_family((lora, pursena_lora_review), "EVALUATION_REVIEWS_DIR", reviews), \
                 patch_family((lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving), "LORA_MODELS_DIR", models):
                sess = er.create_session(reviews, "voice", "cand1",
                                         er.evidence_fingerprint(prod, cand),
                                         comparison["probe_pairs"], audio_by_role)
                sid = sess["session_id"]
                client = TestClient(app_module.app)
                base = f"/api/lora/models/voice/review/session/{sid}/audio"
                resp_a = client.get(f"{base}/A/probe_0")
                resp_b = client.get(f"{base}/B/probe_0")
                self.assertEqual(200, resp_a.status_code)
                self.assertEqual(200, resp_b.status_code)
                # A and B stream different real files (one production, one candidate).
                self.assertNotEqual(resp_a.content, resp_b.content)
                # Unknown label and unknown probe are 404s, not leaks.
                self.assertEqual(404, client.get(f"{base}/C/probe_0").status_code)
                self.assertEqual(404, client.get(f"{base}/A/nope").status_code)
                wrong_adapter = f"/api/lora/models/other-voice/review/session/{sid}/audio/A/probe_0"
                self.assertEqual(404, client.get(wrong_adapter).status_code)
                wrong_adapter = f"/api/lora/models/other-voice/review/session/{sid}/audio/A/probe_0"
                self.assertEqual(404, client.get(wrong_adapter).status_code)


if __name__ == "__main__":
    unittest.main()
