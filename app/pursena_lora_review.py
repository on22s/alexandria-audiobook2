"""LoRA blind A/B evaluation review sessions, audio snapshot streaming, and review history."""

import os
import tempfile
import evaluation_reviews

from json_depth import is_json_depth_exceeded
from urllib.parse import quote
from fastapi import HTTPException
from fastapi.responses import FileResponse
from adapter_naming_transaction import lock_adapter_naming
from core import (
    EVALUATION_REVIEWS_DIR,
    LORA_MODELS_DIR,
    LORA_MODELS_MANIFEST,
    ROOT_DIR,
    _safe_subpath,
)
from utils import is_path_inside
from voice_manifest import (
    get_adapter_asset_snapshot,
    get_adapter_identity_ids_locked,
    validate_adapter_name,
)
from runtime_info import get_runtime_info

from pursena_lora_catalog import _require_adapter_identity_read_recovered, _run_lora_catalog_read
from pursena_lora_promotion import _load_candidate_comparison_full


def _current_evidence_fingerprint(adapter_id: str) -> dict:
    """Re-load + integrity-check both sides, returning their evidence fingerprint.

    Raises the same 409s as the comparison endpoint when evidence is missing or
    no longer matches on disk (checkpoint retrained/promoted/rolled back).
    """
    _comparison, production_result, candidate_result = _load_candidate_comparison_full(
        adapter_id, LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
    return evaluation_reviews.evidence_fingerprint(production_result, candidate_result)


def _role_audio_paths(result: dict, checkpoint_dir: str) -> dict:
    """probe_id -> real audio path for one side's evaluation result."""
    return {probe.get("id"): os.path.join(checkpoint_dir, probe.get("audio_file", ""))
            for probe in result.get("probes", []) if probe.get("id")}


def _open_review_session(adapter_id: str) -> dict:
    comparison, production_result, candidate_result = _load_candidate_comparison_full(
        adapter_id, LORA_MODELS_DIR, LORA_MODELS_MANIFEST)
    fingerprint = evaluation_reviews.evidence_fingerprint(production_result, candidate_result)
    adapter_dir = _safe_subpath(LORA_MODELS_DIR, comparison['adapter_id'])
    candidate_dir = _safe_subpath(
        os.path.join(adapter_dir, "candidates"), comparison["candidate_id"])
    audio_paths_by_role = {
        "production": _role_audio_paths(production_result, adapter_dir),
        "candidate": _role_audio_paths(candidate_result, candidate_dir),
    }
    try:
        session = evaluation_reviews.create_session(
            EVALUATION_REVIEWS_DIR, adapter_id, comparison["candidate_id"],
            fingerprint, comparison["probe_pairs"], audio_paths_by_role,
            build={"short_revision": get_runtime_info(ROOT_DIR).get("short_revision")},
            automated_recommended=comparison["candidate_id"])
    except evaluation_reviews.ReviewError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    # Attach identity-neutral proxy URLs. The candidate's real URL contains
    # "/candidates/", so serving raw URLs would break blindness — stream via a
    # session/label-scoped endpoint that resolves the side server-side.
    adapter_q = quote(adapter_id, safe="")
    session_q = quote(session["session_id"], safe="")
    base = f"/api/lora/models/{adapter_q}/review/session/{session_q}/audio"
    for pair in session["pairs"]:
        probe_q = quote(str(pair["id"]), safe="")
        pair["A"] = {"audio_url": f"{base}/A/{probe_q}"}
        pair["B"] = {"audio_url": f"{base}/B/{probe_q}"}
    return session


class _ReviewAudioSnapshotResponse(FileResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass


def _serve_review_audio(adapter_id: str, session_id: str, label: str, probe_id: str):
    if label not in ("A", "B"):
        raise HTTPException(status_code=404, detail="Unknown sample")
    try:
        path = evaluation_reviews.get_session_audio_path(
            EVALUATION_REVIEWS_DIR, session_id, label, probe_id, adapter_id=adapter_id)
    except evaluation_reviews.ReviewError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    if not is_path_inside(path, LORA_MODELS_DIR):
        raise HTTPException(status_code=404, detail="Audio not found")
    try:
        _resolved, audio = get_adapter_asset_snapshot(path, recording=True)
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=404, detail="Audio not found") from error
    # Stream a captured file so later renames cannot invalidate the response.
    descriptor, snapshot = tempfile.mkstemp(prefix='alexandria-review-', suffix='.wav')
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(audio)
        return _ReviewAudioSnapshotResponse(snapshot, media_type='audio/wav')
    except BaseException:
        os.remove(snapshot)
        raise


def _get_lora_review_identity_ids_locked(adapter_id):
    try:
        validate_adapter_name(adapter_id)
    except ValueError as error:
        raise evaluation_reviews.ReviewError('Invalid adapter id') from error
    try:
        return _run_lora_catalog_read(lambda: get_adapter_identity_ids_locked(LORA_MODELS_DIR, adapter_id))
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


def ensure_lora_review_history(adapter_id):
    with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
        _require_adapter_identity_read_recovered(LORA_MODELS_DIR)
        identities = _get_lora_review_identity_ids_locked(adapter_id)
        reviews = []
        for identity in identities:
            try:
                loaded = evaluation_reviews.list_reviews(EVALUATION_REVIEWS_DIR, identity)
            except RecursionError as error:
                raise evaluation_reviews.ReviewError("Review history could not be read") from error
            reviews.extend(item for item in loaded if isinstance(item, dict))
        if is_json_depth_exceeded(reviews):
            raise evaluation_reviews.ReviewError("Review history could not be read")
        return sorted(
            reviews,
            key=lambda review: review.get('created_at') if isinstance(review.get('created_at'), str) else '',
            reverse=True,
        )[:evaluation_reviews.MAX_REVIEWS]


def apply_lora_review_cleanup(adapter_id):
    with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
        _require_adapter_identity_read_recovered(LORA_MODELS_DIR)
        identities = _get_lora_review_identity_ids_locked(adapter_id)
        results = []
        for identity in identities:
            try:
                results.append(evaluation_reviews.cleanup(EVALUATION_REVIEWS_DIR, identity))
            except (RecursionError, TypeError) as error:
                raise evaluation_reviews.ReviewError("Review history could not be read") from error
        return {key: sum(result[key] for result in results)
                for key in ('removed_count', 'freed_bytes')}
