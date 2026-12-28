"""LoRA model listing, test audio rendering, and cached preview audio generation."""

import os
import tempfile
import time
import uuid
import evaluation_reviews

from fastapi import HTTPException
from audio_validation import GeneratedAudioError, validate_generated_audio
from adapter_checkpoint_transaction import (
    PREVIEW_SIGNATURE_SUFFIX,
    get_lora_preview_file_name as _get_lora_preview_file_name,
    get_lora_preview_signature,
)
from adapter_naming_transaction import lock_adapter_naming
from core import (
    BUILTIN_LORA_DIR,
    CONFIG_PATH,
    LORA_MODELS_DIR,
    LORA_MODELS_MANIFEST,
    _load_builtin_lora_manifest,
    _load_manifest,
    _load_voice_library,
    check_global_gpu_lock,
    claim_gpu_task,
    project_manager,
    release_gpu_task_claim,
)
from hf_utils import download_builtin_adapter
from lora_evidence import get_engine_lora_serving_identity, get_lora_preview_generation, get_tts_model_settings
from voicelab_language import PROBES_BY_LANGUAGE, get_voice_speech_plan
from voice_manifest import get_adapter_manifest_rows, get_resolved_adapter_ids

from pursena_lora_catalog import (
    _get_lora_serving_entry,
    _is_regular_non_symlink,
    _load_lora_app_config_http,
    _load_regular_json,
    _open_regular_fd,
    _read_lora_catalog_http,
    _resolve_adapter_language_safe,
    apply_lora_audio_publication,
    get_lora_adapter_location_locked,
    logger,
)
from pursena_lora_promotion import _get_candidate_summary, _get_checkpoint_swap_journal
from pursena_lora_review import ensure_lora_review_history


def get_current_lora_preview_signature(preview_path):
    """Return a playback validator only for the active checkpoint and WAV."""
    if not _is_regular_non_symlink(preview_path):
        return None
    try:
        generation = get_lora_preview_generation(os.path.dirname(preview_path))
        expected = get_lora_preview_signature(preview_path, generation)
        with open(preview_path + PREVIEW_SIGNATURE_SUFFIX, 'rb', opener=_open_regular_fd) as handle:
            return expected if handle.read(len(expected) + 1) == expected else None
    except OSError:
        return None


def _is_current_lora_preview(preview_path):
    return get_current_lora_preview_signature(preview_path) is not None


def ensure_lora_models():
    """Read adapter metadata and recover review histories in one worker."""
    user_models, favorites = _read_lora_catalog_http(lambda: (
        get_adapter_manifest_rows(LORA_MODELS_DIR, LORA_MODELS_MANIFEST, _load_manifest),
        get_resolved_adapter_ids(LORA_MODELS_DIR, _load_voice_library().get("favorites") or []),
    ))
    raw_models = _load_builtin_lora_manifest() + user_models
    models = []
    synthesis_settings = get_tts_model_settings(_load_lora_app_config_http(CONFIG_PATH))
    serving_identity = get_engine_lora_serving_identity(
        getattr(project_manager, "engine", None), synthesis_settings)
    for m in raw_models:
        if not isinstance(m, dict) or not isinstance(m.get("id"), str) or not m["id"]:
            continue
        m["favorite"] = m["id"] in favorites
        is_builtin = m.get("builtin", False)
        is_downloaded = m.get("downloaded", True)  # user-trained are always downloaded

        if not is_downloaded:
            m["preview_audio_url"] = None
            models.append(m)
            continue

        if is_builtin:
            adapter_dir, url_prefix = get_lora_adapter_location_locked(m["id"], True)
            preview_name = _get_lora_preview_file_name(_resolve_adapter_language_safe(adapter_dir, m))
            preview_path = os.path.join(adapter_dir, preview_name)
            m["preview_audio_url"] = f"{url_prefix}/{preview_name}" if _is_current_lora_preview(preview_path) else None
            m["checkpoint_swap"] = None
        else:
            with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
                adapter_dir, url_prefix = get_lora_adapter_location_locked(m["id"], False)
                voice = _resolve_adapter_language_safe(adapter_dir, m)
                m["language"], m["dataset_language"] = voice.training_language, voice.dataset_language
                preview_name = _get_lora_preview_file_name(voice)
                preview_path = os.path.join(adapter_dir, preview_name)
                m["preview_audio_url"] = f"{url_prefix}/{preview_name}" if _is_current_lora_preview(preview_path) else None
                journal = _get_checkpoint_swap_journal(adapter_dir)
                m["checkpoint_swap"] = ({"status": "recovery_required",
                                          "operation": journal.get("operation", "unknown")}
                                        if journal else None)
                m["candidate_summary"] = _get_candidate_summary(
                    m, adapter_dir, synthesis_settings, serving_identity)

            # Human-review tally, kept separate from the automated recommendation.
            try:
                reviews = ensure_lora_review_history(m['id'])
                valid_reviews = [
                    r for r in reviews
                    if isinstance(r, dict) and (
                        r.get("human") is None or (
                            isinstance(r.get("human"), dict)
                            and (r["human"].get("choice_role") is None
                                 or isinstance(r["human"].get("choice_role"), str))
                        )
                    )
                ]
                m["review_summary"] = evaluation_reviews.get_review_summary(valid_reviews)
            except evaluation_reviews.ReviewError as error:
                logger.warning("Could not summarize review history for %s: %s", m["id"], type(error).__name__)
                m["review_summary"] = evaluation_reviews.get_review_summary([])
        models.append(m)
    return models


def generate_lora_test_audio(request):
    """Own the GPU claim, render, publication and cleanup until this worker exits."""
    # Fail fast before the manifest lookup / possible adapter auto-download
    # below. See F-039.
    check_global_gpu_lock("lora_test")
    entry, adapter_dir = _get_lora_serving_entry(request.adapter_id)
    adapter_id = entry['id']
    is_builtin = entry.get('builtin', False)

    # Claim the GPU slot now, before the possible adapter download and the
    # engine load below - both can take real time and the engine load
    # allocates VRAM. Claiming only after them (the old order) left a window
    # where two concurrent /api/lora/test (or .../preview, which shares this
    # slot) requests could both pass check_global_gpu_lock above and both
    # start that slow/VRAM work before either's claim landed.
    claim_id = claim_gpu_task("lora_test")
    output_path = None
    try:
        if not os.path.isdir(adapter_dir) and is_builtin:
            try:
                download_builtin_adapter(request.adapter_id, BUILTIN_LORA_DIR)
                adapter_dir, _ = get_lora_adapter_location_locked(request.adapter_id, True)
            except Exception as e:
                logger.exception("Auto-download failed for %s", request.adapter_id)
                raise HTTPException(status_code=500, detail="Adapter auto-download failed — see server logs for details.") from e

        engine = project_manager.get_engine()
        if not engine:
            raise HTTPException(status_code=500, detail="Failed to initialize TTS engine")

        root = BUILTIN_LORA_DIR if is_builtin else LORA_MODELS_DIR
        with tempfile.TemporaryDirectory(prefix='.lora-test-', dir=root) as staging:
            output_filename = f"test_{adapter_id}_{int(time.time())}_{uuid.uuid4().hex}.wav"
            output_path = os.path.join(staging, output_filename)

            voice_data = {
                "type": "lora",
                "adapter_id": adapter_id,
                "adapter_path": adapter_dir,
            }
            voice_config = {"_lora_test_": voice_data}
            generated = engine.generate_voice(
                text=request.text,
                instruct_text=request.instruct or "",
                speaker="_lora_test_",
                voice_config=voice_config,
                output_path=output_path,
            )

            if generated is False:
                raise GeneratedAudioError("LoRA test generation was rejected")
            validate_generated_audio(output_path, "LoRA test generation")

            audio_url = apply_lora_audio_publication(adapter_id, is_builtin, output_path, output_filename)
            return {"status": "ok", "audio_url": audio_url}
    except HTTPException:
        raise
    except Exception as e:
        if output_path and os.path.lexists(output_path):
            os.remove(output_path)
        logger.exception("LoRA test generation failed")
        raise HTTPException(status_code=500, detail="LoRA test generation failed — see server logs for details.") from e
    finally:
        release_gpu_task_claim("lora_test", claim_id)


LORA_PREVIEW_TEXT = "The ancient library stood at the crossroads of two forgotten paths, its weathered stone walls covered in ivy that had been growing for centuries."


def _get_engine_in_language(engine, language):
    """Return the loaded engine speaking ``language``, without a second model and without changing it.

    The result shares every attribute with ``engine`` except the language, so work that runs on
    ``engine`` at the same time keeps the language from Setup.
    """
    if getattr(engine, "_language", language) == language:
        return engine
    view_type = type("EngineInLanguage", (type(engine),), {"_language": property(lambda _self: language)})
    view = object.__new__(view_type)
    view.__dict__ = engine.__dict__
    return view


def _get_lora_preview_text(adapter_dir, probes):
    """Return a sentence in the voice's own language: a test sentence, else what its sample recording says."""
    if probes is not None:
        return LORA_PREVIEW_TEXT if probes == PROBES_BY_LANGUAGE["english"] else probes[0][1]
    meta_path = os.path.join(adapter_dir, "training_meta.json")
    try:
        meta = _load_regular_json(meta_path)
    except (OSError, ValueError, RecursionError):
        meta = {}
    spoken = meta.get("ref_sample_text") if isinstance(meta, dict) else None
    return spoken.strip()[:500] if isinstance(spoken, str) and spoken.strip() else LORA_PREVIEW_TEXT


def ensure_lora_preview_audio(adapter_id):
    """Keep cache checks and the entire claimed render inside one worker."""
    entry, adapter_dir = _get_lora_serving_entry(adapter_id)
    adapter_id = entry['id']
    is_builtin = entry.get('builtin', False)
    if is_builtin:
        adapter_dir, url_prefix = get_lora_adapter_location_locked(adapter_id, True)
    else:
        with lock_adapter_naming(LORA_MODELS_DIR, LORA_MODELS_MANIFEST):
            adapter_dir, url_prefix = get_lora_adapter_location_locked(adapter_id, False)

    preview_name = _get_lora_preview_file_name(_resolve_adapter_language_safe(adapter_dir, entry))
    preview_path = os.path.join(adapter_dir, preview_name)

    # A verified cache hit needs neither GPU admission nor a download.
    if _is_current_lora_preview(preview_path):
        try:
            validate_generated_audio(preview_path, "cached LoRA preview")
        except GeneratedAudioError as e:
            logger.warning("Rebuilding invalid LoRA preview for %s: %s", adapter_id, e)
        else:
            if _is_current_lora_preview(preview_path):
                return {"status": "cached", "audio_url": f"{url_prefix}/{preview_name}"}

    # Cache miss past this point. Shares the "lora_test" slot with
    # /api/lora/test since both are "try out this adapter" operations that
    # shouldn't run concurrently with each other either. See F-040.
    check_global_gpu_lock("lora_test")
    # Claim immediately after the check, before the possible adapter download
    # AND the engine load below - both can take real time and the engine
    # load allocates VRAM, so the claim has to land before either starts, not
    # after, or two concurrent preview/test requests can both pass the check
    # above and both begin downloading/loading the model.
    claim_id = claim_gpu_task("lora_test")
    try:
        if not os.path.isdir(adapter_dir) and is_builtin:
            try:
                download_builtin_adapter(adapter_id, BUILTIN_LORA_DIR)
                adapter_dir, _ = get_lora_adapter_location_locked(adapter_id, True)
            except Exception as e:
                logger.exception("Auto-download failed for %s", adapter_id)
                raise HTTPException(status_code=500, detail="Adapter auto-download failed — see server logs for details.") from e

        engine = project_manager.get_engine()
        if not engine:
            raise HTTPException(status_code=500, detail="Failed to initialize TTS engine")

        voice_data = {
            "type": "lora",
            "adapter_id": adapter_id,
            "adapter_path": adapter_dir,
        }
        voice_config = {"_lora_preview_": voice_data}
        generation = get_lora_preview_generation(adapter_dir)
        voice = _resolve_adapter_language_safe(adapter_dir, entry)  # a download brought its files only now
        preview_name = _get_lora_preview_file_name(voice)
        plan = get_voice_speech_plan(_load_lora_app_config_http(CONFIG_PATH), voice)
        engine = _get_engine_in_language(engine, plan["synthesis_settings"]["language"])
        with tempfile.TemporaryDirectory(prefix=".preview_", dir=BUILTIN_LORA_DIR if is_builtin else LORA_MODELS_DIR) as staging:
            staging_path = os.path.join(staging, preview_name)
            engine.generate_voice(
                text=_get_lora_preview_text(adapter_dir, plan["probes"]),
                instruct_text="",
                speaker="_lora_preview_",
                voice_config=voice_config,
                output_path=staging_path,
            )
            validate_generated_audio(staging_path, "LoRA preview")
            audio_url = apply_lora_audio_publication(adapter_id, is_builtin, staging_path, preview_name, generation)
        return {"status": "generated", "audio_url": audio_url}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("LoRA preview generation failed")
        raise HTTPException(status_code=500, detail="LoRA preview generation failed — see server logs for details.") from e
    finally:
        release_gpu_task_claim("lora_test", claim_id)
