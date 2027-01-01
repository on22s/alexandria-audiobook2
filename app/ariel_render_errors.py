"""Render failure classification and export task state helpers for the Editor."""
import functools
import re
import uuid
from audio_generation_owner import AUDIO_GENERATION_CANCELLED, AudioGenerationCancelled
from diagnostics import get_redacted_credentials, get_shareable_text, get_task_failure_text
from review_startup import get_path_free_text
from validation_reporting import get_log_safe_value
from core import process_state, update_claimed_task_state
from project import GENERATION_INPUTS_CHANGED
from tts import (
    GeneratedAudioError,
    UnsupportedVoiceBackendError,
    get_tts_failure_classification,
    ExportCancelled,
)


# Project returns the formatted TTSFailure message. Recover the category
# from its fixed action without copying the classifier's wording here.
_RENDER_ACTIONS = {
    action: category
    for category, action in map(get_tts_failure_classification, (
        UnsupportedVoiceBackendError(), MemoryError(), GeneratedAudioError(),
        FileNotFoundError(), TimeoutError()))
    if action
}


# Actions tts.py passes to apply_tts_failure explicitly. A test parses tts.py
# and fails when a literal action is missing here.
_RENDER_ACTIONS.update({
    "Assign a voice to this speaker before retrying.": "missing_configuration",
    "Give this voice a reference clip and its transcript before retrying.": "missing_configuration",
    "Assign a trained adapter before retrying.": "missing_configuration",
    "Set both clone reference audio and its transcript before retrying.": "missing_configuration",
    "Re-run Install on this Apple Silicon Mac to create mlx_env, or switch TTS mode to Local.":
        "missing_asset",
    "Restore the clone reference audio before retrying.": "missing_asset",
    "Check the TTS server logs before retrying.": "invalid_audio",
})


# Whole messages that hold no book text or speaker name, logged as written.
_FIXED_RENDER_REASONS = frozenset({
    AUDIO_GENERATION_CANCELLED, GENERATION_INPUTS_CHANGED,
    "TTS engine not initialized", "Invalid chunk index", "Generation returned False",
    "Batch returned no waveform for this chunk", "Row voice generation failed",
    "Design voice generation failed", "Internal synthesis window generation failed",
    "TTS returned no audio. Check the TTS logs and voice settings before retrying.",
    # Bare literal details, as batch paths report failure.detail alone.
    "TTS returned no audio.", "LoRA voice has no adapter_path.",
    "External TTS returned no audio file.", "External TTS returned an empty audio file.",
})


def _get_render_error(message, *, speaker=""):
    """Keep fixed advice even when a credential header covers the rest of the line."""
    message = str(message)
    if message in _RENDER_ACTIONS:
        return message
    advice = ""
    for action in _RENDER_ACTIONS:
        if message.endswith(" " + action):
            advice = " " + action
            message = message[:-len(advice)]
            break
    if "/" not in speaker and "\\" not in speaker:
        return get_shareable_text(message) + advice
    # Mask credentials before protecting a name like Guard/Soldier from path shortening.
    clean = get_redacted_credentials(message)
    mask = "\ue000"
    while mask in clean:
        mask = f"\ue000{uuid.uuid4().hex}\ue001"
    masked = re.sub(rf"(?<![\w/\\]){re.escape(speaker)}(?![\w/\\])", mask, clean)
    return get_path_free_text(masked).replace(mask, speaker) + advice


@functools.lru_cache(maxsize=2 ** 15)  # more than the lines of a long book
def _get_line_error(error, speaker):
    """-> the saved failure text of a line, without folders. Each poll asks again for every failed line."""
    return _get_render_error(error, speaker=speaker)


def _get_path_free_row(row):
    """-> a line for the browser (#3885). The saved line keeps the whole text of its failure."""
    if "_prior_done" in row:
        row = row.copy()
        del row["_prior_done"]
    if not row.get("error") or not isinstance(row["error"], str):
        return row
    return {**row, "error": _get_line_error(row["error"], str(row.get("speaker") or ""))}


def _get_render_log_reason(message):
    if message in _FIXED_RENDER_REASONS:
        return message
    fingerprint = get_log_safe_value(message, allow_label=False)
    if isinstance(message, str):
        for action, category in _RENDER_ACTIONS.items():
            if message.endswith(" " + action):
                return f"{category} {fingerprint}"
    return fingerprint


def _set_audio_task_state(*, logs_append=None, **fields):
    """Publish audio worker state only while its exact claim is current.

    Direct/legacy callers with no bound owner (``None``) keep the historical
    write; a stale worker (``False``) is silently dropped so it cannot erase a
    successor's terminal status, cancel flag or logs (R4/R6).
    """
    result = update_claimed_task_state("audio", logs_append=logs_append, **fields)
    if result is None:
        state = process_state["audio"]
        state.update(fields)
        if logs_append is not None:
            logs = state.get("logs")
            if not isinstance(logs, list):
                logs = []
                state["logs"] = logs
            logs.append(logs_append)
    return result is not False


def get_export_task_result(success, message):
    """Adapt the project's success flag and exact cancellation sentinel, not logs."""
    return {"status": "done" if success else ("cancelled" if message == "Export cancelled" else "failed"),
            "message": str(message) if success else get_shareable_text(message)}


def get_export_task_error(error):
    if isinstance(error, (ExportCancelled, AudioGenerationCancelled)):
        return {'status': 'cancelled', 'message': 'Export cancelled'}
    return {'status': 'failed', 'message': get_task_failure_text(error)}
