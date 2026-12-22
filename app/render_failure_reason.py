"""What a log may say about a failed render (#2969).

Users post their logs, and the text of a failure can hold the spoken line, a
speaker name or a path. So a log names the kind of failure and gives a
fingerprint of its text. The saved chunk keeps the whole text.
"""

from audio_generation_owner import AUDIO_GENERATION_CANCELLED
from tts import GeneratedAudioError, UnsupportedVoiceBackendError, get_tts_failure_classification
from validation_reporting import get_log_safe_value

# The render returns "detail action", and each fixed action belongs to one kind
# of failure. The first ones come from the classifier, so its wording is not
# copied. tts.py passes the others to apply_tts_failure as literals.
RENDER_ACTIONS = {
    action: category
    for category, action in map(get_tts_failure_classification, (
        UnsupportedVoiceBackendError(), MemoryError(), GeneratedAudioError(),
        FileNotFoundError(), TimeoutError()))
    if action
} | {
    "Assign a voice to this speaker before retrying.": "missing_configuration",
    "Give this voice a reference clip and its transcript before retrying.": "missing_configuration",
    "Assign a trained adapter before retrying.": "missing_configuration",
    "Set both clone reference audio and its transcript before retrying.": "missing_configuration",
    "Re-run Install on this Apple Silicon Mac to create mlx_env, or switch TTS mode to Local.":
        "missing_asset",
    "Restore the clone reference audio before retrying.": "missing_asset",
    "Check the TTS server logs before retrying.": "invalid_audio",
}
# Whole messages that hold nothing private, shown as they are.
FIXED_RENDER_REASONS = frozenset({
    AUDIO_GENERATION_CANCELLED,
    "TTS engine not initialized", "Invalid chunk index", "Generation returned False",
    "Batch returned no waveform for this chunk", "Row voice generation failed",
    "Design voice generation failed", "Internal synthesis window generation failed",
    "TTS returned no audio. Check the TTS logs and voice settings before retrying.",
    "TTS returned no audio.", "LoRA voice has no adapter_path.",
    "External TTS returned no audio file.", "External TTS returned an empty audio file.",
})


def get_render_failure_reason(message):
    """Return a safe reason for the failure text that a chunk render returned."""
    from project import GENERATION_INPUTS_CHANGED  # project imports this module

    if message == GENERATION_INPUTS_CHANGED or message in FIXED_RENDER_REASONS:
        return message
    fingerprint = get_log_safe_value(message, allow_label=False)
    kind = next((category for action, category in RENDER_ACTIONS.items()
                 if isinstance(message, str) and message.endswith(" " + action)), None)
    return f"{kind} {fingerprint}" if kind else fingerprint
