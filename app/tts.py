import os
import copy
import ntpath
import zlib
import hashlib
import io
import re
import json
import logging
import tempfile
import sys
import threading
import time
import weakref
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from functools import partial, wraps
from types import MethodType
import shutil
import uuid

import numpy as np
import soundfile as sf

import device_utils
import model_revisions
import qwen_tts_compat
from review_startup import get_exception_evidence, get_safe_file_name
from tts_diagnostics import (capture_tts_operation, measure_tts_stage, record_tts_audio,
                             record_tts_cache, record_tts_failure, measure_tts_stage_time,
                             record_tts_reference_cache)
import clone_reference_cache
from adapter_checkpoint_transaction import (ensure_adapter_generation_snapshot, get_adapter_generation_sha256,
                                            get_adapter_serving_metadata)
from lora_evidence import get_file_sha256, get_tts_model_settings, SERVING_IDENTITY_POLICY_VERSION
from audio_validation import GeneratedAudioError, publish_audio_output
from speech_text import normalize_for_speech, get_speech_preparation
from audio_generation_owner import (is_audio_generation_cancelled, ensure_audio_generation_active,
                                    AudioGenerationCancelled, ExportCancelled)
from synthesis_render import (ensure_synthesis_receipts, get_synthesis_window_plan,
                              render_synthesis_windows)
from synthesis_recovery_context import (ensure_synthesis_recovery_batch_parent,
                                        get_synthesis_batch_output_path)
from synthesis_settings import get_enabled_synthesis_recovery_settings
from speech_verification_settings import get_enabled_speech_verification_settings
from speech_retry import SEED_STEP, get_enabled_speech_retry_settings, get_speech_retry_budget
from synthesis_input import (ensure_speech_input_capture, is_speech_input_capture_active,
    capture_speech_input, get_captured_speech_input, promote_speech_input, capture_composite_speech_input)
from synthesis_recovery_serving import (ensure_native_recovery_serving_current,
                                        SynthesisRecoveryDependencyChanged)
from pronunciation import ensure_occurrence_pronunciation_context, get_pronunciation_model_context
from timeline_anchors import get_style_timeline_index, resolve_timeline_anchors
from pydub import AudioSegment
from audio_assembly import AudioSegmentBuilder
from export_limits import ensure_pause_allowed
from audio_pcm_producer import (get_pcm_source_shape, get_audio_duration_ms,
                                get_joined_pcm_shape, get_promoted_pcm_shape, get_silence_pcm_shape)
from voice_manifest import get_resolved_adapter_path, get_adapter_asset_snapshot
from external_tts_executor import ExternalTTSExecutor
from external_tts_client import (ExternalTTSClient, ExternalPrediction,
                                 ensure_external_request_control)

try:
    from .utils import secure_filename as _secure_filename, get_runtime_data_dir as _get_runtime_data_dir, is_path_inside
except ImportError:
    from utils import secure_filename as _secure_filename, get_runtime_data_dir as _get_runtime_data_dir, is_path_inside



# Torch RNG and loaded model operations are shared across local worker threads,
# including distinct engine instances. Reentrancy permits prompt/load helpers
# and fallback generation to use the same admission as their outer render.
_LOCAL_TTS_LOCK = threading.RLock()
_EXTERNAL_RUNTIME_LOCK = threading.Lock()


def create_external_client(url, timeout):
    return ExternalTTSClient(url, timeout)


class _PeakVramAccumulator:
    """Fold local GPU peak samples into one result, or None when none were taken.

    A batch can finish with no GPU reading at all: a CPU-only runtime, or a
    LoRA batch whose every adapter group failed to load. In those cases no
    sample reaches ``record`` and ``get_result`` is None — never a measured-looking
    0.0 GB that a benchmark would score as a successful fit. Sampling stays at
    the caller's existing reset/max-memory sites; this helper only folds values.
    """

    def __init__(self):
        self._peak = None

    def record(self, peak_gb):
        if self._peak is None or peak_gb > self._peak:
            self._peak = peak_gb

    def get_result(self):
        return None if self._peak is None else round(self._peak, 2)


def _close_external_runtime(lock, calls, clients, executor):
    with lock:
        cancelled = list(calls)
        cached = list(clients.values())
    for event in cancelled:
        event.set()
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)
    failure = None
    for client in cached:
        close = getattr(client, "close", None)
        if callable(close):
            try:
                close()
            except Exception as error:
                failure = failure or error
    if failure is not None:
        raise failure
    if executor is not None:
        # Closing the owned SDK wakes workers into diagnostics and private-file
        # cleanup. Keep that work alive until it finishes, before finalization
        # can tear down buffered output. A stuck caller retains failed ownership.
        executor.shutdown(wait=True, cancel_futures=True, timeout=2)


@dataclass(frozen=True)
class TTSFailure:
    category: str
    detail: str
    next_action: str

    def get_message(self):
        return f"{self.detail} {self.next_action}"


@dataclass(frozen=True)
class TTSGenerationResult:
    success: bool
    failure: TTSFailure | None = None
    synthesis_receipt: dict | None = None
    speech_input: dict | None = None


_TTS_FAILURES = ContextVar("tts_generation_failures", default=None)


def capture_batch_speech_inputs(render):
    @wraps(render)
    def wrapped(self, chunks, voice_config, output_dir, batch_seed=-1, *, capture_input=False):
        enabled = capture_input is True or bool(getattr(self, '_speech_verification', None))
        with ensure_speech_input_capture(enabled):
            result = render(self, chunks, voice_config, output_dir, batch_seed)
            if not enabled:
                return result
            inputs = {}
            for index in result['completed']:
                record = get_captured_speech_input(get_synthesis_batch_output_path(output_dir, index))
                if record is not None:
                    inputs[index] = record
            return {**result, 'speech_inputs': inputs}
    return wrapped


def get_tts_failure_classification(error):
    """Classify a failure without changing render or observation state."""
    category = "generation_error"
    next_action = None
    if isinstance(error, UnsupportedVoiceBackendError):
        category = "unsupported_backend"
        next_action = "Select local TTS for this voice or choose a supported external voice."
    elif device_utils.is_allocation_failure(error):
        category = "out_of_memory"
        next_action = "Free GPU memory or reduce the workload before retrying."
    elif isinstance(error, GeneratedAudioError):
        category = "invalid_audio"
        next_action = "Check the TTS output and server logs before retrying."
    elif isinstance(error, FileNotFoundError):
        category = "missing_asset"
        next_action = "Restore the missing voice/model asset before retrying."
    elif isinstance(error, TimeoutError):
        category = "timeout"
        next_action = "Check the TTS server and its logs before retrying."
    return category, next_action


def apply_tts_failure(error, category=None, next_action=None):
    """Record a terminal failure only for the current structured render call."""
    failures = _TTS_FAILURES.get()
    if category is None:
        category, inferred_action = get_tts_failure_classification(error)
        if inferred_action is not None:
            next_action = inferred_action
    record_tts_failure(category, error)
    if failures is None:
        return
    from diagnostics import redact_text
    detail = redact_text(str(error) or type(error).__name__)
    failures.append(TTSFailure(category, detail,
        next_action or "Check the TTS logs and voice settings before retrying."))


def _remove_staging_audio(staging_path):
    try:
        os.remove(staging_path)
    except FileNotFoundError:
        return None
    except OSError as error:
        diagnostic = f"Pending audio cleanup failed at {staging_path}: {error}"
        logging.getLogger(__name__).warning(
            "Pending audio cleanup failed at %s: %s", get_safe_file_name(staging_path), type(error).__name__)
        return diagnostic
    return None


def ensure_local_tts_serialized(method):
    """Serialize local model loading, prompt construction and seeded inference."""
    @wraps(method)
    def run(*args, **kwargs):
        with _LOCAL_TTS_LOCK:
            owner = args[0] if args else None
            tracked = hasattr(owner, '_local_model_active_leases')
            if tracked:
                owner._local_model_active_leases += 1
            try:
                return method(*args, **kwargs)
            finally:
                if tracked:
                    owner._local_model_active_leases -= 1
    return run


def _resolve_asset_path(rel_path):
    """Resolve a voice-config relative path (adapter_path / ref_audio) or an
    output subdir to an absolute path, honoring ALEXANDRIA_DATA_DIR.

    Built-in adapters ship read-only at the repo root; all other voice data
    (lora_models, clone_voices, designed_voices) lives under the runtime data
    dir. A no-op when the data dir IS the repo root (the default layout), so
    existing installs are unaffected — it only corrects paths once data is
    relocated (e.g. the Docker /alexandria/runtime volume)."""
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw = os.fspath(rel_path)
    norm = raw.replace("\\", "/")
    if (not norm or norm.startswith("/") or ntpath.splitdrive(norm)[0]
            or ".." in norm.split("/")):
        raise ValueError("TTS relative asset path must not be absolute or traverse parents")
    norm = os.path.normpath(norm)
    if norm == ".":
        raise ValueError("TTS relative asset path must name an asset")
    base = root_dir if norm.split(os.sep, 1)[0] == "builtin_lora" else _get_runtime_data_dir(root_dir)
    path = os.path.join(base, norm)
    if not is_path_inside(path, base):
        raise ValueError("TTS relative asset path escapes its data root")
    return path


DEFAULT_PAUSE_MS = 500  # Pause between different speakers
SAME_SPEAKER_PAUSE_MS = 250  # Shorter pause for same speaker continuing


def active_character_style(voice_data, chunk_index=None):
    """The identity anchor in force at a line: the entry's `character_style`,
    replaced by the last `style_timeline` point at or before `chunk_index`.
    A point is {"from_index": N, "character_style": "..."} - a character can
    change from a place in the book (a time skip, an aged character) without
    becoming a different speaker. No index -> the base anchor."""
    data = voice_data or {}
    style = (data.get("character_style") or data.get("default_style") or "").strip()
    if chunk_index is None:
        return style
    timeline = data.get("style_timeline")
    points = [(get_style_timeline_index(point), point)
              for point in (timeline if isinstance(timeline, (list, tuple)) else [])
              if isinstance(point, dict)]
    for index, point in sorted(points, key=lambda item: item[0]):
        if index <= chunk_index:
            style = (point.get("character_style") or "").strip()
    return style


# Bookkeeping a voice version carries that must never overlay the entry it is
# applied to: its own label, and the entry's version/timeline structure.
VERSION_OVERLAY_EXCLUDED = ("age_group", "versions", "version_timeline", "style_timeline",
                            "candidates", "active_version", "active_candidate",
                            # a state version's own review bookkeeping (#1040 review C4)
                            "persona_state", "persona_status", "voice_status", "persona_voice_audit")


def get_version_fields(voice_data, version_id):
    """-> the fields one of a character's voice versions puts over its entry,
    or None when the version does not exist. One overlay for the whole-book
    select route and the per-chunk version timeline (Rule 15)."""
    versions = (voice_data or {}).get("versions")
    version = versions.get(version_id) if isinstance(versions, dict) else None
    if not isinstance(version, dict):
        return None
    # Only an empty text ends the entry's link. Without a text in either field, the version says nothing about it (#3701).
    has_link = version.get("alias_of") is not None or version.get("alias") is not None
    return {key: value for key, value in version.items() if key not in VERSION_OVERLAY_EXCLUDED
            and (has_link or key not in ("alias_of", "alias"))}


def get_voice_config_for_version(voice_data, version_id):
    """Resolve a version over its base voice, preserving explicit overrides."""
    fields = get_version_fields(voice_data, version_id) if version_id is not None else None
    return {**voice_data, **fields} if fields else voice_data


def active_version_id(voice_data, chunk_index):
    """The version a `version_timeline` puts in force at a chunk, or None.
    A point is {"from_index": N, "version_id": "..."}: from chunk N on, the
    character speaks with that version (a settled age or gender state, #653)."""
    if chunk_index is None:
        return None
    current = None
    timeline = (voice_data or {}).get("version_timeline")
    points = [(get_style_timeline_index(point), point)
              for point in (timeline if isinstance(timeline, (list, tuple)) else [])
              if isinstance(point, dict)]
    for index, point in sorted(points, key=lambda item: item[0]):
        if index <= chunk_index:
            current = point.get("version_id")
    return current


def get_voice_alias(entry):
    # A persisted non-object entry is malformed data, not an alias; readers
    # (including the narrator fallback) treat it as "none" instead of raising.
    if not isinstance(entry, dict):
        return None
    from speaker_identity import get_normalized_speaker_label
    alias = entry.get("alias_of") or entry.get("alias")
    return alias if isinstance(alias, str) and get_normalized_speaker_label(alias) else None


class VoiceAliasResolutionError(ValueError):
    """An alias chain is cyclic or exceeds the supported depth."""


def get_voice_change_lines(voices):
    """Line 0 and each line where some entry changes to another saved version.

    A delivery clip is another take of the same voice, so a line that uses one is no change.
    """
    from delivery_clips import get_spoken_version_id
    lines = {0}
    for entry in voices.values():
        timeline = entry.get("version_timeline") if isinstance(entry, dict) else None
        points = []
        for point in timeline if isinstance(timeline, (list, tuple)) else ():
            try:
                points.append((get_style_timeline_index(point), get_spoken_version_id(point.get("version_id"))))
            except (AttributeError, ValueError):
                continue  # Generation reports a damaged point to its own speaker.
        current = None
        for line, version_id in sorted(points, key=lambda point: point[0]):
            if version_id != current:
                lines.add(line)
            current = version_id
    return sorted(lines)


def get_voice_sound(voices, name, line):
    """What the saved name renders with at `line`, or None when its entry cannot be used.

    The renderer's own resolver follows aliases, versions and narrator spellings. Each
    voice type renders from one setting: a delivery clip counts as the recording it was
    made for. Style and seed are not part of it, because the app gives every speaker
    their own.
    """
    try:
        name, voices, _ = get_chunk_render_voice_selection(voices, name, {}, line)
    except (TypeError, ValueError):
        return None  # Generation reports a damaged entry or an alias cycle itself.
    entry = voices.get(name)
    if not entry or not isinstance(entry, dict):
        return None
    category = voice_category(entry)
    if category == "lora":
        setting = entry.get("adapter_id") or os.path.basename(str(entry.get("adapter_path")))
    elif category == "ensemble":
        setting = sorted(get_ensemble_member_names(entry))
    elif category == "custom":
        setting = entry.get("voice") or "Ryan"
    elif category == "design":
        setting = entry.get("description")
    else:
        clips = entry.get("delivery_clips")
        clip = clips.get(str(entry.get("delivery_clip"))) if isinstance(clips, dict) else None
        setting = clip.get("for_ref_audio") if isinstance(clip, dict) else entry.get("ref_audio")
    return category, str(setting)


def get_shared_voice_name(voices, speaker, names):
    """The one of these saved names that speaks for `speaker`, or None if they have two voices (#3698).

    They must sound the same on every line, as `voice_collisions.is_one_voice` asks before
    audio starts. An entry that cannot be used has no say. The answer depends only on the
    names, so every line gets the same card: a spelling of the same person first, then the
    first in alphabetical order. A renamed adapter counts as two voices here. Its new name
    is in a file that another program can hold, and a wait must not change a line's voice.
    """
    from speaker_identity import get_person_key
    usable = set(names)
    for line in get_voice_change_lines(voices):
        sounds = {name: get_voice_sound(voices, name, line) for name in names}
        if len(set(sounds.values()) - {None}) > 1:
            return None
        usable.difference_update(name for name in names if sounds[name] is None)
    person = get_person_key(speaker)
    return min(usable, key=lambda name: (get_person_key(name) != person, name), default=None)


def get_voice_config_key(speaker, voice_config):
    """Return the stored key a script spelling names, or the spelling itself.

    Exact keys win. The pre-#2378 identity key handles case, punctuation
    and spacing variants of a script spelling. The #2378 accent fold is a
    fallback. Several stored keys with that identity speak for the spelling
    only if they have one voice (#3698): of two independently configured
    voices, neither is chosen for the other (#2497).

    An invisible-only spelling has an empty identity key and never matches a
    stored key (#2408).
    """
    voice_config = voice_config or {}
    if speaker in voice_config:
        return speaker
    from speaker_identity import (get_main_speaker_identity_key,
                                  get_speaker_identity_key)
    for get_key in (get_main_speaker_identity_key, get_speaker_identity_key):
        key = get_key(speaker)
        matches = [name for name in voice_config if get_key(name) == key] if key else []
        if len(matches) > 1:
            matches = [get_shared_voice_name(voice_config, speaker, matches)]
        if matches and matches[0] is not None:
            return matches[0]
    return speaker


def get_resolved_speaker(speaker, voice_config, *, match_script_spelling=True):
    """Follow speaker aliases, refusing cycles or an excessive chain.

    Match the incoming script spelling once. Saved alias targets and other
    authored references are exact keys, even when their entries are missing.
    A reached non-object entry raises a row-scoped error (#2170 R2).
    """
    name = get_voice_config_key(speaker, voice_config) if match_script_spelling else speaker
    seen = set()
    for _ in range(16):
        if name in seen:
            raise VoiceAliasResolutionError(f"Alias cycle detected for speaker '{speaker}'")
        seen.add(name)
        entry = (voice_config or {}).get(name)
        if not entry:
            return name
        if not isinstance(entry, dict):
            raise VoiceAliasResolutionError(
                f"Voice configuration for speaker '{name}' is malformed")
        alias = get_voice_alias(entry)
        if alias is None:
            return name
        name = alias
    raise VoiceAliasResolutionError(f"Alias chain for '{speaker}' exceeded 16 iterations")


def get_render_speaker(speaker, voices, resolved):
    """The name whose card in `resolved` speaks a line of `speaker`.

    `resolved` holds the cards as they are on one line. Only the saved `voices` tell
    whether two spellings have one voice in the whole book (#3698).
    """
    return get_resolved_speaker(get_voice_config_key(speaker, voices), resolved)


def get_ensemble_member_names(voice_data):
    """The member names a saved ensemble config offers to dispatch (Rule 15).

    A list/tuple is canonical; a mapping (which the version route accepts)
    offers its keys; a bare string is one name. Any other shape is malformed
    and offers nothing, so a corrupt entry settles as "no members configured"
    instead of iterating an int (#2170 R2).

    Every consumer (walker, projection, version route and dispatch) reads this
    one function, so a persisted collection is normalized identically: order is
    preserved and non-text entries are ignored rather than erroring in one
    consumer and disappearing in another (#2170 F4). New writes reject such
    collections at the public version/candidate/save seam.
    """
    members = (voice_data or {}).get("members")
    if isinstance(members, dict):
        names = list(members)
    elif isinstance(members, (list, tuple)):
        names = list(members)
    elif isinstance(members, str):
        return [members]
    else:
        return []
    return [name for name in names if isinstance(name, str)]


def validate_ensemble_members(members):
    """Refuse an ordered member collection carrying a non-text name (#2170 F4).

    Runtime normalization ignores such entries for already-persisted data, but
    a new write must not silently discard part of what the client submitted.
    Scalars keep the established "no members configured" settlement.
    """
    if isinstance(members, dict):
        names = list(members)
    elif isinstance(members, (list, tuple)):
        names = list(members)
    else:
        return
    if any(not isinstance(name, str) for name in names):
        raise ValueError(
            "Ensemble members must be an ordered list or object of speaker names; "
            "every name must be text.")


def get_materialized_voice_entry(voice_config, name, chunk_index):
    """One saved entry with its active version and style timeline applied.

    The single entry-level materialization shared by the row walker, narrator
    resolution and projection, so every consumer reads the same overlay
    (#2170 R7)."""
    data = (voice_config or {}).get(name)
    if not isinstance(data, dict):
        return None
    version_id = active_version_id(data, chunk_index) if data.get("version_timeline") else None
    versioned = get_voice_config_for_version(data, version_id or None)
    if versioned is not data:
        data = versioned
    if data.get("style_timeline"):
        data = {**data, "character_style": active_character_style(data, chunk_index)}
    return data


def iter_dispatch_voice_names(voice_config, speaker, chunk_index):
    """The ordered ``(name, is_member)`` entries dispatch reads for one row.

    Dispatch follows a selected alias exclusively and renders only the root
    ensemble's members: a member that is itself an ensemble is refused before
    its descendants are read. Mirroring those boundaries keeps a malformed
    entry behind a mask or in a rejected nested ensemble unread (#2170 R1/R3).
    Order follows the saved member order, never hash iteration order (#2170 R7).
    """
    pending, seen, result = [(speaker, False)], set(), []
    while pending:
        name, is_member = pending.pop(0)
        if name in seen or not isinstance(name, str):
            continue
        seen.add(name)
        result.append((name, is_member))
        entry = get_materialized_voice_entry(voice_config, name, chunk_index)
        if not isinstance(entry, dict):
            continue
        alias = get_voice_alias(entry)
        if alias is not None:
            pending.append((alias, is_member))
            continue
        if not is_member and voice_category(entry) == "ensemble":
            pending.extend((member, True) for member in get_ensemble_member_names(entry)
                           if isinstance(member, str))
    return result


def voice_config_for_chunk(voice_config, speaker, chunk_index):
    """Materialize every entry dispatch can read for one row.

    Every reachable voice uses the containing line's source index. A selected
    alias masks its members and only the root ensemble's members are expanded,
    so the walk matches dispatch instead of over-consuming an unused member
    (#2170 R1/R3)."""
    if not isinstance((voice_config or {}).get(speaker), dict):
        return voice_config
    updates = {}
    for name, _ in iter_dispatch_voice_names(voice_config, speaker, chunk_index):
        entry = get_materialized_voice_entry(voice_config, name, chunk_index)
        if entry is not None and entry is not voice_config.get(name):
            updates[name] = entry
    return {**voice_config, **updates} if updates else voice_config


VOICE_RENDER_IDENTITY_FIELDS = ("type", "voice", "character_style", "default_style", "seed",
    "ref_audio", "ref_text", "description", "adapter_id", "adapter_path",
    "adapter_generation_sha256", "members")
VOICE_PRONUNCIATION_EXCLUSIONS = frozenset(("character_style", "default_style", "seed"))


def get_voice_render_identity(config, *, canonical=True):
    """The render-affecting fields of one voice entry, per backend (Rule 15).

    Only VoiceDesign turns `description` into speech instructions; custom,
    clone, LoRA and ensemble renders never receive it. Replacing an inert
    description with None keeps a cosmetic edit from reinterpreting finished
    audio, pronunciation scope or a saved take. `canonical=False` rebuilds the
    pre-#2170 projection verbatim, which existing scoped rules were written
    with; only that compatibility path may ask for it.
    """
    identity = {field: copy.deepcopy((config or {}).get(field))
                for field in VOICE_RENDER_IDENTITY_FIELDS}
    if canonical and voice_category(config) != "design":
        identity["description"] = None
    return identity


NARRATOR_SPELLINGS = ("NARRATOR", "Narrator")


def is_narrator_name(name):
    """Whether a spelling is a narrator key the strategy resolver recognizes."""
    return isinstance(name, str) and name.upper() == "NARRATOR"


def get_saved_voice_alias(voice_config, name):
    """The explicit alias saved on a name, or None (never raises on a null entry)."""
    entry = (voice_config or {}).get(name)
    return get_voice_alias(entry) if isinstance(entry, dict) else None


def get_effective_saved_alias(voice_config, name, chunk_index):
    """The alias a name actually uses after its active version is applied."""
    entry = get_materialized_voice_entry(voice_config, name, chunk_index)
    return get_voice_alias(entry) if isinstance(entry, dict) else None


def get_configured_narrator_spelling(voice_config):
    """The spelling the narrator resolver reads first, or None (Rule 15).

    `resolve_narrator_voice_config` consults NARRATOR, then Narrator. Every
    alias-precedence decision must consult that same entry, or the reached
    spelling and the resolver disagree across mixed spellings (#2170 R1).
    A strategy on Narrator counts when the NARRATOR card has none (#3843).
    """
    saved = [key for key in NARRATOR_SPELLINGS if (voice_config or {}).get(key)]
    if len(saved) > 1:
        cards = [voice_config[key] for key in saved]
        if all(isinstance(card, dict) and get_voice_alias(card) is None for card in cards) and [
                card.get("narrator_strategy") in (None, "", "global") for card in cards] == [True, False]:
            return saved[1]
    return saved[0] if saved else None


def is_narrator_strategy_for(name, spelling, voice_config):
    """Whether the narrator card ``spelling`` chooses the voice of ``name``.

    A strategy that counts because the NARRATOR card has none is for Narrator
    only, and every other spelling keeps its own voice (#3843).
    """
    return name == spelling or spelling == NARRATOR_SPELLINGS[0] or not voice_config.get(NARRATOR_SPELLINGS[0])


def finalize_resolved_voice_config(resolved, speaker=None, names=None):
    """Strip a row-resolved narrator strategy so the engine cannot re-resolve it.

    Dynamic selection happens once per row in `resolve_row_narrators`; leaving
    `narrator_strategy` on a canonical narrator spelling lets the engine
    re-apply it without this row's chunk context (#2170). Every canonical
    spelling is finalized because the engine reads NARRATOR before Narrator
    regardless of which spelling the row reached.
    """
    targets = [key for key in resolved if key in NARRATOR_SPELLINGS]
    if names:
        targets.extend(name for name in names if name not in targets)
    if isinstance(speaker, str) and is_narrator_name(speaker) and speaker not in targets:
        targets.append(speaker)
    final = None
    for name in targets:
        entry = resolved.get(name)
        if not isinstance(entry, dict):
            continue
        if entry.get('narrator_strategy') in (None, 'global'):
            continue
        if final is None:
            final = dict(resolved)
        final[name] = {key: value for key, value in entry.items() if key != 'narrator_strategy'}
    return resolved if final is None else final


def get_row_narrator_selection(voice_config, chunk, chunk_index):
    """The one row-effective narrator choice, or None when nothing overrides.

    A configured alias is the fallback for the sibling spelling; otherwise a
    dynamic strategy resolves from this row's context. Computed once per row so
    two reached spellings cannot overwrite each other in traversal order
    (#2170 R3/R7/R8).
    """
    spelling = get_configured_narrator_spelling(voice_config)
    if spelling is None:
        return None
    if not isinstance((voice_config or {}).get(spelling), dict):
        # A persisted non-object spelling is an unavailable fallback, never a
        # fatal error for a row that merely reaches a sibling (#2170 N1).
        return None
    chain = voice_config_for_chunk(voice_config, spelling, chunk_index)
    if get_effective_saved_alias(chain, spelling, chunk_index) is not None:
        target = get_resolved_speaker(spelling, chain)
        selected = chain.get(target) if isinstance(chain, dict) else None
        return (target, selected, chain) if isinstance(selected, dict) else None
    selection = resolve_narrator_voice_config(spelling, voice_config, chunk)
    if selection is voice_config:
        # A global strategy with no alias leaves the saved entry authoritative;
        # it must not overwrite a distinct sibling spelling.
        return None
    materialized = voice_config_for_chunk(selection, spelling, chunk_index)
    target = get_resolved_speaker(spelling, materialized)
    selected = materialized.get(target) if isinstance(materialized, dict) else None
    return (target, selected, materialized) if isinstance(selected, dict) else None


def refuses_nested_ensemble(voice_config, speaker):
    """Whether dispatch refuses this row's root as a nested ensemble (#2170 N2).

    Runs the engine's flat-ensemble rule over the materialized row from its
    root, so the fallback decision reaches the same verdict as generation
    (Rule 15) instead of re-walking members with a second, partial rule.
    """
    try:
        root = get_resolved_speaker(speaker, voice_config, match_script_spelling=False)
        voice_data = (voice_config or {}).get(root)
        if voice_category(voice_data) != "ensemble":
            return False
        resolve_flat_ensemble_members(voice_config, voice_data)
        return False
    except ValueError:
        return True


def _apply_narrator_selection(resolved, name, selection, chain, target, chunk_index):
    """A copy of the row with one narrator selection and its overlays applied."""
    applied = dict(resolved)
    if chain is not None:
        for descendant, _ in iter_dispatch_voice_names(chain, target, chunk_index):
            value = chain.get(descendant)
            if isinstance(value, dict):
                applied[descendant] = value
    applied[name] = selection
    return applied


def resolve_row_narrators(voices, effective, speaker, chunk, chunk_index, root_speaker=None):
    """Settle every narrator dispatch can reach with this row's context.

    Deterministic: reachable names come from ordered casts, and one
    row-effective narrator selection is computed before it is applied, so two
    reached spellings cannot overwrite each other (#2170 R7). A reached
    spelling's own effective alias always wins over the sibling fallback
    (#2170 R3/R5); an unreached configured spelling's malformed alias is only
    an unavailable fallback (#2170 R2), while a reached one still raises.
    """
    root_speaker = speaker if root_speaker is None else root_speaker
    reachable = iter_dispatch_voice_names(effective, speaker, chunk_index)
    reached = []
    for name, _ in reachable:
        if is_narrator_name(name) and name not in reached:
            reached.append(name)
    paths = [name for name in reached if name in NARRATOR_SPELLINGS]
    if not paths:
        return effective, reached
    spelling = get_configured_narrator_spelling(voices)
    selection = selection_target = selection_chain = None
    if spelling is not None:
        try:
            selected = get_row_narrator_selection(voices, chunk, chunk_index)
        except VoiceAliasResolutionError as error:
            if spelling in reached:
                if "cycle" in str(error).lower():
                    # Attribute the reached cycle to the row's own speaker, as
                    # the root alias walk and the engine do (#2170 R3).
                    raise VoiceAliasResolutionError(
                        f"Alias cycle detected for speaker '{root_speaker}'") from error
                raise
            # The configured spelling is not rendered by this row; its broken
            # alias cannot affect a sibling spelling's own resolution.
            selected = None
        if selected is not None:
            selection_target, selection, selection_chain = selected
    resolved = effective
    for name in paths:
        entry = get_materialized_voice_entry(resolved, name, chunk_index)
        if isinstance(entry, dict) and get_voice_alias(entry) is not None:
            # An explicit alias (raw or from the active version) is what
            # dispatch follows; never replace it with the sibling's target.
            continue
        if not isinstance(selection, dict) or not is_narrator_strategy_for(name, spelling, voices):
            continue
        applied = _apply_narrator_selection(
            resolved, name, selection, selection_chain, selection_target, chunk_index)
        if voice_category(selection) == "ensemble" and (
                refuses_nested_ensemble(resolved, speaker)
                or refuses_nested_ensemble(applied, speaker)):
            # Keep the spelling's own saved voice: a fallback that would nest an
            # ensemble, or a row that already refuses, must not gain a new
            # row-scoped refusal and must not replace a refusal silently (#2170 N2).
            continue
        resolved = applied
    return resolved, reached


def native_batch_matches_resolved(voices, name, index, resolved):
    """Whether native batching's saved-config re-read is this row's selection.

    Native batch consumers (`_local_batch_custom`/clone/LoRA/design) re-derive
    the canonical entry with `voice_config_for_chunk(voices, name, index)`
    instead of using the row-resolved voices. That re-read is only equivalent
    when the render identity agrees, including whether a field is absent versus
    explicitly null: the two produce different provider requests through the
    category defaults (#2170 F1/R4).
    """
    entry = resolved.get(name)
    expected = voice_config_for_chunk(voices, name, index).get(name)
    if not isinstance(entry, dict) or not isinstance(expected, dict):
        return entry == expected
    for field in VOICE_RENDER_IDENTITY_FIELDS:
        if (field in entry, entry.get(field)) != (field in expected, expected.get(field)):
            return False
    return True


def get_chunk_render_voice_selection(voices, speaker, chunk, index):
    """Return the row's canonical speaker, materialized voices and native-batch eligibility."""
    name, aliases = get_voice_config_key(speaker, voices), {}
    native_batch = True
    narrator_names = set()
    for _ in range(16):
        if name in aliases:
            raise VoiceAliasResolutionError(f"Alias cycle detected for speaker '{speaker}'")
        entry = voices.get(name)
        if is_narrator_name(name) and entry and not isinstance(entry, dict):
            # A malformed narrator entry that this row actually renders is a
            # row-scoped error; a sibling-only fallback resolves it as "no
            # selection" in get_row_narrator_selection (#2170 N1).
            raise VoiceAliasResolutionError(
                f"Voice configuration for speaker '{name}' is malformed")
        saved_alias = get_voice_alias(entry or {})
        selected = voices if saved_alias else resolve_narrator_voice_config(name, voices, chunk)
        effective = voice_config_for_chunk(selected, name, index)
        effective, reached = resolve_row_narrators(
            voices, effective, name, chunk, index, root_speaker=speaker)
        narrator_names.update(reached)
        alias = get_voice_alias(effective.get(name) or {})
        native_batch = native_batch and selected is voices and alias == saved_alias
        if alias is None:
            if aliases:
                effective = {**effective, **aliases}
            effective = finalize_resolved_voice_config(effective, name, narrator_names)
            if native_batch:
                native_batch = native_batch_matches_resolved(voices, name, index, effective)
            return name, effective, native_batch
        aliases[name] = effective[name]
        name = alias
    raise VoiceAliasResolutionError(f"Alias chain for '{speaker}' exceeded 16 iterations")


def get_chunk_voice_inputs(voices, chunk, index, resolve_alias=None, *, canonical=True):
    """Read effective inputs with the selected root first, then member voices.

    Only the root ensemble's members are read; a member that is itself an
    ensemble is refused by dispatch, so its descendants are not projected
    (#2170 R1).
    """
    resolve_alias = resolve_alias or get_resolved_speaker
    speaker, effective, _ = get_chunk_render_voice_selection(voices, chunk.get("speaker"), chunk, index)
    inputs, pending, seen = {}, [(speaker, False)], set()
    while pending:
        name, is_member = pending.pop(0)
        if name in seen:
            continue
        seen.add(name)
        # Selection already resolved the script spelling. The remaining names
        # are saved references and missing entries must remain missing.
        if name in effective:
            name = resolve_alias(name, effective)
        if name in inputs:
            continue
        config = effective.get(name)
        config = config if isinstance(config, dict) else {}
        inputs[name] = get_voice_render_identity(config, canonical=canonical)
        if not is_member and voice_category(config) == "ensemble":
            pending.extend((member, True) for member in get_ensemble_member_names(config)
                           if isinstance(member, str))
    return inputs


def _get_pronunciation_voice_sha256(voices, chunk, index, *, canonical):
    inputs = get_chunk_voice_inputs(voices, chunk, index, canonical=canonical)
    identity = {name: {key: value for key, value in fields.items()
                        if key not in VOICE_PRONUNCIATION_EXCLUSIONS}
                 for name, fields in inputs.items()}
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8", errors="surrogatepass")
    return hashlib.sha256(encoded).hexdigest()


def get_pronunciation_render_context(voices, chunk, index, model_settings, *, source_speaker=None):
    """Identify the selected root/group assignment and actual speech mode."""
    voice_sha256 = _get_pronunciation_voice_sha256(voices, chunk, index, canonical=True)
    context = {"speaker": chunk.get("speaker") if source_speaker is None else source_speaker,
               "voice_sha256": voice_sha256,
               **get_pronunciation_model_context(model_settings)}
    legacy_sha256 = _get_pronunciation_voice_sha256(voices, chunk, index, canonical=False)
    if legacy_sha256 != voice_sha256:
        # Rules approved before #2170 were scoped with the raw description.
        context["voice_sha256_legacy"] = legacy_sha256
    return {key: value if isinstance(value, str) and len(value) <= 256 else None
            for key, value in context.items()}


CHUNK_SEED_PRIME = SEED_STEP


def get_chunk_seed(text, take=0):
    """Return a stable, non-negative seed for normalized text and a take."""
    normalized = " ".join(str(text).split())
    return (zlib.crc32(normalized.encode("utf-8")) + int(take) * CHUNK_SEED_PRIME) % 2**31


def get_reproducible_voice_config(resolved, seed, *, take=0):
    """Copy voices, retaining pinned originals and offsetting numbered takes."""
    reproducible = {}
    for name, data in resolved.items():
        if not isinstance(data, dict):
            reproducible[name] = copy.deepcopy(data)
            continue
        entry = copy.deepcopy(data)
        try:
            current_seed = int(entry.get("seed", -1))
        except (TypeError, ValueError):
            current_seed = -1
        if current_seed < 0:
            entry["seed"] = seed
        elif int(take) > 0:
            entry["seed"] = (current_seed + int(take) * CHUNK_SEED_PRIME) % 2**31
        reproducible[name] = entry
    return reproducible


def get_batch_voice_config(voice_config, speaker, chunk_index, batch_seed):
    """Override seeds after timeline selection without mutating stored voices."""
    resolved = voice_config_for_chunk(voice_config, speaker, chunk_index)
    return get_seeded_batch_voice_config(resolved, batch_seed)


def get_seeded_batch_voice_config(resolved, batch_seed):
    """Apply a batch seed to an already materialized selection."""
    if batch_seed < 0:
        return resolved
    return {name: {**data, "seed": batch_seed} if isinstance(data, dict) else data
            for name, data in resolved.items()}


def anchored_instruct(voice_data, instruct_text):
    """CustomVoice: the identity anchor first, the line's own emotion after.
    Measured 2026-09-18 (custom_voice_instruct_drift, 120 real lines, Ryan):
    the per-line instructs alone wander 3.5 semitones in pitch over a run at
    ECAPA 0.74 to the voice's own opening; a constant anchor in front of them
    holds it to 2.5 st at 0.77 (anchor alone: 2.4 st, 0.82, but no emotion).
    This path ignored `character_style` entirely before."""
    anchor = (voice_data.get("character_style") or "").strip()
    line = (instruct_text or "").strip()
    if anchor and line:
        return f"{anchor} {line}"
    return anchor or line or (voice_data.get("default_style") or "").strip() or "neutral"


@dataclass(frozen=True)
class CustomVoiceRequest:
    voice: str
    seed: int
    instruct: str


@dataclass(frozen=True)
class LoRARequest:
    """Stable request identity for a LoRA adapter and its serving inputs."""
    adapter_path: str
    generation_sha256: str
    seed: int
    instruct: str


@dataclass(frozen=True)
class CloneRequest:
    """Stable request identity for a cloned reference voice."""
    ref_audio_path: str
    ref_text: str
    seed: int


def get_custom_voice_request(voice_config, speaker, instruct_text):
    """The actual native speaker, seed and anchored instruction selection."""
    voice_data = voice_config.get(speaker)
    if not voice_data:
        return None
    return CustomVoiceRequest(voice_data.get("voice", "Ryan"), int(voice_data.get("seed", -1)),
                              anchored_instruct(voice_data, instruct_text))


def get_clone_voice_request(voice_data):
    """Resolve the same reference and seed used by native clone windows."""
    ref_audio = voice_data["ref_audio"]
    if not os.path.isabs(ref_audio):
        ref_audio = _resolve_asset_path(ref_audio)
    seed = int(voice_data.get("seed", -1))
    if isinstance(voice_data["ref_text"], str) and 0 <= seed < 2**64:
        return CloneRequest(ref_audio, voice_data["ref_text"], seed)
    return None


def get_lora_served_instruct(voice_data, prepared_instruct):
    """The instruction a LoRA voice is rendered with: the line's plus the voice's style."""
    character_style = voice_data.get("character_style", "") or voice_data.get("default_style", "")
    served_instruct = prepared_instruct or ""
    if character_style:
        served_instruct = f"{served_instruct} {character_style}".strip()
    return served_instruct


def get_lora_voice_request(voice_data, prepared_instruct):
    """Resolve native LoRA identity; instruction must already be speech-prepared."""
    adapter_path = voice_data.get("adapter_path")
    if not adapter_path:
        return None
    if not os.path.isabs(adapter_path):
        adapter_path = _resolve_asset_path(adapter_path)
    adapter_path = get_resolved_adapter_path(adapter_path)
    try:
        seed = int(voice_data.get("seed", -1))
    except (TypeError, ValueError):
        seed = -1
    served_instruct = get_lora_served_instruct(voice_data, prepared_instruct)
    if os.path.isdir(adapter_path) and 0 <= seed < 2**64:
        return LoRARequest(adapter_path,
            voice_data.get("adapter_generation_sha256") or get_adapter_generation_sha256(adapter_path),
            seed, served_instruct)
    return None


def voice_is_set(voice_data):
    """Does this character have a voice yet? True for any assigned LoRA /
    clone / designed / ensemble voice, and for a custom entry that carries a
    persona (a description or reference audio). False for the bare default
    the Voices tab writes for every character as soon as it renders - which
    is why "has an entry in voice_config.json" is not the test (#602: that
    made "only characters without a voice" select nobody)."""
    data = voice_data or {}
    if voice_category(data) != "custom":
        return True
    return bool((data.get("description") or "").strip() or data.get("ref_audio"))


def is_voice_config_present(speaker, voice_config):
    """Whether single and batch generation have an entry for this speaker."""
    return bool((voice_config or {}).get(speaker))


def voice_category(voice_data):
    """Normalize a voice config entry's type into a routing category.

    Collapses the "lora"/"builtin_lora" pair into a single "lora" category so
    the membership test isn't duplicated at every call site. Returns one of
    "clone", "lora", "design", "ensemble", or "custom".
    """
    voice_type = voice_data.get("type", "custom") if isinstance(voice_data, dict) else "custom"
    if voice_type == "clone":
        return "clone"
    if voice_type in ("lora", "builtin_lora"):
        return "lora"
    if voice_type == "design":
        return "design"
    if voice_type == "ensemble":
        return "ensemble"
    return "custom"


def resolve_flat_ensemble_members(voice_config, voice_data):
    """Resolved member names dispatch renders for a one-level ensemble.

    The single flat-ensemble rule (Rule 15): at least one member, and every
    member resolves to a present, non-ensemble entry. Dispatch's own member
    check reads this function, and so does the narrator fallback's nesting
    decision, so readiness and generation cannot disagree (#2170 N2).
    """
    members = get_ensemble_member_names(voice_data)
    if not members:
        raise ValueError("Ensemble voice has no members configured.")
    resolved = []
    for member in members:
        name = get_resolved_speaker(member, voice_config, match_script_spelling=False)
        entry = (voice_config or {}).get(name)
        if not entry:
            raise ValueError(f"Ensemble member '{name}' has no voice configuration.")
        if voice_category(entry) == "ensemble":
            raise ValueError(
                f"Ensemble member '{name}' is itself an ensemble; "
                f"ensembles cannot be nested.")
        resolved.append(name)
    return resolved


def resolve_narrator_voice_config(speaker, voice_config, chunk=None):
    """Resolve an optional dynamic narrator strategy for one chunk.

    Strategies are opt-in and fall back to the configured NARRATOR voice when
    the chunk has no matching focus/version metadata.
    """
    if str(speaker or "").upper() != "NARRATOR":
        return voice_config
    spelling = get_configured_narrator_spelling(voice_config)
    narrator = voice_config[spelling] if spelling else {}
    if not isinstance(narrator, dict) or not is_narrator_strategy_for(speaker, spelling, voice_config):
        # A malformed optional strategy is "no override", not an error for an
        # unrelated row; the reached root spelling is rejected earlier (#2170 N1).
        return voice_config
    strategy = narrator.get("narrator_strategy", "global")
    if not isinstance(strategy, str):
        strategy = "global"
    versions = narrator.get("versions")
    if not isinstance(versions, dict):
        versions = {}
    chunk = chunk or {}
    selected = None
    if strategy in {"focus", "character", "character_gender", "character_age", "character_gender_age"}:
        focus = chunk.get("focus_speaker") or chunk.get("character_focus")
        focus_voice = voice_config.get(focus) if isinstance(focus, str) and focus in voice_config else None
        if isinstance(focus_voice, dict):
            wanted_gender = chunk.get("narrator_gender") or chunk.get("focus_gender")
            wanted_age = chunk.get("narrator_age_group") or chunk.get("focus_age_group")
            gender_ok = strategy not in {"character_gender", "character_gender_age"} or not wanted_gender or focus_voice.get("gender") == wanted_gender
            age_ok = strategy not in {"character_age", "character_gender_age"} or not wanted_age or focus_voice.get("age_group") == wanted_age
            if gender_ok and age_ok:
                selected = focus_voice
    elif strategy == "chapter":
        version_id = chunk.get("narrator_version") or chunk.get("chapter_narrator_version")
        selected = versions.get(version_id) if isinstance(version_id, str) and version_id else None
        if selected is None:
            selected = narrator
    elif strategy not in {"gender", "age", "gender_age"}:
        selected = narrator
    if selected is None and strategy in {"gender", "age", "gender_age"}:
        wanted_gender = chunk.get("narrator_gender") or chunk.get("focus_gender")
        wanted_age = chunk.get("narrator_age_group") or chunk.get("focus_age_group")
        for version in versions.values():
            if not isinstance(version, dict):
                continue
            gender_ok = strategy == "age" or not wanted_gender or version.get("gender") == wanted_gender
            age_ok = strategy == "gender" or not wanted_age or version.get("age_group") == wanted_age
            if gender_ok and age_ok:
                selected = version
                break
    if not isinstance(selected, dict):
        selected = narrator
    if selected is narrator:
        return voice_config
    resolved = dict(voice_config)
    resolved[speaker] = dict(selected)
    if is_narrator_strategy_for("NARRATOR", spelling, voice_config):
        resolved["NARRATOR"] = resolved[speaker]
    return resolved


def mix_to_unison(wav_paths, output_path, max_stretch=1.35):
    """Align same-text clips to a common length and mix them into one track.

    For an "ensemble" speaker, each member renders the same line separately, so
    the clips differ in length and prosody. Time-stretching every clip to the
    LONGEST one makes them start and end together (nobody is sped up). Words
    still drift mid-line — this is a chorus/doubling effect, not true unison.
    Word-level alignment would need forced alignment and is out of scope.

    A clip needing more than `max_stretch` is left alone: stretching that far
    smears it audibly, and letting it drift sounds better than destroying it.

    Returns True on success.
    """
    import librosa

    clips, rates = [], set()
    for path in wav_paths:
        audio, sr = sf.read(path)
        if not len(audio):
            raise ValueError(f"ensemble clip has no audio frames: {path}")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # force mono before mixing
        clips.append(np.asarray(audio, dtype=np.float32))
        rates.add(sr)
    if not clips:
        raise ValueError("mix_to_unison needs at least one clip")
    if len(rates) > 1:
        raise ValueError(f"cannot mix clips with different sample rates: {sorted(rates)}")
    sample_rate = rates.pop()

    target_len = max(len(c) for c in clips)
    aligned = []
    for clip in clips:
        stretch = target_len / len(clip)
        if stretch > max_stretch:
            print(f"  Unison: clip is {stretch:.2f}x shorter than the longest "
                  f"(> {max_stretch}x); leaving it unstretched to avoid smearing")
            out = clip
        else:
            # librosa rate>1 speeds up; to reach target_len use len/target_len.
            out = librosa.effects.time_stretch(clip, rate=len(clip) / target_len)
        if len(out) < target_len:
            out = np.pad(out, (0, target_len - len(out)))
        aligned.append(out[:target_len])

    # Power-preserving sum: /N would duck the line, straight sum would clip.
    mixed = np.sum(aligned, axis=0) / np.sqrt(len(aligned))

    # Match the loudest input so the line neither jumps out nor hides.
    loudest = max(float(np.abs(c).max()) for c in clips)
    peak = float(np.abs(mixed).max())
    if peak > 0 and loudest > 0:
        mixed = mixed * (loudest / peak)

    # The ensemble path writes directly rather than through _save_wav, so it
    # needs the same check - a mixed file can be truncated exactly as a
    # generated one can.
    from audio_validation import save_generated_wav
    save_generated_wav(mixed, sample_rate, output_path, "ensemble mix")
    return True


def sanitize_filename(name):
    """Make a string safe for use in filenames. Uses secure_filename to prevent path
    traversal, then collapses remaining spaces/dots/etc. to underscores to match the
    naming convention existing on-disk files were written with."""
    safe = _secure_filename(name) or "unnamed"
    return re.sub(r'[^\w\-]', '_', safe).lower()


# Dead air the model emits around each line. Measured 2026-09-18 over 6,550
# LoRA-path lines (ab_test_runtime/chapter_audio + voice_drift): median
# 310-340 ms of leading silence (p90 540-600 ms) and 80 ms trailing, i.e.
# 4-5% of a book, ~2.5-2.9 minutes per hour - and it sits on top of the
# configured pause, so a 250 ms same-speaker gap was really ~670 ms. Trimmed
# at join time (not at generation, so nothing on disk changes and the
# editor's per-line files are untouched), keeping a short head and tail so no
# onset is clipped. The CustomVoice path emits ~80 ms and is unaffected.
EDGE_SILENCE_THRESHOLD_DBFS = -45.0
EDGE_SILENCE_KEEP_HEAD_MS = 40
EDGE_SILENCE_KEEP_TAIL_MS = 80
_EDGE_SILENCE_STEP_MS = 10


def ensure_audio_export_active(cancel_check):
    if cancel_check and cancel_check():
        raise ExportCancelled('Export cancelled')


def _silent_edge_ms(segment, from_end, threshold_db, cancel_check=None):
    """Milliseconds of silence at the start (or end) of a segment."""
    length = len(segment)
    silent = 0
    while silent < length:
        ensure_audio_export_active(cancel_check)
        start = length - silent - _EDGE_SILENCE_STEP_MS if from_end else silent
        slice_ = segment[max(0, start):max(0, start) + _EDGE_SILENCE_STEP_MS]
        if len(slice_) == 0 or slice_.dBFS > threshold_db:
            break
        silent += _EDGE_SILENCE_STEP_MS
    return min(silent, length)


def get_trim_bounds_ms(segment, threshold_db=EDGE_SILENCE_THRESHOLD_DBFS,
                       keep_head_ms=EDGE_SILENCE_KEEP_HEAD_MS,
                       keep_tail_ms=EDGE_SILENCE_KEEP_TAIL_MS, cancel_check=None):
    """-> (start_ms, end_ms) for the canonical edge-trim rule."""
    ensure_audio_export_active(cancel_check)
    if segment is None or len(segment) == 0:
        return 0, 0
    lead = _silent_edge_ms(segment, False, threshold_db, cancel_check)
    if lead >= len(segment):
        return 0, len(segment)
    tail = _silent_edge_ms(segment, True, threshold_db, cancel_check)
    return max(0, lead - keep_head_ms), len(segment) - max(0, tail - keep_tail_ms)


def trim_edge_silence(segment, threshold_db=EDGE_SILENCE_THRESHOLD_DBFS,
                      keep_head_ms=EDGE_SILENCE_KEEP_HEAD_MS,
                      keep_tail_ms=EDGE_SILENCE_KEEP_TAIL_MS, cancel_check=None):
    """-> the segment with leading/trailing silence cut back to keep_head_ms /
    keep_tail_ms. A segment that is silent throughout is returned unchanged
    (a missing line must stay visible as its full length, not vanish)."""
    ensure_audio_export_active(cancel_check)
    if segment is None or len(segment) == 0:
        return segment
    bounds = get_trim_bounds_ms(segment, threshold_db, keep_head_ms, keep_tail_ms,
                                cancel_check)
    return segment[bounds[0]:bounds[1]] if bounds != (0, len(segment)) else segment


def get_pause_duration_ms(previous_chunk, next_chunk, pause_ms=DEFAULT_PAUSE_MS,
                          same_speaker_pause_ms=SAME_SPEAKER_PAUSE_MS):
    """Return the pause rule, rejecting values above the shared export limit."""
    override = previous_chunk.get("pause_after")
    if override is not None:
        duration = int(override)
    elif next_chunk.get("speaker") == previous_chunk.get("speaker"):
        duration = same_speaker_pause_ms
    else:
        duration = pause_ms
    ensure_pause_allowed(duration)
    return duration


def combine_audio_with_pauses(audio_segments, speakers, pause_ms=DEFAULT_PAUSE_MS,
                              same_speaker_pause_ms=SAME_SPEAKER_PAUSE_MS,
                              pause_overrides=None, cancel_check=None):
    """Combine audio segments with pauses between them.

    Args:
        pause_overrides: Optional list aligned with audio_segments. Each entry is
            the pause (ms) to insert *after* that segment, or None to use the
            default speaker-change logic. The last entry is ignored.
    """
    if len(speakers) != len(audio_segments):
        raise ValueError('Audio segments and speakers must have the same length.')
    if not audio_segments:
        return None

    ensure_audio_export_active(cancel_check)
    audio_segments = [trim_edge_silence(s, cancel_check=cancel_check) for s in audio_segments]
    prev_speaker = speakers[0]
    if len(audio_segments) == 1:
        ensure_audio_export_active(cancel_check)
        return audio_segments[0]
    combined = AudioSegmentBuilder(audio_segments[0])

    for i, (segment, speaker) in enumerate(zip(audio_segments[1:], speakers[1:])):
        ensure_audio_export_active(cancel_check)
        override = pause_overrides[i] if pause_overrides else None
        gap = AudioSegment.silent(duration=get_pause_duration_ms(
            {"speaker": prev_speaker, "pause_after": override}, {"speaker": speaker},
            pause_ms, same_speaker_pause_ms))
        combined.append(gap + segment)
        prev_speaker = speaker

    combined = combined.finish()
    ensure_audio_export_active(cancel_check)
    return combined


def compute_timeline(chunks_with_audio, pause_ms=DEFAULT_PAUSE_MS,
                     same_speaker_pause_ms=SAME_SPEAKER_PAUSE_MS, cancel_check=None):
    """Compute a timeline of (chunk, segment, abs_start_ms) tuples.

    Args:
        chunks_with_audio: list of (chunk_dict, AudioSegment) tuples.
            Each chunk_dict may have an optional 'pause_after' key (int ms)
            that overrides the default pause inserted after that chunk.
        pause_ms: Default pause between different speakers.
        same_speaker_pause_ms: Default pause when same speaker continues.

    Returns:
        list of (chunk_dict, AudioSegment, abs_start_ms) tuples.
    """
    return list(iter_timeline(chunks_with_audio, pause_ms, same_speaker_pause_ms,
                              cancel_check=cancel_check))


def iter_timeline(chunks_with_audio, pause_ms=DEFAULT_PAUSE_MS,
                  same_speaker_pause_ms=SAME_SPEAKER_PAUSE_MS, cancel_check=None,
                  already_trimmed=False):
    """Yield the existing trimmed timeline without retaining preceding audio."""
    cursor_ms = 0
    prefix_shape = None
    prev_chunk = None

    for chunk, segment in chunks_with_audio:
        ensure_audio_export_active(cancel_check)
        if not already_trimmed:
            segment = trim_edge_silence(segment, cancel_check=cancel_check)   # same cut the combined audio gets
        segment_shape = get_pcm_source_shape(segment)
        if prev_chunk is not None:
            pause = get_pause_duration_ms(
                prev_chunk, chunk, pause_ms, same_speaker_pause_ms)
            # Mirror combine's (gap + segment), then prefix promotion. The
            # integer PCM clock retains fractional milliseconds across a book.
            piece = get_joined_pcm_shape(get_silence_pcm_shape(pause), segment_shape)
            joined = get_joined_pcm_shape(prefix_shape, piece)
            if joined is not None:
                promoted = get_promoted_pcm_shape(segment_shape, joined[0])
                cursor_ms = 1000 * (joined[1] - promoted[1]) / joined[0][1]
            else:
                cursor_ms += pause
            prefix_shape = joined
        else:
            prefix_shape = segment_shape

        yield chunk, segment, cursor_ms
        cursor_ms = (1000 * prefix_shape[1] / prefix_shape[0][1]
                     if prefix_shape is not None else cursor_ms + get_audio_duration_ms(segment))
        prev_chunk = chunk
        del segment



class UnsupportedVoiceBackendError(ValueError):
    """The selected backend cannot serve this voice category."""


from tts_capabilities import get_tts_backend_capabilities
from mlx_tts_backend import (MLXBackendUnavailable, MLXGenerationCancelled, MLXWorkerClient,
                             get_mlx_backend_status, get_mlx_settings)


def get_memory_bounded_codec_decode(decode):
    """Keep Qwen's normal decode; bound only its activation peak after OOM."""
    @wraps(decode)
    def decode_with_recovery(codes, chunk_size=300, left_context_size=25):
        import gc
        import torch

        while True:
            try:
                return decode(codes, chunk_size=chunk_size, left_context_size=left_context_size)
            except torch.OutOfMemoryError:
                if chunk_size <= 25:
                    raise
                next_size = max(25, min(chunk_size, codes.shape[-1]) // 2)
                if next_size >= chunk_size:
                    raise
                print(f"Audio codec out of memory; retrying the same codes in {next_size}-frame chunks.")
            # Leaving the exception scope releases its traceback/activation tensors.
            gc.collect()
            torch.cuda.empty_cache()
            chunk_size = next_size
    return decode_with_recovery


class TTSEngine:
    """TTS engine supporting local (qwen-tts) and external (Gradio) backends.

    Mode is determined by config["tts"]["mode"]:
      - "local": Loads Qwen3TTSModel directly. No external server needed.
      - "external": Connects via Gradio client to a running TTS server.
      - "mlx": Apple Silicon only; an owned worker in a separate MLX env
        (mlx_tts_backend.py) renders custom, clone and design voices.

    Models and clients are lazily initialized on first use.
    """

    _LOCAL_MODEL_IDS = {
        "custom": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "clone": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "lora": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    }

    def __init__(self, config):
        model_settings = get_tts_model_settings(config)
        tts_config = config.get("tts", {})
        self._mode = model_settings["mode"]
        self._synthesis_windows = copy.deepcopy(model_settings.get("synthesis_windows"))
        # Recovery changes execution/retention, never the acoustic model or LoRA
        # evidence identity returned by get_model_settings.
        self._synthesis_recovery = get_enabled_synthesis_recovery_settings(tts_config.get("synthesis_recovery"))
        self._speech_verification = get_enabled_speech_verification_settings(tts_config.get('speech_verification'))
        self._speech_retry = get_enabled_speech_retry_settings(tts_config.get('speech_retry'))
        from external_tts_client import get_external_tts_urls, get_external_tts_settings
        external_settings = get_external_tts_settings(tts_config)
        self._url = external_settings['url']
        # Each endpoint has one lazily created client per configured worker.
        # Every client keeps its own lock: gradio_client cannot be shared
        # concurrently. `url` alone is the one-endpoint pool.
        self._external_urls = get_external_tts_urls(external_settings)
        self._external_timeout = external_settings['external_timeout_seconds']
        self._external_parallel_workers = max(1, int(tts_config.get("parallel_workers", 2) or 1))
        self._device = model_settings["device"]
        self._compile_codec_enabled = model_settings["compile_codec"]

        # Cap on generated audio tokens per sequence. One source for both the
        # VRAM estimate and every generate call — if they ever disagree, the
        # estimate under-counts memory per sequence and over-sizes the batch.
        self._max_new_tokens = model_settings["max_new_tokens"]

        # Language setting (passed to Qwen3-TTS)
        self._language = model_settings["language"]

        # Sub-batching config
        self._sub_batch_enabled = tts_config.get("sub_batch_enabled", True)
        self._sub_batch_min_size = max(1, tts_config.get("sub_batch_min_size", 4))
        self._sub_batch_ratio = max(1.0, float(tts_config.get("sub_batch_ratio", 5)))
        self._sub_batch_max_items = int(tts_config.get("sub_batch_max_items", 0))  # 0 = auto

        # Lazy-loaded backends (guarded by _model_lock to prevent concurrent loads)
        self._model_lock = threading.Lock()
        self._local_model_active_leases = 0
        self._local_model_devices = {}
        self._local_release_pending_devices = set()
        self._local_release_pending_families = set()
        self._local_model_release_events = []
        self._local_custom_model = None
        self._local_clone_model = None
        self._local_design_model = None
        self._local_lora_model = None
        self._custom_warmup_needed = True
        self._lora_adapter_path = None  # track which adapter is currently loaded
        self._lora_generation_sha256 = None
        self._gradio_clients = {}       # (url, worker) -> gradio_client.Client
        self._external_locks = {}       # (url, worker) -> threading.Lock
        self._external_pool_lock = threading.Lock()
        self._external_next = 0
        self._external_client_next = {}
        self._external_executor = None
        self._mlx_settings = get_mlx_settings(tts_config)
        self._mlx_client = None  # started on the first MLX request
        self._external_calls = set()
        self._external_closed = False

        self._prepared_reference_cache = clone_reference_cache.ReferenceLRU(
            clone_reference_cache.PREPARED_MAX_ENTRIES, clone_reference_cache.PREPARED_MAX_BYTES)
        self._clone_prompt_cache = clone_reference_cache.ReferenceLRU(
            clone_reference_cache.PROMPT_MAX_ENTRIES, clone_reference_cache.PROMPT_MAX_BYTES)
        self._clone_prompt_model_ref = None
        # LoRA clone prompt cache: (adapter_path, serving generation) -> reusable prompt
        self._lora_prompt_cache = {}

    @property
    def mode(self):
        return self._mode

    @staticmethod
    def _concat_audio(wav):
        """Concatenate audio array(s) into a single numpy array."""
        if isinstance(wav, list):
            return np.concatenate(wav) if len(wav) > 1 else wav[0]
        return wav

    def _get_model_device(self, model=None):
        """Return the model's device, or the configured device before loading."""
        device = getattr(model, "device", None)
        return self._resolve_device() if device is None else device

    def get_memory_device(self, model=None):
        """Return the model's CUDA device, or the configured device before loading."""
        device = self._get_model_device(model)
        return device if str(device).startswith("cuda") else None

    def _vram_snapshot(self, label=""):
        """Log and return current VRAM state in GB (allocated/reserved/free/total)."""
        import torch
        if not torch.cuda.is_available():
            return {}
        device = self.get_memory_device()
        if device is None:
            return {}
        alloc = torch.cuda.memory_allocated(device) / 1e9
        reserved = torch.cuda.memory_reserved(device) / 1e9
        free, total = torch.cuda.mem_get_info(device)
        free /= 1e9
        total /= 1e9
        snap = {"allocated_gb": round(alloc, 2), "reserved_gb": round(reserved, 2),
                "free_gb": round(free, 2), "total_gb": round(total, 1)}
        tag = f"[{label}] " if label else ""
        print(f"VRAM {tag}{alloc:.2f} alloc / {reserved:.2f} reserved / {free:.2f} free / {total:.1f} total GB")
        return snap

    @staticmethod
    def _clear_gpu_cache():
        """Free GPU memory: garbage-collect Python objects, then clear CUDA cache.
        A no-op when torch was never imported - external mode holds no GPU
        memory and should not pull torch in just to empty an unused cache."""
        import gc
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None:
            torch.cuda.empty_cache()

    @staticmethod
    def _reset_compile_cache():
        """Reset torch.compile dynamo state to prevent guard accumulation.

        torch.compile(dynamic=True) accumulates shape guards across calls.
        With varying batch sizes and sequence lengths, the guard list grows
        and CPU-side guard evaluation becomes a bottleneck, causing
        progressive throughput degradation.  Resetting clears all in-memory
        guards; the next call pays a one-time recompilation cost (fast due
        to inductor disk cache) but prevents the slowdown from compounding.

        Only applied on ROCm (AMD GPUs). On NVIDIA, max-autotune mode
        re-benchmarks all kernel variants after each reset, and the
        benchmarking cost scales with tensor size — causing worse slowdown
        than the guard accumulation it prevents.
        """
        import torch
        if not (hasattr(torch.version, "hip") and torch.version.hip):
            return  # skip on NVIDIA/CPU — recompilation cost outweighs benefit
        torch._dynamo.reset()

    def _estimate_max_batch_size(self, model, clone_prompt_tokens=0,
                                ref_text_chars=0, max_text_chars=0):
        """Estimate how many sequences fit in free VRAM based on KV cache math.

        Uses the talker's architecture (num_layers, num_kv_heads, head_dim) to
        calculate KV cache bytes per token, then estimates total tokens per
        sequence from clone prompt size + text length + max generation length.

        The generation length is read from self._max_new_tokens - the same value
        the generate calls use - rather than taken as an argument, so the two
        cannot drift apart and silently over-size the batch.

        Returns max batch size (>= 1). CPU use has no VRAM limit; an unreadable
        GPU model config conservatively allows one sequence.

        Apple MPS always gets one sequence (#1650). qwen-tts left-pads batched
        inputs, and on an M4 every padded two-line batch failed with
        "probability tensor contains either inf, nan or element < 0" while the
        same lines rendered one at a time. Until a native run shows padded
        batches are sound there, MPS renders each line as its own request.
        """
        max_new_tokens = self._max_new_tokens
        if device_utils.is_mps_device(self._get_model_device(model)):
            return 1
        import torch
        if not torch.cuda.is_available():
            return 9999

        device = self.get_memory_device(model)
        if device is None:
            return 9999

        try:
            config = model.model.talker.config
            num_layers = config.num_hidden_layers
            num_kv_heads = config.num_key_value_heads
            head_dim = config.hidden_size // config.num_attention_heads
        except AttributeError:
            return 1  # cannot size GPU memory safely without model dimensions

        dtype_bytes = 2  # bf16
        kv_per_token = num_layers * 2 * num_kv_heads * head_dim * dtype_bytes

        # Total tokens per sequence (worst case: padded to longest + full generation)
        overhead = 10  # role tokens + prefix + special tokens
        ref_text_tokens = ref_text_chars // 3 if ref_text_chars else 0
        text_tokens = max_text_chars // 3 if max_text_chars else 0
        total_tokens = overhead + clone_prompt_tokens + ref_text_tokens + text_tokens + max_new_tokens

        # Overhead factor covers prefill activations, codec, allocator fragmentation
        OVERHEAD_FACTOR = 2.0
        mem_per_seq = total_tokens * kv_per_token * OVERHEAD_FACTOR

        # Available = driver-level free + PyTorch reserved-but-unallocated
        free_driver, _ = torch.cuda.mem_get_info(device)
        reserved_unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        free_total = free_driver + reserved_unused

        budget = int(free_total * 0.8)
        max_batch = max(1, int(budget // mem_per_seq))

        print(f"VRAM estimate: {free_total / 1e9:.1f}GB free, "
              f"{total_tokens} tok/seq ({clone_prompt_tokens} prompt + "
              f"{ref_text_tokens + text_tokens} text + {max_new_tokens} gen), "
              f"{mem_per_seq / 1e6:.0f}MB/seq -> max_batch={max_batch}")

        return max_batch

    def _build_sub_batches(self, texts, max_items=None):
        """Split sorted-by-length texts into sub-batches.

        Splits on three criteria (checked in order):
        1. VRAM item limit: when max_items is set (from _estimate_max_batch_size)
        2. Length ratio: when longest/shortest > sub_batch_ratio
        3. Minimum size: ratio splits only happen after sub_batch_min_size items

        Returns list of (start, end) index tuples.
        """
        if len(texts) <= 1:
            return [(0, len(texts))]

        # Manual cap overrides VRAM estimate when set (take the stricter of the two)
        if self._sub_batch_max_items > 0:
            max_items = min(max_items, self._sub_batch_max_items) if max_items else self._sub_batch_max_items

        if not self._sub_batch_enabled:
            # Ratio-based splitting is disabled, but STILL honor the VRAM/manual
            # item cap so a huge render isn't issued as one OOM-ing batch.
            if max_items and max_items > 0 and len(texts) > max_items:
                return [(s, min(s + max_items, len(texts))) for s in range(0, len(texts), max_items)]
            return [(0, len(texts))]

        sub_batches = []
        batch_start = 0

        for i in range(1, len(texts)):
            shortest = max(len(texts[batch_start]), 1)
            should_split = False

            # VRAM-estimated item limit (highest priority — based on actual
            # free GPU memory and per-sequence KV cache cost)
            if max_items is not None and (i - batch_start) >= max_items:
                should_split = True
            # Ratio split: large length disparity wastes padding —
            # only split after min_size items to preserve parallelism
            elif (i - batch_start) >= self._sub_batch_min_size:
                if len(texts[i]) > self._sub_batch_ratio * shortest:
                    should_split = True

            if should_split:
                sub_batches.append((batch_start, i))
                batch_start = i

        sub_batches.append((batch_start, len(texts)))
        return sub_batches

    def _build_seeded_sub_batches(self, texts, chunks, voice_config, batch_seed, max_items):
        """Refine length/cap partitions without mixing effective voice seeds."""
        partitions = self._build_sub_batches(texts, max_items=max_items)
        if batch_seed >= 0:
            return [(start, end, batch_seed) for start, end in partitions]
        seeds = []
        for chunk in chunks:
            speaker = chunk.get("speaker", "")
            resolved = get_batch_voice_config(voice_config, speaker, chunk["index"], batch_seed)
            try:
                seed = int(resolved.get(speaker, {}).get("seed", -1))
            except (TypeError, ValueError, OverflowError):
                seed = -1
            seeds.append(seed if seed >= 0 else -1)
        sub_batches = []
        for start, end in partitions:
            batch_start = start
            for position in range(start + 1, end):
                if seeds[position] != seeds[batch_start]:
                    sub_batches.append((batch_start, position, seeds[batch_start]))
                    batch_start = position
            sub_batches.append((batch_start, end, seeds[batch_start]))
        return sub_batches

    # ── Lazy initialization ──────────────────────────────────────

    @ensure_local_tts_serialized
    def _warmup_model(self, model) -> bool:
        """Run a short warmup generation to pre-tune MIOpen/GPU solvers.

        First generation after model load is ~2x slower due to MIOpen autotuning.
        This warmup pays that cost upfront so real generations run at full speed.
        """
        import time
        t0 = time.time()
        try:
            model.generate_custom_voice(
                text="The ancient library stood at the crossroads of two forgotten paths, its weathered stone walls covered in ivy that had been growing for centuries.",
                language=self._language,
                speaker="serena",
                instruct="neutral",
                non_streaming_mode=True,
                max_new_tokens=self._max_new_tokens,
            )
            print(f"Warmup done in {time.time()-t0:.1f}s")
            return True
        except Exception as e:
            print(f"Warmup failed (non-fatal): {type(e).__name__}")
            return False

    @ensure_local_tts_serialized
    def ensure_custom_warmup(self, model=None) -> bool:
        """Warm the CustomVoice backend once, retrying after non-fatal failure."""
        if not self._custom_warmup_needed:
            return True
        if model is None:
            model = self._init_local_custom()
        print("Running batch warmup generation...")
        succeeded = self._warmup_model(model)
        self._custom_warmup_needed = not succeeded
        return succeeded

    def _resolve_device(self):
        """Resolve the TTS device; 'auto' prefers CPU over Apple MPS (#1650)."""
        return device_utils.resolve_tts_device(self._device)

    def _enable_rocm_optimizations(self):
        """Apply ROCm-specific optimizations. No-op on NVIDIA/CPU. See
        device_utils.enable_rocm_optimizations for the per-step rationale
        (MIOpen fast-find, flash attention via Triton AMD, triton_key shim)."""
        import torch
        device_utils.enable_rocm_optimizations()

        # Correct under-reported GPU properties on consumer RDNA2/3.
        # ROCm reports half the CU count and warp size 32 instead of 64,
        # causing PyTorch to under-schedule work on RX 6000/7000 GPUs.
        self._patch_rdna_device_properties(torch)


    @staticmethod
    def _patch_rdna_device_properties(torch):
        """Monkey-patch torch.cuda.get_device_properties to report correct
        CU count and wavefront size for consumer RDNA2/3 GPUs.

        ROCm exposes these GPUs with half CU count and warp_size=32
        (matching the CDNA/MI convention). The actual hardware has the
        full CU count and native wavefront64. Under-reporting causes
        PyTorch to generate smaller kernel launches.

        Based on AMD-GPU-BOOST (github.com/Painter3000/AMD-GPU-BOOST).
        """
        if hasattr(torch.cuda, '_rdna_props_patched'):
            return

        # Known RDNA GPU corrections: {name_substring: (true_CUs, true_warp)}
        _rdna_corrections = {
            # RDNA4. Verified on this machine 2026-07-27: rocminfo reports
            # "Compute Unit: 64" while torch reports multi_processor_count=32,
            # i.e. torch is given the WGP count, the same halving this patch
            # exists to undo on RDNA2/3. Warp stays 32 because rocminfo reports
            # "Wavefront Size: 32" for gfx1201 - unlike the entries below, there
            # is no measured basis here for forcing 64.
            "9070 XT":  (64, 32),
            "7900 XTX": (96, 64),
            "7900 XT":  (84, 64),
            "7900 GRE": (80, 64),
            "7800 XT":  (60, 64),
            "7700 XT":  (54, 64),
            "7600":     (32, 64),
            "6950 XT":  (80, 64),
            "6900 XT":  (80, 64),
            "6800 XT":  (72, 64),
            "6800":     (60, 64),
            "6750 XT":  (40, 64),
            "6700 XT":  (40, 64),
            "6700":     (36, 64),
            "6650 XT":  (32, 64),
            "6600 XT":  (32, 64),
            "6600":     (28, 64),
        }

        original_fn = torch.cuda.get_device_properties
        _cache = {}

        def _patched_get_device_properties(device=None):
            if device is None:
                device = torch.cuda.current_device()
            if isinstance(device, int):
                key = device
            else:
                try:
                    dev = torch.device(device) if isinstance(device, str) else device
                    key = dev.index if dev.index is not None else torch.cuda.current_device()
                except Exception:
                    key = 0

            if key in _cache:
                return _cache[key]

            props = original_fn(device)

            # Find matching correction
            correction = None
            for substr, vals in _rdna_corrections.items():
                if substr in props.name:
                    correction = vals
                    break

            if correction:
                true_cus, true_warp = correction
                _ov = {"multi_processor_count": true_cus, "warp_size": true_warp}

                class _RDNADeviceProps:
                    __slots__ = ("_orig", "_ov")

                    def __init__(self, orig, ov):
                        object.__setattr__(self, "_orig", orig)
                        object.__setattr__(self, "_ov", ov)

                    def __getattr__(self, name):
                        ov = object.__getattribute__(self, "_ov")
                        if name in ov:
                            return ov[name]
                        try:
                            return getattr(object.__getattribute__(self, "_orig"), name)
                        except RuntimeError:
                            # Some ROCm/driver combos raise RuntimeError (not
                            # AttributeError) for certain C-extension device
                            # property fields. The SimpleNamespace this proxy
                            # replaced caught (AttributeError, RuntimeError)
                            # per-attribute and just omitted that attribute -
                            # re-raise as AttributeError so callers using
                            # getattr(obj, name, default)/hasattr still get
                            # that same "not available" signal instead of an
                            # unhandled RuntimeError propagating through.
                            raise AttributeError(name)

                    def __repr__(self):
                        return repr(object.__getattribute__(self, "_orig"))

                patched = _RDNADeviceProps(props, _ov)
                # Safely calculate old thread count - handle missing warp_size on unusual ROCm versions
                old_warp = getattr(props, 'warp_size', 32)  # Default to 32 if missing
                old_threads = props.multi_processor_count * old_warp
                new_threads = true_cus * true_warp
                print(f"  [RDNA fix] {props.name}: CUs {props.multi_processor_count}->{true_cus}, "
                      f"warp {old_warp}->{true_warp}, "
                      f"threads {old_threads}->{new_threads}")
                _cache[key] = patched
                return patched

            _cache[key] = props
            return props

        torch.cuda.get_device_properties = _patched_get_device_properties
        torch.cuda._rdna_props_patched = True

    def _compile_codec(self, model):
        """Apply torch.compile to the audio codec for faster decoding.

        CURRENTLY NO EFFECT (#1113, measured 2026-10-12): qwen_tts decodes via
        `speech_tokenizer.model.decode(...)`, but torch.compile on the module
        only compiles forward(), so renders are unchanged and no inductor cache
        is written. Compiling `.decode` instead made compilation run, but on
        ROCm it then stalled CPU-bound in symbolic-shape compilation (0 chunks
        in 23 min). The speed figures below predate that library change.

        The codec decoder has 136 attention modules and many small ops that
        benefit enormously from compilation.  Profiling shows the codec is
        47% of single-gen time and 85% of batch time uncompiled.  With
        torch.compile (dynamic=True, max-autotune), batch throughput
        improves from ~1.3x to ~4.3x real-time and single generation
        drops from ~14s to ~9s.

        max-autotune mode benchmarks GPU kernels to pick the fastest and
        handles varying batch sizes gracefully (unlike reduce-overhead
        which uses CUDA graphs that break on shape changes).
        """
        import torch, time
        vram_before = self._vram_snapshot("pre-compile_codec")
        t0 = time.time()
        try:
            codec = model.model.speech_tokenizer.model
            model.model.speech_tokenizer.model = torch.compile(
                codec, mode="max-autotune", dynamic=True,
            )
            compile_time = time.time() - t0
            vram_after = self._vram_snapshot("post-compile_codec")
            delta = vram_after.get("allocated_gb", 0) - vram_before.get("allocated_gb", 0)
            print(f"Codec compiled OK in {compile_time:.1f}s (VRAM delta: {delta:+.2f} GB).")
        except Exception as e:
            print(f"Codec compilation FAILED after {time.time()-t0:.1f}s: {type(e).__name__}")

    @staticmethod
    def _resolve_local_model_path(model_id):
        """Check if a HuggingFace model is cached locally and return its snapshot path.

        Uses try_to_load_from_cache to find the local snapshot directory.
        Returns the local path string if cached, or None if not cached.
        """
        from huggingface_hub import try_to_load_from_cache
        revision = model_revisions.get_model_revision(model_id)
        kwargs = {"revision": revision} if revision else {}
        result = try_to_load_from_cache(model_id, "config.json", **kwargs)
        if isinstance(result, str):
            # result is the full path to config.json inside the snapshot dir
            return os.path.dirname(result)
        if revision:
            # A download from before the revision was fixed has the same weights.
            result = try_to_load_from_cache(model_id, "config.json")
            if isinstance(result, str):
                return os.path.dirname(result)
        return None

    @staticmethod
    def _load_model(model_cls, model_id, load_kwargs, *, release_for_oom=None):
        """Retry one allocation failure after cleanup, preserving cache repair."""
        for attempt in range(2):
            ensure_audio_generation_active()
            try:
                return TTSEngine._load_model_attempt(model_cls, model_id, load_kwargs)
            except AudioGenerationCancelled:
                raise
            except Exception as error:
                if attempt or not device_utils.is_allocation_failure(error):
                    raise
            # Leave the exception scope before cleanup: failed loader frames may
            # retain partially allocated models. Never interpret a retry differently.
            ensure_audio_generation_active()
            cleanup = release_for_oom or TTSEngine._clear_gpu_cache
            cleanup()

    @staticmethod
    def _load_model_attempt(model_cls, model_id, load_kwargs):
        """Load a model, preferring local cache to avoid network issues.

        Checks if the model snapshot exists in the HF cache and loads from
        the local directory path directly, bypassing all HF Hub network calls.
        Falls back to normal download on first install when cache is empty.
        If loading from local cache fails (e.g. incomplete snapshot), retries
        with the model ID so HF Hub can download any missing files.
        """
        local_path = TTSEngine._resolve_local_model_path(model_id)
        if local_path:
            print(f"  Loading from local cache: {get_safe_file_name(local_path)}")
            from synthesis_recovery_native import (capture_native_recovery_load,
                complete_native_recovery_load)
            from synthesis_recovery_identity import RecoveryIdentityUnavailable
            proposal = None
            try:
                proposal = capture_native_recovery_load(model_cls, model_id, local_path, load_kwargs)
            except (RecoveryIdentityUnavailable, OSError, ValueError, RecursionError) as error:
                print(f"  Recovery model identity unavailable: {type(error).__name__}")
            try:
                # Use the exact canonical directory whose names/bytes were
                # captured. A cache ref alias cannot redirect the admitted load.
                source = proposal.snapshot.root if proposal is not None else local_path
                model = model_cls.from_pretrained(source, **load_kwargs)
            except Exception as e:
                if device_utils.is_allocation_failure(e):
                    raise
                proposal = None
                print(f"  Warning: Failed to load from local cache: {get_exception_evidence(e)}")
                print(f"  Retrying with model ID (may download missing files)...")
                download_source = (model_revisions.download_model_snapshot(model_id)
                                   if model_revisions.get_model_revision(model_id) else model_id)
                model = model_cls.from_pretrained(download_source, **load_kwargs)
            if proposal is not None:
                try:
                    complete_native_recovery_load(model, proposal)
                except (RecoveryIdentityUnavailable, OSError, ValueError, RecursionError) as error:
                    print(f"  Recovery loaded model is unproven: {type(error).__name__}")
        else:
            print(f"  Model not cached locally, downloading {get_safe_file_name(model_id)}...")
            download_source = (model_revisions.download_model_snapshot(model_id)
                               if model_revisions.get_model_revision(model_id) else model_id)
            model = model_cls.from_pretrained(download_source, **load_kwargs)
        codec = getattr(getattr(model, "model", None), "speech_tokenizer", None)
        codec_model = getattr(codec, "model", None)
        if getattr(getattr(codec_model, "config", None), "model_type", None) == "qwen3_tts_tokenizer_12hz":
            decoder = codec_model.decoder
            decoder.chunked_decode = get_memory_bounded_codec_decode(decoder.chunked_decode)
        return model

    @staticmethod
    def get_local_model_inventory():
        """Observe known cached base assets; never construct an engine or load."""
        from synthesis_recovery_identity import get_model_asset_observation
        records = []
        for model_id in dict.fromkeys(TTSEngine._LOCAL_MODEL_IDS.values()):
            families = [name for name, value in TTSEngine._LOCAL_MODEL_IDS.items() if value == model_id]
            try:
                path = TTSEngine._resolve_local_model_path(model_id)
                observation = get_model_asset_observation(path) if path else {'state': 'not_cached'}
            except (ImportError, OSError, ValueError, RuntimeError, RecursionError):
                observation = {'state': 'unavailable'}
            records.append({'model_id': model_id, 'families': families, **observation})
        return records

    def get_model_residency(self):
        """Observe this engine without loading models or waiting for inference."""
        if not _LOCAL_TTS_LOCK.acquire(blocking=False):
            return {"state": "busy", "active_leases": None, "residents": None}
        try:
            native = sys.modules.get('synthesis_recovery_native')
            observe_load = getattr(native, 'get_native_recovery_load_observation', None)
            return {"state": "observed", "active_leases": self._local_model_active_leases,
                    "cleanup_pending": bool(self._local_release_pending_devices),
                    "release_events": copy.deepcopy(self._local_model_release_events),
                    "residents": [{"family": name, "device": self._local_model_devices.get(name),
                                   "load_capture": observe_load(getattr(self, f"_local_{name}_model"))
                                   if observe_load is not None else None}
                                  for name in ("custom", "clone", "design", "lora")
                                  if getattr(self, f"_local_{name}_model") is not None]}
        finally:
            _LOCAL_TTS_LOCK.release()

    def _release_local_model_family(self, name):
        """Drop one serialized family and its dependent caches."""
        setattr(self, f"_local_{name}_model", None)
        self._local_model_devices.pop(name, None)
        if name == "custom":
            self._custom_warmup_needed = True
        elif name == "clone":
            self._clear_clone_reference_caches()
        elif name == "lora":
            self._lora_adapter_path = None
            self._lora_generation_sha256 = None
            self._lora_prompt_cache.clear()

    def ensure_idle_local_models_released(self):
        """Release idle residents under the existing serialization boundary.

        Callers still need task/host ownership before admitting GPU work.
        Synchronization failure leaves model references and caches intact.
        """
        if not _LOCAL_TTS_LOCK.acquire(blocking=False):
            return False
        try:
            if self._local_model_active_leases or not self._model_lock.acquire(blocking=False):
                return False
            try:
                mlx_client = getattr(self, "_mlx_client", None)
                if mlx_client is not None and not mlx_client.ensure_stopped_if_idle():
                    return False
                families = [name for name in ("custom", "clone", "design", "lora")
                            if getattr(self, f"_local_{name}_model") is not None]
                return self._release_local_model_families(families)
            finally:
                self._model_lock.release()
        finally:
            _LOCAL_TTS_LOCK.release()

    def _release_local_model_families(self, families, *, extra_devices=()):
        """Caller holds local serialization/model lock; failed cleanup stays fenced."""
        families = sorted(set(families) | self._local_release_pending_families)
        devices = ({self._local_model_devices.get(name) for name in families
                    if getattr(self, f"_local_{name}_model") is not None}
                   | self._local_release_pending_devices | set(extra_devices))
        if not families and not devices:
            return True
        if None in devices:
            return False
        devices = sorted(devices)
        started = time.monotonic()
        event = {"families": list(families), "result": "failed", "phase": "synchronize",
                 "before": [device_utils.get_loaded_torch_memory_observation(d) for d in devices]}
        torch = sys.modules.get("torch")
        try:
            for device in devices:
                if device.startswith("cuda"):
                    if torch is None:
                        return False
                    torch.cuda.synchronize(device)
                elif device == "mps":
                    if torch is None:
                        return False
                    torch.mps.synchronize()
                elif device != "cpu":
                    return False
            self._local_release_pending_devices.update(devices)
            self._local_release_pending_families.update(families)
            event["phase"] = "drop_models"
            for name in families:
                self._release_local_model_family(name)
            event["phase"] = "clear_cache"
            self._clear_gpu_cache()
            if "mps" in devices:
                torch.mps.empty_cache()
            self._local_release_pending_devices.clear()
            self._local_release_pending_families.clear()
            event.update(result="released", phase="complete")
            return True
        finally:
            event["after"] = [device_utils.get_loaded_torch_memory_observation(d) for d in devices]
            event["elapsed_seconds"] = max(0, time.monotonic() - started)
            self._local_model_release_events.append(event)
            del self._local_model_release_events[:-8]

    def _release_inactive_models_after_oom(self, family, device):
        families = [name for name in ("custom", "clone", "design", "lora")
                    if name != family and getattr(self, f"_local_{name}_model") is not None]
        if not self._release_local_model_families(families, extra_devices=(device,)):
            raise RuntimeError("Cannot release inactive models with unknown loaded devices")

    def _release_inactive_local_models(self, family, device, dtype):
        """Keep cached families only when another load has ample headroom.

        Called under local serialization and _model_lock, before loading. The
        current 1.7B families need ~4.2 GB bf16 weights including the codec;
        budget 5 GB plus at least an equal amount for inference/fragmentation.
        Scale for fp32 and the configured finite generation window. Unknown
        GPU capacity and CPU/MPS use a single resident family conservatively.
        Existing inference headroom checks still govern each render.
        """
        families = ("custom", "clone", "design", "lora")
        inactive = [name for name in families if name != family
                    and getattr(self, f"_local_{name}_model", None) is not None]
        if not inactive:
            return
        import torch
        if str(device).startswith("cuda"):
            try:
                free, _ = torch.cuda.mem_get_info(device)
                dtype_bytes = torch.finfo(dtype).bits // 8
                load_budget = 5e9 * (dtype_bytes / 2)
                required = load_budget * max(2.0, self._max_new_tokens / 1024)
                # Driver free is conservative: allocator reservations are not
                # counted as available for retaining another full family.
                if free * 0.8 >= required:
                    return
            except Exception as exc:
                print(f"Cannot size local model capacity: {type(exc).__name__}; releasing inactive families.")
        on_mps = any(self._local_model_devices.get(name) == "mps" for name in inactive)
        if on_mps:
            torch.mps.synchronize()
        for name in inactive:
            print(f"Releasing inactive local {name} model before loading {family}...")
            self._release_local_model_family(name)
        self._clear_gpu_cache()
        if on_mps:
            # _clear_gpu_cache empties only CUDA. Without this, the released
            # family's blocks stay in the MPS allocator while the next one
            # loads: 8.4 GB -> 16.2 GB driver memory on a 16 GB M4 (#1440).
            torch.mps.empty_cache()

    @ensure_local_tts_serialized
    @measure_tts_stage("model_preparation")
    def _init_local_custom(self):
        """Load Qwen3-TTS CustomVoice model on demand."""
        if self._local_custom_model is not None:
            return self._local_custom_model

        with self._model_lock:
            if self._local_custom_model is not None:
                return self._local_custom_model

            self._enable_rocm_optimizations()

            import torch
            qwen_tts_compat.ensure_qwen_tts_compat()
            from qwen_tts import Qwen3TTSModel

            device = self._resolve_device()
            dtype = device_utils.compute_dtype(device)

            self._release_inactive_local_models("custom", device, dtype)

            print(f"Loading Qwen3-TTS CustomVoice model on {device} ({dtype})...")
            vram_before = self._vram_snapshot("pre-load")
            load_kwargs = {"dtype": dtype, **device_utils.get_attention_load_kwargs(device)}
            if device != "cpu":
                load_kwargs["device_map"] = device
            self._local_custom_model = self._load_model(
                Qwen3TTSModel, self._LOCAL_MODEL_IDS["custom"], load_kwargs,
                release_for_oom=lambda: self._release_inactive_models_after_oom("custom", device),
            )
            self._local_model_devices["custom"] = device
            vram_after = self._vram_snapshot("post-load")
            model_gb = vram_after.get("allocated_gb", 0) - vram_before.get("allocated_gb", 0)
            print(f"CustomVoice model loaded: {model_gb:.2f} GB VRAM footprint")
            if self._compile_codec_enabled:
                self._compile_codec(self._local_custom_model)
            return self._local_custom_model

    @ensure_local_tts_serialized
    @measure_tts_stage("model_preparation")
    def _init_local_clone(self):
        """Load Qwen3-TTS Base model (for voice cloning) on demand."""
        if self._local_clone_model is not None:
            return self._local_clone_model

        with self._model_lock:
            if self._local_clone_model is not None:
                return self._local_clone_model

            self._enable_rocm_optimizations()

            import torch
            qwen_tts_compat.ensure_qwen_tts_compat()
            from qwen_tts import Qwen3TTSModel

            device = self._resolve_device()
            dtype = device_utils.compute_dtype(device)

            self._release_inactive_local_models("clone", device, dtype)

            print(f"Loading Qwen3-TTS Base model (voice cloning) on {device} ({dtype})...")
            load_kwargs = {"dtype": dtype, **device_utils.get_attention_load_kwargs(device)}
            if device != "cpu":
                load_kwargs["device_map"] = device
            self._local_clone_model = self._load_model(
                Qwen3TTSModel, self._LOCAL_MODEL_IDS["clone"], load_kwargs,
                release_for_oom=lambda: self._release_inactive_models_after_oom("clone", device),
            )
            self._local_model_devices["clone"] = device
            if self._compile_codec_enabled:
                self._compile_codec(self._local_clone_model)
            print("Base model (voice cloning) loaded.")
            return self._local_clone_model

    @ensure_local_tts_serialized
    @measure_tts_stage("model_preparation")
    def _init_local_design(self):
        """Load Qwen3-TTS VoiceDesign model on demand."""
        if self._local_design_model is not None:
            return self._local_design_model

        with self._model_lock:
            if self._local_design_model is not None:
                return self._local_design_model

            self._enable_rocm_optimizations()

            import torch
            qwen_tts_compat.ensure_qwen_tts_compat()
            from qwen_tts import Qwen3TTSModel

            device = self._resolve_device()
            dtype = device_utils.compute_dtype(device)

            self._release_inactive_local_models("design", device, dtype)

            print(f"Loading Qwen3-TTS VoiceDesign model on {device} ({dtype})...")
            load_kwargs = {"dtype": dtype, **device_utils.get_attention_load_kwargs(device)}
            if device != "cpu":
                load_kwargs["device_map"] = device
            self._local_design_model = self._load_model(
                Qwen3TTSModel, self._LOCAL_MODEL_IDS["design"], load_kwargs,
                release_for_oom=lambda: self._release_inactive_models_after_oom("design", device),
            )
            self._local_model_devices["design"] = device
            if self._compile_codec_enabled:
                self._compile_codec(self._local_design_model)
            print("VoiceDesign model loaded.")
            return self._local_design_model

    @ensure_local_tts_serialized
    @measure_tts_stage("model_preparation")
    def _init_local_lora(self, adapter_path, generation_sha256=None, source_adapter_path=None):
        """Load Qwen3-TTS Base model with a LoRA adapter on demand.

        Caches the model; if a different adapter is requested the old one
        is unloaded first to free VRAM.
        """
        source_adapter_path = source_adapter_path or adapter_path
        if generation_sha256 is None:
            with ensure_adapter_generation_snapshot(adapter_path) as (snapshot, generation):
                return self._init_local_lora(snapshot, generation, source_adapter_path)
        if (self._local_lora_model is not None and self._lora_adapter_path == source_adapter_path
                and self._lora_generation_sha256 == generation_sha256):
            return self._local_lora_model

        with self._model_lock:
            if (self._local_lora_model is not None and self._lora_adapter_path == source_adapter_path
                    and self._lora_generation_sha256 == generation_sha256):
                return self._local_lora_model

            # Unload previous adapter if switching
            if self._local_lora_model is not None:
                print(f"Unloading previous LoRA adapter ({get_safe_file_name(self._lora_adapter_path)})...")
                del self._local_lora_model
                self._local_lora_model = None
                self._lora_adapter_path = None
                self._lora_generation_sha256 = None
                self._lora_prompt_cache.clear()
                self._clear_gpu_cache()

            self._enable_rocm_optimizations()

            import torch
            qwen_tts_compat.ensure_qwen_tts_compat()
            from qwen_tts import Qwen3TTSModel
            from peft import PeftModel

            device = self._resolve_device()
            dtype = device_utils.compute_dtype(device)

            self._release_inactive_local_models("lora", device, dtype)

            print(f"Loading Qwen3-TTS Base model + LoRA adapter on {device} ({dtype})...")
            load_kwargs = {"dtype": dtype, **device_utils.get_attention_load_kwargs(device)}
            if device != "cpu":
                load_kwargs["device_map"] = device

            model = self._load_model(
                Qwen3TTSModel, self._LOCAL_MODEL_IDS["lora"], load_kwargs,
                release_for_oom=lambda: self._release_inactive_models_after_oom("lora", device),
            )

            merge_sha256 = None
            if dtype is torch.bfloat16:
                model.model.talker = PeftModel.from_pretrained(
                    model.model.talker,
                    adapter_path,
                    autocast_adapter_dtype=True,
                )
                model._aa2_recovery_lora_unmerged = True
                print("LoRA bf16 serving keeps fp32 adapters unmerged; "
                      "synthesis recovery certificates and window reuse are unavailable "
                      "for this serving mode.")
            else:
                if getattr(model, '_aa2_recovery_loaded_model', None) is not None:
                    from synthesis_recovery_serving import get_native_lora_merge_sha256
                    from synthesis_recovery_identity import RecoveryIdentityUnavailable
                    try:
                        merge_sha256 = get_native_lora_merge_sha256()
                    except (RecoveryIdentityUnavailable, ImportError, AttributeError, ValueError, OSError):
                        pass
                model.model.talker = PeftModel.from_pretrained(
                    model.model.talker,
                    adapter_path,
                ).merge_and_unload()
            model.model.talker.eval()
            if merge_sha256 is not None:
                try:
                    if get_native_lora_merge_sha256() == merge_sha256:
                        model._aa2_recovery_lora_merge_sha256 = merge_sha256
                except (RecoveryIdentityUnavailable, ImportError, AttributeError, ValueError, OSError):
                    pass

            if self._compile_codec_enabled:
                self._compile_codec(model)

            serving_identity = {
                "device": device,
                "dtype": str(dtype).removeprefix("torch."),
                "merge_mode": "unmerged" if dtype is torch.bfloat16 else "merged",
                "policy_version": SERVING_IDENTITY_POLICY_VERSION,
            }
            model._lora_serving_identity = dict(serving_identity)
            self._local_lora_model = model
            self._local_model_devices["lora"] = device
            self._lora_adapter_path = source_adapter_path
            self._lora_generation_sha256 = generation_sha256
            print(f"LoRA adapter loaded from {get_safe_file_name(source_adapter_path)}")
            return model

    def external_endpoints(self):
        """The external endpoint pool, in round-robin order."""
        return list(self._external_urls)

    def _next_external_url(self):
        """Round-robin over the pool; the ONE place an endpoint is chosen."""
        with self._external_pool_lock:
            url = self._external_urls[self._external_next % len(self._external_urls)]
            self._external_next += 1
            return url

    def _external_endpoint(self, url=None):
        """-> (client, lock) for the next endpoint worker, creating its client on demand."""
        url = url or self._next_external_url()
        with self._external_pool_lock:
            if self._external_closed:
                raise RuntimeError("External TTS engine is closed")
            worker = self._external_client_next.get(url, 0) % self._external_parallel_workers
            self._external_client_next[url] = worker + 1
            key = (url, worker)
            lock = self._external_locks.setdefault(key, threading.Lock())
            client = self._gradio_clients.get(key)
        if client is None:
            with lock:
                client = self._gradio_clients.get(key)
                if client is None:
                    print("Connecting to TTS server...")
                    client = create_external_client(url, self._external_timeout)
                    with self._external_pool_lock:
                        closed = self._external_closed
                        if not closed:
                            self._gradio_clients[key] = client
                    if closed:
                        close = getattr(client, "close", None)
                        if close is not None:
                            close()
                        raise RuntimeError("External TTS engine is closed")
                    print("External TTS client ready.")
        return client, lock

    def _ensure_external_executor(self):
        with _EXTERNAL_RUNTIME_LOCK:
            if not hasattr(self, "_external_pool_lock"):
                self._external_pool_lock = threading.Lock()
            if not hasattr(self, "_gradio_clients"):
                self._gradio_clients = {}
            if not hasattr(self, "_external_calls"):
                self._external_calls = set()
            if not hasattr(self, "_external_closed"):
                self._external_closed = False
            if self._external_closed:
                raise RuntimeError("External TTS engine is closed")
            executor = getattr(self, "_external_executor", None)
            if executor is None:
                workers = (getattr(self, "_external_parallel_workers", 1)
                           * len(getattr(self, "_external_urls", None) or [None]))
                executor = ExternalTTSExecutor(workers)
                self._external_executor = executor
                self._external_finalizer = weakref.finalize(
                    self, _close_external_runtime, self._external_pool_lock,
                    self._external_calls, self._gradio_clients, executor)
            return executor

    def _submit_external(self, function, cancelled, *args):
        executor = self._ensure_external_executor()
        with self._external_pool_lock:
            if self._external_closed:
                cancelled.set()
                raise RuntimeError("External TTS engine is closed")
            self._external_calls.add(cancelled)
        try:
            future = executor.submit(partial(copy_context().run, function), *args)
        except BaseException:
            with self._external_pool_lock:
                self._external_calls.discard(cancelled)
            cancelled.set()
            raise
        owner = weakref.ref(self)
        def release(future):
            engine = owner()
            if engine is not None:
                with engine._external_pool_lock:
                    engine._external_calls.discard(cancelled)
        future.add_done_callback(release)
        return future

    def close_external(self):
        with _EXTERNAL_RUNTIME_LOCK:
            if not hasattr(self, "_external_pool_lock"):
                return
            with self._external_pool_lock:
                self._external_closed = True
            executor = getattr(self, "_external_executor", None)
        _close_external_runtime(self._external_pool_lock, getattr(self, "_external_calls", set()),
                                self._gradio_clients, executor)
        finalizer = getattr(self, "_external_finalizer", None)
        if finalizer is not None:
            finalizer.detach()

    # ── Clone prompt cache (local mode) ──────────────────────────

    def _clear_clone_reference_caches(self):
        self._clone_prompt_cache.clear()
        prepared = getattr(self, '_prepared_reference_cache', None)
        if prepared is not None:
            prepared.clear()
        self._clone_prompt_model_ref = None

    def _capture_clone_prompt_cache_copy(self, prompt):
        try:
            captured = clone_reference_cache.copy_clone_prompt(prompt, self._clone_prompt_cache.max_bytes)
        except Exception as error:
            # Optional retention must not turn a usable provider result into a
            # render failure. Release cache storage before ordinary generation.
            self._clone_prompt_cache.clear()
            self._prepared_reference_cache.clear()
            logging.warning('Clone reference cache copy bypassed (%s).', type(error).__name__)
            captured = None
        if captured is None:
            self._clone_prompt_cache.record_bypass()
        return captured

    @ensure_local_tts_serialized
    @measure_tts_stage("reference_preparation")
    def _get_clone_prompt(self, speaker, voice_config):
        """Prepare an admitted reference, sharing bounded content/model work."""
        try:
            return self._prepare_clone_prompt(speaker, voice_config)
        finally:
            record_tts_reference_cache(self._prepared_reference_cache.snapshot(),
                                       self._clone_prompt_cache.snapshot())

    def _prepare_clone_prompt(self, speaker, voice_config):
        ensure_audio_generation_active()
        voice_data = voice_config.get(speaker, {})
        ref_audio_path = voice_data.get("ref_audio")
        ref_text = voice_data.get("ref_text")

        if not ref_audio_path or not ref_text:
            raise ValueError(f"Clone voice for '{speaker}' missing ref_audio or ref_text")
        # Resolve relative paths against project root (parent of app/)
        if not os.path.isabs(ref_audio_path):
            ref_audio_path = _resolve_asset_path(ref_audio_path)
        # Hash and decode one captured reference, resolving historical adapter
        # directories under publication admission before reading their bytes.
        ref_audio_path, audio_bytes = get_adapter_asset_snapshot(ref_audio_path, recording=True)
        digest = hashlib.sha256(audio_bytes).hexdigest()
        # Admission always precedes hits, including a resident-family change.
        model = self._init_local_clone()
        owner = self._clone_prompt_model_ref
        if owner is None or owner() is not model:
            self._clear_clone_reference_caches()
            try:
                self._clone_prompt_model_ref = weakref.ref(model)
            except TypeError:
                # An unknown provider without weak identity remains uncached.
                pass
        prepared_key = (clone_reference_cache.PREPROCESSING_VERSION, digest)
        cache_prompt = self._clone_prompt_model_ref is not None and type(ref_text) is str
        prompt_key = (*prepared_key, ref_text) if cache_prompt else None
        if cache_prompt:
            cached = self._clone_prompt_cache.lookup(prompt_key)
            if cached is not None:
                copied = self._capture_clone_prompt_cache_copy(cached)
                if copied is not None:
                    ensure_audio_generation_active()
                    record_tts_cache(True)
                    return copied[0]
                cached = None  # Release the evicted buffers before rebuilding.
        else:
            self._clone_prompt_cache.record_bypass()
        record_tts_cache(False)

        prepared = self._prepared_reference_cache.lookup(prepared_key)
        audio_array = None
        if prepared is not None:
            try:
                audio_array = prepared[0].copy(order='C')
                sample_rate = prepared[1]
            except MemoryError:
                self._prepared_reference_cache.clear()
                self._prepared_reference_cache.record_bypass()
                prepared = None
        staged_reference = None
        if audio_array is None:
            # Preserve float64 decode/mono mean before the provider's float32
            # conversion. Changing that order changes reference samples.
            audio_array, sample_rate = sf.read(io.BytesIO(audio_bytes))
            if audio_array.ndim > 1:
                audio_array = audio_array.mean(axis=1)
            charge = (audio_array.nbytes + sys.getsizeof(audio_array)
                      + sys.getsizeof(sample_rate) + sys.getsizeof((audio_array, sample_rate)))
            if charge <= self._prepared_reference_cache.max_bytes:
                try:
                    snapshot = audio_array.copy(order='C')
                    snapshot.flags.writeable = False
                    staged_reference = (snapshot, sample_rate)
                except MemoryError:
                    self._prepared_reference_cache.clear()
                    self._prepared_reference_cache.record_bypass()
            else:
                self._prepared_reference_cache.record_bypass()

        print(f"Creating clone prompt for '{speaker}'...")
        ensure_audio_generation_active()
        prompt = model.create_voice_clone_prompt(
            ref_audio=(audio_array, sample_rate),
            ref_text=ref_text,
        )
        ensure_audio_generation_active()
        if staged_reference is not None:
            self._prepared_reference_cache.store(prepared_key, staged_reference, charge)
        if cache_prompt:
            captured = self._capture_clone_prompt_cache_copy(prompt)
            if captured is not None:
                self._clone_prompt_cache.store(prompt_key, captured[0], captured[1])
        ensure_audio_generation_active()
        print(f"Clone prompt prepared for '{speaker}'.")
        return prompt

    def get_voice_backend(self, category):
        """Return the selected backend or reject unsupported local-model fallback."""
        try:
            capabilities = get_tts_backend_capabilities(self._mode)
        except ValueError as error:
            raise UnsupportedVoiceBackendError(str(error)) from error
        if category not in capabilities['voice_categories']:
            raise UnsupportedVoiceBackendError(
                f"{category} voices require local TTS mode; external TTS supports custom and clone voices.")
        return self._mode

    def get_model_settings(self):
        """Return the actual model settings used by this initialized engine."""
        settings = {"mode": self._mode, "device": self._device,
                    "compile_codec": self._compile_codec_enabled,
                    "max_new_tokens": self._max_new_tokens, "language": self._language}
        if getattr(self, "_synthesis_windows", None) is not None:
            settings["synthesis_windows"] = copy.deepcopy(self._synthesis_windows)
        return settings

    def get_lora_serving_identity(self):
        """Metadata-only copy of the observed serving identity, or None."""
        if not self._model_lock.acquire(blocking=False):
            return None
        try:
            model = self._local_lora_model
            identity = getattr(model, "_lora_serving_identity", None)
            return copy.deepcopy(identity) if isinstance(identity, dict) else None
        finally:
            self._model_lock.release()

    def get_synthesis_recovery_policy(self):
        return copy.deepcopy(getattr(self, "_synthesis_recovery", None))

    def get_speech_verification_policy(self):
        return copy.deepcopy(getattr(self, '_speech_verification', None))

    def get_speech_retry_policy(self):
        return copy.deepcopy(getattr(self, '_speech_retry', None))

    def _get_synthesis_window_plan(self, text, category, voice_data=None, voice_config=None):
        settings = getattr(self, "_synthesis_windows", None)
        if settings is None:
            return None
        keys = [f"{self.get_voice_backend(category)}.{category}"]
        if category == "ensemble":
            for member in self._get_ensemble_members(voice_data, voice_config):
                member_category = voice_category(voice_config[member])
                keys.append(f"{self.get_voice_backend(member_category)}.{member_category}")
        return get_synthesis_window_plan(text, settings, keys)

    def _render_synthesis_windows(self, text, category, render, output_path,
                                  voice_data=None, voice_config=None, recovery_request=None):
        try:
            ensure_audio_generation_active()
            plan = self._get_synthesis_window_plan(text, category, voice_data, voice_config)
            if plan is None:
                return None
            from synthesis_recovery import ensure_synthesis_recovery
            with ensure_synthesis_recovery(self, category, plan, self._synthesis_windows,
                                           recovery_request) as recovery:
                from synthesis_workspace import get_synthesis_workspace_parent
                from synthesis_recovery_context import get_synthesis_recovery_parent
                # Only this synchronous built-in output writer is initially
                # qualified. Unknown/external providers can outlive their caller.
                workspace_parent = get_synthesis_workspace_parent(
                    self, category, get_synthesis_recovery_parent())
                options = {} if workspace_parent is None else {'workspace_parent': workspace_parent}
                render_synthesis_windows(plan, render, output_path, self._synthesis_windows,
                                         cancel_check=is_audio_generation_cancelled, recovery=recovery, **options)
            return True
        except (AudioGenerationCancelled, ExportCancelled):
            raise
        except Exception as error:
            apply_tts_failure(error)
            return False

    # ── Core generation methods ──────────────────────────────────

    def _get_mlx_client(self):
        status = get_mlx_backend_status(self._mlx_settings)
        if not status["ready"]:
            raise MLXBackendUnavailable(" ".join(status["problems"]))
        if self._mlx_client is None:
            self._mlx_client = MLXWorkerClient(self._mlx_settings["python"])
        return self._mlx_client

    def _mlx_render(self, family, text, output_path, request, capture_label):
        """Render one MLX request privately, publish it like local output; reply or None."""
        # Eight digits: a designed preview has 32 in its own name already (#3886).
        staging_path = f"{output_path}.pending.{uuid.uuid4().hex[:8]}"
        payload = dict(request, op="generate", family=family, text=text,
                       # A LoRA voice is the clone (Base) model plus an adapter applied in the worker.
                       model=self._mlx_settings["models"]["clone" if family == "lora" else family],
                       max_tokens=self._max_new_tokens, output=staging_path)
        try:
            print(f"TTS [mlx {family}] generating for text={len(text)} chars")
            started = time.time()
            with measure_tts_stage_time("inference_decode"):
                reply = self._get_mlx_client().request(payload, cancel_check=is_audio_generation_cancelled)
            seconds = time.time() - started
            duration = reply["samples"] / reply["sample_rate"]
            print(f"TTS [mlx {family}] done: {seconds:.1f}s -> {duration:.1f}s audio "
                  f"({duration / seconds if seconds > 0 else 0:.2f}x real-time)")
            if not publish_audio_output(staging_path, output_path, cancel_check=is_audio_generation_cancelled):
                return None
            capture_speech_input(output_path, text, payload["language"], capture_label)
            cache = reply.get("reference_cache")
            if family == "clone" and isinstance(cache, dict):
                record_tts_reference_cache(cache.get("prepared_audio") or {}, cache.get("reference_codes") or {})
            return reply
        except MLXGenerationCancelled:
            return None
        except MLXBackendUnavailable as error:
            print(f"MLX TTS unavailable: {type(error).__name__}")
            apply_tts_failure(error, "missing_asset",
                              "Re-run Install on this Apple Silicon Mac to create mlx_env, or switch TTS mode to Local.")
            return None
        except Exception as error:
            print(f"Error generating MLX {family} voice: {type(error).__name__}")
            apply_tts_failure(error)
            return None
        finally:
            try:
                os.remove(staging_path)
            except FileNotFoundError:
                pass

    def _mlx_generate_custom(self, text, instruct_text, speaker, voice_config, output_path):
        request = get_custom_voice_request(voice_config, speaker, instruct_text)
        if request is None:
            print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
            apply_tts_failure(f"No voice configuration for '{speaker}'.", "missing_configuration",
                              "Assign a voice to this speaker before retrying.")
            return False
        return self._mlx_render("custom", text, output_path,
                                {"speaker": request.voice, "instruct": request.instruct,
                                 "seed": request.seed, "language": self._language}, "mlx_custom_api") is not None

    def _mlx_generate_clone(self, text, speaker, voice_config, output_path):
        voice_data = voice_config.get(speaker) if isinstance(voice_config, dict) else None
        try:
            request = get_clone_voice_request(voice_data) if voice_data else None
        except (KeyError, TypeError, ValueError, OSError):
            request = None
        if request is None:
            print(f"Warning: No clone reference for '{speaker}'. Skipping.")
            apply_tts_failure(f"No clone reference for '{speaker}'.", "missing_configuration",
                              "Give this voice a reference clip and its transcript before retrying.")
            return False
        return self._mlx_render("clone", text, output_path,
                                {"ref_audio": request.ref_audio_path, "ref_text": request.ref_text,
                                 "seed": request.seed, "language": self._language}, "mlx_clone_api") is not None

    def _mlx_generate_lora(self, text, instruct_text, voice_data, adapter_path, output_path):
        """LoRA through the MLX worker, from the same admitted private snapshot as local serving."""
        try:
            seed = int(voice_data.get("seed", -1))
        except (TypeError, ValueError):
            seed = -1
        expected = voice_data.get("adapter_generation_sha256")
        # The worker reads the snapshot while it renders, so it is held for the whole request.
        with ensure_adapter_generation_snapshot(adapter_path) as (snapshot, generation):
            if expected is not None and generation != expected:
                raise ValueError('Adapter generation changed since benchmark fixture admission')
            get_adapter_serving_metadata(snapshot)  # same transcript/identity checks as local serving
            return self._mlx_render("lora", text, output_path, {
                "adapter_path": snapshot, "adapter_generation": generation,
                "ref_audio": os.path.join(snapshot, "ref_sample.wav"),
                "instruct": get_lora_served_instruct(voice_data, instruct_text),
                "seed": seed, "language": self._language}, "mlx_lora_api") is not None

    def _mlx_batch(self, chunks, voice_config, output_dir, kind, batch_seed=-1):
        """MLX renders one line at a time in its single worker; same result shape as other batches."""
        results = {"completed": [], "failed": []}
        for chunk in chunks:
            if is_audio_generation_cancelled():
                break
            idx, speaker = chunk["index"], chunk.get("speaker", "")
            config = get_batch_voice_config(voice_config, speaker, idx, batch_seed)
            output_path = get_synthesis_batch_output_path(output_dir, idx)
            if kind == "custom":
                success = self._generate_custom_voice_prepared(
                    chunk.get("text", ""), chunk.get("instruct", ""), speaker, config, output_path)
            elif kind == "lora":
                success = self._generate_lora_voice_prepared(
                    chunk.get("text", ""), chunk.get("instruct", ""), config.get(speaker, {}), output_path)
            else:
                success = self._generate_clone_voice_prepared(chunk.get("text", ""), speaker, config, output_path)
            if success:
                results["completed"].append(idx)
            else:
                results["failed"].append((idx, f"MLX {kind} voice generation failed"))
        return results

    def _external_single(self, generate, output_path):
        """Bound one external request without publishing late audio."""
        from concurrent.futures import TimeoutError as FutureTimeout
        staging_path = f"{output_path}.pending.{uuid.uuid4().hex}"
        cancelled = threading.Event()
        deadline = time.monotonic() + self._external_timeout
        retry_budget = get_speech_retry_budget()
        # Provenance flag is sampled when the deadline is first clamped, so a
        # later mutation of the budget cannot reclassify this timeout.
        budget_limited = False
        if retry_budget is not None:
            retry_budget.check_active()
            if retry_budget.deadline < deadline:
                budget_limited = True
            deadline = min(deadline, retry_budget.deadline)
        capture_inputs = is_speech_input_capture_active()

        def work():
            try:
                if cancelled.is_set() or time.monotonic() >= deadline:
                    return False, time.monotonic(), None
                with (ensure_external_request_control(deadline, cancelled),
                      ensure_speech_input_capture(capture_inputs)):
                    success = generate(staging_path, cancelled)
                    proof = get_captured_speech_input(staging_path) if success else None
                    return success, time.monotonic(), proof
            except Exception as error:
                print(f"External TTS request failed: {get_exception_evidence(error)}")
                apply_tts_failure(error)
                return False, time.monotonic(), None
            finally:
                if cancelled.is_set():
                    _remove_staging_audio(staging_path)
        future = self._submit_external(work, cancelled)
        try:
            success, finished_at, speech_input = future.result(timeout=max(0, deadline - time.monotonic()))
            if finished_at > deadline:
                raise FutureTimeout()
        except FutureTimeout:
            cancelled.set()
            future.cancel()
            cleanup_error = _remove_staging_audio(staging_path)
            if budget_limited:
                primary = (f"External TTS timed out at speech retry deadline "
                           f"(configured external limit {self._external_timeout}s)")
            else:
                primary = f"External TTS timed out after {self._external_timeout}s"
            print(primary)
            message = primary
            if cleanup_error:
                message += f"; {cleanup_error}"
            apply_tts_failure(TimeoutError(message))
            return False
        except Exception as error:
            apply_tts_failure(error)
            success = False
        except BaseException:
            cancelled.set()
            future.cancel()
            _remove_staging_audio(staging_path)
            raise
        if (success and os.path.exists(staging_path)
                and publish_audio_output(staging_path, output_path, cancelled)):
            promote_speech_input(speech_input, output_path)
            return True
        _remove_staging_audio(staging_path)
        return False

    @capture_tts_operation("generate_custom_voice")
    def generate_custom_voice(self, text, instruct_text, speaker, voice_config, output_path):
        """Generate audio using CustomVoice model. Returns True on success."""
        prepared = get_speech_preparation(text, instruct_text)
        return self._generate_custom_voice_prepared(
            prepared["text"], prepared["instruct"], speaker, voice_config, output_path)

    def _generate_custom_voice_prepared(self, text, instruct_text, speaker, voice_config, output_path):
        """Render explicitly prepared input; public callers use the raw wrapper."""
        windowed = self._render_synthesis_windows(
            text, "custom", lambda span, path: self._generate_custom_voice_prepared(
                span, instruct_text, speaker, voice_config, path), output_path,
            recovery_request=(get_custom_voice_request(voice_config, speaker, instruct_text)
                              if getattr(self, '_synthesis_recovery', None) else None))
        if windowed is not None:
            return windowed
        backend = self.get_voice_backend("custom")
        if backend == "local":
            return self._local_generate_custom(text, instruct_text, speaker, voice_config, output_path)
        elif backend == "mlx":
            return self._mlx_generate_custom(text, instruct_text, speaker, voice_config, output_path)
        else:
            return self._external_single(
                lambda staged, cancelled: self._external_generate_custom(
                    text, instruct_text, speaker, voice_config, staged, cancelled=cancelled),
                output_path)

    @capture_tts_operation("generate_clone_voice")
    def generate_clone_voice(self, text, speaker, voice_config, output_path):
        """Generate audio using voice cloning. Returns True on success."""
        return self._generate_clone_voice_prepared(
            normalize_for_speech(text), speaker, voice_config, output_path)

    def _generate_clone_voice_prepared(self, text, speaker, voice_config, output_path,
                                       recovery_request=None, instruct_text=""):
        """Render explicitly prepared input; public callers use the raw wrapper."""
        request = recovery_request
        voice_data = voice_config.get(speaker, {}) if isinstance(voice_config, dict) else {}
        if (request is None and getattr(self, "_synthesis_recovery", None)
                and getattr(self, "_synthesis_windows", None)
                and self.get_voice_backend("clone") == "local"
                and voice_data.get("ref_audio") and voice_data.get("ref_text")):
            try:
                request = get_clone_voice_request(voice_data)
            except (TypeError, ValueError, OSError):
                request = None
        windowed = self._render_synthesis_windows(
            text, "clone", lambda span, path: self._generate_clone_voice_prepared(
                span, speaker, voice_config, path, recovery_request=request,
                instruct_text=instruct_text), output_path,
            recovery_request=request)
        if windowed is not None:
            return windowed
        backend = self.get_voice_backend("clone")
        if backend == "local":
            return self._local_generate_clone(text, speaker, voice_config, output_path)
        elif backend == "mlx":
            return self._mlx_generate_clone(text, speaker, voice_config, output_path)
        else:
            return self._external_single(
                lambda staged, cancelled: self._external_generate_clone(
                    text, speaker, voice_config, staged, instruct_text=instruct_text,
                    cancelled=cancelled),
                output_path)

    @capture_tts_operation("generate_voice_result")
    def generate_voice_result(self, text, instruct_text, speaker, voice_config, output_path, *, capture_input=False):
        """Return call-local diagnostics without changing legacy boolean methods."""
        failures = []
        token = _TTS_FAILURES.set(failures)
        try:
            with (ensure_synthesis_receipts() as receipts,
                  ensure_speech_input_capture(capture_input is True or bool(getattr(self, '_speech_verification', None)))):
                try:
                    success = bool(self.generate_voice(
                        text, instruct_text, speaker, voice_config, output_path))
                except Exception as error:
                    apply_tts_failure(error)
                    success = False
                speech_input = get_captured_speech_input(output_path) if success else None
            # An ensemble can wrap the original member failure; retain its cause.
            return TTSGenerationResult(success, None if success or not failures else failures[0],
                                       receipts[-1] if success and receipts else None, speech_input)
        finally:
            _TTS_FAILURES.reset(token)

    @capture_tts_operation("generate_voice")
    def generate_voice(self, text, instruct_text, speaker, voice_config, output_path):
        """Generate audio using the appropriate method based on voice type config."""
        prepared = get_speech_preparation(text, instruct_text)
        return self._generate_voice_prepared(
            prepared["text"], prepared["instruct"], speaker, voice_config, output_path)

    def _dispatch_prepared_voice(self, text, instruct_text, speaker, voice_config, output_path):
        """Retain public dispatcher overrides without re-preparing native input."""
        render = self.generate_voice
        if (isinstance(render, MethodType) and render.__self__ is self
                and render.__func__ is _RAW_GENERATE_VOICE):
            return self._generate_voice_prepared(text, instruct_text, speaker, voice_config, output_path)
        return render(text, instruct_text, speaker, voice_config, output_path)

    def _generate_voice_prepared(self, text, instruct_text, speaker, voice_config, output_path):
        """Dispatch input whose simultaneous speech preparation has already run."""
        speaker = get_resolved_speaker(speaker, voice_config, match_script_spelling=False)
        voice_config = resolve_narrator_voice_config(speaker, voice_config)
        voice_data = voice_config.get(speaker)
        if not is_voice_config_present(speaker, voice_config):
            print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
            apply_tts_failure(f"No voice configuration for '{speaker}'.", "missing_configuration",
                              "Assign a voice to this speaker before retrying.")
            return False

        category = voice_category(voice_data)
        try:
            self.get_voice_backend(category)
        except UnsupportedVoiceBackendError as error:
            print(f"Error: unsupported TTS backend for {category} voice. Try local TTS mode.")
            apply_tts_failure(error)
            return False

        if category == "clone":
            render = self.generate_clone_voice
            if (isinstance(render, MethodType) and render.__self__ is self
                    and render.__func__ is _RAW_CLONE_VOICE):
                return self._generate_clone_voice_prepared(text, speaker, voice_config, output_path,
                                                           instruct_text=instruct_text)
            # Preserve historical override input and preparation semantics.
            return render(text, speaker, voice_config, output_path)
        elif category == "lora":
            render = self.generate_lora_voice
            if (isinstance(render, MethodType) and render.__self__ is self
                    and render.__func__ is _RAW_LORA_VOICE):
                return self._generate_lora_voice_prepared(text, instruct_text, voice_data, output_path)
            return render(text, instruct_text, voice_data, output_path)
        elif category == "design":
            render = self.generate_design_voice
            if (isinstance(render, MethodType) and render.__self__ is self
                    and render.__func__ is _RAW_DESIGN_VOICE):
                return self._generate_design_voice_prepared(text, instruct_text, voice_data, output_path)
            return render(text, instruct_text, voice_data, output_path)
        elif category == "ensemble":
            render = self.generate_ensemble_voice
            if (isinstance(render, MethodType) and render.__self__ is self
                    and render.__func__ is _RAW_ENSEMBLE_VOICE):
                return self._generate_ensemble_voice_prepared(text, instruct_text, voice_data, voice_config, output_path)
            return render(text, instruct_text, voice_data, voice_config, output_path)
        else:
            render = self.generate_custom_voice
            if (isinstance(render, MethodType) and render.__self__ is self
                    and render.__func__ is _RAW_CUSTOM_VOICE):
                return self._generate_custom_voice_prepared(
                    text, instruct_text, speaker, voice_config, output_path)
            # Preserve historical override input and preparation semantics.
            return render(text, instruct_text, speaker, voice_config, output_path)

    @capture_tts_operation("generate_ensemble_voice")
    def generate_ensemble_voice(self, text, instruct_text, voice_data, voice_config,
                                output_path):
        """Render one line as several characters speaking at once.

        Members are ordinary speaker keys, so each is rendered through
        generate_voice with whatever voice it already has — a member with a LoRA
        assigned keeps that LoRA. The clips are then aligned and mixed by
        mix_to_unison.
        """
        prepared = get_speech_preparation(text, instruct_text)
        return self._generate_ensemble_voice_prepared(
            prepared["text"], prepared["instruct"], voice_data, voice_config, output_path)

    def _get_ensemble_members(self, voice_data, voice_config):
        resolved_members = resolve_flat_ensemble_members(voice_config, voice_data)
        for member in resolved_members:
            self.get_voice_backend(voice_category(voice_config[member]))
        return resolved_members

    def _generate_ensemble_voice_prepared(self, text, instruct_text, voice_data, voice_config, output_path):
        resolved_members = self._get_ensemble_members(voice_data, voice_config)
        windowed = self._render_synthesis_windows(
            text, "ensemble", lambda span, path: self._generate_ensemble_voice_prepared(
                span, instruct_text, voice_data, voice_config, path), output_path,
            voice_data=voice_data, voice_config=voice_config)
        if windowed is not None:
            return windowed
        members = get_ensemble_member_names(voice_data)
        from synthesis_workspace import ensure_synthesis_workspace, get_synthesis_workspace_parent
        from synthesis_recovery_context import get_synthesis_recovery_parent
        from contextlib import ExitStack
        workspace_parent = get_synthesis_workspace_parent(
            self, "ensemble", get_synthesis_recovery_parent())
        with ExitStack() as cleanup:
            if workspace_parent is not None:
                directory = cleanup.enter_context(
                    ensure_synthesis_workspace(workspace_parent, max(2, len(resolved_members))))
            else:
                directory = tempfile.mkdtemp(prefix="unison_")
                cleanup.callback(shutil.rmtree, directory, ignore_errors=True)
            member_paths = []
            for i, member in enumerate(resolved_members):
                member_path = os.path.join(str(directory), f"window-{i}.wav")
                if not self._dispatch_prepared_voice(text, instruct_text, member,
                                                    voice_config, member_path):
                    raise RuntimeError(
                        f"Ensemble member '{member}' failed to generate.")
                member_paths.append(member_path)

            print(f"  Unison: mixing {len(member_paths)} voices ({', '.join(members)})")
            success = mix_to_unison(member_paths, output_path)
            if success and mix_to_unison is _RAW_MIX_TO_UNISON:
                capture_composite_speech_input(member_paths, output_path, text, 'ensemble')
            return success

    # ── Voice design generation ──────────────────────────────────

    @ensure_local_tts_serialized
    @capture_tts_operation("generate_voice_design")
    def generate_voice_design(self, description, sample_text, language=None, seed=-1, preview_path=None):
        """Generate a voice from a text description using the VoiceDesign model.

        Args:
            description: Natural language description of the desired voice
            sample_text: Text to synthesize with the designed voice
            language: Language code (defaults to engine's configured language)
            seed: Random seed (-1 for random, >= 0 for reproducible)

        Returns:
            (wav_path, sample_rate) on success

        Raises:
            RuntimeError: If generation fails
        """
        backend = self.get_voice_backend("design")
        import time

        lang = language or self._language
        print(f"VoiceDesign: generating preview for description={len(description)} chars"
              f"{f', seed={seed}' if seed >= 0 else ''}")

        # Save to the requested registered path, or to the Designer previews
        # directory (matching where app.py's /api/voice_design/save reads it).
        if preview_path is None:
            previews_dir = _resolve_asset_path(os.path.join("designed_voices", "previews"))
            os.makedirs(previews_dir, exist_ok=True)
            wav_path = os.path.join(previews_dir, f"preview_{uuid.uuid4().hex}.wav")
        else:
            wav_path = str(preview_path)
            os.makedirs(os.path.dirname(wav_path) or '.', exist_ok=True)

        if backend == "mlx":
            reply = self._mlx_render("design", sample_text, wav_path,
                                     {"instruct": description, "seed": seed, "language": lang}, "mlx_design_api")
            if reply is None:
                raise RuntimeError("MLX VoiceDesign generation failed")
            return wav_path, reply["sample_rate"]

        import torch
        model = self._init_local_design()

        if seed >= 0:
            torch.manual_seed(seed)

        t_start = time.time()
        with measure_tts_stage_time("inference_decode"):
            wavs, sr = model.generate_voice_design(
                text=sample_text,
                instruct=description,
                language=lang,
                non_streaming_mode=True,
                max_new_tokens=self._max_new_tokens,
            )
        gen_time = time.time() - t_start

        if wavs is None or len(wavs) == 0:
            raise RuntimeError("VoiceDesign model returned no audio")

        audio = np.concatenate(wavs) if len(wavs) > 1 else wavs[0]
        duration = len(audio) / sr
        print(f"VoiceDesign: done in {gen_time:.1f}s -> {duration:.1f}s audio")
        self._save_wav(audio, sr, wav_path)
        capture_speech_input(wav_path, sample_text, lang, 'local_design_api')

        return wav_path, sr

    @capture_tts_operation("generate_design_voice")
    def generate_design_voice(self, text, instruct_text, voice_data, output_path):
        """Generate audio using VoiceDesign model with combined description + instruct.

        The voice_data 'description' field provides the base voice identity,
        and the per-line instruct_text is appended for delivery/emotion direction.
        """
        prepared = get_speech_preparation(text, instruct_text)
        return self._generate_design_voice_prepared(
            prepared["text"], prepared["instruct"], voice_data, output_path)

    def _generate_design_voice_prepared(self, text, instruct_text, voice_data, output_path):
        self.get_voice_backend("design")
        windowed = self._render_synthesis_windows(
            text, "design", lambda span, path: self._generate_design_voice_prepared(
                span, instruct_text, voice_data, path), output_path)
        if windowed is not None:
            return windowed
        import shutil

        base_desc = (voice_data.get("description") or "").strip()
        instruct = (anchored_instruct(voice_data, instruct_text)
                    if (voice_data.get("character_style") or "").strip()
                    else (instruct_text or "").strip())

        if base_desc and instruct:
            description = f"{base_desc}, {instruct}"
        elif base_desc:
            description = base_desc
        elif instruct:
            description = instruct
        else:
            print("Warning: Design voice has no description or instruct. Using generic.")
            description = "A clear, natural speaking voice"

        seed = int(voice_data.get("seed", -1))

        def render(preview_path=None):
            preview_options = {'preview_path': preview_path} if preview_path is not None else {}
            wav_path, sr = self.generate_voice_design(
                description=description, sample_text=text, seed=seed,
                **preview_options)
            speech_input = get_captured_speech_input(wav_path)
            staging_path = f"{output_path}.pending.{uuid.uuid4().hex}"
            try:
                shutil.copy2(wav_path, staging_path)
                success = publish_audio_output(staging_path, output_path)
                if success:
                    promote_speech_input(speech_input, output_path)
                return success
            finally:
                try:
                    os.remove(staging_path)
                except FileNotFoundError:
                    pass
                except OSError as error:
                    logging.getLogger(__name__).warning("Design staging cleanup failed at %s: %s",
                        get_safe_file_name(staging_path), type(error).__name__)
                # A generated preview is throwaway even when output copying fails.
                if os.path.abspath(wav_path) != os.path.abspath(output_path):
                    try:
                        os.remove(wav_path)
                    except FileNotFoundError:
                        pass
                    except OSError as error:
                        logging.getLogger(__name__).warning("Design preview cleanup failed at %s: %s",
                            get_safe_file_name(wav_path), type(error).__name__)

        from synthesis_workspace import ensure_synthesis_workspace, get_synthesis_workspace_parent
        from synthesis_recovery_context import get_synthesis_recovery_parent
        workspace_parent = get_synthesis_workspace_parent(
            self, "design", get_synthesis_recovery_parent())
        if workspace_parent is None:
            return render()
        with ensure_synthesis_workspace(workspace_parent, 2) as directory:
            return render(os.path.join(str(directory), "window-0.wav"))

    # ── LoRA voice generation ────────────────────────────────────

    @capture_tts_operation("generate_lora_voice")
    def generate_lora_voice(self, text, instruct_text, voice_data, output_path):
        """Generate audio using a LoRA-finetuned Base model.

        The adapter directory must contain:
          - PEFT adapter weights (adapter_model.safetensors / adapter_config.json)
          - ref_sample.wav (reference audio for voice cloning prompt)
          - training_meta.json (with ref_sample_text)

        The LoRA weights refine voice identity beyond what the reference alone provides.
        """
        prepared = get_speech_preparation(text, instruct_text)
        return self._generate_lora_voice_prepared(
            prepared["text"], prepared["instruct"], voice_data, output_path)

    @ensure_local_tts_serialized
    def _generate_lora_voice_prepared(self, text, instruct_text, voice_data, output_path,
                                      recovery_request=None):
        try:
            self.get_voice_backend("lora")
            adapter_path = voice_data.get("adapter_path")
            request = recovery_request
            if (request is None and getattr(self, "_synthesis_recovery", None)
                    and getattr(self, "_synthesis_windows", None) and adapter_path):
                request = get_lora_voice_request(voice_data, instruct_text)
            windowed = self._render_synthesis_windows(
                text, "lora", lambda span, path: self._generate_lora_voice_prepared(
                    span, instruct_text, voice_data, path, recovery_request=request), output_path,
                recovery_request=request)
            if windowed is not None:
                return windowed
            import time

            adapter_path = voice_data.get("adapter_path")
            if not adapter_path:
                print(f"Error: No adapter_path in voice_data")
                apply_tts_failure("LoRA voice has no adapter_path.", "missing_configuration",
                                  "Assign a trained adapter before retrying.")
                return False

            # Resolve relative paths against project root
            if not os.path.isabs(adapter_path):
                adapter_path = _resolve_asset_path(adapter_path)
            adapter_path = get_resolved_adapter_path(adapter_path)

            if (not os.path.isdir(adapter_path)
                    and os.path.basename(adapter_path).startswith("builtin_")):
                # Auto-download built-in adapters from HF
                adapter_id = os.path.basename(adapter_path)
                if adapter_id.startswith("builtin_"):
                    print(f"Adapter {get_safe_file_name(adapter_id)} not downloaded, attempting auto-download...")
                    try:
                        try:
                            from .hf_utils import download_builtin_adapter
                        except ImportError:
                            from hf_utils import download_builtin_adapter
                        builtin_dir = os.path.dirname(adapter_path)
                        download_builtin_adapter(adapter_id, builtin_dir)
                    except Exception as e:
                        print(f"Error: Auto-download failed for {get_safe_file_name(adapter_id)}: {type(e).__name__}")
                        apply_tts_failure(e)
                        return False

            if self.get_voice_backend("lora") == "mlx":
                return self._mlx_generate_lora(text, instruct_text, voice_data, adapter_path, output_path)

            # User adapters are checked inside snapshot admission, where an ID
            # renamed after the lookup above can still resolve to its bundle.
            model, prompt = self._ensure_local_lora_generation(adapter_path, voice_data.get("adapter_generation_sha256"))
            print(f"TTS [local lora] generating for adapter={get_safe_file_name(adapter_path)}, "
                  f"text={len(text)} chars")

            # Build instruct_ids so the Base model can follow style prompts
            gen_extra = {}
            instruct = get_lora_served_instruct(voice_data, instruct_text)
            if instruct:
                instruct_formatted = f"<|im_start|>user\n{instruct}<|im_end|>\n"
                gen_extra["instruct_ids"] = model._tokenize_texts([instruct_formatted])

            # THE LORA PATH NEVER SEEDED. generate_voice_design,
            # _local_generate_custom and _local_generate_clone all read
            # voice_data["seed"] and call torch.manual_seed; this one did not,
            # in 121 lines, so the seed field was silently ignored for every
            # `lora` voice - 22 characters including NARRATOR, which speaks
            # 1,581 of 2,606 lines. Each line was an independent draw of the
            # voice, which is audible as the narrator changing between
            # paragraphs, and it made every A/B on this path uncontrolled:
            # the same input produced an 18% swing in clip length.
            #
            # Verified before fixing: torch.manual_seed alone IS sufficient
            # here. Seeding externally before three calls gave byte-identical
            # output, so neither the cached clone prompt nor the ROCm kernels
            # add nondeterminism of their own.
            import torch
            seed = int(voice_data.get("seed", -1))
            if seed >= 0:
                torch.manual_seed(seed)

            t_start = time.time()
            with measure_tts_stage_time("inference_decode"):
                wavs, sr = model.generate_voice_clone(
                    text=text,
                    language=self._language,
                    voice_clone_prompt=prompt,
                    non_streaming_mode=True,
                    max_new_tokens=self._max_new_tokens,
                    **gen_extra,
                )
            gen_time = time.time() - t_start

            if wavs is None or len(wavs) == 0:
                print(f"Error: No audio generated for {len(text)} chars")
                apply_tts_failure("TTS returned no audio.", "invalid_audio")
                return False

            audio = np.concatenate(wavs) if len(wavs) > 1 else wavs[0]
            duration = len(audio) / sr
            rtf = duration / gen_time if gen_time > 0 else 0
            print(f"TTS [local lora] done: {gen_time:.1f}s -> {duration:.1f}s audio ({rtf:.2f}x real-time)")
            self._save_wav(audio, sr, output_path)
            capture_speech_input(output_path, text, self._language, 'local_lora_api')
            return True

        except Exception as e:
            print("Error: LoRA voices require local TTS mode." if isinstance(e, UnsupportedVoiceBackendError)
                  else f"Error generating LoRA voice: {get_exception_evidence(e)}")
            apply_tts_failure(e)
            return False

    @ensure_local_tts_serialized
    def _ensure_local_lora_generation(self, adapter_path, expected_generation=None):
        """Load metadata, model and prompt from one admitted private serving snapshot."""
        with ensure_adapter_generation_snapshot(adapter_path) as (snapshot, generation):
            if expected_generation is not None and generation != expected_generation:
                raise ValueError('Adapter generation changed since benchmark fixture admission')
            meta = get_adapter_serving_metadata(snapshot)
            model = self._init_local_lora(snapshot, generation_sha256=generation, source_adapter_path=adapter_path)
            prompt = self._ensure_lora_prompt(snapshot, model, meta['ref_sample_text'], generation_sha256=generation, source_adapter_path=adapter_path)
            # A provider must not mutate the captured serving evidence while loading.
            if get_adapter_generation_sha256(snapshot) != generation:
                self._lora_prompt_cache.pop((adapter_path, generation), None)
                with self._model_lock:
                    if self._lora_adapter_path == adapter_path and self._lora_generation_sha256 == generation:
                        self._lora_generation_sha256 = None
                raise ValueError('Captured adapter generation changed while loading')
            return model, prompt

    @ensure_local_tts_serialized
    @measure_tts_stage("reference_preparation")
    def _ensure_lora_prompt(self, adapter_path, model, ref_text, generation_sha256=None, source_adapter_path=None):
        """Build and cache the clone prompt used by LoRA inference."""
        source_adapter_path = source_adapter_path or adapter_path
        if generation_sha256 is None:
            with ensure_adapter_generation_snapshot(adapter_path) as (snapshot, generation):
                return self._ensure_lora_prompt(snapshot, model, ref_text, generation, source_adapter_path)
        cache_key = (source_adapter_path, generation_sha256)
        record_tts_cache(cache_key in self._lora_prompt_cache)
        if cache_key not in self._lora_prompt_cache:
            audio_array, sample_rate = sf.read(os.path.join(adapter_path, "ref_sample.wav"))
            if audio_array.ndim > 1:
                audio_array = audio_array.mean(axis=1)
            print("Creating clone prompt for LoRA adapter...")
            prompt = model.create_voice_clone_prompt(
                ref_audio=(audio_array, sample_rate),
                ref_text=ref_text,
                x_vector_only_mode=True,
            )
            self._lora_prompt_cache[cache_key] = prompt
            print("Clone prompt cached for LoRA adapter.")
        return self._lora_prompt_cache[cache_key]

    def _generate_prepared_batch_parent(self, chunk, voice_config, output_dir, batch_seed):
        idx = chunk["index"]
        output_path = get_synthesis_batch_output_path(output_dir, idx)
        resolved = get_seeded_batch_voice_config(voice_config, batch_seed)
        failures = []
        token = _TTS_FAILURES.set(failures)
        try:
            with (ensure_synthesis_recovery_batch_parent(chunk.get("uid")),
                  ensure_synthesis_receipts() as receipts):
                success = self._dispatch_prepared_voice(
                    chunk["text"], chunk.get("instruct", ""), chunk.get("speaker"), resolved, output_path)
        finally:
            _TTS_FAILURES.reset(token)
        return (success, receipts[-1] if success and receipts else None,
                failures[0] if failures else None)

    # ── Batch generation ─────────────────────────────────────────

    @capture_tts_operation("generate_batch")
    @capture_batch_speech_inputs
    def generate_batch(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Generate multiple audio files.

        Local mode: uses native list-based batch API for custom voices.
        External mode: sequential individual calls.

        Args:
            chunks: List of dicts with 'text', 'instruct', 'speaker', 'index' keys
            voice_config: Voice configuration dict
            output_dir: Directory to save output files
            batch_seed: Nonnegative override for all generations; -1 keeps saved voice seeds

        Returns:
            dict with 'completed' (list of indices) and 'failed' (list of (index, error) tuples)
        """
        results = {"completed": [], "failed": []}

        if not chunks or is_audio_generation_cancelled():
            return results

        # Materialize timeline anchors against the submitted row list once, so
        # native, external and fallback dispatch all select the same voice. A
        # batch may hold only the pending rows, so anchors outside its range keep
        # their recorded index instead of being treated as removed.
        voice_config = resolve_timeline_anchors(voice_config, chunks, sparse=True)

        # Resolve each row before its one canonical speech preparation. Stable
        # UID/rules remain on copies through native, external and fallback paths.
        dynamic_chunks = []
        native_chunks = []
        row_voices = {}
        for chunk in chunks:
            requested_speaker = chunk.get("speaker")
            source_speaker = chunk.get("_source_speaker", requested_speaker)
            try:
                speaker, resolved, native_batch = get_chunk_render_voice_selection(
                    voice_config, requested_speaker, chunk, chunk["index"])
                if not is_voice_config_present(speaker, resolved):
                    results["failed"].append((chunk["index"],
                        f"No voice configuration for '{speaker}'."))
                    continue
                self.get_voice_backend(voice_category(resolved.get(speaker)))
                context = (get_pronunciation_render_context(
                    voice_config, chunk, chunk["index"],
                    {"mode": self._mode, "language": self._language}, source_speaker=source_speaker)
                    if chunk.get("pronunciation_rules") else None)
            except (UnsupportedVoiceBackendError, ValueError, TypeError, OverflowError) as error:
                results["failed"].append((chunk["index"], str(error)))
                continue
            with ensure_occurrence_pronunciation_context(chunk, context):
                prepared = get_speech_preparation(chunk.get("text"), chunk.get("instruct", ""))
            chunk = {**chunk, **prepared, "speaker": speaker, "_source_speaker": source_speaker}
            row_voices[chunk["index"]] = resolved
            (native_chunks if native_batch else dynamic_chunks).append(chunk)
        # Row-dependent selections use the settled config directly. Keep native
        # batching where its own timeline, speaker and seed inputs still match.
        for chunk in dynamic_chunks:
            if is_audio_generation_cancelled():
                return results
            idx = chunk["index"]
            try:
                success, receipt, _ = self._generate_prepared_batch_parent(chunk, row_voices[idx], output_dir, batch_seed)
                if success:
                    results["completed"].append(idx)
                    if receipt is not None:
                        results.setdefault("synthesis_receipts", {})[idx] = receipt
                else:
                    results["failed"].append((idx, "Row voice generation failed"))
            except Exception as e:
                results["failed"].append((idx, str(e)))
        chunks = native_chunks
        if not chunks:
            return results

        # Reset torch.compile state to prevent progressive slowdown
        # from dynamo guard accumulation across batches
        if self._compile_codec_enabled:
            self._reset_compile_cache()

        # Split parents keep their original index/config; unsplit rows retain
        # native list batching. Speech preparation has already run exactly once.
        if getattr(self, "_synthesis_windows", None) is not None:
            native_chunks = []
            for chunk in chunks:
                if is_audio_generation_cancelled():
                    return results
                idx, speaker = chunk["index"], chunk.get("speaker")
                try:
                    effective = row_voices[idx]
                    data = effective.get(speaker, {})
                    plan = self._get_synthesis_window_plan(chunk["text"], voice_category(data), data, effective)
                    if plan is None:
                        native_chunks.append(chunk)
                        continue
                    success, receipt, failure = self._generate_prepared_batch_parent(chunk, effective, output_dir, batch_seed)
                    if success:
                        results["completed"].append(idx)
                        if receipt is not None:
                            results.setdefault("synthesis_receipts", {})[idx] = receipt
                    else:
                        results["failed"].append((idx, failure.detail if failure
                                                  else "Internal synthesis window generation failed"))
                except Exception as error:
                    results["failed"].append((idx, str(error)))
            chunks = native_chunks
            if not chunks:
                return results

        # Separate chunks by voice type
        custom_chunks = []
        clone_chunks = []
        lora_chunks = []
        design_chunks = []
        ensemble_chunks = []

        for chunk in chunks:
            speaker = chunk.get("speaker")
            voice_data = row_voices[chunk["index"]].get(speaker, {})
            category = voice_category(voice_data)

            if category == "clone":
                clone_chunks.append(chunk)
            elif category == "lora":
                lora_chunks.append(chunk)
            elif category == "design":
                design_chunks.append(chunk)
            elif category == "ensemble":
                ensemble_chunks.append(chunk)
            else:
                custom_chunks.append(chunk)

        # Ensemble chunks need several different voices each, so they can't join
        # a same-voice batch — render them one at a time.
        if ensemble_chunks:
            if is_audio_generation_cancelled():
                return results
            batch_results = self._sequential_ensemble(ensemble_chunks, row_voices, output_dir, batch_seed)
            results["completed"].extend(batch_results["completed"])
            results["failed"].extend(batch_results["failed"])
            self._clear_gpu_cache()

        # Process custom voice chunks
        if custom_chunks:
            if is_audio_generation_cancelled():
                return results
            backend = self.get_voice_backend("custom")
            if backend == "local":
                batch_results = self._local_batch_custom(custom_chunks, voice_config, output_dir, batch_seed)
            elif backend == "mlx":
                batch_results = self._mlx_batch(custom_chunks, voice_config, output_dir, "custom", batch_seed)
            else:
                batch_results = self._external_batch(custom_chunks, voice_config, output_dir, "custom", batch_seed)
            results["completed"].extend(batch_results["completed"])
            results["failed"].extend(batch_results["failed"])
            self._clear_gpu_cache()

        # Process clone voice chunks (batched by speaker in local mode)
        if clone_chunks:
            if is_audio_generation_cancelled():
                return results
            backend = self.get_voice_backend("clone")
            if backend == "local":
                batch_results = self._local_batch_clone(clone_chunks, voice_config, output_dir, batch_seed)
            elif backend == "mlx":
                batch_results = self._mlx_batch(clone_chunks, voice_config, output_dir, "clone", batch_seed)
            else:
                batch_results = self._external_batch(clone_chunks, voice_config, output_dir, "clone", batch_seed)
            results["completed"].extend(batch_results["completed"])
            results["failed"].extend(batch_results["failed"])
            self._clear_gpu_cache()

        # Process LoRA voice chunks (batched by adapter in local mode)
        if lora_chunks:
            if is_audio_generation_cancelled():
                return results
            try:
                lora_backend = self.get_voice_backend("lora")
            except UnsupportedVoiceBackendError:
                lora_backend = None  # unchanged: the local batch reports the refusal per line
            if lora_backend == "mlx":
                batch_results = self._mlx_batch(lora_chunks, voice_config, output_dir, "lora", batch_seed)
            else:
                batch_results = self._local_batch_lora(lora_chunks, voice_config, output_dir, batch_seed)
            results["completed"].extend(batch_results["completed"])
            results["failed"].extend(batch_results["failed"])
            self._clear_gpu_cache()

        # Process design voice chunks (sequential — each line has unique description)
        if design_chunks:
            if is_audio_generation_cancelled():
                return results
            for chunk in design_chunks:
                if is_audio_generation_cancelled():
                    return results
                idx = chunk["index"]
                output_path = get_synthesis_batch_output_path(output_dir, idx)
                speaker = chunk.get("speaker")
                voice_data = get_batch_voice_config(voice_config, speaker, idx, batch_seed).get(speaker, {})
                try:
                    render = self.generate_design_voice
                    if (isinstance(render, MethodType) and render.__self__ is self
                            and render.__func__ is _RAW_DESIGN_VOICE):
                        render = self._generate_design_voice_prepared
                    from synthesis_recovery_context import ensure_synthesis_recovery_batch_parent
                    with ensure_synthesis_recovery_batch_parent(chunk.get("uid")):
                        success = render(
                            text=chunk["text"], instruct_text=chunk.get("instruct", ""),
                            voice_data=voice_data, output_path=output_path,
                        )
                    if success:
                        results["completed"].append(idx)
                    else:
                        results["failed"].append((idx, "Design voice generation failed"))
                except Exception as e:
                    results["failed"].append((idx, str(e)))

        return results

    # ── Connection test ──────────────────────────────────────────

    def set_sub_batch_size(self, max_items: int):
        """Set the sub-batch size for benchmarking. Public wrapper for _sub_batch_max_items."""
        self._sub_batch_max_items = max_items

    @capture_tts_operation("run_benchmark_batch")
    def run_benchmark_batch(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Run a benchmark batch generation. Public wrapper for _local_batch_custom."""
        return self._local_batch_custom(chunks, voice_config, output_dir, batch_seed)

    @capture_tts_operation("run_clone_benchmark_batch")
    def run_clone_benchmark_batch(self, chunks, voice_config, output_dir,
                                  batch_seed=-1):
        """Run a benchmark batch through the production clone implementation."""
        return self._local_batch_clone(chunks, voice_config, output_dir, batch_seed)

    @ensure_local_tts_serialized
    def enable_codec_compilation(self):
        """Enable torch.compile for codec. Public wrapper for internal compilation."""
        if hasattr(self, '_compile_codec_enabled') and hasattr(self, '_compile_codec'):
            self._compile_codec_enabled = True
            if getattr(self, '_local_custom_model', None) is not None:
                self._compile_codec(self._local_custom_model)

    # ── Local backend methods ────────────────────────────────────

    @ensure_local_tts_serialized
    def _local_generate_custom(self, text, instruct_text, speaker, voice_config, output_path):
        """Generate custom voice audio using local Qwen3-TTS model."""
        try:
            import torch

            request = get_custom_voice_request(voice_config, speaker, instruct_text)
            if request is None:
                print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
                apply_tts_failure(f"No voice configuration for '{speaker}'.", "missing_configuration",
                                  "Assign a voice to this speaker before retrying.")
                return False

            voice, seed, instruct = request.voice, request.seed, request.instruct

            import time

            print(f"TTS [local] generating for speaker='{speaker}', instruct={len(instruct)} chars, text={len(text)} chars")

            model = self._init_local_custom()

            ensure_native_recovery_serving_current(self, request)
            if seed >= 0:
                torch.manual_seed(seed)

            t_start = time.time()
            with measure_tts_stage_time("inference_decode"):
                wavs, sr = model.generate_custom_voice(
                    text=text,
                    language=self._language,
                    speaker=voice,
                    instruct=instruct,
                    non_streaming_mode=True,
                    max_new_tokens=self._max_new_tokens,
                )
            gen_time = time.time() - t_start

            if wavs is None or len(wavs) == 0:
                print(f"Error: No audio generated for {len(text)} chars")
                apply_tts_failure("TTS returned no audio.", "invalid_audio")
                return False

            # wavs is a list of numpy arrays; concatenate them
            audio = np.concatenate(wavs) if len(wavs) > 1 else wavs[0]
            duration = len(audio) / sr
            rtf = duration / gen_time if gen_time > 0 else 0
            print(f"TTS [local] done: {gen_time:.1f}s -> {duration:.1f}s audio ({rtf:.2f}x real-time)")
            self._save_wav(audio, sr, output_path)
            capture_speech_input(output_path, text, self._language, 'local_custom_api')
            return True

        except SynthesisRecoveryDependencyChanged:
            raise
        except Exception as e:
            print(f"Error generating custom voice for '{speaker}': {get_exception_evidence(e)}")
            apply_tts_failure(e)
            return False

    @ensure_local_tts_serialized
    def _local_generate_clone(self, text, speaker, voice_config, output_path):
        """Generate voice-cloned audio using local Qwen3-TTS Base model."""
        try:
            import torch

            voice_data = voice_config.get(speaker)
            if not voice_data:
                print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
                apply_tts_failure(f"No voice configuration for '{speaker}'.", "missing_configuration",
                                  "Assign a voice to this speaker before retrying.")
                return False

            seed = int(voice_data.get("seed", -1))

            import time

            print(f"TTS [local clone] generating for speaker='{speaker}', text={len(text)} chars")

            prompt = self._get_clone_prompt(speaker, voice_config)
            model = self._init_local_clone()

            if seed >= 0:
                torch.manual_seed(seed)

            t_start = time.time()
            with measure_tts_stage_time("inference_decode"):
                wavs, sr = model.generate_voice_clone(
                    text=text,
                    language=self._language,
                    voice_clone_prompt=prompt,
                    non_streaming_mode=True,
                    max_new_tokens=self._max_new_tokens,
                )
            gen_time = time.time() - t_start

            if wavs is None or len(wavs) == 0:
                print(f"Error: No audio generated for {len(text)} chars")
                apply_tts_failure("TTS returned no audio.", "invalid_audio")
                return False

            audio = np.concatenate(wavs) if len(wavs) > 1 else wavs[0]
            duration = len(audio) / sr
            rtf = duration / gen_time if gen_time > 0 else 0
            print(f"TTS [local clone] done: {gen_time:.1f}s -> {duration:.1f}s audio ({rtf:.2f}x real-time)")
            self._save_wav(audio, sr, output_path)
            capture_speech_input(output_path, text, self._language, 'local_clone_api')
            return True

        except Exception as e:
            print(f"Error generating clone voice for '{speaker}': {get_exception_evidence(e)}")
            apply_tts_failure(e)
            return False

    def save_batch_waveforms(self, waveforms, indices, sample_rate, output_dir, log_saved=False):
        """Publish available waveforms and return independent results and duration."""
        waveform_count = len(waveforms)
        if waveform_count > len(indices):
            raise ValueError(f"Batch returned {waveform_count} waveforms for {len(indices)} chunks")
        result = {"completed": [], "failed": []}
        for index in indices[waveform_count:]:
            result["failed"].append((index, "Batch returned no waveform for this chunk"))
        duration = 0.0
        for waveform, index in zip(waveforms, indices):
            try:
                path = get_synthesis_batch_output_path(output_dir, index)
                audio = self._concat_audio(waveform)
                self._save_wav(audio, sample_rate, path)
                result["completed"].append(index)
                clip_duration = len(audio) / sample_rate
                duration += clip_duration
                if log_saved:
                    print(f"    Chunk {index} saved: {os.path.getsize(path)} bytes ({clip_duration:.1f}s audio)")
            except Exception as error:
                print(f"    Error saving chunk {index}: {type(error).__name__}")
                result["failed"].append((index, str(error)))
        return result, duration

    def save_submitted_batch_waveforms(self, waveforms, indices, texts, sample_rate, output_dir,
                                      category, log_saved=False):
        result, duration = self.save_batch_waveforms(waveforms, indices, sample_rate, output_dir,
                                                    log_saved=log_saved)
        render = self.save_batch_waveforms
        if (is_speech_input_capture_active() and len(indices) == len(texts)
                and isinstance(render, MethodType) and render.__func__ is _RAW_SAVE_BATCH_WAVEFORMS):
            submitted = dict(zip(indices, texts))
            for index in result['completed']:
                if index in submitted:
                    capture_speech_input(get_synthesis_batch_output_path(output_dir, index),
                        submitted[index], self._language, 'local_' + category + '_batch_api')
        return result, duration

    @ensure_local_tts_serialized
    def _local_batch_custom(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Batch generate custom voice using native list API with sub-batching.

        Autoregressive batch generation runs for as long as the longest sequence.
        Shorter sequences waste compute on padding. To minimize this, chunks are
        sorted by text length and split into sub-batches when the length ratio
        exceeds the configured threshold. Disabling length-ratio splitting
        still preserves item caps and effective seed boundaries.
        """
        import torch
        import time

        results = {"completed": [], "failed": []}
        peak_vram = _PeakVramAccumulator()

        texts = []
        speakers = []
        instructs = []
        indices = []

        for chunk in chunks:
            idx = chunk["index"]
            text = chunk.get("text", "")
            instruct_text = chunk.get("instruct", "")
            speaker_name = chunk.get("speaker", "")

            voice_data = voice_config_for_chunk(voice_config, speaker_name, idx).get(speaker_name, {})
            voice = voice_data.get("voice", "Ryan")
            instruct = anchored_instruct(voice_data, instruct_text)

            texts.append(text)
            speakers.append(voice)
            instructs.append(instruct)
            indices.append(idx)

        total_text_chars = sum(len(t) for t in texts)

        # Sort by text length to group similar-length chunks together.
        # This reduces wasted padding during autoregressive generation
        # (the LLM runs until ALL sequences finish, so short chunks
        # waste compute waiting for long ones).
        sort_order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        texts = [texts[i] for i in sort_order]
        speakers = [speakers[i] for i in sort_order]
        instructs = [instructs[i] for i in sort_order]
        indices = [indices[i] for i in sort_order]
        sorted_chunks = [chunks[i] for i in sort_order]

        model = self._init_local_custom()
        measure_gpu_peak = torch.cuda.is_available() and self.get_memory_device(model) is not None

        # Warmup on first batch to pre-tune MIOpen/GPU solvers
        self.ensure_custom_warmup(model)

        # Clear stale GPU cache from any prior generation to avoid
        # fragmented VRAM blocking large batch allocations (ROCm especially).
        self._clear_gpu_cache()


        max_items = self._estimate_max_batch_size(
            model, max_text_chars=len(texts[-1]),
        )
        sub_batches = self._build_seeded_sub_batches(
            texts, sorted_chunks, voice_config, batch_seed, max_items)

        print(f"Batch [local]: generating {len(texts)} chunks ({total_text_chars} chars) "
              f"in {len(sub_batches)} sub-batch(es)...")

        t_total_start = time.time()
        total_audio_duration = 0.0

        for sb_idx, (start, end, seed) in enumerate(sub_batches):
            sb_texts = texts[start:end]
            sb_speakers = speakers[start:end]
            sb_instructs = instructs[start:end]
            sb_indices = indices[start:end]
            sb_chars = sum(len(t) for t in sb_texts)

            print(f"  Sub-batch {sb_idx+1}/{len(sub_batches)}: {len(sb_texts)} chunks "
                  f"({sb_chars} chars, {len(sb_texts[0])}-{len(sb_texts[-1])} chars/chunk)")

            try:
                if seed >= 0:
                    torch.manual_seed(seed)

                if measure_gpu_peak:
                    torch.cuda.reset_peak_memory_stats(self.get_memory_device(model))
                t_start = time.time()
                with measure_tts_stage_time("inference_decode"):
                    wavs_list, sr = model.generate_custom_voice(
                        text=sb_texts,
                        language=[self._language] * len(sb_texts),
                        speaker=sb_speakers,
                        instruct=sb_instructs,
                        non_streaming_mode=True,
                        max_new_tokens=self._max_new_tokens,
                    )
                gen_time = time.time() - t_start
                if measure_gpu_peak:
                    peak_gb = torch.cuda.max_memory_allocated(self.get_memory_device(model)) / 1e9
                    peak_vram.record(peak_gb)
                    print(f"  Peak VRAM sub-batch {sb_idx+1}: {peak_gb:.2f} GB")

                if wavs_list is None:
                    for idx in sb_indices:
                        results["failed"].append((idx, "Batch returned None"))
                    continue

                saved, sb_audio_duration = self.save_submitted_batch_waveforms(
                    wavs_list, sb_indices, sb_texts, sr, output_dir, 'custom', log_saved=True)
                results["completed"].extend(saved["completed"])
                results["failed"].extend(saved["failed"])

                total_audio_duration += sb_audio_duration
                sb_rtf = sb_audio_duration / gen_time if gen_time > 0 else 0
                print(f"  Sub-batch {sb_idx+1} done: {gen_time:.1f}s -> {sb_audio_duration:.1f}s audio ({sb_rtf:.2f}x RT)")

            except Exception as e:
                print(f"  Sub-batch {sb_idx+1} failed: {type(e).__name__}")
                for idx in sb_indices:
                    results["failed"].append((idx, f"Batch error: {e}"))

            # Free GPU memory between sub-batches to prevent VRAM exhaustion
            self._clear_gpu_cache()

        total_time = time.time() - t_total_start
        rtf = total_audio_duration / total_time if total_time > 0 else 0
        print(f"Batch total: {total_time:.1f}s -> {total_audio_duration:.1f}s audio ({rtf:.2f}x real-time)")



        results["peak_vram_gb"] = peak_vram.get_result()
        return results

    @ensure_local_tts_serialized
    def _local_batch_clone(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Batch generate clone voices, grouped by speaker.

        Chunks sharing the same speaker (same reference audio) are batched
        together through generate_voice_clone(text=[list], ...).
        Sub-batching by text length is applied within each speaker group.
        """
        import torch
        import time

        results = {"completed": [], "failed": []}
        peak_vram = _PeakVramAccumulator()

        # Group only chunks that resolve to the same speaker and clone reference.
        speaker_groups = {}
        for chunk in chunks:
            speaker = chunk.get("speaker", "")
            try:
                selected = voice_config_for_chunk(voice_config, speaker, chunk["index"])
                data = selected.get(speaker, {})
                key = json.dumps([speaker, data.get("ref_audio"), data.get("ref_text")],
                                 sort_keys=True)
                speaker_groups.setdefault(key, (speaker, selected, []))[2].append(chunk)
            except (ValueError, TypeError, OverflowError) as error:
                results["failed"].append((chunk["index"], str(error)))

        model = self._init_local_clone()
        measure_gpu_peak = torch.cuda.is_available() and self.get_memory_device(model) is not None

        self._clear_gpu_cache()


        t_total_start = time.time()
        total_audio_duration = 0.0

        for speaker, selected, group in speaker_groups.values():
            try:
                prompt = self._get_clone_prompt(speaker, selected)
            except Exception as e:
                print(f"  Error building clone prompt for '{speaker}': {type(e).__name__}")
                for chunk in group:
                    results["failed"].append((chunk["index"], str(e)))
                continue

            texts = [c["text"] for c in group]
            indices = [c["index"] for c in group]

            # Sort by text length for sub-batching efficiency
            sort_order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            texts = [texts[i] for i in sort_order]
            indices = [indices[i] for i in sort_order]
            sorted_chunks = [group[i] for i in sort_order]

            # Estimate max batch size from VRAM + clone prompt overhead
            clone_tokens = prompt[0].ref_code.shape[0] if prompt[0].ref_code is not None else 0
            ref_text_chars = len(prompt[0].ref_text) if prompt[0].ref_text else 0
            max_items = self._estimate_max_batch_size(
                model, clone_tokens, ref_text_chars, len(texts[-1]),
            )
            sub_batches = self._build_seeded_sub_batches(
                texts, sorted_chunks, voice_config, batch_seed, max_items)

            print(f"Batch [clone] speaker='{speaker}': {len(texts)} chunks "
                  f"in {len(sub_batches)} sub-batch(es)")

            for sb_idx, (start, end, seed) in enumerate(sub_batches):
                sb_texts = texts[start:end]
                sb_indices = indices[start:end]

                print(f"  Sub-batch {sb_idx+1}/{len(sub_batches)}: {len(sb_texts)} chunks "
                      f"({len(sb_texts[0])}-{len(sb_texts[-1])} chars/chunk)")

                try:
                    if seed >= 0:
                        torch.manual_seed(seed)
                    if measure_gpu_peak:
                        torch.cuda.reset_peak_memory_stats(self.get_memory_device(model))
                    t_start = time.time()
                    with measure_tts_stage_time("inference_decode"):
                        wavs_list, sr = model.generate_voice_clone(
                            text=sb_texts,
                            language=self._language,
                            voice_clone_prompt=prompt,
                            non_streaming_mode=True,
                            max_new_tokens=self._max_new_tokens,
                        )
                    gen_time = time.time() - t_start
                    if measure_gpu_peak:
                        peak_gb = torch.cuda.max_memory_allocated(self.get_memory_device(model)) / 1e9
                        peak_vram.record(peak_gb)
                        print(f"  Peak VRAM clone sub-batch {sb_idx+1}: {peak_gb:.2f} GB")

                    if wavs_list is None:
                        for idx in sb_indices:
                            results["failed"].append((idx, "Batch returned None"))
                        continue

                    saved, sb_audio_duration = self.save_submitted_batch_waveforms(
                        wavs_list, sb_indices, sb_texts, sr, output_dir, 'clone')
                    results["completed"].extend(saved["completed"])
                    results["failed"].extend(saved["failed"])

                    total_audio_duration += sb_audio_duration
                    sb_rtf = sb_audio_duration / gen_time if gen_time > 0 else 0
                    print(f"  Sub-batch {sb_idx+1} done: {gen_time:.1f}s -> {sb_audio_duration:.1f}s audio ({sb_rtf:.2f}x RT)")

                except Exception as e:
                    print(f"  Sub-batch {sb_idx+1} failed: {type(e).__name__}")
                    for idx in sb_indices:
                        results["failed"].append((idx, f"Batch error: {e}"))

                self._clear_gpu_cache()

        total_time = time.time() - t_total_start
        rtf = total_audio_duration / total_time if total_time > 0 else 0
        print(f"Batch [clone] total: {total_time:.1f}s -> {total_audio_duration:.1f}s audio ({rtf:.2f}x real-time)")



        results["peak_vram_gb"] = peak_vram.get_result()
        return results

    @ensure_local_tts_serialized
    def _local_batch_lora(self, chunks, voice_config, output_dir, batch_seed=-1):
        """Batch generate LoRA voices, grouped by adapter.

        Chunks sharing the same adapter are batched together through
        generate_voice_clone(text=[list], instruct_ids=[list], ...).
        Sub-batching by text length is applied within each adapter group.
        """
        import torch
        import time

        results = {"completed": [], "failed": []}
        peak_vram = _PeakVramAccumulator()

        # Group chunks by adapter_path (resolved to absolute). Two different
        # speakers can share the same adapter (e.g. aliases, or one trained
        # voice reused for two characters) while having different
        # character_style/default_style - so each chunk keeps its own
        # voice_data instead of the group inheriting just the first chunk's.
        adapter_groups = {}  # (adapter_path, generation pin) -> [(chunk, voice_data), ...]
        for chunk in chunks:
            speaker = chunk.get("speaker", "")
            voice_data = voice_config_for_chunk(voice_config, speaker, chunk["index"]).get(speaker, {})
            adapter_path = voice_data.get("adapter_path", "")

            if not adapter_path:
                results["failed"].append((chunk["index"], "No adapter_path"))
                continue

            if not os.path.isabs(adapter_path):
                adapter_path = _resolve_asset_path(adapter_path)
            adapter_path = get_resolved_adapter_path(adapter_path)

            adapter_groups.setdefault((adapter_path, voice_data.get("adapter_generation_sha256")), []).append((chunk, voice_data))

        self._clear_gpu_cache()

        t_total_start = time.time()
        total_audio_duration = 0.0

        for (adapter_path, expected_generation), group_entries in adapter_groups.items():
            group = [c for c, _ in group_entries]
            if (not os.path.isdir(adapter_path)
                    and os.path.basename(adapter_path).startswith("builtin_")):
                # Auto-download built-in adapters from HF, mirroring the
                # single-chunk generate_lora_voice path — otherwise a built-in
                # LoRA voice that hasn't been fetched yet fails every chunk of a
                # batch render while single-chunk regen of the same voice works.
                adapter_id = os.path.basename(adapter_path)
                downloaded = False
                if adapter_id.startswith("builtin_"):
                    print(f"  Adapter {get_safe_file_name(adapter_id)} not downloaded, attempting auto-download...")
                    try:
                        try:
                            from .hf_utils import download_builtin_adapter
                        except ImportError:
                            from hf_utils import download_builtin_adapter
                        download_builtin_adapter(adapter_id, os.path.dirname(adapter_path))
                        downloaded = os.path.isdir(adapter_path)
                    except Exception as e:
                        print(f"  Error: Auto-download failed for {get_safe_file_name(adapter_id)}: {type(e).__name__}")
                if not downloaded:
                    print(f"  Error: adapter path not found: {get_safe_file_name(adapter_path)}")
                    for chunk in group:
                        results["failed"].append((chunk["index"], f"Adapter not found: {adapter_path}"))
                    continue

            # Release the prior group's local references before the loader
            # evicts its cached generation and admits the next model.
            model = prompt = None
            try:
                model, prompt = self._ensure_local_lora_generation(adapter_path, expected_generation)
                measure_gpu_peak = torch.cuda.is_available() and self.get_memory_device(model) is not None
            except Exception as e:
                print(f"  Error loading LoRA adapter {get_safe_file_name(adapter_path)}: {type(e).__name__}")
                for chunk in group:
                    results["failed"].append((chunk["index"], str(e)))
                continue

            texts = [c["text"] for c in group]
            instructs_raw = [c.get("instruct", "") for c in group]
            character_styles = [(vd.get("character_style", "") or vd.get("default_style", ""))
                                for _, vd in group_entries]
            indices = [c["index"] for c in group]

            # Sort by text length
            sort_order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            texts = [texts[i] for i in sort_order]
            instructs_raw = [instructs_raw[i] for i in sort_order]
            character_styles = [character_styles[i] for i in sort_order]
            indices = [indices[i] for i in sort_order]
            sorted_chunks = [group[i] for i in sort_order]

            # Estimate max batch size from VRAM + clone prompt overhead
            clone_tokens = prompt[0].ref_code.shape[0] if prompt[0].ref_code is not None else 0
            ref_text_chars = len(prompt[0].ref_text) if prompt[0].ref_text else 0
            max_items = self._estimate_max_batch_size(
                model, clone_tokens, ref_text_chars, len(texts[-1]),
            )
            sub_batches = self._build_seeded_sub_batches(
                texts, sorted_chunks, voice_config, batch_seed, max_items)

            print(f"Batch [lora] adapter='{get_safe_file_name(adapter_path)}': {len(texts)} chunks "
                  f"in {len(sub_batches)} sub-batch(es)")

            for sb_idx, (start, end, seed) in enumerate(sub_batches):
                sb_texts = texts[start:end]
                sb_instructs = instructs_raw[start:end]
                sb_character_styles = character_styles[start:end]
                sb_indices = indices[start:end]

                print(f"  Sub-batch {sb_idx+1}/{len(sub_batches)}: {len(sb_texts)} chunks "
                      f"({len(sb_texts[0])}-{len(sb_texts[-1])} chars/chunk)")

                try:
                    if seed >= 0:
                        torch.manual_seed(seed)
                    # Build instruct_ids list for this sub-batch
                    instruct_ids = []
                    for inst, character_style in zip(sb_instructs, sb_character_styles):
                        instruct = inst or ""
                        if character_style:
                            instruct = f"{instruct} {character_style}".strip()
                        if instruct:
                            instruct_formatted = f"<|im_start|>user\n{instruct}<|im_end|>\n"
                            instruct_ids.append(model._tokenize_texts([instruct_formatted])[0])
                        else:
                            instruct_ids.append(None)

                    gen_extra = {}
                    if any(iid is not None for iid in instruct_ids):
                        gen_extra["instruct_ids"] = instruct_ids

                    if measure_gpu_peak:
                        torch.cuda.reset_peak_memory_stats(self.get_memory_device(model))
                    t_start = time.time()
                    with measure_tts_stage_time("inference_decode"):
                        wavs_list, sr = model.generate_voice_clone(
                            text=sb_texts,
                            language=self._language,
                            voice_clone_prompt=prompt,
                            non_streaming_mode=True,
                            max_new_tokens=self._max_new_tokens,
                            **gen_extra,
                        )
                    gen_time = time.time() - t_start
                    if measure_gpu_peak:
                        peak_gb = torch.cuda.max_memory_allocated(self.get_memory_device(model)) / 1e9
                        peak_vram.record(peak_gb)
                        print(f"  Peak VRAM lora sub-batch {sb_idx+1}: {peak_gb:.2f} GB")

                    if wavs_list is None:
                        for idx in sb_indices:
                            results["failed"].append((idx, "Batch returned None"))
                        continue

                    saved, sb_audio_duration = self.save_submitted_batch_waveforms(
                        wavs_list, sb_indices, sb_texts, sr, output_dir, 'lora')
                    results["completed"].extend(saved["completed"])
                    results["failed"].extend(saved["failed"])

                    total_audio_duration += sb_audio_duration
                    sb_rtf = sb_audio_duration / gen_time if gen_time > 0 else 0
                    print(f"  Sub-batch {sb_idx+1} done: {gen_time:.1f}s -> {sb_audio_duration:.1f}s audio ({sb_rtf:.2f}x RT)")

                except Exception as e:
                    print(f"  Sub-batch {sb_idx+1} failed: {type(e).__name__}")
                    for idx in sb_indices:
                        results["failed"].append((idx, f"Batch error: {e}"))

                self._clear_gpu_cache()

        total_time = time.time() - t_total_start
        rtf = total_audio_duration / total_time if total_time > 0 else 0
        print(f"Batch [lora] total: {total_time:.1f}s -> {total_audio_duration:.1f}s audio ({rtf:.2f}x real-time)")

        results["peak_vram_gb"] = peak_vram.get_result()



        return results

    # ── External backend methods ─────────────────────────────────

    @staticmethod
    @measure_tts_stage("audio_validation_save")
    def _save_external_audio(source_path, output_path, cancelled=None):
        """Validate the copied response before replacing a published render."""
        from audio_validation import validate_generated_audio
        max_audio_bytes = 64 * 1024 * 1024
        chunk_bytes = 64 * 1024
        mode_mask = 0o170000
        mode_reg = 0o100000
        reparse_flag = 0x400

        if isinstance(source_path, os.PathLike):
            source_path = os.fspath(source_path)
        if not isinstance(source_path, str) or not source_path or "\x00" in source_path:
            raise GeneratedAudioError("External TTS returned an invalid audio source path.")

        if isinstance(output_path, os.PathLike):
            output_path = os.fspath(output_path)
        if not isinstance(output_path, str) or not output_path or "\x00" in output_path:
            raise ValueError("External TTS output path must be a non-empty string path.")

        try:
            dst_info = os.lstat(output_path)
        except FileNotFoundError:
            dst_info = None
        if dst_info is not None and (
            (dst_info.st_mode & mode_mask) != mode_reg
            or (getattr(dst_info, "st_file_attributes", 0) & reparse_flag)
        ):
            raise ValueError("External TTS output path must not be a symlink or non-regular file.")

        source_lstat = os.lstat(source_path)
        if ((source_lstat.st_mode & mode_mask) != mode_reg
                or (getattr(source_lstat, "st_file_attributes", 0) & reparse_flag)):
            raise GeneratedAudioError("External TTS audio source must be a regular file.")
        if source_lstat.st_size == 0:
            raise GeneratedAudioError("External TTS returned an empty audio file.")
        if source_lstat.st_size > max_audio_bytes:
            raise GeneratedAudioError(
                f"External TTS audio file exceeds maximum size of {max_audio_bytes} bytes."
            )

        staging_dir = os.path.dirname(output_path) or "."
        open_flags = (os.O_RDONLY
                      | getattr(os, "O_NOFOLLOW", 0)
                      | getattr(os, "O_NONBLOCK", 0)
                      | getattr(os, "O_BINARY", 0))
        staging_path = None
        src_fd = None
        dst_fd = None
        try:
            src_fd = os.open(source_path, open_flags)
            src_info = os.fstat(src_fd)
            if ((src_info.st_mode & mode_mask) != mode_reg
                    or (getattr(src_info, "st_file_attributes", 0) & reparse_flag)
                    or (src_info.st_dev, src_info.st_ino) != (source_lstat.st_dev, source_lstat.st_ino)):
                raise GeneratedAudioError("External TTS audio source changed or is not a regular file.")
            if src_info.st_size == 0:
                raise GeneratedAudioError("External TTS returned an empty audio file.")
            if src_info.st_size > max_audio_bytes:
                raise GeneratedAudioError(
                    f"External TTS audio file exceeds maximum size of {max_audio_bytes} bytes."
                )
            if src_info.st_ino == 0 and src_info.st_size != source_lstat.st_size:
                raise GeneratedAudioError("External TTS audio source changed or is not a regular file.")

            if cancelled and cancelled.is_set():
                return False

            # Short fixed prefix keeps staging names well below POSIX 255-byte and Windows path limits.
            dst_fd, staging_path = tempfile.mkstemp(
                prefix=".ext-audio.", suffix=".tmp", dir=staging_dir
            )
            src_file = os.fdopen(src_fd, "rb")
            src_fd = None
            with src_file:
                dst_file = os.fdopen(dst_fd, "wb")
                dst_fd = None
                with dst_file:
                    copied_bytes = 0
                    while True:
                        if cancelled and cancelled.is_set():
                            return False
                        chunk = src_file.read(chunk_bytes)
                        if not chunk:
                            break
                        copied_bytes += len(chunk)
                        if copied_bytes > max_audio_bytes:
                            raise GeneratedAudioError(
                                f"External TTS audio file exceeds maximum size of {max_audio_bytes} bytes."
                            )
                        dst_file.write(chunk)
                    if copied_bytes == 0:
                        raise GeneratedAudioError("External TTS returned an empty audio file.")
                    dst_file.flush()
                    os.fsync(dst_file.fileno())

            validate_generated_audio(staging_path, "external TTS")
            if cancelled and cancelled.is_set():
                return False
            try:
                dst_before_publish = os.lstat(output_path)
            except FileNotFoundError:
                dst_before_publish = None
            if dst_before_publish is not None and (
                (dst_before_publish.st_mode & mode_mask) != mode_reg
                or (getattr(dst_before_publish, "st_file_attributes", 0) & reparse_flag)
            ):
                raise ValueError("External TTS output path must not be a symlink or non-regular file.")

            published = publish_audio_output(staging_path, output_path, cancelled)
            if published:
                record_tts_audio(output_path)
            return published
        finally:
            if dst_fd is not None:
                try:
                    os.close(dst_fd)
                except OSError as close_error:
                    logging.getLogger(__name__).warning(
                        "External audio staging descriptor close failed: %s",
                        type(close_error).__name__,
                    )
            if src_fd is not None:
                try:
                    os.close(src_fd)
                except OSError as close_error:
                    logging.getLogger(__name__).warning(
                        "External audio source descriptor close failed: %s",
                        type(close_error).__name__,
                    )
            if staging_path is not None:
                try:
                    os.remove(staging_path)
                except FileNotFoundError:
                    pass
                except OSError as cleanup_error:
                    logging.getLogger(__name__).warning(
                        "External audio staging cleanup failed at %s: %s",
                        get_safe_file_name(staging_path),
                        type(cleanup_error).__name__,
                    )

    def _save_external_prediction(self, result, output_path, cancelled, text):
        """Consume a provider result while its client is still serialized."""
        text_len = len(text) if isinstance(text, str) else 0
        try:
            if (not isinstance(result, (list, tuple))
                    or len(result) < 1
                    or not isinstance(result[0], str)
                    or not result[0]
                    or "\x00" in result[0]):
                print(f"Error: No audio file generated for {text_len} chars")
                apply_tts_failure("External TTS returned no audio file.", "invalid_audio",
                                  "Check the TTS server logs before retrying.")
                return False
            generated_audio_filepath = result[0]
            try:
                source_info = os.lstat(generated_audio_filepath)
            except (OSError, ValueError):
                print(f"Error: No audio file generated for {text_len} chars")
                apply_tts_failure("External TTS returned no audio file.", "invalid_audio",
                                  "Check the TTS server logs before retrying.")
                return False

            if ((source_info.st_mode & 0o170000) == 0o100000
                    and not (getattr(source_info, "st_file_attributes", 0) & 0x400)
                    and source_info.st_size == 0):
                print(f"Error: Generated audio file is empty for {text_len} chars")
                apply_tts_failure("External TTS returned an empty audio file.", "invalid_audio",
                                  "Check the TTS server logs before retrying.")
                return False

            if cancelled and cancelled.is_set():
                return False
            return self._save_external_audio(generated_audio_filepath, output_path, cancelled)
        finally:
            if isinstance(result, ExternalPrediction):
                result.close()

    def _external_generate_custom(self, text, instruct_text, speaker, voice_config, output_path,
                                  endpoint=None, cancelled=None):
        """Generate custom voice audio via an external Gradio server (a pool
        endpoint when given, else the next one round-robin)."""
        try:
            voice_data = voice_config.get(speaker)
            if not voice_data:
                print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
                apply_tts_failure(f"No voice configuration for '{speaker}'.", "missing_configuration",
                                  "Assign a voice to this speaker before retrying.")
                return False

            voice = voice_data.get("voice", "Ryan")
            seed = int(voice_data.get("seed", -1))

            instruct = anchored_instruct(voice_data, instruct_text)

            print(f"TTS [external] generating for speaker='{speaker}', instruct={len(instruct)} chars, text={len(text)} chars")

            client, lock = self._external_endpoint(endpoint)

            with lock:
                if cancelled and cancelled.is_set():
                    return False
                with measure_tts_stage_time("external_request"):
                    result = client.predict_compatible(
                        text=text,
                        language=self._language,
                        speaker=voice,
                        instruct=instruct,
                        model_size="1.7B",
                        seed=seed,
                        api_name="/generate_custom_voice"
                    )

                success = self._save_external_prediction(result, output_path, cancelled, text)
                if success:
                    capture_speech_input(output_path, text, self._language, 'external_custom_api')
                return success

        except Exception as e:
            print(f"Error generating custom voice for '{speaker}': {get_exception_evidence(e)}")
            apply_tts_failure(e)
            return False

    def _external_generate_clone(self, text, speaker, voice_config, output_path, endpoint=None,
                                 cancelled=None, instruct_text=""):
        """Generate voice-cloned audio via an external Gradio server (a pool
        endpoint when given, else the next one round-robin)."""
        try:
            from gradio_client import handle_file

            voice_data = voice_config.get(speaker)
            if not voice_data:
                print(f"Warning: No voice configuration for '{speaker}'. Skipping.")
                apply_tts_failure(f"No voice configuration for '{speaker}'.", "missing_configuration",
                                  "Assign a voice to this speaker before retrying.")
                return False

            ref_audio = voice_data.get("ref_audio")
            ref_text = voice_data.get("ref_text")
            seed = int(voice_data.get("seed", -1))
            instruct = (instruct_text or "").strip() if isinstance(instruct_text, str) else ""
            try:
                # The identity anchor in force, default_style included.
                character_style = active_character_style(voice_data)
            except AttributeError:
                print("Warning: clone voice style is not text; rendering without it.")
                character_style = ""

            if not ref_audio or not ref_text:
                print(f"Warning: Clone voice for '{speaker}' missing ref_audio or ref_text. Skipping.")
                apply_tts_failure(f"Clone voice for '{speaker}' is missing reference audio or transcript.", "missing_configuration",
                                  "Set both clone reference audio and its transcript before retrying.")
                return False

            # Resolve relative paths against project root
            if not os.path.isabs(ref_audio):
                ref_audio = _resolve_asset_path(ref_audio)

            try:
                ref_audio, reference_bytes = get_adapter_asset_snapshot(ref_audio, recording=True)
            except FileNotFoundError:
                print(f"Warning: Reference audio not found for '{speaker}': {get_safe_file_name(ref_audio)}")
                apply_tts_failure(f"Reference audio not found for '{speaker}': {ref_audio}", "missing_asset",
                                  "Restore the clone reference audio before retrying.")
                return False

            client, lock = self._external_endpoint(endpoint)

            # Gradio uploads lazily. Keep captured bytes private until predict
            # exits, so renaming or replacing the source cannot change input.
            with lock:
                if cancelled and cancelled.is_set():
                    return False
                with tempfile.TemporaryDirectory(prefix="external_clone_ref_") as directory:
                    reference_path = os.path.join(directory, os.path.basename(ref_audio))
                    with open(reference_path, "wb") as handle:
                        handle.write(reference_bytes)
                    if cancelled and cancelled.is_set():
                        return False
                    with measure_tts_stage_time("external_request"):
                        result = client.predict_compatible(
                            handle_file(reference_path),
                            ref_text,
                            text,
                            self._language,
                            False,       # use_xvector_only
                            "1.7B",
                            200,         # max_chunk_chars
                            0,           # chunk_gap
                            seed,
                            speaker=speaker,
                            instruct=instruct,
                            character_style=character_style,
                            api_name="/generate_voice_clone"
                        )

                success = self._save_external_prediction(result, output_path, cancelled, text)
                if success:
                    capture_speech_input(output_path, text, self._language, 'external_clone_api')
                return success

        except Exception as e:
            print(f"Error generating clone voice for '{speaker}': {get_exception_evidence(e)}")
            apply_tts_failure(e)
            return False

    def _sequential_ensemble(self, chunks, row_voices, output_dir, batch_seed=-1):
        """Render ensemble chunks one at a time (each needs several voices)."""
        results = {"completed": [], "failed": []}

        for chunk in chunks:
            idx = chunk["index"]
            try:
                success, _, _ = self._generate_prepared_batch_parent(
                    chunk, row_voices[idx], output_dir, batch_seed)
                if success:
                    results["completed"].append(idx)
                else:
                    results["failed"].append((idx, "Ensemble generation failed"))
            except Exception as e:
                results["failed"].append((idx, str(e)))

        return results

    def _external_batch(self, chunks, voice_config, output_dir, kind, batch_seed=-1):
        """External-mode batch submits up to `parallel_workers` lines per
        pool endpoint. Each worker serializes requests through its client
        lock, with deadlines measured from submission. Same keys as local
        batches, except peak_vram_gb is None: external synthesis has no local
        VRAM reading to report.

        One engine pool serves all calls. SDK I/O runs in cached owned clients
        and is stopped at the request deadline; queued cancellation removes work
        without adding application threads or publishing late audio."""
        from concurrent.futures import TimeoutError as FutureTimeout
        import time
        results = {"completed": [], "failed": [], "peak_vram_gb": None}
        if not chunks or is_audio_generation_cancelled():
            return results
        generate = {
            "custom": lambda c, out, ep, cancelled: self._external_generate_custom(
                c.get("text", ""), c.get("instruct", ""), c.get("speaker", ""), get_batch_voice_config(voice_config, c.get("speaker", ""), c["index"], batch_seed), out,
                endpoint=ep, cancelled=cancelled),
            "clone": lambda c, out, ep, cancelled: self._external_generate_clone(
                c.get("text", ""), c.get("speaker", ""), get_batch_voice_config(voice_config, c.get("speaker", ""), c["index"], batch_seed), out,
                endpoint=ep, cancelled=cancelled, instruct_text=c.get("instruct", "")),
        }[kind]
        futures = {}
        capture_inputs = is_speech_input_capture_active()

        remove_staging_audio = _remove_staging_audio

        def cancel_pending():
            for pending in futures.values():
                pending[1].set()
            for pending in futures.values():
                pending[0].cancel()
                remove_staging_audio(pending[2])

        def render_to_staging(chunk, staging_path, endpoint, cancelled, deadline):
            try:
                if cancelled.is_set() or time.monotonic() >= deadline:
                    return False, time.monotonic(), None
                with (ensure_external_request_control(deadline, cancelled),
                      ensure_speech_input_capture(capture_inputs)):
                    success = generate(chunk, staging_path, endpoint, cancelled)
                    proof = get_captured_speech_input(staging_path) if success else None
                    return success, time.monotonic(), proof
            finally:
                if cancelled.is_set():
                    remove_staging_audio(staging_path)

        try:
            for chunk in chunks:
                if is_audio_generation_cancelled():
                    cancel_pending()
                    return results
                idx = chunk["index"]
                output_path = get_synthesis_batch_output_path(output_dir, idx)
                staging_path = f"{output_path}.pending.{uuid.uuid4().hex}"
                cancelled = threading.Event()
                deadline = time.monotonic() + self._external_timeout
                future = self._submit_external(render_to_staging, cancelled, chunk, staging_path,
                                               self._next_external_url(), cancelled, deadline)
                futures[idx] = (future, cancelled, staging_path, output_path, deadline)
            for idx, (future, cancelled, staging_path, output_path, deadline) in futures.items():
                try:
                    while True:
                        if is_audio_generation_cancelled():
                            cancel_pending()
                            return results
                        try:
                            success, finished_at, speech_input = future.result(
                                timeout=min(.1, max(0, deadline - time.monotonic())))
                            break
                        except FutureTimeout:
                            if future.done():
                                error = future.exception()
                                if error is not None:
                                    raise error
                            if time.monotonic() >= deadline:
                                raise
                    if is_audio_generation_cancelled():
                        cancel_pending()
                        return results
                    if finished_at > deadline:
                        raise FutureTimeout()
                except FutureTimeout:
                    cancelled.set()
                    future.cancel()
                    cleanup_error = remove_staging_audio(staging_path)
                    message = f"external TTS timed out after {self._external_timeout}s"
                    if cleanup_error:
                        message += f"; {cleanup_error}"
                    results["failed"].append((idx, message))
                    continue
                except Exception as e:                              # noqa: BLE001
                    cancelled.set()
                    cleanup_error = remove_staging_audio(staging_path)
                    message = str(e) or type(e).__name__
                    if cleanup_error:
                        message += f"; {cleanup_error}"
                    results["failed"].append((idx, message))
                    continue
                if success and os.path.exists(staging_path):
                    if publish_audio_output(staging_path, output_path, cancelled):
                        promote_speech_input(speech_input, output_path)
                        results["completed"].append(idx)
                    else:
                        cleanup_error = remove_staging_audio(staging_path)
                        message = "external TTS cancelled before publication"
                        if cleanup_error:
                            message += f"; {cleanup_error}"
                        results["failed"].append((idx, message))
                else:
                    cleanup_error = remove_staging_audio(staging_path)
                    message = f"{kind} voice generation failed"
                    if cleanup_error:
                        message += f"; {cleanup_error}"
                    results["failed"].append((idx, message))
        except BaseException:
            cancel_pending()
            raise
        return results

    # ── Utility ──────────────────────────────────────────────────

    @staticmethod
    @measure_tts_stage("audio_validation_save")
    def _save_wav(audio_array, sample_rate, output_path):
        """Save a numpy audio array as a WAV file, and verify it is one.

        EVERY generation path funnels through here - lora, clone, custom,
        design, and all three batch variants - which is why the check belongs
        at this single point rather than in seven callers that would drift.

        WHY VALIDATE AT ALL. `project.py` already validates when assembling
        chunks into an export, while this layer, which CREATES the audio, only
        called sf.write and returned. That asymmetry is worse than no checking:
        a guard in the assembly layer makes the pipeline look protected while
        the layer that can actually produce a bad file does not look at it.

        The failure this catches is not hypothetical. Truncating a real
        195,884-byte render to 5,000 bytes still DECODES - libsndfile returns
        whatever frames are present rather than raising - so a run killed
        mid-write, or a disk that fills, yields a short, valid, wrong file.
        Existence and size both pass on it.

        Raises GeneratedAudioError rather than returning False. The callers
        already treat exceptions as failure, and a returned flag is what six
        experiment harnesses ignored.
        """
        from audio_validation import save_generated_wav
        result = save_generated_wav(audio_array, sample_rate, output_path,
                                    f"TTS generation to {os.path.basename(output_path)}")
        record_tts_audio(output_path)
        return result


# Immutable references qualify the native recovery serving path. A public or
# internal override remains an ordinary temporary renderer.
_RAW_RECOVERY_METHODS = {name: getattr(TTSEngine, name) for name in (
    'generate_voice_result', 'generate_voice', '_dispatch_prepared_voice', '_generate_voice_prepared',
    'generate_custom_voice', '_generate_custom_voice_prepared', '_render_synthesis_windows',
    '_get_synthesis_window_plan', '_generate_prepared_batch_parent', '_local_generate_custom',
    'get_voice_backend', 'get_synthesis_recovery_policy', 'get_model_settings', 'generate_batch',
    '_init_local_custom', '_load_model', '_load_model_attempt', '_release_inactive_models_after_oom',
    '_release_inactive_local_models', '_release_local_model_families', '_release_local_model_family',
    '_clear_gpu_cache', '_resolve_local_model_path', '_resolve_device', '_save_wav')}
_RAW_RECOVERY_MODEL_IDS = dict(TTSEngine._LOCAL_MODEL_IDS)
_RAW_RECOVERY_ALLOCATION_FAILURE = device_utils.is_allocation_failure
from gpu_stats import OOM_MARKERS as _RAW_RECOVERY_ALLOCATION_MARKERS
_RAW_RECOVERY_FUNCTIONS = {name: globals()[name] for name in (
    'get_custom_voice_request', 'get_clone_voice_request', 'get_lora_voice_request',
    'anchored_instruct', 'get_memory_bounded_codec_decode')}


# Capture native wrappers once so class/instance replacements take the fallback.
_RAW_CUSTOM_VOICE = TTSEngine.generate_custom_voice
_RAW_CLONE_VOICE = TTSEngine.generate_clone_voice
_RAW_LORA_VOICE = TTSEngine.generate_lora_voice
_RAW_DESIGN_VOICE = TTSEngine.generate_design_voice
_RAW_ENSEMBLE_VOICE = TTSEngine.generate_ensemble_voice
_RAW_GENERATE_VOICE = TTSEngine.generate_voice
_RAW_SAVE_BATCH_WAVEFORMS = TTSEngine.save_batch_waveforms
_RAW_BATCH_WORKSPACE_METHODS = {name: getattr(TTSEngine, name) for name in (
    '_local_batch_custom', 'save_batch_waveforms', 'save_submitted_batch_waveforms')}

# Per-category writer identities. Registration is refused when any participating
# method was replaced, so an overridden provider keeps its old lifetime.
_RAW_COMMON_SINGLE_METHODS = {name: getattr(TTSEngine, name) for name in (
    'generate_voice_result', 'generate_voice', '_dispatch_prepared_voice',
    '_generate_voice_prepared', '_render_synthesis_windows',
    '_get_synthesis_window_plan', '_save_wav', 'get_voice_backend')}

_RAW_CLONE_METHODS = {**_RAW_COMMON_SINGLE_METHODS, **{
    name: getattr(TTSEngine, name) for name in (
        'generate_clone_voice', '_generate_clone_voice_prepared',
        '_local_generate_clone', '_init_local_clone', '_get_clone_prompt',
        '_prepare_clone_prompt')}}

_RAW_DESIGN_METHODS = {**_RAW_COMMON_SINGLE_METHODS, **{
    name: getattr(TTSEngine, name) for name in (
        'generate_design_voice', '_generate_design_voice_prepared',
        'generate_voice_design', '_init_local_design')}}

_RAW_LORA_METHODS = {**_RAW_COMMON_SINGLE_METHODS, **{
    name: getattr(TTSEngine, name) for name in (
        'generate_lora_voice', '_generate_lora_voice_prepared',
        '_ensure_local_lora_generation', '_init_local_lora', '_ensure_lora_prompt')}}

_RAW_ENSEMBLE_METHODS = {**_RAW_COMMON_SINGLE_METHODS, **{
    name: getattr(TTSEngine, name) for name in (
        'generate_ensemble_voice', '_generate_ensemble_voice_prepared',
        '_get_ensemble_members')}}

_RAW_CLONE_BATCH_METHODS = {name: getattr(TTSEngine, name) for name in (
    '_local_batch_clone', 'save_batch_waveforms', 'save_submitted_batch_waveforms',
    'generate_batch', '_generate_prepared_batch_parent')}
_RAW_LORA_BATCH_METHODS = {name: getattr(TTSEngine, name) for name in (
    '_local_batch_lora', 'save_batch_waveforms', 'save_submitted_batch_waveforms',
    'generate_batch', '_generate_prepared_batch_parent')}
_RAW_DESIGN_BATCH_METHODS = {name: getattr(TTSEngine, name) for name in (
    'generate_batch', 'generate_design_voice', '_generate_design_voice_prepared',
    '_generate_prepared_batch_parent')}
_RAW_ENSEMBLE_BATCH_METHODS = {name: getattr(TTSEngine, name) for name in (
    'generate_batch', '_sequential_ensemble', '_dispatch_prepared_voice',
    'generate_ensemble_voice', '_generate_ensemble_voice_prepared',
    '_generate_prepared_batch_parent')}
_RAW_MIX_TO_UNISON = mix_to_unison


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
