"""One locked write path for the active voice configuration."""

from json_depth import STATE_MAX_JSON_DEPTH, is_json_depth_exceeded, loads_bounded
import json
import os
import shutil
import hashlib
from pathlib import Path

from utils import atomic_json_write, file_lock

# A review or a new script reads no more than this from voice_config.json, so no save may write more (#4600, #4663).
MAX_VOICE_CONFIG_BYTES = 16 * 1024**2


class InvalidVoiceConfigError(ValueError):
    """The saved voice document cannot be decoded as an object."""


class VoiceConfigReadError(OSError):
    """The saved voice document could not be read."""


class VoiceConfigTooLargeError(ValueError):
    """The changed voice document would be too large to read again."""


class _CompactJSONEncoder(json.JSONEncoder):
    """For `atomic_json_write`, which asks every encoder for indents."""

    def __init__(self, **options):
        options.update(indent=None, separators=(",", ":"))
        super().__init__(**options)


def _get_encoded_voices(config, limit, newline, *, is_compact, allow_nan=False):
    """-> the JSON bytes, or None as soon as they pass `limit`. Indents can turn 1 MiB of deep lists into 80 MiB."""
    encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=allow_nan, indent=None if is_compact else 2,
                               separators=(",", ":") if is_compact else None)
    payload = bytearray()
    for piece in encoder.iterencode(config):
        payload += piece.replace("\n", newline).encode("utf-8")
        if len(payload) > limit:
            return None
    return bytes(payload)


def get_voice_config_bytes(config, limit=MAX_VOICE_CONFIG_BYTES):
    """-> indented JSON, or compact JSON if only that fits in `limit` bytes. Refuse if neither does."""
    for is_compact in (False, True):
        payload = _get_encoded_voices(config, limit, "\n", is_compact=is_compact)
        if payload is not None:
            return payload
    raise VoiceConfigTooLargeError(f"The voice configuration would be larger than {limit} bytes")


def get_voice_config_write_options(config, path, *, needs_indents=False):
    """-> the extra arguments for `atomic_json_write`: none, or a compact `encoder` if `config` fits only with that.

    A file that is too large already can still be saved while the app can read it, so the user can make it smaller.
    `needs_indents` is for `atomic_json_write_pair`, which has no encoder."""
    from project_scope_files import MAX_SCOPE_METADATA_BYTES
    if _get_encoded_voices(config, MAX_VOICE_CONFIG_BYTES, os.linesep, is_compact=False, allow_nan=True) is not None:
        return {}
    try:
        is_already_too_large = os.path.getsize(path) > MAX_VOICE_CONFIG_BYTES
    except OSError:
        is_already_too_large = False
    limit = MAX_SCOPE_METADATA_BYTES if is_already_too_large else MAX_VOICE_CONFIG_BYTES
    if _get_encoded_voices(config, limit, os.linesep, is_compact=not needs_indents, allow_nan=True) is None:
        raise VoiceConfigTooLargeError(
            f"The voices were not saved, because their file would be larger than {limit // 1024**2} MiB and the app could "
            "not read it again. Remove saved voices or long notes that you no longer need, then try again.")
    return {} if needs_indents else {"encoder": _CompactJSONEncoder}


def read_voice_config(path):
    """Read a bounded, regular voice file; only a missing directory entry is empty."""
    from project_scope_files import capture_scope_file
    path = Path(os.path.abspath(path))
    try:
        proof, raw = capture_scope_file(path.parent, path.name, include_bytes=True)
    except (ValueError, OSError) as exc:
        raise VoiceConfigReadError("Voice config could not be read") from exc
    if not proof["exists"]:
        return {}
    try:
        current = loads_bounded(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise InvalidVoiceConfigError("Voice config could not be decoded") from exc
    if not isinstance(current, dict):
        raise InvalidVoiceConfigError("Voice config must be a JSON object")
    return current


def apply_voice_config_update(path, transform, expected=None, backup_path=None, expected_revision=None,
                              *, publish=None):
    """Read, transform, and atomically save a voice config under its file lock.

    ``transform`` receives the current dict and returns a new dict. A CLI
    repair can pass its reported snapshot as ``expected`` so an intervening
    UI save is rejected instead of overwritten. A paired-file publisher may
    replace the default atomic write; the caller must hold its companion lock.
    """
    with file_lock(path):
        current = read_voice_config(path)
        if expected_revision is not None:
            try:
                current_revision = get_voice_config_revision(current)
            except (ValueError, RecursionError) as exc:
                raise InvalidVoiceConfigError("Voice config has an invalid revision") from exc
            if current_revision != expected_revision:
                raise VoiceConfigConflict("Voice configuration changed; reload it before saving")
        if expected is not None and current != expected:
            raise RuntimeError("Voice config changed since the repair report; rerun the report")
        updated = transform(current)
        if not isinstance(updated, dict):
            raise ValueError("Voice config update must return a JSON object")
        # Validate the FINAL proposed map BEFORE any commit with the
        # one storable validator: the stored encoding itself (indent=2,
        # finite only), not just the compact revision digest. A
        # nonfinite or unserializable map is a no-write 400-class
        # refusal here, never an after-write 400 with the bad bytes
        # already persisted.
        ensure_voice_config_storable(updated, path)
        if backup_path:
            if os.path.lexists(backup_path):
                raise FileExistsError(f"Voice config backup already exists: {backup_path}")
            shutil.copy2(path, backup_path)
        if publish is None:
            atomic_json_write(updated, path, allow_nonatomic_fallback=False, **get_voice_config_write_options(updated, path))
        else:
            publish(updated, path)
        return updated



class VoiceConfigConflict(RuntimeError):
    """A guarded save was based on a stale book or voice snapshot."""


_MAX_VOICE_CONFIG_DEPTH = STATE_MAX_JSON_DEPTH
_json_nesting_exceeds = is_json_depth_exceeded


def is_voice_config_depth_exceeded(config):
    """Whether a voice map nests beyond the one shared depth bound.

    The single iterative rule used by BOTH the structured read boundary
    (``get_book_snapshot``) and the pre-write validator below: refusal
    must not depend on how deep the runtime's JSON decoder/encoder
    happens to recurse (Python 3.12 parses nesting that 3.10 rejects in
    ``json.loads`` itself, leaving the response encoder to fail outside
    the route's error mapping). Pure iteration, no serialization.
    """
    return _json_nesting_exceeds(config, _MAX_VOICE_CONFIG_DEPTH)


def ensure_voice_config_storable(config, path=None):
    """Refuse a final map the actual storage encoding cannot write.

    Preserve BOTH guarantees before any invalidation, backup or write:
    (1) the canonical revision validation - sort_keys (mixed-type keys
    refuse) and UTF-8 encoding (unpaired surrogates refuse, which a
    bare json.dumps str would accept); and (2) actual stored-encoding
    readiness - ``atomic_json_write`` uses ``json.dump(indent=2)``,
    whose encoder on some runtimes raises RecursionError for nesting
    where the compact revision encoder succeeds. An explicit bounded
    depth check runs first and iteratively, so refusal near the
    recursion ceiling does not depend on how many frames the caller
    already holds (preflight and actual dump could otherwise differ).
    Legitimate voice maps nest only a handful of levels; 100 leaves a
    wide reserve below every runtime's ceiling.

    With the ``path`` that it replaces, a map must also be small enough to
    be read again (#4663).
    """
    if is_voice_config_depth_exceeded(config):
        raise ValueError("Voice configuration values must be finite JSON values")
    try:
        get_voice_config_revision(config)
        json.dumps(config, indent=2, ensure_ascii=False,
                   allow_nan=False).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Voice configuration keys and strings must be valid UTF-8 text") from exc
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError(
            "Voice configuration values must be finite JSON values") from exc
    if path is not None:
        get_voice_config_write_options(config, path)


def get_voice_config_revision(config):
    """Return one canonical revision for every stored voice field."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
