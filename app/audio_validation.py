"""Shared integrity validation with optional generated-speech admission."""
import os
import contextlib
import hashlib
import io
import logging
import tempfile
from pathlib import Path
import stat
import struct
import time
import unicodedata
import uuid
from direct_path_admission import is_plain_path
from utils import file_lock
from export_file_io import replace_export_output


class GeneratedAudioError(RuntimeError):
    """Generated output failed structural, sample, or speech validation."""


class GeneratedAudioCancelled(GeneratedAudioError):
    """Optional validation cancellation, kept distinct from bad audio."""


def is_audio_file_present(path, resolve_path):
    """Read nonempty file presence through the project's confined-path resolver.

    This is a UI fact, not decoding or generated-audio validation.
    """
    try:
        file = Path(resolve_path(path))
        return file.is_file() and file.stat().st_size > 0
    except (OSError, ValueError, TypeError):
        return False


def validate_finite_audio_values(values, context="audio measurement"):
    """Reject non-finite PCM or metrics without substituting plausible values."""
    import numpy as np
    try:
        finite = bool(np.isfinite(values).all())
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} contains invalid numeric values") from error
    if not finite:
        raise ValueError(f"{context} contains non-finite values")



def get_audio_lock_target(path):
    """Bound lock metadata and keep unique staging files free of sidecars."""
    absolute = os.path.abspath(os.fspath(path))
    canonical = os.path.normcase(os.path.join(os.path.realpath(os.path.dirname(absolute)), os.path.basename(absolute)))
    digest = hashlib.sha256(os.fsencode(canonical)).hexdigest()
    stripe = int(digest[:8], 16) % 4096
    uid = os.getuid() if hasattr(os, 'getuid') else 'user'
    return Path(tempfile.gettempdir()) / f'alexandria-audio-locks-{uid}-v1' / f'{stripe:04x}'


@contextlib.contextmanager
def ensure_audio_output(path):
    """Hold a shared kernel lock only around output-file operations."""
    target = get_audio_lock_target(path)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with file_lock(target):
        yield


def _remove_stale_audio_locked(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def remove_stale_audio(path):
    """Remove an earlier output under the same admission as publication."""
    with ensure_audio_output(path):
        _remove_stale_audio_locked(path)


def _get_wav_destination(path, context):
    if not is_plain_path(path):
        raise GeneratedAudioError(f"{context} requires a direct output path")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise GeneratedAudioError(f"{context} requires a regular output file")
    return info


class _WavWriteStream(io.FileIO):
    """Keep filesystem errors from crossing SoundFile's C callbacks."""

    pending_error: OSError | KeyboardInterrupt | None = None

    def _run_callback(self, operation, failure, *args):
        if self.pending_error is not None:
            return failure
        try:
            return operation(*args)
        except (OSError, KeyboardInterrupt) as error:
            # CFFI would swallow even a KeyboardInterrupt. Re-raise it after sf.write.
            self.pending_error = error
            return failure

    def seek(self, pos, whence=os.SEEK_SET):
        return self._run_callback(super().seek, -1, pos, whence)

    def tell(self):
        return self._run_callback(super().tell, -1)

    def write(self, data):
        remaining = memoryview(data)
        while remaining:
            count = self._run_callback(os.write, 0, self.fileno(), remaining)
            if not count:
                break
            remaining = remaining[count:]
        return len(data) - len(remaining)


def save_generated_wav(values, sample_rate, path, context="audio generation"):
    """Publish only a complete, validated WAV under the output lock."""
    import numpy as np
    import soundfile as sf
    values = np.asarray(values)
    if values.ndim not in (1, 2) or (values.ndim == 2 and values.shape[1] not in (1, 2)):
        raise GeneratedAudioError(f"{context} requires mono samples or frames by one or two channels")
    if not len(values):
        raise GeneratedAudioError(f"{context} wrote no audio frames (0 frames @ {sample_rate} Hz)")
    try:
        validate_finite_audio_values(values, context)
    except ValueError as error:
        raise GeneratedAudioError(str(error)) from error
    # Floating samples use normalized PCM. Integer PCM has its own range.
    if values.dtype.kind == "f" and (values.min() < -1.0 or values.max() > 1.0):
        raise GeneratedAudioError(f"{context} contains samples outside the PCM range [-1, 1]")

    with ensure_audio_output(path):
        # Project roots can be aliases. Resolve the directory once, never the output itself.
        requested = Path(path)
        if os.path.basename(path) in ("", ".", "..") or requested.parent.is_symlink():
            raise GeneratedAudioError(f"{context} requires a direct output path")
        destination = requested.parent.resolve(strict=True) / requested.name
        prior = _get_wav_destination(destination, context)
        # Synthesis workspace recovery recognizes <window>.wav.pending.<uuid>.
        # Bound the prefix even for four-byte characters in long user filenames.
        staged = destination.with_name(f"{destination.name[:48]}.pending.{uuid.uuid4().hex}")
        stream = _WavWriteStream(staged, "x+b")
        created = None
        try:
            with stream:
                descriptor = stream.fileno()
                created = os.fstat(descriptor)
                # Empty render slots come from mkstemp. Let the umask set their WAV mode.
                if prior is not None and prior.st_size and hasattr(os, "fchmod"):
                    mode = stat.S_IMODE(prior.st_mode) & 0o777
                    if mode != stat.S_IMODE(created.st_mode):
                        os.fchmod(descriptor, mode)
                try:
                    sf.write(stream, values, sample_rate, format="WAV")
                except (sf.SoundFileError, AssertionError) as error:
                    if stream.pending_error is not None:
                        raise stream.pending_error from error
                    raise
                if stream.pending_error is not None:
                    raise stream.pending_error
                os.fsync(descriptor)
            written = staged.lstat()
            if not os.path.samestat(created, written):
                raise GeneratedAudioError(f"{context} staged WAV changed before validation")
            validate_generated_audio(staged, context, expected_frames=len(values))
            for attempt in range(5):
                _get_wav_destination(destination, context)
                current = staged.lstat()
                if (not os.path.samestat(written, current) or current.st_size != written.st_size
                        or current.st_mtime_ns != written.st_mtime_ns):
                    raise GeneratedAudioError(f"{context} staged WAV changed before publication")
                try:
                    os.replace(staged, destination)
                    return path
                except PermissionError as error:
                    if attempt == 4 or getattr(error, "winerror", None) not in (5, 32):
                        raise
                    time.sleep(0.05 * (2 ** attempt))
        except BaseException:
            try:
                if created is None or os.path.samestat(created, staged.lstat()):
                    staged.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                logging.getLogger(__name__).warning(
                    "Could not remove staged WAV (%s, errno %s).",
                    type(cleanup_error).__name__, cleanup_error.errno)
            raise


def publish_audio_output(staging_path, output_path, cancelled=None, *, cancel_check=None,
                         source_dir_fd=None, source_fd=None, source_version=None, destination_dir_fd=None):
    """Publish a validated private file without racing stale-output cleanup.

    ``cancelled`` is the legacy Event API used by external-engine writers. Its
    state must be honored at every recheck, including the Windows fallback that
    runs after blocking identity reads, not only on entry.
    """
    def is_cancelled():
        # Revalidate the bound owner first: it is the last potentially blocking
        # acquisition, so an independent Event/caller/deadline stop arriving
        # while the writer waits on it is observed by the checks below (F05).
        # The reverse order lost such a stop because it was sampled before the
        # wait. A bound task owner is an independent authority from the
        # backend's request-local Event. Production writers that pass only an
        # Event (and conversion paths that pass neither) must still refuse
        # after an acknowledged audio-task cancellation (R8).
        from audio_generation_owner import (AudioGenerationCancelled,
                                            ensure_audio_generation_commit_active,
                                            get_audio_generation_owner)
        if get_audio_generation_owner() is not None:
            try:
                ensure_audio_generation_commit_active()
            except AudioGenerationCancelled:
                return True
        if cancelled is not None and cancelled.is_set():
            return True
        if cancel_check is not None and cancel_check():
            return True
        return False

    with ensure_audio_output(output_path):
        if is_cancelled():
            return False
        if any(value is not None for value in (source_dir_fd, source_fd, source_version, destination_dir_fd)):
            from synthesis_workspace import _RAW_ENCODING_CHECKS
            if (any(type(fd) is not int or fd < 0 for fd in (source_dir_fd, source_fd, destination_dir_fd))
                    or type(source_version) is not tuple or len(source_version) != 8
                    or any(type(value) is not int for value in source_version)
                    or not isinstance(staging_path, str) or staging_path in ('', '.', '..')
                    or os.path.basename(staging_path) != staging_path):
                raise ValueError('Invalid registered publication source')
            _RAW_ENCODING_CHECKS[0](source_dir_fd, staging_path, source_fd, source_version)
            name = os.path.basename(output_path)
            if not name or name in ('.', '..'):
                raise ValueError('Invalid registered publication destination')
            # The descriptor checks above can block; repeat the ownership
            # check immediately before the only destructive call.
            if is_cancelled():
                return False
            os.replace(staging_path, name, src_dir_fd=source_dir_fd, dst_dir_fd=destination_dir_fd)
            _RAW_ENCODING_CHECKS[1](name, source_fd, source_version, destination_dir_fd)
        else:
            if replace_export_output(staging_path, output_path, cancel_check=is_cancelled) is False:
                return False
        return True


_RAW_PUBLISH_AUDIO_OUTPUT = publish_audio_output


def _count_speech_units(text):
    """Count spoken letters/digits for both duration bounds.

    Han, kana and Hangul count as four units so compact scripts do not inherit
    an English character-rate assumption. Shared deliberately: the minimum and
    maximum must weigh the same text identically.
    """
    units = 0
    for char in unicodedata.normalize("NFC", text):
        # Halfwidth voicing marks and both Hangul filler widths pass isalnum()
        # but add no spoken sound. The long-vowel mark (ｰ) still counts.
        if not char.isalnum() or char in "\uff9e\uff9f\uffa0\u3164":
            continue
        name = unicodedata.name(char, "").removeprefix("HALFWIDTH ")
        units += 4 if name.startswith(("CJK", "HIRAGANA", "KATAKANA", "HANGUL")) else 1
    return units


def get_minimum_speech_duration(text):
    """Reject only gross duration failures, leaving short utterances unrestricted.

    Eighty letters/digits per second is a deliberately generous ceiling, not a
    speaking-rate quality score. Count Han, kana and Hangul as four units so
    compact scripts do not inherit an English character-rate assumption.
    """
    units = _count_speech_units(text)
    return units / 80 if units >= 80 else 0


MAXIMUM_SPEECH_ALLOWANCE_SECONDS = 10.0
MAXIMUM_SECONDS_PER_SPEECH_UNIT = 0.6


def get_maximum_speech_duration(text, extra_seconds=0):
    """Reject only gross duration failures, leaving long real takes unrestricted.

    A fixed allowance covers short lines, opening/closing silence and text
    whose spoken form is longer than its characters (digits, symbols, acronyms).
    The per-unit rate is about three times the steepest measured clean seconds-
    per-unit slope, leaving every verified real take under the limit with room
    to spare. Seam silence that an internal window join has already added to
    the audio is passed as ``extra_seconds`` by those callers; nothing else may
    widen it. With windows off, a runaway that reaches the model's generation
    cap is caught only up to 256 units at the default cap; longer capped takes
    remain #1520.
    """
    return (MAXIMUM_SPEECH_ALLOWANCE_SECONDS
            + MAXIMUM_SECONDS_PER_SPEECH_UNIT * _count_speech_units(text)
            + extra_seconds)


def validate_wav_container(stream, context="audio generation", *, cancel_check=None):
    """Check conventional RIFF/WAVE extents on the caller's open descriptor.

    Decoders can clamp both reported and decoded frames to the physical bytes.
    This validates declared subchunks independently, preserving the stream offset.
    Non-WAV formats and the legacy wrapped-length large-WAV path retain their
    existing full-decoder validation; this does not certify RF64 declarations.
    """
    position = stream.tell()
    try:
        stream.seek(0)
        head = stream.read(12)
        if len(head) != 12 or head[:4] != b"RIFF" or head[8:] != b"WAVE":
            return
        size = os.fstat(stream.fileno()).st_size
        extent = struct.unpack("<I", head[4:8])[0] + 8
        if size < extent:
            raise GeneratedAudioError(f"{context} wrote truncated audio: header declares {extent} bytes, file is {size} ({extent - size} missing)")
        # Existing RIFF writers can wrap their 32-bit lengths above 4 GiB. Keep
        # that compatibility, without claiming conventional subchunk proof there.
        if size >= 2**32:
            return
        offset, count = 12, 0
        found = set()
        while offset < extent:
            if cancel_check is not None and cancel_check():
                raise GeneratedAudioCancelled(f"{context} validation cancelled")
            if count >= 65536:
                raise GeneratedAudioError(f"{context} WAV contains too many subchunks to validate")
            if offset + 8 > extent:
                raise GeneratedAudioError(f"{context} wrote truncated WAV subchunk header")
            stream.seek(offset)
            chunk = stream.read(8)
            if len(chunk) != 8:
                raise GeneratedAudioError(f"{context} wrote truncated WAV subchunk header")
            length = struct.unpack("<I", chunk[4:])[0]
            end = offset + 8 + length
            padded = end + (length & 1)
            # Python's wave writer historically omits the final pad for odd
            # PCM_U8 data. Admit only that terminal, physically complete case;
            # metadata and any following chunk still require their padding.
            terminal_data = chunk[:4] == b"data" and end == extent == size
            if end > extent or padded > extent and not terminal_data:
                raise GeneratedAudioError(f"{context} wrote truncated WAV subchunk payload or padding")
            if chunk[:4] in (b"fmt ", b"data"):
                found.add(chunk[:4])
            offset = end if terminal_data else padded
            count += 1
        if offset != extent or found != {b"fmt ", b"data"}:
            raise GeneratedAudioError(f"{context} WAV does not contain format and data inside its RIFF extent")
    finally:
        stream.seek(position)


def validate_generated_audio(path, context="audio generation", *, expected_text=None, cancel_check=None,
                            extra_audio_seconds=0, expected_frames=None):
    """Validate all frames, optionally polling a cancellation predicate per block."""
    def check():
        if cancel_check is not None and cancel_check():
            raise GeneratedAudioCancelled(f"{context} validation cancelled")
    check()
    if not os.path.exists(path):
        raise GeneratedAudioError(f"{context} wrote no file: {path}")
    size = os.path.getsize(path)
    if size == 0:
        raise GeneratedAudioError(f"{context} wrote an empty file: {path}")

    try:
        import soundfile as sf
        info = sf.info(path)
        frames, rate = info.frames, info.samplerate
        # Reading the entire stream exercises decoding beyond the header.
        decoded_frames = 0
        peak = 0.0
        with sf.SoundFile(path) as audio:
            while True:
                check()
                block = audio.read(65536)
                if not len(block):
                    break
                try:
                    validate_finite_audio_values(block, context)
                except ValueError as error:
                    # It decoded; its samples are the fault. Say so rather
                    # than report it below as undecodable.
                    raise GeneratedAudioError(str(error)) from error
                if expected_text is not None:
                    import numpy as np
                    peak = max(peak, float(np.max(np.abs(block))))
                decoded_frames += len(block)
    except GeneratedAudioError:  # includes cancellation; already names its fault
        raise
    except Exception as exc:  # noqa: BLE001
        raise GeneratedAudioError(
            f"{context} wrote undecodable audio: {type(exc).__name__}: "
            f"{str(exc)[:120]}") from exc
    check()
    if not frames or not rate:
        raise GeneratedAudioError(
            f"{context} wrote no audio frames ({frames} frames @ {rate} Hz)")

    if decoded_frames != frames:
        raise GeneratedAudioError(
            f"{context} wrote incomplete audio: frame count header declares "
            f"{frames}, decoded {decoded_frames}")
    if expected_frames is not None and decoded_frames != expected_frames:
        raise GeneratedAudioError(
            f"{context} wrote {decoded_frames} frames, expected {expected_frames}")

    if expected_text is not None:
        if peak < 1e-5:
            raise GeneratedAudioError(f"{context} returned effectively silent speech")
        minimum = get_minimum_speech_duration(expected_text)
        if frames / rate < minimum:
            raise GeneratedAudioError(
                f"{context} returned speech too short for the requested text "
                f"({frames / rate:.3f}s; minimum {minimum:.3f}s)")
        maximum = get_maximum_speech_duration(expected_text, extra_audio_seconds)
        if frames / rate > maximum:
            raise GeneratedAudioError(
                f"{context} returned speech too long for the requested text "
                f"({frames / rate:.3f}s; maximum {maximum:.3f}s)")

    with open(path, "rb") as handle:
        validate_wav_container(handle, context, cancel_check=cancel_check)
    return path


from loaded_module_code import save_loaded_module_code as _save_loaded_module_code
_LOADED_RECOVERY_CODE_SHA256 = _save_loaded_module_code()
