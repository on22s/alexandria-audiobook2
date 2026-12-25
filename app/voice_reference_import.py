"""Gate on voice-reference (clone) imports: normalise, measure, refuse, record.

A clone reference is the whole identity of a cloned voice, and until
2026-09-11 the only check on an upload was its file extension. A silent,
clipped, or 1-second clip cloned fine and produced a bad voice nobody could
explain, and nothing recorded where the audio came from or whether we may use
it. This module does what the Qwen3-TTS reference path actually needs
(24 kHz mono PCM16 WAV, one clean 3-30 s sentence), measures the result, and
turns the measurements into named problems. The route refuses on any problem;
the manifest keeps the measurements and the provenance beside the file.

Thresholds, with the reason each exists:
- MIN_SECONDS 3.0 / MAX_SECONDS 30.0: the engine prompt window; train_lora's
  own reference cap is 30 s, and under 3 s there is not one full sentence.
- MAX_CLIPPING_RATIO 0.01: >1 % of samples at full scale is a clipped
  recording, and the timbre the model copies is the distortion.
- MAX_SILENCE_RATIO 0.5: a clip that is mostly silence tells the model little
  and the ICL prompt is mostly padding.
- MIN_PEAK 0.05: below -26 dBFS peak the clip is effectively empty.
"""
import contextlib
import errno
import hashlib
import io
import math
import os
import stat
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from audio_channels import get_validated_audio_channel_filter
from subprocess_ownership import run_owned_capture
from windows_file_identity import ensure_windows_file_identity

ensure_windows_file_identity()

TARGET_RATE = 24000          # what tts.py writes and reads; see _save_wav
MIN_SECONDS = 3.0
MAX_SECONDS = 30.0
MAX_CLIPPING_RATIO = 0.01
MAX_SILENCE_RATIO = 0.5
MIN_PEAK = 0.05

_REPARSE_POINT_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_NAME_SURROGATE_TAG_BIT = 0x20000000
_SPECIAL_OPEN_ERRNOS = frozenset(
    code
    for code in (
        errno.ELOOP,
        errno.EISDIR,
        getattr(errno, "EMLINK", None),
        getattr(errno, "ENXIO", None),
        getattr(errno, "ENOTDIR", None),
    )
    if code is not None
)


def _is_reparse_point(info: os.stat_result) -> bool:
    """Return True when ``info`` marks a Windows reparse point or name surrogate."""
    reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", _REPARSE_POINT_ATTR)
    file_attrs = getattr(info, "st_file_attributes", 0) or 0
    reparse_tag = getattr(info, "st_reparse_tag", 0) or 0
    return bool((reparse_attr and (file_attrs & reparse_attr)) or (reparse_tag & _NAME_SURROGATE_TAG_BIT))


def _same_stat_identity(before: os.stat_result, after: os.stat_result, *, is_dir: bool = False) -> bool:
    """Return whether two stat results refer to the same filesystem entry.

    Allows Windows cloud drives that report ``st_ino == 0`` when ``st_dev``
    matches (and for regular files, size and timestamps match as well).
    """
    if before.st_dev != after.st_dev or before.st_ino != after.st_ino:
        return False
    if not is_dir and before.st_ino == 0:
        return (
            getattr(before, "st_size", None) == getattr(after, "st_size", None)
            and getattr(before, "st_mtime_ns", None) == getattr(after, "st_mtime_ns", None)
            and getattr(before, "st_ctime_ns", None) == getattr(after, "st_ctime_ns", None)
        )
    return True


def _normalize_file_path(raw_path, *, label: str) -> tuple[str, str, str]:
    """Validate and split a file path without following symlinks."""
    if isinstance(raw_path, (bytes, bytearray)) or not isinstance(raw_path, (str, os.PathLike)):
        raise ValueError(f"{label} path must be a string or path")
    path_str = os.fspath(raw_path)
    if not isinstance(path_str, str) or not path_str or "\x00" in path_str:
        raise ValueError(f"{label} path is invalid")
    if os.path.basename(path_str) in ("", ".", ".."):
        raise ValueError(f"{label} path must refer to a file")
    abs_path = os.path.abspath(path_str)
    parent_dir, name = os.path.split(abs_path)
    if not parent_dir or name in ("", ".", ".."):
        raise ValueError(f"{label} path must refer to a file")
    return abs_path, parent_dir, name


def _validate_destination_parent(parent_dir: str) -> os.stat_result:
    """Ensure the destination parent exists and is a real directory."""
    try:
        info = os.lstat(parent_dir)
    except OSError as exc:
        raise ValueError("destination parent directory is unavailable") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ValueError("destination parent directory must not be a symbolic link")
    if _is_reparse_point(info):
        raise ValueError("destination parent directory must not be a reparse point")
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("destination parent must be a directory")
    return info


def _validate_destination_path(dst_path: str) -> os.stat_result | None:
    """Validate ``dst_path`` if present; refuse links, FIFOs, directories, and reparse points."""
    try:
        info = os.lstat(dst_path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError("destination path could not be inspected") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ValueError("destination must not be a symbolic link")
    if _is_reparse_point(info):
        raise ValueError("destination must not be a reparse point")
    if stat.S_ISDIR(info.st_mode):
        raise ValueError("destination must not be a directory")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("destination must be a regular file")
    if info.st_nlink > 1:
        raise ValueError("destination must not be a hard link")
    return info


def _open_regular_read_stream(abs_path: str, *, label: str):
    """Open a regular file for reading without following symlinks or blocking on FIFOs."""
    before = os.lstat(abs_path)
    if stat.S_ISLNK(before.st_mode):
        raise ValueError(f"{label} must not be a symbolic link")
    if _is_reparse_point(before):
        raise ValueError(f"{label} must not be a reparse point")
    if stat.S_ISDIR(before.st_mode):
        raise ValueError(f"{label} must not be a directory")
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label} must be a regular file")

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOINHERIT", 0)
    )
    try:
        fd = os.open(abs_path, flags)
    except OSError as exc:
        if exc.errno in _SPECIAL_OPEN_ERRNOS:
            raise ValueError(f"{label} must be a regular file") from exc
        raise

    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError(f"{label} must be a regular file")
        if not _same_stat_identity(before, opened, is_dir=False):
            raise ValueError(f"{label} changed while opening")
        stream = os.fdopen(fd, "rb")
        fd = -1
        return stream
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def _validate_regular_input(abs_path: str, *, label: str) -> os.stat_result:
    """Confirm ``abs_path`` is a readable regular file and return its opened stat."""
    with _open_regular_read_stream(abs_path, label=label) as stream:
        return os.fstat(stream.fileno())


def _verify_regular_input_unchanged(abs_path: str, before: os.stat_result, *, label: str) -> None:
    """Confirm ``abs_path`` was not swapped to another entry while decoding."""
    try:
        after = os.lstat(abs_path)
    except OSError as exc:
        raise ValueError(f"{label} changed during decode") from exc
    if (
        stat.S_ISLNK(after.st_mode)
        or _is_reparse_point(after)
        or not stat.S_ISREG(after.st_mode)
        or not _same_stat_identity(before, after, is_dir=False)
    ):
        raise ValueError(f"{label} changed during decode")


def _format_decode_error(exc: Exception) -> str:
    """Format a decode failure without exposing raw host filesystem paths."""
    if isinstance(exc, subprocess.CalledProcessError):
        return f"could not decode audio: decoder exited with status {exc.returncode}"
    if isinstance(exc, subprocess.TimeoutExpired):
        return "could not decode audio: decoder timed out"
    if isinstance(exc, OSError):
        if exc.filename is not None or exc.filename2 is not None:
            detail = exc.strerror or type(exc).__name__
            return f"could not decode audio: {detail}"
        return f"could not decode audio: {exc}"
    return f"could not decode audio: {exc}"


def _format_normalise_error(exc: Exception) -> str:
    """Format a normalisation/export failure without leaking raw host paths."""
    if isinstance(exc, OSError) and (exc.filename is not None or exc.filename2 is not None):
        detail = exc.strerror or type(exc).__name__
        return f"could not normalise audio: {detail}"
    return f"could not normalise audio: {exc}"


def _fsync_parent_dir(parent_dir: str) -> None:
    """Best-effort durability sync on the parent directory on POSIX."""
    if os.name == "nt":
        return
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    dir_fd = -1
    try:
        dir_fd = os.open(parent_dir, flags)
        os.fsync(dir_fd)
    except (OSError, AttributeError):
        return
    finally:
        if dir_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(dir_fd)


def _write_normalized_audio_atomic(
    audio,
    abs_dst: str,
    parent_dir: str,
    parent_before: os.stat_result,
    dst_before: os.stat_result | None,
) -> None:
    """Stage normalized WAV beside ``abs_dst``, fsync, recheck identity, and replace atomically."""
    fd = -1
    tmp_path: str | None = None
    replaced = False
    try:
        try:
            normalized = audio.set_channels(1).set_frame_rate(TARGET_RATE).set_sample_width(2)
            fd, tmp_path = tempfile.mkstemp(
                prefix=".ref_import_",
                suffix=".wav.tmp",
                dir=parent_dir,
            )
            stream = os.fdopen(fd, "wb+")
            fd = -1
            with stream as target:
                normalized.export(target, format="wav")
                target.flush()
                os.fsync(target.fileno())
                tmp_before = os.fstat(target.fileno())
        except Exception as exc:                            # noqa: BLE001
            raise ValueError(_format_normalise_error(exc)) from exc

        parent_after = _validate_destination_parent(parent_dir)
        if not _same_stat_identity(parent_before, parent_after, is_dir=True):
            raise ValueError("destination parent directory changed during normalisation")

        dst_after = _validate_destination_path(abs_dst)
        if dst_before is None:
            if dst_after is not None:
                raise ValueError("destination appeared during normalisation")
        elif dst_after is None or not _same_stat_identity(dst_before, dst_after, is_dir=False):
            raise ValueError("destination changed during normalisation")

        try:
            tmp_after = os.lstat(tmp_path)
        except OSError as exc:
            raise ValueError("staged audio file disappeared before replace") from exc
        if (
            stat.S_ISLNK(tmp_after.st_mode)
            or _is_reparse_point(tmp_after)
            or not stat.S_ISREG(tmp_after.st_mode)
            or tmp_after.st_nlink > 1
            or not _same_stat_identity(tmp_before, tmp_after, is_dir=False)
        ):
            raise ValueError("staged audio file changed before replace")

        try:
            os.replace(tmp_path, abs_dst)
            replaced = True
        except Exception as exc:                            # noqa: BLE001
            raise ValueError(_format_normalise_error(exc)) from exc

        _fsync_parent_dir(parent_dir)
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        if not replaced and tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def normalize_reference_audio(src, dst, channel="mix"):
    """Decode any container (pydub/ffmpeg) and write 24 kHz mono 16-bit WAV.

    Raises ValueError when decoding, normalising, or exporting fails."""
    from pydub import AudioSegment

    abs_src, _, _ = _normalize_file_path(src, label="source audio")
    abs_dst, parent_dir, _ = _normalize_file_path(dst, label="destination")
    parent_before = _validate_destination_parent(parent_dir)
    dst_before = _validate_destination_path(abs_dst)

    try:
        src_before = _validate_regular_input(abs_src, label="source audio")
        # Bound the decoder output itself, including WAV inputs (pydub's WAV
        # fast path ignores duration). Normalize before buffering so channels
        # and input sample rate cannot multiply the PCM allocation.
        channel_args = get_validated_audio_channel_filter(abs_src, channel, run_owned_capture)
        decoded = subprocess.run([
            AudioSegment.converter, "-nostdin", "-v", "error", "-i", abs_src,
            "-map", "0:a:0", "-vn", "-t", str(MAX_SECONDS + 1), *channel_args,
            "-ac", "1", "-ar", str(TARGET_RATE), "-f", "s16le", "pipe:1",
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        _verify_regular_input_unchanged(abs_src, src_before, label="source audio")
        audio = AudioSegment.from_raw(io.BytesIO(decoded.stdout),
                                      sample_width=2, frame_rate=TARGET_RATE, channels=1)
    except ValueError as exc:
        if str(exc).startswith("could not decode audio:"):
            raise
        raise ValueError(f"could not decode audio: {exc}") from exc
    except Exception as exc:                                # noqa: BLE001
        raise ValueError(_format_decode_error(exc)) from exc
    duration = len(decoded.stdout) / (2 * TARGET_RATE)
    if duration > MAX_SECONDS:
        # The bounded prefix proves refusal; metadata is only for the message.
        # Missing or inaccurate metadata can never admit an oversized input.
        duration_label = f"at least {duration:.1f}s"
        try:
            with _open_regular_read_stream(abs_src, label="source audio") as src_stream:
                reported_duration = sf.info(src_stream).duration
            if math.isfinite(reported_duration) and reported_duration >= duration:
                duration_label = f"{reported_duration:.1f}s"
        except Exception:
            pass
        raise ValueError(f"too long: {duration_label} (at most {MAX_SECONDS:.0f}s; trim to one sentence)")

    _write_normalized_audio_atomic(audio, abs_dst, parent_dir, parent_before, dst_before)
    return dst


def measure_reference_audio(path):
    """-> {duration_s, sample_rate, peak, silence_ratio, clipping_ratio, sha256}
    for a normalised WAV. Measurements only; judging them is check_reference_audio."""
    abs_path, _, _ = _normalize_file_path(path, label="reference audio")
    n = silent = clipped = 0
    peak = 0.0
    digest = hashlib.sha256()
    with _open_regular_read_stream(abs_path, label="reference audio") as stream:
        opened = os.fstat(stream.fileno())
        with sf.SoundFile(stream, mode="r", closefd=False) as audio:
            rate = audio.samplerate
            for samples in audio.blocks(blocksize=24000, dtype="float32", always_2d=True):
                mono = samples.mean(axis=1) if samples.shape[1] > 1 else samples[:, 0]
                amplitude = np.abs(mono)
                n += int(mono.size)
                peak = max(peak, float(np.max(amplitude)))
                silent += int(np.count_nonzero(amplitude < 0.001))
                clipped += int(np.count_nonzero(amplitude >= 0.999))
        stream.seek(0)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        after = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(after.st_mode)
            or not _same_stat_identity(opened, after, is_dir=False)
            or after.st_size != opened.st_size
            or after.st_mtime_ns != opened.st_mtime_ns
            or after.st_ctime_ns != opened.st_ctime_ns
        ):
            raise ValueError("reference audio changed during measurement")
    return {
        "duration_s": n / rate if rate else 0.0,
        "sample_rate": int(rate),
        "peak": peak,
        "silence_ratio": silent / n if n else 1.0,
        "clipping_ratio": clipped / n if n else 0.0,
        "sha256": digest.hexdigest(),
    }


def check_reference_audio(measures):
    """-> list of problems (empty = usable). Every violated rule is named, so
    a refusal says what to fix rather than that something is wrong."""
    problems = []
    d = measures["duration_s"]
    if d < MIN_SECONDS:
        problems.append(f"too short: {d:.1f}s (need at least {MIN_SECONDS:.0f}s, one complete sentence)")
    if d > MAX_SECONDS:
        problems.append(f"too long: {d:.1f}s (at most {MAX_SECONDS:.0f}s; trim to one sentence)")
    if measures["peak"] < MIN_PEAK:
        problems.append(f"near-empty audio: peak {measures['peak']:.3f} (below {MIN_PEAK})")
    if measures["clipping_ratio"] > MAX_CLIPPING_RATIO:
        problems.append(f"clipped: {100*measures['clipping_ratio']:.1f}% of samples at full scale")
    if measures["silence_ratio"] > MAX_SILENCE_RATIO:
        problems.append(f"mostly silence: {100*measures['silence_ratio']:.0f}% of samples silent")
    return problems


def _probe_destination_state(dst) -> tuple[os.stat_result | None, os.stat_result | None]:
    """Snapshot parent and destination ``lstat`` state before an import attempt."""
    try:
        abs_dst, parent_dir, _ = _normalize_file_path(dst, label="destination")
    except ValueError:
        return None, None
    try:
        parent_info = os.lstat(parent_dir)
    except OSError:
        parent_info = None
    try:
        dst_info = os.lstat(abs_dst)
    except OSError:
        dst_info = None
    return parent_info, dst_info


def _cleanup_imported_destination(
    dst,
    parent_before: os.stat_result | None,
    dst_before: os.stat_result | None,
    normalized: bool,
) -> None:
    """Remove an orphaned or partial regular ``dst`` without touching links or unrelated files."""
    try:
        abs_dst, parent_dir, _ = _normalize_file_path(dst, label="destination")
    except ValueError:
        return
    try:
        parent_after = os.lstat(parent_dir)
    except OSError:
        return
    if (
        stat.S_ISLNK(parent_after.st_mode)
        or _is_reparse_point(parent_after)
        or not stat.S_ISDIR(parent_after.st_mode)
        or (parent_before is not None and not _same_stat_identity(parent_before, parent_after, is_dir=True))
    ):
        return
    try:
        current = os.lstat(abs_dst)
    except OSError:
        return
    if (
        stat.S_ISLNK(current.st_mode)
        or _is_reparse_point(current)
        or not stat.S_ISREG(current.st_mode)
        or current.st_nlink > 1
    ):
        return
    if (
        dst_before is not None
        and not normalized
        and _same_stat_identity(dst_before, current, is_dir=False)
        and current.st_size == dst_before.st_size
        and current.st_mtime_ns == dst_before.st_mtime_ns
        and current.st_ctime_ns == dst_before.st_ctime_ns
    ):
        return
    with contextlib.suppress(OSError):
        os.unlink(abs_dst)


def import_reference_audio(src, dst, channel="mix"):
    """Normalise src into dst, measure, and return (measures, problems).
    On a decode or normalisation failure returns ({}, [reason]) and removes dst."""
    parent_before, dst_before = _probe_destination_state(dst)
    normalized = False
    try:
        if channel == "mix":
            normalize_reference_audio(src, dst)
        else:
            normalize_reference_audio(src, dst, channel)
        normalized = True
        measures = measure_reference_audio(dst)
        return measures, check_reference_audio(measures)
    except ValueError as exc:
        _cleanup_imported_destination(dst, parent_before, dst_before, normalized)
        return {}, [str(exc)]
    except BaseException:
        _cleanup_imported_destination(dst, parent_before, dst_before, normalized)
        raise
