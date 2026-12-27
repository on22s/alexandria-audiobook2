"""Audio decoding, probing, and oversized-WAV handling for alexandria_preparer_rocm_compatible."""

import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from typing import Optional

import numpy as np
import soundfile as sf

import zanoba_preparer_runtime

from audio_channels import get_validated_audio_channel_filter

logger = zanoba_preparer_runtime.logger

# ── Oversized-WAV handling (>4 GiB data-chunk header wrap) ───────────────────
# Standard WAV uses a 32-bit unsigned chunk-size field, so any WAV whose audio
# `data` chunk exceeds 4 GiB wraps that field and reports a bogus header
# duration (only the bytes after the modulus). `soundfile`/`librosa.load`
# honor the wrapped header and silently truncate. Audiobook WAVs at this
# project's rates (44.1 kHz stereo PCM_16) hit the wrap at ~6.8 hours — every
# full-length audiobook in the test corpus is affected.
#
# We detect the wrap by comparing on-disk file size against header-implied
# data size. When detected, we route the load through ffmpeg with
# `-ignore_length 1`, which makes the WAV demuxer ignore the chunk-size field
# and decode until EOF, giving us the full audio. Streaming via subprocess
# also avoids materialising the entire native-rate float32 array in RAM
# (a 27-hour 44.1 kHz mono float32 buffer is ~16 GB; the user has files
# that long).

def _wav_overflow_info(path):
    """Return (is_oversized, true_duration_s, header_duration_s) for a WAV
    file. `is_oversized` is True when the on-disk size implies more audio
    than the header reports (the >4 GiB data-chunk-size wrap). For non-WAV
    files the function returns (False, header_dur, header_dur).
    """
    try:
        info = sf.info(path)
    except Exception as e:
        logger.debug(f"sf.info failed in _wav_overflow_info: {e}")
        return False, 0.0, 0.0
    header_dur = info.duration
    if info.format != 'WAV':
        return False, header_dur, header_dur
    # Bytes per sample frame. soundfile exposes subtypes like PCM_16/PCM_24/PCM_32/FLOAT.
    subtype_bytes = {'PCM_16': 2, 'PCM_24': 3, 'PCM_32': 4, 'FLOAT': 4, 'DOUBLE': 8}
    bps = subtype_bytes.get(info.subtype, 2)
    file_size = os.path.getsize(path)
    # Subtract a generous 1 MB for header/junk chunks — true audio bytes
    # is essentially file_size minus a kilobyte or two of metadata.
    audio_bytes_estimate = max(0, file_size - 1024 * 1024)
    true_dur = audio_bytes_estimate / (info.samplerate * info.channels * bps)
    is_oversized = file_size > 2**32 and true_dur > header_dur * 1.5
    return is_oversized, true_dur if is_oversized else header_dur, header_dur


def _is_riff_wav(path) -> bool:
    """True when the file begins with a RIFF/WAVE header where -ignore_length applies."""
    try:
        with open(path, "rb") as stream:
            header = stream.read(12)
        return len(header) == 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    except OSError:
        return False


def _ffmpeg_input_args(src_path) -> list[str]:
    """Build ffmpeg input flags, passing WAV-only -ignore_length only for RIFF WAVs."""
    if _is_riff_wav(src_path):
        return ["-ignore_length", "1", "-i", src_path]
    return ["-i", src_path]


def _probe_audio_with_ffprobe(path) -> tuple[int, float, int]:
    """Probe containers soundfile cannot read (such as M4A/M4B) via ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels,duration:format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, encoding="utf-8", errors="replace", timeout=30, check=True,
    )
    data = json.loads(result.stdout)
    streams = data.get("streams") if isinstance(data, dict) else None
    if not streams or not isinstance(streams[0], dict):
        raise ValueError("No audio stream found")
    stream = streams[0]
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    sample_rate = int(stream["sample_rate"])
    channels = int(stream["channels"])
    if sample_rate <= 0 or not 1 <= channels <= 65535:
        raise ValueError("Invalid audio stream sample rate or channel count")
    duration = None
    for candidate in (stream.get("duration"), fmt.get("duration")):
        if candidate is None:
            continue
        try:
            parsed = float(candidate)
        except (TypeError, ValueError):
            continue
        if math.isfinite(parsed) and parsed > 0:
            duration = parsed
            break
    if duration is None:
        raise ValueError("Invalid audio duration")
    return sample_rate, duration, channels


# 32-bit RIFF WAV chunk-size fields overflow at 2**32 bytes (~24h 51m 18s at
# 24 kHz mono PCM_16). Reserve 1 MiB of header headroom so files safely under
# 4 GiB stay byte-for-byte plain RIFF WAV and old runs keep their resume hashes.
_WAV_RIFF_MAX_BYTES = 2**32 - 1024 * 1024


def _scratch_wav_needs_rf64(
    duration_secs: Optional[float] = None,
    *,
    num_samples: Optional[int] = None,
    sample_rate: int = 24000,
    channels: int = 1,
    bytes_per_sample: int = 2,
    max_bytes: int = _WAV_RIFF_MAX_BYTES,
) -> bool:
    """True when a PCM WAV would exceed the 32-bit RIFF size limit."""
    if num_samples is not None:
        return num_samples * channels * bytes_per_sample > max_bytes
    if duration_secs is None or not math.isfinite(duration_secs) or duration_secs <= 0:
        return False
    return duration_secs * sample_rate * channels * bytes_per_sample > max_bytes


def _get_riff_declared_end(path) -> Optional[int]:
    """Return 8 + RIFF chunk size for a RIFF/WAVE file, or None for other formats."""
    try:
        with open(path, "rb") as stream:
            header = stream.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return None
        return 8 + struct.unpack("<I", header[4:8])[0]
    except OSError:
        return None


def is_scratch_wav_cut(wav_path) -> bool:
    """True when a RIFF header describes less audio than the file holds."""
    declared_end = _get_riff_declared_end(wav_path)
    return declared_end is not None and os.path.getsize(wav_path) > declared_end + 1


def ensure_readable_scratch_wav(wav_path, *, max_bytes: int = _WAV_RIFF_MAX_BYTES) -> bool:
    """Upgrade a wrapped or oversized RIFF scratch WAV to RF64 atomically.

    Files under ``max_bytes`` with a consistent RIFF header are untouched
    byte-for-byte so existing runs keep their resume SHA-256 hashes.
    """
    declared_end = _get_riff_declared_end(wav_path)
    if declared_end is None:
        return False
    try:
        file_size = os.path.getsize(wav_path)
    except OSError:
        return False
    if file_size <= max_bytes and file_size <= declared_end + 1:
        return False
    logger.warning(
        f"⚠ 24 kHz scratch WAV exceeds 32-bit RIFF limit ({file_size} bytes, "
        f"header end {declared_end}); rewriting header as RF64 so the tail is readable."
    )
    parent = os.path.dirname(os.path.abspath(wav_path)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".rf64_", suffix=".wav", dir=parent)
    os.close(fd)
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ignore_length", "1", "-i", str(wav_path),
                "-map", "0:a:0", "-c:a", "copy", "-rf64", "always", tmp_path,
            ],
            check=True,
        )
        os.replace(tmp_path, wav_path)
        return True
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _write_scratch_wav(path, audio, sample_rate: int = 24000, *, max_bytes: int = _WAV_RIFF_MAX_BYTES) -> None:
    """Write a 24 kHz PCM_16 scratch WAV, switching to RF64 only over the 32-bit limit."""
    if _scratch_wav_needs_rf64(num_samples=len(audio), sample_rate=sample_rate, max_bytes=max_bytes):
        sf.write(path, audio, sample_rate, format="RF64", subtype="PCM_16")
    else:
        sf.write(path, audio, sample_rate, subtype="PCM_16")


def _get_audio_duration_hint(src_path, fallback_duration: Optional[float] = None) -> float:
    """Best-effort source duration in seconds for deciding RF64 before decoding."""
    if fallback_duration is not None and math.isfinite(fallback_duration) and fallback_duration > 0:
        return float(fallback_duration)
    _oversized, true_dur, _header_dur = _wav_overflow_info(src_path)
    if math.isfinite(true_dur) and true_dur > 0:
        return float(true_dur)
    try:
        _sr, probed_dur, _ch = _probe_audio_with_ffprobe(src_path)
        return float(probed_dur)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return 0.0


def _ffmpeg_decode_to_wav(src_path, dst_wav_path, target_sr, mono=True, channel="mix",
                          *, use_rf64: bool = False, max_riff_bytes: int = _WAV_RIFF_MAX_BYTES):
    """Decode an audio file to a 16-bit PCM WAV via ffmpeg, ignoring any
    bogus WAV chunk-size header. Returns the resulting file's on-disk size.
    Raises subprocess.CalledProcessError on ffmpeg failure.
    """
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *_ffmpeg_input_args(src_path),
        "-map", "0:a:0",
        *get_validated_audio_channel_filter(src_path, channel),
        "-ac", "1" if mono else "2",
        "-ar", str(target_sr),
        "-c:a", "pcm_s16le",
        *(["-rf64", "always"] if use_rf64 else []),
        dst_wav_path,
    ]
    logger.debug(f"  ffmpeg decode → {dst_wav_path} ({target_sr}Hz, {'mono' if mono else 'stereo'})")
    subprocess.run(cmd, check=True)
    if not use_rf64:
        ensure_readable_scratch_wav(dst_wav_path, max_bytes=max_riff_bytes)
    return os.path.getsize(dst_wav_path)


def decode_audio_to_memmap(src_path, target_sr, output_path, mono=True, channel="mix"):
    """Decode to a file-backed float32 array without capturing the full PCM."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        *_ffmpeg_input_args(src_path),
        "-map", "0:a:0",
        *get_validated_audio_channel_filter(src_path, channel),
        "-ac", "1" if mono else "2",
        "-ar", str(target_sr),
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-",
    ]
    logger.debug(f"  ffmpeg decode → {output_path} ({target_sr}Hz)")
    with open(output_path, "wb") as stream:
        subprocess.run(cmd, check=True, stdout=stream)
    return get_decoded_audio_memmap(output_path)


def get_decoded_audio_memmap(output_path):
    """Read a complete, nonempty float32 PCM file as a read-only mapping."""
    size = os.path.getsize(output_path)
    if not size or size % np.dtype(np.float32).itemsize:
        raise ValueError(f"Invalid decoded PCM length: {size} bytes")
    return np.memmap(output_path, dtype=np.float32, mode="r")


def decode_audio_to_asr_streams(src_path, scratch_path, asr_path, channel="mix",
                                *, use_rf64: bool = False, max_riff_bytes: int = _WAV_RIFF_MAX_BYTES):
    """Decode once into independently resampled scratch and ASR streams."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *_ffmpeg_input_args(src_path),
        "-map", "0:a:0",
        *get_validated_audio_channel_filter(src_path, channel),
        "-ac", "1", "-ar", "24000",
        "-c:a", "pcm_s16le",
        *(["-rf64", "always"] if use_rf64 else []),
        scratch_path,
        "-map", "0:a:0",
        *get_validated_audio_channel_filter(src_path, channel),
        "-ac", "1", "-ar", "16000",
        "-f", "f32le", "-acodec", "pcm_f32le", asr_path,
    ]
    logger.debug(f"  ffmpeg decode → {scratch_path} (24kHz) and {asr_path} (16kHz)")
    subprocess.run(cmd, check=True)
    if not use_rf64:
        ensure_readable_scratch_wav(scratch_path, max_bytes=max_riff_bytes)
    return get_decoded_audio_memmap(asr_path)


def _is_mpeg_audio(path) -> bool:
    try:
        return sf.info(str(path)).subtype.startswith("MPEG_LAYER")
    except (sf.LibsndfileError, OSError, RuntimeError, ValueError):
        return False


def _is_mp3_without_duration_header(path) -> bool:
    """True for an MP3 that lacks Xing/Info/VBRI duration headers.

    Without one of those tags, libsndfile and ffprobe guess duration from the
    first frame's bitrate, which can overestimate a good VBR MP3 that starts
    with silence.
    """
    try:
        with open(path, "rb") as handle:
            head = handle.read(10)
            if len(head) < 4:
                return False
            if head[:4] in (b"RIFF", b"RF64", b"fLaC", b"OggS", b"FORM", b"riff"):
                return False
            if len(head) >= 8 and head[4:8] == b"ftyp":
                return False
            offset = 0
            # Some taggers put a second ID3v2 tag in front of the first one.
            for _ in range(16):
                if len(head) != 10 or head[:3] != b"ID3":
                    break
                size = (
                    ((head[6] & 0x7F) << 21)
                    | ((head[7] & 0x7F) << 14)
                    | ((head[8] & 0x7F) << 7)
                    | (head[9] & 0x7F)
                )
                footer = 10 if (head[5] & 0x10) else 0
                offset += 10 + size + footer
                handle.seek(offset)
                head = handle.read(10)
            handle.seek(offset)
            chunk = handle.read(2048).lstrip(b"\x00")
    except OSError:
        return False
    if len(chunk) < 4 or chunk[0] != 0xFF or (chunk[1] & 0xE0) != 0xE0 or ((chunk[1] >> 1) & 0x03) == 0:
        return _is_mpeg_audio(path)  # A recorded stream can start inside a frame.
    if b"VBRI" in chunk[:1500]:
        return False
    at = max(chunk.find(marker, 0, 1500) for marker in (b"Xing", b"Info"))
    if at < 0:
        return True
    has_frame_count = int.from_bytes(chunk[at + 4:at + 8], "big") & 1 and any(chunk[at + 8:at + 12])
    return not has_frame_count


def needs_ffmpeg_loader(path, is_oversized, duration, channel) -> bool:
    """True when libsndfile cannot load this audio completely, or not in memory.

    libsndfile stops an MP3 at the length in its header, or at a guess if it finds none. Both can be too short.
    It still reads a short MP3 with a header on a computer without ffmpeg.
    """
    return (is_oversized or duration > 600 or duration <= 0 or channel != "mix"
            or _is_mp3_without_duration_header(path) or (_is_mpeg_audio(path) and shutil.which("ffmpeg") is not None))


# A stream written through a pipe, or joined Ogg files, has no length in its
# header. libsndfile then reports 2^63-1 frames. No recording lasts a year.
UNKNOWN_LENGTH_SECONDS = 365 * 24 * 3600


def get_declared_wav_duration(path, info) -> float:
    """Return the seconds that a RIFF WAV's data chunk declares, or 0 when it declares nothing usable.

    libsndfile shortens info.duration to the bytes on disk, which hides a cut file.
    """
    bytes_per_sample = {'PCM_U8': 1, 'PCM_16': 2, 'PCM_24': 3, 'PCM_32': 4, 'FLOAT': 4, 'DOUBLE': 8}.get(info.subtype)
    if (info.format not in ('WAV', 'WAVEX') or not bytes_per_sample
            or info.samplerate <= 0 or info.channels <= 0 or not _is_riff_wav(path)):
        return 0.0
    try:
        with open(path, "rb") as stream:
            stream.seek(12)
            while len(header := stream.read(8)) == 8:
                size = int.from_bytes(header[4:], "little")
                if header[:4] == b"data":
                    # Writers to a pipe put a 2 GiB (0x7FFFF000..0x7FFFFFFF) or 4 GiB (>=0xFFFFFF00) placeholder here.
                    if 0x7FFFF000 <= size <= 0x7FFFFFFF or size >= 0xFFFFFF00:
                        return 0.0
                    return size / (info.samplerate * info.channels * bytes_per_sample)
                stream.seek(size + size % 2, 1)
    except OSError:
        pass
    return 0.0


def warn_if_audio_is_cut(expected_seconds, decoded_seconds, src_path=None):
    """Say when decoding read clearly less audio than the file header promises."""
    if not expected_seconds or not 0 < expected_seconds < UNKNOWN_LENGTH_SECONDS:
        return
    if src_path is not None and _is_mp3_without_duration_header(src_path):
        return
    missing = expected_seconds - decoded_seconds
    if missing > max(2.0, expected_seconds * 0.01):
        logger.warning(
            f"⚠ Only {decoded_seconds:.1f}s of {expected_seconds:.1f}s could be read. The audio file is "
            "damaged or incomplete, so the dataset will miss that part.")
