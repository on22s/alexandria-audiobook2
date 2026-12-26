"""Bounded full-source conversion for privately owned sound asset imports."""
import hashlib
from json_depth import loads_bounded
import logging
import math
import os
from pathlib import Path
import subprocess
import time

from audio_take_history import _ensure_plain_path, _open_regular
from audio_validation import validate_wav_container
from export_quality import _run_owned_check
from json_metadata import get_unique_json_object
from project_scope_files import capture_scope_file
from sound_design_cues import MAX_RATE, MAX_SECONDS
from tts import ensure_audio_export_active

logger = logging.getLogger(__name__)

# v2 stores every cue at the dry clock of a Qwen3-TTS book. The mixer's own
# converter (audioop.ratecv) has no anti-alias filter, so a cue left at 44.1 or
# 48 kHz aliased on every mix (#2841). A recorded identity is CONVERSION plus
# the resampler that ran: a key of RESAMPLE_FILTERS, or 'none' (the source was
# already at TARGET_RATE).
CONVERSION = 'ffmpeg-f64le-24000hz-normalized-s32le-v2'
TARGET_RATE = 24000
# Rename a key whenever its filter changes, so an asset made by the old filter
# is rebuilt on re-import instead of reused. 'swr' was ffmpeg's default swr
# filter, which folded 12 to 13 kHz back at -12 to -34 dBc; it is never reused.
RESAMPLE_FILTERS = {
    'soxr': 'resampler=soxr:precision=28',
    # ffmpeg builds without libsoxr, Pinokio's conda-forge build among them,
    # take this path. These options keep aliases below -100 dBc from 12 kHz up.
    'swr3': 'resampler=swr:filter_size=256:cutoff=0.96:kaiser_beta=14',
}
RESAMPLERS = (*RESAMPLE_FILTERS, 'none')
# Appended to an identity when the resampled output overshot full scale and
# was clipped. It describes one output, not how outputs are made.
CLIPPED_MARK = ':clipped='


def get_sound_design_filter(resampler, rate):
    return f'aresample={rate}:{RESAMPLE_FILTERS[resampler]}'


def get_sound_design_conversions():
    return tuple(f'{CONVERSION}:{resampler}' for resampler in RESAMPLERS)


def is_current_sound_design_conversion(conversion):
    """Whether this build may reuse an asset that records this identity."""
    return conversion.split(CLIPPED_MARK, 1)[0] in get_sound_design_conversions()


def get_sound_design_resampler(cancel_check=None, timeout=60):
    """Name the best resampler this ffmpeg build provides."""
    raw = _run_owned_check(['ffmpeg', '-hide_banner', '-buildconf'],
                           cancel_check, timeout, output_limit=65536)
    return 'soxr' if b'--enable-libsoxr' in raw.split() else 'swr3'


def get_sound_design_pcm(values):
    """Quantize finite samples and count individual samples outside [-1, 1]."""
    import numpy as np
    clipped = int(np.count_nonzero((values < -1) | (values > 1)))
    pcm = np.clip(np.rint(values * 2147483648), -2147483648, 2147483647).astype('<i4')
    return pcm.tobytes(), clipped


def decode_sound_design_asset(root, source_name, output_name, *, source_limit,
                             pcm_limit, cancel_check=None, timeout=300):
    """Write a private canonical file; the caller retains its quota/lifetime lease.

    Failure preserves the partial output for the caller's recovery policy. This
    function neither publishes an asset nor changes a cue or selected book.
    """
    import numpy as np
    if (type(source_limit) is not int or not 0 < source_limit <= 1024**3
            or type(pcm_limit) is not int or not 0 < pcm_limit <= 4 * 1024**3
            or type(timeout) not in (int, float) or not math.isfinite(timeout)
            or not 0 < timeout <= 3600):
        raise ValueError('Invalid sound asset resource limits')
    check = lambda: ensure_audio_export_active(cancel_check)
    check()
    before, _ = capture_scope_file(root, source_name, limit=source_limit,
                                   cancel_check=cancel_check)
    if not before['exists'] or not before['size']:
        raise ValueError('Sound asset source is missing or empty')
    root = Path(os.path.abspath(root))
    source = root / source_name
    # Use the same confined-name validation for a not-yet-created destination.
    target, _ = capture_scope_file(root, output_name, limit=pcm_limit,
                                   cancel_check=cancel_check)
    if target['exists']:
        raise ValueError('Sound asset output already exists')
    output = _ensure_plain_path(root / output_name, root)
    with _open_regular(source, root, source_limit)[0] as stream:
        validate_wav_container(stream, 'Sound asset', cancel_check=cancel_check)
        head = stream.read(12)
        input_format = (['-f', 'wav']
                        if len(head) == 12 and head[:4] == b'RIFF' and head[8:] == b'WAVE'
                        else [])
    # One deadline covers every media process of this import.
    deadline = time.monotonic() + timeout

    def remaining(command, cap=None):
        left = deadline - time.monotonic()
        if left <= 0:
            raise subprocess.TimeoutExpired(command, timeout)
        return left if cap is None else min(left, cap)

    command = [
        'ffprobe', '-v', 'error', *input_format, '-select_streams', 'a:0', '-show_entries',
        'stream=sample_rate,channels,codec_name:format=format_name',
        '-of', 'json', str(source)]
    raw = _run_owned_check(command, cancel_check, remaining(command, 60), output_limit=65536)
    document = loads_bounded(raw, object_pairs_hook=get_unique_json_object,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Non-finite media metadata')))
    if not isinstance(document, dict):
        raise ValueError('Invalid sound asset media metadata')
    streams = document.get('streams')
    container = document.get('format')
    if (not isinstance(streams, list) or len(streams) != 1
            or not isinstance(streams[0], dict) or not isinstance(container, dict)):
        raise ValueError('Sound asset needs one selected audio stream')
    row = streams[0]
    rate, channels = row.get('sample_rate'), row.get('channels')
    format_name, codec = container.get('format_name'), row.get('codec_name')
    if (not isinstance(rate, str) or not rate.isascii() or not rate.isdigit()
            or len(rate) > 6 or not 0 < int(rate) <= MAX_RATE
            or type(channels) is not int or channels not in (1, 2)
            or format_name not in ('wav', 'flac', 'mp3', 'ogg')
            or not isinstance(codec, str) or not 0 < len(codec) <= 64):
        raise ValueError('Unsupported sound asset format or geometry')
    rate = int(rate)
    resampler = 'none' if rate == TARGET_RATE else get_sound_design_resampler(
        cancel_check, remaining(['ffmpeg', '-buildconf'], 60))
    maximum_frames = min(pcm_limit // (channels * 4), TARGET_RATE * MAX_SECONDS)
    if not maximum_frames:
        raise ValueError('Sound asset allowance cannot hold one frame')
    digest = hashlib.sha256()
    clipped = 0

    def run_decoder(filters, limit, destination):
        """Stream f64 PCM and return its frame count.

        Without a destination this only validates the source. A resampler can
        overshoot full scale, so its output is clipped and counted instead of
        range-checked.
        """
        frames, pending = 0, bytearray()
        def consume(block):
            nonlocal frames, clipped
            check()
            pending.extend(block)
            count = len(pending) // (channels * 8) * (channels * 8)
            if not count:
                return
            values = np.frombuffer(bytes(pending[:count]), dtype='<f8')
            del pending[:count]
            if not np.isfinite(values).all() or (not filters and (
                    (values < -1).any() or (values > 1).any())):
                raise ValueError('Sound asset contains invalid or out-of-range samples')
            frames += len(values) // channels
            if frames > limit:
                raise ValueError('Sound asset exceeds its decoded allowance')
            if destination is None:
                return
            canonical, overshoot = get_sound_design_pcm(values)
            clipped += overshoot
            if destination.write(canonical) != len(canonical):
                raise OSError('Incomplete sound asset PCM write')
            digest.update(canonical)
        command = [
            'ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-err_detect', 'explode',
            *input_format, '-i', str(source), '-map', '0:a:0', '-vn', '-sn', '-dn', *filters,
            '-threads', '1', '-c:a', 'pcm_f64le', '-f', 'f64le', 'pipe:1']
        _run_owned_check(command, cancel_check, remaining(command),
                         output_limit=limit * channels * 8, consume_output=consume)
        if pending or not frames:
            raise ValueError('Sound asset decoder returned incomplete PCM frames')
        return frames

    if resampler != 'none':
        # Validate the source at its own rate first, with the same range check
        # an unresampled source gets. ffmpeg returns at least
        # frames * TARGET_RATE / rate - 1 frames (measured: within -0.5 for
        # soxr and swr3 once past the filter delay), so a source that fits
        # after resampling has at most this many frames. The resampling pass
        # below enforces the exact allowance on the stored frames.
        source_frames = run_decoder(
            [], min(rate * MAX_SECONDS, (maximum_frames + 1) * rate // TARGET_RATE), None)
    if resampler == 'none':
        filters = []
    else:
        rounded = (source_frames * TARGET_RATE * 2 + rate) // (2 * rate)
        if resampler == 'swr3' or rounded == 0:
            # Without padding, swr3 drops short cues or truncates their tail
            # flush, and soxr emits zero frames when the rounded target length
            # is zero (e.g. 1 frame at 96 kHz or 1-3 frames at 192 kHz).
            # Match the mix path's pad-and-trim, flooring to one output frame.
            projected = max(1, rounded)
            filters = ['-af', ('aformat=sample_fmts=dbl,apad=pad_len=4096,'
                               + get_sound_design_filter(resampler, TARGET_RATE)
                               + f',atrim=end_sample={projected}')]
        else:
            filters = ['-af', get_sound_design_filter(resampler, TARGET_RATE)]
    with output.open('xb') as destination:
        frames = run_decoder(filters, maximum_frames, destination)
        check()
        destination.flush()
        os.fsync(destination.fileno())
    after, _ = capture_scope_file(root, source_name, limit=source_limit,
                                  cancel_check=cancel_check)
    if after != before:
        raise ValueError('Sound asset source changed during import')
    check()
    conversion = f'{CONVERSION}:{resampler}'
    if clipped:
        # Rule 8: the stored audio differs from the source, so say by how much.
        conversion += f'{CLIPPED_MARK}{clipped}'
        logger.warning('Sound asset import clipped %d of %d samples that the %s resampler '
                       'pushed past full scale', clipped, frames * channels, resampler)
    return dict(conversion=conversion, source=before, sha256=digest.hexdigest(),
                frames=frames, frame_rate=TARGET_RATE, channels=channels, sample_width=4,
                bytes=frames * channels * 4, codec=codec, format=format_name)
