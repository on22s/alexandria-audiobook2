"""Optional, measured export processing. All FFmpeg work is owned and cancellable."""
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import time

from audio_mastering_filter import MasteringOptions, get_mastering_options, get_mastering_filter
from direct_path_admission import get_direct_spelling, is_plain_path
from tts import ensure_audio_export_active
from windows_file_identity import ensure_windows_file_identity

ensure_windows_file_identity()

_NAME_SURROGATE_TAG_BIT = 0x20000000
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
_UNSUPPORTED_DIR_FSYNC_ERRNOS = frozenset(
    code for name in ('EINVAL', 'ENOSYS', 'ENOTSUP', 'EOPNOTSUPP')
    if (code := getattr(errno, name, None)) is not None
)


def _get_media_path(path):
    try:
        raw = os.fspath(path)
    except TypeError as error:
        raise ValueError('Mastering media path must be a non-empty path.') from error
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    if not raw or '\x00' in raw:
        raise ValueError('Mastering media path must be a non-empty path.')
    return os.path.abspath(raw)


def _get_output_media_paths(path):
    try:
        raw = os.fspath(path)
    except TypeError as error:
        raise ValueError('Mastering output path must be a regular file path.') from error
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    if not raw or '\x00' in raw:
        raise ValueError('Mastering output path must be a regular file path.')
    _, tail = os.path.splitdrive(raw)
    separators = ('/',) if os.sep == '/' else (os.sep, '/')
    if not tail or any(tail.endswith(sep) for sep in separators):
        raise ValueError('Mastering output path must be a regular file path.')
    if tail in ('.', '..') or any(tail.endswith(sep + leaf) for sep in separators for leaf in ('.', '..')):
        raise ValueError('Mastering output path must be a regular file path.')
    uncollapsed = raw if os.path.isabs(raw) else os.path.join(os.getcwd(), raw)
    normalized = os.path.abspath(uncollapsed)
    if Path(normalized).name in ('', '.', '..'):
        raise ValueError('Mastering output path must be a regular file path.')
    return uncollapsed, normalized


def _normalize_ffmpeg_input_args(input_args):
    arguments = list(input_args)
    normalized = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument == '-i' and index + 1 < len(arguments):
            normalized.append('-i')
            normalized.append(_get_media_path(arguments[index + 1]))
            index += 2
            continue
        normalized.append(os.fsdecode(os.fspath(argument)) if isinstance(argument, os.PathLike) else argument)
        index += 1
    return normalized


def _is_link_or_reparse(info):
    return bool(
        stat.S_ISLNK(info.st_mode)
        or (getattr(info, 'st_reparse_tag', 0) & _NAME_SURROGATE_TAG_BIT)
        or (getattr(info, 'st_file_attributes', 0) & _FILE_ATTRIBUTE_REPARSE_POINT)
    )


def _is_same_file_identity(first, second):
    """Compare stat identities without rejecting Windows drives where st_ino == 0."""
    return first.st_dev == second.st_dev and first.st_ino == second.st_ino


def _check_output_parent(parent):
    info = os.lstat(parent)
    if _is_link_or_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError('Mastering output parent must be a real directory.')
    return info


def _check_output_destination(destination):
    try:
        info = os.lstat(destination)
    except FileNotFoundError:
        return None
    if _is_link_or_reparse(info) or not stat.S_ISREG(info.st_mode):
        raise ValueError('Mastering output path must be a regular file.')
    return info


def _fsync_staged_regular_file(staged_path, expected_info):
    before = os.lstat(staged_path)
    if (_is_link_or_reparse(before) or not stat.S_ISREG(before.st_mode)
            or not _is_same_file_identity(before, expected_info)):
        raise ValueError('Mastering staged output is not the expected regular file.')
    flags = (os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
             | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
    fd = os.open(staged_path, flags)
    try:
        opened = os.fstat(fd)
        if (not stat.S_ISREG(opened.st_mode)
                or not _is_same_file_identity(before, opened)
                or opened.st_size != before.st_size):
            raise ValueError('Mastering staged output changed before sync.')
        os.fsync(fd)
        return opened
    finally:
        os.close(fd)


def _open_pinned_parent_dir(parent, parent_info):
    if os.name == 'nt' or not hasattr(os, 'O_DIRECTORY') or not hasattr(os, 'O_NOFOLLOW'):
        return None
    parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        opened_parent_info = os.fstat(parent_fd)
        if (not stat.S_ISDIR(opened_parent_info.st_mode)
                or not _is_same_file_identity(parent_info, opened_parent_info)):
            raise ValueError('Mastering output parent changed during admission.')
    except BaseException:
        os.close(parent_fd)
        raise
    return parent_fd


def _fsync_directory_fd(directory_fd):
    try:
        os.fsync(directory_fd)
    except OSError as error:
        if error.errno not in _UNSUPPORTED_DIR_FSYNC_ERRNOS:
            raise


def get_audio_sha256(path, cancel_check=None):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            ensure_audio_export_active(cancel_check)
            digest.update(block)
    return digest.hexdigest()


def get_loudnorm_record(stderr):
    records = re.findall(r'\{[^{}]*"input_i"[^{}]*\}', stderr)
    if not records:
        raise ValueError('FFmpeg did not return loudness measurements.')
    record = json.loads(records[-1])
    for key in ('input_i', 'input_tp', 'input_lra', 'input_thresh', 'target_offset'):
        value = float(record[key])
        if not math.isfinite(value):
            raise ValueError('Audio has no finite loudness measurement (silence or invalid audio).')
    return record


def run_mastering_ffmpeg(arguments, cancel_check=None, timeout=600, *, executable=None):
    from audio_ffmpeg import run_audio_ffmpeg
    if timeout is None:
        raise ValueError('Mastering requires a finite timeout.')
    return run_audio_ffmpeg(arguments, cancel_check, timeout=timeout,
                            **({'executable':executable} if executable is not None else {}))


def get_loudness_measurements(input_args, options, cancel_check=None, *, output_channels=None, executable=None, timeout=600):
    normalized_inputs = _normalize_ffmpeg_input_args(input_args)
    return get_loudnorm_record(run_mastering_ffmpeg(
        [*normalized_inputs, '-map', '0:a:0', '-vn', '-af', get_mastering_filter(options, output_channels=output_channels),
         '-f', 'null', '-'], cancel_check, timeout=timeout,
        **({'executable':executable} if executable is not None else {})))


def get_mastering_report(path, options, before, encoded_stderr, cancel_check=None, *, executable=None, timeout=600):
    media_path = _get_media_path(path)
    after = get_loudness_measurements(['-i', media_path], options, cancel_check, timeout=timeout,
        **({'executable':executable} if executable is not None else {}))
    encoded = get_loudnorm_record(encoded_stderr)
    mode = encoded.get('normalization_type')
    if mode not in ('linear', 'dynamic'):
        raise ValueError('FFmpeg did not identify the normalization mode.')
    def metrics(record):
        return {'integrated_lufs': float(record['input_i']), 'true_peak_dbtp': float(record['input_tp']),
                'range_lu': float(record['input_lra'])}
    return {'settings': get_mastering_options(options), 'before': metrics(before), 'after': metrics(after),
            'mode': mode, 'sha256': get_audio_sha256(media_path, cancel_check)}


def export_mastered_pcm(raw_path, output_path, settings, options, cancel_check=None):
    width, rate, channels = (settings[key] for key in ('sample_width', 'frame_rate', 'channels'))
    if width not in (1, 2, 4) or not 8000 <= rate <= 192000 or not 1 <= channels <= 32:
        raise ValueError('Unsupported mastering PCM format.')
    raw_media_path = _get_media_path(raw_path)
    uncollapsed_output, normalized_output = _get_output_media_paths(output_path)
    if os.stat(raw_media_path).st_size % (width * channels):
        raise ValueError('Mastering PCM snapshot has an incomplete frame.')
    formats = {1: 's8', 2: 's16le', 4: 's32le'}
    input_args = ['-f', formats[width], '-ar', str(rate), '-ac', str(channels), '-i', raw_media_path]
    fmt = settings['format']
    if fmt not in ('wav', 'mp3'):
        raise ValueError('Mastering supports MP3 and WAV PCM export.')
    if not is_plain_path(uncollapsed_output):
        raise ValueError('Mastering output path must be a direct regular file path.')
    destination = Path(get_direct_spelling(normalized_output))
    parent = destination.parent
    parent_info = _check_output_parent(parent)
    _check_output_destination(destination)
    parent_fd = _open_pinned_parent_dir(parent, parent_info)
    staged_path = None
    replaced = False
    try:
        codec = 'libmp3lame' if fmt == 'mp3' else {1: 'pcm_u8', 2: 'pcm_s16le', 4: 'pcm_s32le'}[width]
        from audio_encoding_layout import get_audio_encoding_layout
        output_layout = get_audio_encoding_layout(fmt, rate, channels)
        mix_channels = output_layout['channels'] if output_layout['channels'] != channels else None
        before = get_loudness_measurements(input_args, options, cancel_check, output_channels=mix_channels)
        args = [*input_args, '-map', '0:a:0', '-af', get_mastering_filter(options, before, output_channels=mix_channels),
                '-ar', str(output_layout['frame_rate']), '-ac', str(output_layout['channels']), '-c:a', codec]
        if fmt == 'mp3':
            args += ['-b:a', settings['options'].get('bitrate', '192k')]
        else:
            args += ['-rf64', 'auto']
        staged_fd, staged_name = tempfile.mkstemp(prefix='.mastering-', suffix='.' + fmt, dir=str(parent))
        staged_path = Path(os.path.abspath(staged_name))
        try:
            staged_created_info = os.fstat(staged_fd)
        finally:
            os.close(staged_fd)
        if not stat.S_ISREG(staged_created_info.st_mode):
            raise ValueError('Mastering staged output is not a regular file.')
        stderr = run_mastering_ffmpeg([*args, '-f', fmt, str(staged_path)], cancel_check)
        staged_encoded_info = os.lstat(staged_path)
        if (_is_link_or_reparse(staged_encoded_info) or not stat.S_ISREG(staged_encoded_info.st_mode)
                or not _is_same_file_identity(staged_encoded_info, staged_created_info)):
            raise ValueError('Mastering staged output changed during encoding.')
        report = get_mastering_report(staged_path, options, before, stderr, cancel_check)
        staged_info = _fsync_staged_regular_file(staged_path, staged_created_info)
        if (staged_info.st_size != staged_encoded_info.st_size
                or staged_info.st_mtime_ns != staged_encoded_info.st_mtime_ns):
            raise ValueError('Mastering staged output changed during verification.')
        ensure_audio_export_active(cancel_check)
        if not is_plain_path(uncollapsed_output):
            raise ValueError('Mastering output path must be a direct regular file path.')
        current_parent_info = _check_output_parent(parent)
        if not _is_same_file_identity(parent_info, current_parent_info):
            raise ValueError('Mastering output parent changed before publication.')
        if parent_fd is not None:
            fd_parent_info = os.fstat(parent_fd)
            if (not stat.S_ISDIR(fd_parent_info.st_mode)
                    or not _is_same_file_identity(parent_info, fd_parent_info)):
                raise ValueError('Mastering output parent changed before publication.')
        _check_output_destination(destination)
        staged_now = os.lstat(staged_path)
        if (_is_link_or_reparse(staged_now) or not stat.S_ISREG(staged_now.st_mode)
                or not _is_same_file_identity(staged_now, staged_info)
                or staged_now.st_size != staged_info.st_size
                or staged_now.st_mtime_ns != staged_info.st_mtime_ns):
            raise ValueError('Mastering staged output changed before publication.')
        os.replace(staged_path, destination)
        replaced = True
        if parent_fd is not None:
            _fsync_directory_fd(parent_fd)
        return report
    finally:
        if not replaced and staged_path is not None:
            try:
                os.unlink(staged_path)
            except OSError:
                pass
        if parent_fd is not None:
            os.close(parent_fd)
