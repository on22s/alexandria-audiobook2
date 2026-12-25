"""Owned, cancellable FFmpeg M4B encoding with progress from the encoder."""
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

from subprocess_ownership import keep_export_cancellation_primary, start_owned_subprocess
from tts import ensure_audio_export_active
from export_staging import create_export_staging
from pcm_worker_contract import get_duration_encode_timeout


def get_m4b_duration(duration_seconds):
    """Coerce one M4B duration to a finite non-negative float."""
    if isinstance(duration_seconds, bool):
        raise ValueError('M4B duration must be a finite non-negative number')
    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('M4B duration must be a finite non-negative number') from error
    if not math.isfinite(duration) or duration < 0:
        raise ValueError('M4B duration must be a finite non-negative number')
    return duration


def get_m4b_encode_timeout(duration_seconds):
    """Return the shared finite wall-clock safety bound for one M4B encode."""
    return get_duration_encode_timeout(duration_seconds)


def _get_media_path(path):
    try:
        raw = os.fspath(path)
    except TypeError as error:
        raise ValueError('M4B encoder media path must be a non-empty path') from error
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    if not raw or '\x00' in raw:
        raise ValueError('M4B encoder media path must be a non-empty path')
    return os.path.abspath(raw)


def _normalize_encode_command(command):
    if isinstance(command, (str, bytes)) or not isinstance(command, (list, tuple)) or len(command) < 2:
        raise ValueError('M4B encoder command must include an executable and output path')
    try:
        executable = os.fspath(command[0])
    except TypeError as error:
        raise ValueError('M4B encoder executable must be a non-empty path') from error
    if isinstance(executable, bytes):
        executable = os.fsdecode(executable)
    if not executable or '\x00' in executable:
        raise ValueError('M4B encoder executable must be a non-empty path')
    output_path = _get_media_path(command[-1])
    prefix = [executable]
    index = 1
    middle_end = len(command) - 1
    while index < middle_end:
        argument = command[index]
        if argument in ('-i', b'-i') and index + 1 < middle_end:
            prefix.append('-i')
            prefix.append(_get_media_path(command[index + 1]))
            index += 2
            continue
        prefix.append(os.fsdecode(os.fspath(argument)) if isinstance(argument, os.PathLike) else argument)
        index += 1
    return prefix, output_path


def encode_m4b(command, duration_seconds, cancel_check=None, progress_callback=None, timeout=None):
    duration_seconds = get_m4b_duration(duration_seconds)
    if timeout is None:
        timeout = get_m4b_encode_timeout(duration_seconds)
    else:
        if isinstance(timeout, bool):
            raise ValueError('M4B encoder timeout must be finite and positive')
        try:
            timeout = float(timeout)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError('M4B encoder timeout must be finite and positive') from error
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('M4B encoder timeout must be finite and positive')
    prefix, output_path = _normalize_encode_command(command)
    from core import ensure_failed_subprocess_stopped
    ensure_audio_export_active(cancel_check)
    primary_error = None
    process = None
    with create_export_staging(Path(output_path).parent, 'progress') as staging:
        directory = staging.path
        progress_path = directory / 'progress.txt'
        progress_path.touch()
        progress_arg = os.path.abspath(os.fspath(progress_path))
        term_index = next((idx for idx in range(1, len(prefix)) if prefix[idx] in ('--', b'--')), None)
        if term_index is not None:
            cmd = [*prefix[:term_index], '-nostats', '-progress', progress_arg, *prefix[term_index:], output_path]
        else:
            cmd = [*prefix, '-nostats', '-progress', progress_arg, output_path]
        started = time.monotonic()
        last_encoded = -1
        with tempfile.TemporaryFile() as errors, progress_path.open(encoding='utf-8') as progress:
            try:
                process = start_owned_subprocess(cmd, stdout=subprocess.DEVNULL, stderr=errors,
                                                 start_new_session=True)
                while True:
                    ensure_audio_export_active(cancel_check)
                    elapsed = time.monotonic() - started
                    if elapsed >= timeout:
                        result = process.poll()
                        if result is None:
                            raise subprocess.TimeoutExpired(command, timeout)
                        break
                    while True:
                        offset = progress.tell()
                        line = progress.readline()
                        if not line.endswith("\n"):
                            progress.seek(offset)
                            break
                        if not line.startswith('out_time_us='):
                            continue
                        try:
                            encoded = int(line.strip().split('=', 1)[1]) / 1_000_000
                        except ValueError:
                            continue
                        if encoded >= 0 and encoded > last_encoded:
                            last_encoded = encoded
                            if progress_callback:
                                progress_callback(f'Encoding M4B: {encoded:.1f}/{duration_seconds:.1f} s; elapsed {elapsed:.1f} s')
                    try:
                        result = process.wait(timeout=min(.1, timeout - elapsed))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                ensure_audio_export_active(cancel_check)
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - 4096))
                return result, errors.read().decode('utf-8', errors='replace')
            except BaseException as exc:
                primary_error = exc
                raise
            finally:
                if process is not None:
                    try:
                        if process.poll() is None:
                            with keep_export_cancellation_primary(primary_error):
                                ensure_failed_subprocess_stopped(process, {})
                    finally:
                        control = getattr(process, '_alexandria_control', None)
                        if control is not None:
                            control.close()
