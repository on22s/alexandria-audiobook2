"""Bounded owned media checks without model or export-policy imports."""
from collections import deque
import os
import subprocess
import threading
import time

from subprocess_ownership import keep_export_cancellation_primary, start_owned_subprocess, stop_owned_subprocess


class MediaProcessError(ValueError):
    """An owned media child exited unsuccessfully."""


def get_media_process_environment(environment=None):
    """Copy child settings without report paths escaping bounded diagnostics.

    Explicit Windows environment mappings can use case aliases even though
    inherited os.environ normally normalizes their names.
    """
    return {key:value for key,value in (os.environ if environment is None else environment).items()
            if key.upper() != 'FFREPORT'}


def run_owned_media_check(command, check_active, timeout, *, output_limit=0,
                         consume_line=None, progress_callback=None, consume_output=None,
                         cancellation_errors=(), input_source=None, environment=None):
    """Drain finite chunks on both pipes while the caller controls lifetime."""
    output, errors = bytearray(), []
    diagnostics = deque(maxlen=12)
    primary_error = None
    process = None
    readers = []
    started = time.monotonic()

    def raise_reader_error():
        if errors:
            if isinstance(errors[0], cancellation_errors):
                raise errors[0]
            raise ValueError(errors[0])

    def read_output(active_process):
        size = 0
        try:
            stdout = active_process.stdout
            if stdout is None:
                raise RuntimeError('Media process stdout pipe is unavailable.')
            while block := stdout.read(65536):
                size += len(block)
                if size > output_limit:
                    if not errors:
                        errors.append('Media probe exceeded its bounded output allowance.')
                elif not errors:
                    if consume_output is None:
                        output.extend(block)
                    else:
                        consume_output(block)
        except BaseException as error:
            if not errors:
                errors.append(error if isinstance(error, cancellation_errors) else str(error)[:240])

    def read_errors(active_process):
        try:
            stderr = active_process.stderr
            if stderr is None:
                raise RuntimeError('Media process stderr pipe is unavailable.')
            while raw := stderr.readline(4097):
                line = raw.decode('utf-8', errors='replace').rstrip()
                diagnostics.append(line[-512:])
                if consume_line is not None:
                    consume_line(line)
        except BaseException as error:
            if not errors:
                errors.append(error if isinstance(error, cancellation_errors) else str(error)[:240])

    try:
        check_active()
        # FFREPORT can create an unbounded report in any inherited directory.
        # Diagnostics for owned checks belong exclusively to the drained pipes.
        child_environment = get_media_process_environment(environment)
        process = start_owned_subprocess(command, stdout=subprocess.PIPE if output_limit else subprocess.DEVNULL,
                                         stderr=subprocess.PIPE, stdin=input_source, start_new_session=True,
                                         env=child_environment)
        for function in ([read_output, read_errors] if output_limit else [read_errors]):
            thread = threading.Thread(target=function, args=(process,), daemon=True)
            readers.append(thread)
            thread.start()
        next_progress = started + 2
        while True:
            check_active()
            raise_reader_error()
            elapsed = time.monotonic() - started
            if timeout is not None and elapsed >= timeout:
                result = process.poll()
                if result is None:
                    raise subprocess.TimeoutExpired(command, timeout)
                break
            if progress_callback and time.monotonic() >= next_progress:
                progress_callback(f'Checking finished export: {elapsed:.1f} seconds elapsed')
                next_progress = time.monotonic() + 2
            try:
                result = process.wait(timeout=min(.1, timeout - elapsed) if timeout is not None else .1)
                break
            except subprocess.TimeoutExpired:
                continue
        for thread in readers:
            thread.join(timeout=2)
        raise_reader_error()
        if any(thread.is_alive() for thread in readers):
            raise ValueError('Media check retained an incomplete diagnostic stream.')
        check_active()
        if result:
            raise MediaProcessError('Finished export could not be decoded: ' + '\n'.join(diagnostics)[-2048:])
        return bytes(output)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if process is not None:
            try:
                if process.poll() is None or any(thread.is_alive() for thread in readers):
                    with keep_export_cancellation_primary(primary_error, cancellation_errors):
                        stop_owned_subprocess(process, timeout=1, force_after_grace=True)
                for thread in readers:
                    thread.join(timeout=2)
                if consume_output is not None:
                    # A sink may still own a caller's file. Do not release its
                    # worker/lease while that file operation is unwinding.
                    for thread in readers:
                        thread.join()
                for pipe in (process.stdout, process.stderr):
                    if pipe is not None and not any(thread.is_alive() for thread in readers):
                        pipe.close()
            finally:
                control = getattr(process, '_alexandria_control', None)
                if control is not None:
                    control.close()
