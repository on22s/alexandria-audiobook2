"""Shared descendant ownership and signal dispatch for supervised tasks."""
import ctypes
from contextlib import contextmanager
import errno
import functools
import json
import logging
import math
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any
import weakref


SUBPROCESS_TERMINATE_GRACE_SECONDS = 10.0
logger = logging.getLogger("AlexandriaUI")
_DEAD_PROC_STATES = frozenset((b"Z", b"X", b"x"))
_ORPHAN_WAKE_SIGNALS = frozenset(
    sig for sig in (
        getattr(signal, "SIGTERM", None),
        getattr(signal, "SIGINT", None),
        getattr(signal, "SIGHUP", None),
        getattr(signal, "SIGKILL", None),
    ) if sig is not None
)


@contextmanager
def mark_unlaunched_exec_errors():
    """Mark executable rejections at Popen, excluding ambiguous I/O failures."""
    try:
        yield
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.ENOEXEC,
                           getattr(errno, "ETXTBSY", errno.ENOEXEC)):
            launch_error: Any = error
            launch_error.worker_not_launched = True
        raise


def get_worker_launch_error_message(error):
    message = {'error': str(error), 'errno': getattr(error, 'errno', None)}
    if getattr(error, 'worker_not_launched', False):
        message['worker_not_launched'] = True
    return message


def get_worker_launch_error(message):
    error: Any = OSError(message.get('errno'), message['error'])
    if message.get('worker_not_launched') is True:
        error.worker_not_launched = True
    return error


def log_subprocess_stop_fallback(error, message):
    """Explain a taskkill refusal without flattening unexpected cleanup errors."""
    if sys.platform == 'win32':
        from windows_subprocess_job import WindowsGracefulTerminationRefused
        if isinstance(error, WindowsGracefulTerminationRefused):
            reason = (' '.join(error.stderr.split())[:512]
                      if isinstance(error.stderr, str) else '')
            logger.warning('%s (taskkill exit %s for owned process %s): %s',
                           message, error.returncode, error.pid,
                           reason or 'no diagnostic returned')
            logger.debug('Windows graceful-stop refusal details', exc_info=True)
            return
    logger.warning(message, exc_info=True)


def terminate_windows_process_tree(proc_or_pid, force=False, timeout=SUBPROCESS_TERMINATE_GRACE_SECONDS):
    """Terminate an owned Windows job, or dispatch a legacy tree operation."""
    owner = getattr(proc_or_pid, "_alexandria_windows_owner", None)
    if owner is not None:
        if force:
            owner.terminate()
        else:
            owner.sendall(f"{int(signal.SIGTERM)}\n".encode())
        return
    pid = proc_or_pid.pid if hasattr(proc_or_pid, "pid") else proc_or_pid
    command = ["taskkill", "/PID", str(pid), "/T"]
    if force:
        command.append("/F")
    try:
        # taskkill writes in the console code page, not the ANSI one (#3818).
        subprocess.run(command, check=True, capture_output=True, encoding='oem',
                       errors='replace', timeout=timeout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        logger.warning("Windows taskkill failed for PID %s: %s", pid, error)
        raise OSError(f"Windows taskkill failed for PID {pid}") from error


def send_subprocess_signal(proc_or_pid, sig, termination_grace=SUBPROCESS_TERMINATE_GRACE_SECONDS) -> None:
    """Dispatch signals through the task owner or its native process group.

    Linux owned subprocesses use a dedicated reaper and control channel;
    Windows owned subprocesses dispatch through their Job Object controller.
    Other POSIX subprocesses are started with start_new_session=True
    (see _stream_subprocess_to_logs), which makes each the leader of its own
    process group (pgid == pid). Signalling only the direct child (proc.terminate/
    send_signal) misses grandchildren — e.g. Voice Lab's `train` stage runs
    batch_train_lora.py which spawns train_lora.py, and profiling spawns a llama
    process — so a cancel would leave the real GPU worker running orphaned and a
    pause would freeze only the idle wrapper. Kill the group instead.

    Accepts a Popen or a bare pid. Raises ProcessLookupError/OSError like
    proc.send_signal so existing callers' handlers still catch an already-exited
    process. BrokenPipeError means that a task owner closed its channel, which
    does not prove that it ended (see is_owner_channel_closed). Windows review
    workers first receive their private cooperative cancel file; other Windows
    termination retains the job/taskkill operation.
    Other signals and unresolved POSIX groups retain direct-process dispatch."""
    cancel_path = getattr(proc_or_pid, '_alexandria_cancel_path', None)
    if (sys.platform == 'win32' and sig == signal.SIGTERM
            and isinstance(cancel_path, str)
            and getattr(proc_or_pid, '_alexandria_windows_owner', None) is not None):
        Path(cancel_path).touch(exist_ok=True)
        return
    control = getattr(proc_or_pid, "_alexandria_control", None)
    if control is not None:
        if _is_orphaned_worker_group_running(proc_or_pid):
            if _signal_orphaned_worker_group(proc_or_pid, sig):
                return
            raise ProcessLookupError(errno.ESRCH, "Orphaned worker process group already exited")
        try:
            control.sendall(f"{int(sig)}\n".encode())
            return
        except (BrokenPipeError, ConnectionResetError):
            if _signal_orphaned_worker_group(proc_or_pid, sig):
                return
            raise
    pid = proc_or_pid.pid if hasattr(proc_or_pid, "pid") else proc_or_pid
    if sys.platform == "win32" and sig == signal.SIGTERM:
        terminate_windows_process_tree(proc_or_pid, timeout=termination_grace)
        return
    if sys.platform != "win32":
        try:
            pgid = getattr(proc_or_pid, "_alexandria_pgid", None)
            os.killpg(pgid if pgid is not None else os.getpgid(pid), sig)
            return
        except ProcessLookupError:
            raise  # process/group already gone — let caller treat as exited
        except OSError:
            pass  # couldn't resolve/signal the group; fall back to direct
    if hasattr(proc_or_pid, "send_signal"):
        proc_or_pid.send_signal(sig)
    else:
        os.kill(pid, sig)


def is_subprocess_tree_running(process):
    windows_owner = getattr(process, '_alexandria_windows_owner', None)
    if windows_owner is not None:
        from windows_subprocess_job import WindowsJobClosedError
        try:
            return bool(windows_owner.job.get_active_process_count())
        except WindowsJobClosedError:
            return False
    if getattr(process, '_alexandria_control', None) is not None or os.name != 'posix':
        returncode = process.poll()
        if returncode is None:
            return True
        if (isinstance(returncode, int) and not isinstance(returncode, bool)
                and returncode < 0
                and _is_orphaned_worker_group_running(process, returncode=returncode)):
            return True
        return False
    try:
        os.killpg(process.pid, 0)
        return True
    except PermissionError:
        # The group exists, but none of its members accept our signals. macOS
        # also answers this for an exited worker that nobody has reaped yet.
        # It isn't proof of an exit, so callers keep their grace and forced tail.
        return True
    except ProcessLookupError:
        return False


def is_owner_channel_closed(process, error):
    """Whether a signal failed because a POSIX owner closed its channel (#3821).

    The owner does that after it reaped its work, shortly before it exits. An
    owner that got stuck looks the same, so the caller must wait for the exit.
    """
    return (isinstance(error, (BrokenPipeError, ConnectionResetError)) and sys.platform != 'win32'
            and getattr(process, '_alexandria_control', None) is not None)


def stop_owned_subprocess(process, interrupt=False, timeout=5, *, force_after_grace=False):
    """Stop owned work, retaining the caller's grace and forced-tail policy."""
    graceful_signal = signal.SIGINT if interrupt and sys.platform != 'win32' else signal.SIGTERM
    deadline = time.monotonic() + timeout
    owner_reaped = False
    graceful_channel_closed = False
    try:
        if is_subprocess_tree_running(process):
            try:
                send_subprocess_signal(process, graceful_signal, termination_grace=timeout)
            except ProcessLookupError:
                pass
            except OSError as error:
                # The wait below gives a closing owner its grace to exit.
                if not is_owner_channel_closed(process, error):
                    if not force_after_grace and not (
                            sys.platform == 'win32'
                            and getattr(process, '_alexandria_windows_owner', None) is not None):
                        raise
                    log_subprocess_stop_fallback(
                        error, 'Graceful subprocess stop unavailable; retaining forced cleanup')
                else:
                    graceful_channel_closed = True
        if force_after_grace:
            deadline = time.monotonic() + timeout
        while is_subprocess_tree_running(process) and time.monotonic() < deadline:
            if graceful_channel_closed and _is_orphaned_worker_group_running(process):
                graceful_channel_closed = False
                _signal_orphaned_worker_group(process, graceful_signal)
                if not _is_orphaned_worker_group_running(process):
                    break
            time.sleep(.05)
    finally:
        if force_after_grace or is_subprocess_tree_running(process):
            try:
                if sys.platform == 'win32':
                    terminate_windows_process_tree(process, force=True, timeout=timeout)
                else:
                    send_subprocess_signal(process, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError as error:
                # A failed force tail must reach the owner's cleanup recovery.
                if not is_owner_channel_closed(process, error):
                    raise
                # The POSIX owner may finish and close its channel before the
                # force tail arrives. Only its bounded, confirmed exit proves
                # descendant cleanup; a live owner must still fail loudly.
                process.wait(timeout=timeout)
                owner_reaped = True
                if _is_orphaned_worker_group_running(process):
                    _signal_orphaned_worker_group(process, signal.SIGKILL)
    if not owner_reaped:
        if force_after_grace:
            process.wait()
        else:
            process.wait(timeout=timeout)
    if _is_orphaned_worker_group_running(process):
        wait_timeout = max(timeout, SUBPROCESS_TERMINATE_GRACE_SECONDS) if force_after_grace else timeout
        _wait_for_orphaned_worker_group_exit(process, timeout=wait_timeout)


class OwnedSubprocessCancelled(ValueError):
    """Cancellation of owned work; it outranks a later stop failure (#1874)."""


@contextmanager
def _keep_cancellation_primary(error, cancellation_types=(OwnedSubprocessCancelled,)):
    """Raise a stop failure, unless it would replace a cancellation in flight.

    A cancelled job must still be reported as cancelled, so the stop failure
    becomes the cancellation's ``__cause__`` and stays visible.
    """
    try:
        yield
    except BaseException as cleanup_error:
        if isinstance(error, cancellation_types):
            raise error from cleanup_error
        raise


def keep_export_cancellation_primary(error, cancellation_errors=()):
    """Guard only a failed stop. Owner close must still reach the task runner."""
    # Queue and remote launchers deploy subprocess_ownership by itself.
    from audio_generation_owner import ExportCancelled
    return _keep_cancellation_primary(error, (OwnedSubprocessCancelled, ExportCancelled, cancellation_errors))


def release_owned_subprocess(process, error=None):
    """Stop a still-running owned worker, then close its owner control.

    ``error`` is the exception in flight, if any. A stop failure keeps a
    cancellation primary, as in run_owned_capture. The control is always
    closed and its failure is never demoted: a Windows owner cleanup error
    must reach the task runner, which retains the owner and its leases.
    """
    if process is None:
        return
    try:
        with _keep_cancellation_primary(error):
            if process.poll() is None or _is_orphaned_worker_group_running(process):
                stop_owned_subprocess(process, timeout=1)
    finally:
        control = getattr(process, '_alexandria_control', None)
        if control is not None:
            control.close()


def run_owned_capture(command, *, timeout, cancel_check=None, **kwargs):
    """Capture a bounded command, stopping and reaping its owned descendants."""
    if cancel_check is not None and cancel_check():
        raise OwnedSubprocessCancelled("Owned capture cancelled")
    process = start_owned_subprocess(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=(os.name == 'posix'),
        creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0),
        termination_grace=1, **kwargs)
    try:
        try:
            if cancel_check is None:
                stdout, stderr = process.communicate(timeout=timeout)
            else:
                deadline = None if timeout is None else time.monotonic() + timeout
                while True:
                    if cancel_check():
                        raise OwnedSubprocessCancelled("Owned capture cancelled")
                    remaining = None if deadline is None else deadline - time.monotonic()
                    try:
                        stdout, stderr = process.communicate(
                            timeout=.1 if remaining is None else max(0, min(.1, remaining)))
                        break
                    except subprocess.TimeoutExpired as error:
                        if deadline is not None and time.monotonic() >= deadline:
                            raise subprocess.TimeoutExpired(
                                error.cmd, timeout, output=error.output,
                                stderr=error.stderr) from error
        except BaseException as error:
            with _keep_cancellation_primary(error):
                stop_owned_subprocess(process, timeout=1)
            raise
        if _is_orphaned_worker_group_running(process):
            stop_owned_subprocess(process, timeout=1)
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    finally:
        control = getattr(process, '_alexandria_control', None)
        if control is not None:
            control.close()
        process.stdout.close()
        process.stderr.close()


def save_owned_exit_notice(path, result):
    from utils import atomic_json_write
    atomic_json_write({'exit_code': result}, str(path), allow_nonatomic_fallback=False)


def get_owned_exit_result(path):
    try:
        notice = json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    if not isinstance(notice, dict) or type(notice.get('exit_code')) is not int:
        raise ValueError('Malformed subprocess root-exit notice')
    return notice['exit_code']


_STOP_RECEIPT_TEMP_PREFIX = '.stop-receipt-'
_EXCLUSIVE_MOVE_FALLBACK_ERRNOS = frozenset((
    errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP,
    errno.EPERM, errno.EACCES, errno.EXDEV,
))


def save_subprocess_stop_receipt(path):
    """Publish a complete stop receipt once. Readers poll for its existence."""
    path = os.fsdecode(path)
    if os.path.lexists(path):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), path)
    receipt = tempfile.NamedTemporaryFile(
        dir=Path(path).parent, prefix=_STOP_RECEIPT_TEMP_PREFIX, delete=False)
    try:
        with receipt:
            receipt.write(b'stopped\n')
            receipt.flush()
            os.fsync(receipt.fileno())
        if sys.platform == 'win32':
            # Only Windows guarantees that rename refuses an existing file.
            os.rename(receipt.name, path)
            return
        # Prefer an atomic no-overwrite move so the staging entry disappears in
        # the same operation that publishes path, closing the post-link ENOTEMPTY
        # race when a reader removes the receipt directory right away (#4642).
        try:
            from source_upload_publication import move_source_upload_exclusively
        except ImportError:
            move_source_upload_exclusively = None
        if move_source_upload_exclusively is not None:
            try:
                move_source_upload_exclusively(receipt.name, path)
                return
            except OSError as error:
                if error.errno not in _EXCLUSIVE_MOVE_FALLBACK_ERRNOS:
                    raise
        os.link(receipt.name, path)
    finally:
        Path(receipt.name).unlink(missing_ok=True)


def get_subprocess_lease_options(environment, task_lease_fd=None):
    """Read lease capabilities supported by the platform's outside task owner."""
    gpu_lease_fd = None
    if sys.platform not in ('linux', 'darwin'):
        return dict(gpu_lease_fd=None, task_lease_fd=None)
    if (environment.get('ALEXANDRIA_GPU_LOCK_HELD') == '1'
            and environment.get('ALEXANDRIA_GPU_LOCK_PID') == str(os.getpid())):
        gpu_lease_fd = int(environment.get('ALEXANDRIA_GPU_LOCK_FD', '9'))
    return dict(gpu_lease_fd=gpu_lease_fd, task_lease_fd=task_lease_fd)


def start_owned_subprocess(command, *, gpu_lease_fd=None, task_lease_fd=None,
                           stop_receipt_path=None, disconnect_signal=None, exit_notice_path=None,
                           termination_grace=None, **kwargs):
    """Start a command with a dedicated reaper, retaining its signal channel.

    `termination_grace` (seconds) is how long a graceful stop (TERM through
    the control channel, or TERM on disconnect) may run before the owner
    escalates the remaining descendants to KILL. On Linux an omitted grace
    keeps the cooperative behaviour - no internal escalation - because callers
    such as benchmark_remote_command rely on it and escalate themselves;
    Windows and macOS apply SUBPROCESS_TERMINATE_GRACE_SECONDS instead.
    """
    if sys.platform == "win32":
        unsupported = [name for name, value in (
            ('stop_receipt_path', stop_receipt_path),
            ('disconnect_signal', disconnect_signal),
            ('gpu_lease_fd', gpu_lease_fd),
            ('task_lease_fd', task_lease_fd),
        ) if value is not None]
        if unsupported:
            raise ValueError(
                'Windows owned subprocesses do not support ' + ', '.join(unsupported) +
                '; use the native Job Object owner (exit_notice_path, termination_grace, inherited_handles) instead')
        from windows_subprocess_owner import start_windows_owned_subprocess
        return start_windows_owned_subprocess(
            command, exit_notice_path=exit_notice_path, termination_grace=termination_grace, **kwargs)
    if sys.platform == "darwin":
        from macos_subprocess_owner import start_macos_owned_subprocess
        return start_macos_owned_subprocess(
            command, gpu_lease_fd=gpu_lease_fd, task_lease_fd=task_lease_fd,
            stop_receipt_path=stop_receipt_path, disconnect_signal=disconnect_signal,
            exit_notice_path=exit_notice_path, termination_grace=termination_grace, **kwargs)
    if sys.platform != "linux":
        with mark_unlaunched_exec_errors():
            return subprocess.Popen(command, **kwargs)
    if disconnect_signal is None:
        disconnect_signal = signal.SIGKILL
    control, child_control = socket.socketpair()
    process = None
    try:
        retained = [child_control.fileno()]
        retained.extend(fd for fd in (gpu_lease_fd, task_lease_fd) if fd is not None)
        receipt_args = [] if stop_receipt_path is None else ['--stop-receipt', str(stop_receipt_path)]
        if disconnect_signal == signal.SIGTERM:
            receipt_args.append('--disconnect-term')
        elif disconnect_signal != signal.SIGKILL:
            raise ValueError('Unsupported subprocess disconnect signal')
        if exit_notice_path is not None:
            receipt_args.extend(['--exit-notice', str(exit_notice_path)])
        if termination_grace is not None:
            grace = termination_grace
            if (isinstance(grace, bool) or not isinstance(grace, (int, float))
                    or not math.isfinite(grace) or grace < 0):
                raise ValueError('termination_grace must be a finite number of seconds >= 0')
            receipt_args.extend(['--stop-timeout', repr(float(grace))])
        if receipt_args:
            receipt_args.append('--')
        with mark_unlaunched_exec_errors():
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()),
                 str(child_control.fileno()), str(gpu_lease_fd) if gpu_lease_fd is not None else "-", *receipt_args, *command],
                pass_fds=tuple(set(retained)), **kwargs)
        child_control.close()
        response = bytearray()
        while not response.endswith(b"\n"):
            part = control.recv(1)
            if not part:
                raise OSError("Subprocess owner exited before command admission")
            response.extend(part)
        admission = json.loads(response)
        if "error" in admission:
            raise get_worker_launch_error(admission)
        owned_process: Any = process
        owned_process._alexandria_control = control
        worker_pid = admission.get("started")
        worker_identity = admission.get("started_identity")
        if (type(worker_pid) is int and worker_pid > 0
                and isinstance(worker_identity, str) and worker_identity):
            owned_process._alexandria_worker_group = (worker_pid, worker_identity)
            if isinstance(control, socket.socket):
                owned_process._alexandria_control = control = _OwnerControl(control, process)
        return process
    except BaseException:
        control.close()
        if process is not None:
            process.wait()
            closed = set()
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None and id(stream) not in closed:
                    closed.add(id(stream))
                    try:
                        stream.close()
                    except BaseException:
                        # Preserve the admission error while closing other pipes.
                        pass
        raise
    finally:
        child_control.close()


class _OwnerControl(socket.socket):
    """A Linux owner's channel. Closing it stops the work, even if the owner was killed.

    A live owner kills its tree when the channel closes. Callers rely on that:
    they stop a worker only while poll() is None, which a killed owner never is,
    and then close the channel (#4005).
    """

    def __init__(self, control, process):
        family, kind, proto = control.family, control.type, control.proto
        fd = control.detach()
        try:
            super().__init__(family=family, type=kind, proto=proto, fileno=fd)
        except BaseException:
            os.close(fd)
            raise
        # Weak, so that a dropped process still closes its channel at once.
        self._process = weakref.ref(process)

    def close(self):
        super().close()
        process = self._process()
        if process is not None:
            _wait_for_orphaned_worker_group_exit(process, timeout=SUBPROCESS_TERMINATE_GRACE_SECONDS)


def _parse_proc_stat_fields(raw):
    """Return the post-comm fields from raw /proc/{pid}/stat bytes."""
    parts = raw.rsplit(b")", 1)
    if len(parts) != 2:
        raise ValueError("Malformed /proc stat record: missing closing parenthesis")
    fields = parts[1].split()
    if len(fields) <= 19:
        raise ValueError("Malformed /proc stat record: insufficient fields")
    return fields


def _read_proc_stat_fields(pid):
    """Read /proc/{pid}/stat as bytes so non-UTF-8 comm names never fail."""
    return _parse_proc_stat_fields(Path(f"/proc/{pid}/stat").read_bytes())


def _get_process_stat(pid):
    """Read state, parenthood, process group, and birth time from one stat read."""
    fields = _read_proc_stat_fields(pid)
    return fields[0], int(fields[1]), int(fields[2]), fields[19].decode("ascii")


def get_process_record(pid):
    """Read kernel parenthood and birth time from one process observation."""
    _state, ppid, _pgrp, identity = _get_process_stat(pid)
    return ppid, identity


def get_process_identity(pid):
    """Read the kernel birth time used to reject recycled PID observations."""
    return get_process_record(pid)[1]


def ensure_procfs_descendant_support():
    """Refuse work if Linux cannot enumerate the live reaper's children."""
    pid = os.getpid()
    # NStgid lists process IDs from the procfs mount's PID namespace down
    # to ours. Even equal numbers in two namespaces are unsafe for pidfds.
    try:
        status = Path("/proc/self/status").read_bytes()
    except OSError as error:
        raise OSError(error.errno, "Subprocess ownership requires a readable procfs status to check the PID namespace") from error
    ids = next((line.split()[1:] for line in status.splitlines() if line.startswith(b"NStgid:")), [])
    if ids != [str(pid).encode()]:
        raise OSError(errno.ENOTSUP, "Subprocess ownership requires procfs in the current PID namespace")
    try:
        Path(f"/proc/{pid}/task/{pid}/children").read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise OSError(error.errno, "Subprocess ownership requires readable Linux procfs task/children support") from error


def _get_descendants_of(root, root_identity):
    """Walk verified descendants of `(root, root_identity)`, rejecting stale PIDs."""
    pending = [(root, root_identity)]
    found = {}
    while pending:
        parent, parent_identity = pending.pop()
        try:
            if get_process_identity(parent) != parent_identity:
                continue
            threads = list(Path(f"/proc/{parent}/task").iterdir())
        except (FileNotFoundError, ProcessLookupError):
            continue
        for thread in threads:
            try:
                children = (thread / "children").read_text(encoding="utf-8", errors="replace").split()
                if get_process_identity(parent) != parent_identity:
                    break
            except (FileNotFoundError, ProcessLookupError):
                continue
            for raw in children:
                if not (raw.isascii() and raw.isdigit()):
                    continue
                pid = int(raw)
                if pid in found:
                    continue
                try:
                    current_parent, identity = get_process_record(pid)
                    if current_parent != parent or get_process_identity(parent) != parent_identity:
                        continue
                except (FileNotFoundError, ProcessLookupError):
                    continue
                found[pid] = identity
                pending.append((pid, identity))
    return found


def get_owned_descendants():
    """Walk this reaper's descendants, rejecting stale parent/child identities."""
    root = os.getpid()
    return _get_descendants_of(root, get_process_identity(root))


def _get_tracked_worker_group(process):
    """Return validated `(worker_pid, birth_time)` for a Linux owned process."""
    group = getattr(process, "_alexandria_worker_group", None)
    if (isinstance(group, tuple) and len(group) == 2
            and type(group[0]) is int and group[0] > 0
            and isinstance(group[1], str) and group[1]):
        return group
    return None


def _get_live_pgrp_members(pgrp):
    """Return `{pid: birth_time}` for live processes in group or session `pgrp`.

    The worker leads its own session. A descendant that moved to another group
    with setpgid() keeps that session, and a live member pins both numbers.
    """
    found = {}
    wanted = str(pgrp).encode("ascii")
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return found
    for entry in entries:
        name = entry.name
        if not (name.isascii() and name.isdigit()):
            continue
        pid = int(name)
        try:
            fields = _read_proc_stat_fields(pid)
        except (OSError, ValueError):
            continue
        if wanted in fields[2:4] and fields[0] not in _DEAD_PROC_STATES:
            found[pid] = fields[19].decode("ascii")
    return found


def _refresh_orphaned_worker_members(process):
    """Discover and prune verified live members of a Linux orphaned worker tree."""
    group = _get_tracked_worker_group(process)
    if group is None:
        return False, None, {}
    worker_pid, worker_identity = group
    existing = getattr(process, "_alexandria_orphaned_members", None)
    pending = list(existing.items()) if isinstance(existing, dict) else []
    pending.append((worker_pid, worker_identity))
    verified = {}
    seen = set()
    leader_pgrp = None
    pgrp_scanned = False
    while pending:
        pid, identity = pending.pop()
        key = (pid, identity)
        if key in seen:
            continue
        seen.add(key)
        try:
            state, _ppid, proc_pgrp, current_identity = _get_process_stat(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
        if current_identity != identity or state in _DEAD_PROC_STATES:
            continue
        verified[pid] = identity
        is_original_leader = pid == worker_pid and identity == worker_identity
        if is_original_leader:
            leader_pgrp = proc_pgrp
        if not pgrp_scanned and proc_pgrp == worker_pid:
            pgrp_members = _get_live_pgrp_members(worker_pid)
            # Re-verify this witness stayed live in worker_pid across the scan
            # so Linux's PGID lifetime invariant rules out PGID reuse.
            try:
                w_state, _w_ppid, w_pgrp, w_identity = _get_process_stat(pid)
            except (FileNotFoundError, ProcessLookupError):
                w_state = w_pgrp = w_identity = None
            if w_identity != identity or w_state in _DEAD_PROC_STATES:
                verified.pop(pid, None)
                continue
            if is_original_leader:
                leader_pgrp = w_pgrp
            if w_pgrp == worker_pid:
                pgrp_scanned = True
                for gpid, gidentity in pgrp_members.items():
                    if (gpid, gidentity) not in seen:
                        pending.append((gpid, gidentity))
        for child_pid, child_identity in _get_descendants_of(pid, identity).items():
            if (child_pid, child_identity) not in seen:
                pending.append((child_pid, child_identity))
    leader_live = verified.get(worker_pid) == worker_identity
    if not leader_live:
        leader_pgrp = None
    process._alexandria_orphaned_members = verified
    return leader_live, leader_pgrp, verified


def _is_orphaned_worker_group_running(process, *, returncode=None):
    """Whether a Linux worker survived abnormal death of its owner process."""
    if sys.platform != "linux":
        return False
    if _get_tracked_worker_group(process) is None:
        return False
    if returncode is None:
        returncode = process.poll()
    if not (isinstance(returncode, int) and not isinstance(returncode, bool) and returncode < 0):
        return False
    _leader_live, _leader_pgrp, members = _refresh_orphaned_worker_members(process)
    return bool(members)


def _send_verified_pid_signal(pid, identity, sig):
    """Signal one process by verified birth time through a pidfd."""
    pidfds = ensure_pidfd_support()
    descriptor = None
    try:
        descriptor = pidfds.pidfd_open(pid, 0)
        state, _ppid, _pgrp, current_identity = _get_process_stat(pid)
        if current_identity != identity or state in _DEAD_PROC_STATES:
            return False
        if sig in _ORPHAN_WAKE_SIGNALS:
            try:
                pidfds.pidfd_send_signal(descriptor, signal.SIGCONT, None, 0)
            except ProcessLookupError:
                return False
        pidfds.pidfd_send_signal(descriptor, sig, None, 0)
        return True
    except (FileNotFoundError, ProcessLookupError):
        return False
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _signal_orphaned_worker_group(process, sig):
    """Signal a verified surviving Linux worker group after abnormal owner death."""
    if sys.platform != "linux":
        return False
    group = _get_tracked_worker_group(process)
    if group is None:
        return False
    returncode = process.poll()
    if not (isinstance(returncode, int) and not isinstance(returncode, bool) and returncode < 0):
        return False
    worker_pid, worker_identity = group
    leader_live, leader_pgrp, members = _refresh_orphaned_worker_members(process)
    if not members:
        return False
    signaled = False
    signaled_pgrp = None
    if leader_live and leader_pgrp == worker_pid:
        try:
            state, _ppid, pgrp, current_identity = _get_process_stat(worker_pid)
        except (FileNotFoundError, ProcessLookupError):
            state = None
            pgrp = None
            current_identity = None
        if current_identity == worker_identity and pgrp == worker_pid and state not in _DEAD_PROC_STATES:
            if sig in _ORPHAN_WAKE_SIGNALS:
                try:
                    os.killpg(worker_pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
            try:
                os.killpg(worker_pid, sig)
                signaled = True
                signaled_pgrp = worker_pid
            except ProcessLookupError:
                pass
    for pid, identity in list(members.items()):
        if signaled_pgrp is not None:
            try:
                _state, _ppid, pgrp, current_identity = _get_process_stat(pid)
            except (FileNotFoundError, ProcessLookupError):
                continue
            if current_identity != identity or pgrp == signaled_pgrp:
                continue
        if _send_verified_pid_signal(pid, identity, sig):
            signaled = True
    return signaled


def _wait_for_orphaned_worker_group_exit(process, timeout):
    """Wait until a signaled orphaned worker tree exits, or fail loudly."""
    deadline = time.monotonic() + timeout
    while _is_orphaned_worker_group_running(process):
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(getattr(process, "args", process), timeout)
        _signal_orphaned_worker_group(process, signal.SIGKILL)
        time.sleep(.01)


@functools.cache
def ensure_pidfd_support():
    """Select and verify stable kernel handles before admitting any worker.

    Resolved once per process: the implementation and the kernel's answer do
    not change while it runs. A failed probe raises and is not cached.

    The probe opens a pidfd for this process AND sends it signal 0, so a host
    whose seccomp profile allows pidfd_open but filters pidfd_send_signal is
    refused at admission instead of failing mid-cleanup. The error names the
    step that failed.
    """
    pidfd_open = getattr(os, "pidfd_open", None)
    pidfd_send_signal = getattr(signal, "pidfd_send_signal", None)
    if callable(pidfd_open) and callable(pidfd_send_signal):
        pidfds = SimpleNamespace(implementation="python", pidfd_open=pidfd_open,
                                 pidfd_send_signal=pidfd_send_signal)
    else:
        # Some Python builds omit these APIs even when libc provides them.
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            libc.pidfd_open.argtypes = (ctypes.c_int, ctypes.c_uint)
            libc.pidfd_open.restype = ctypes.c_int
            libc.pidfd_send_signal.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint)
            libc.pidfd_send_signal.restype = ctypes.c_int
        except AttributeError as error:
            raise OSError(errno.ENOSYS, "Linux subprocess ownership requires pidfd APIs") from error

        def open_pidfd(pid, flags):
            descriptor = libc.pidfd_open(pid, flags)
            if descriptor < 0:
                code = ctypes.get_errno()
                raise OSError(code, f"pidfd_open failed: {os.strerror(code)}")
            return descriptor

        def send_pidfd_signal(descriptor, sig, info, flags):
            if libc.pidfd_send_signal(descriptor, sig, info, flags) < 0:
                code = ctypes.get_errno()
                raise OSError(code, f"pidfd_send_signal failed: {os.strerror(code)}")

        pidfds = SimpleNamespace(implementation="libc", pidfd_open=open_pidfd,
                                 pidfd_send_signal=send_pidfd_signal)
    descriptor = None
    step = "pidfd_open"
    try:
        descriptor = pidfds.pidfd_open(os.getpid(), 0)
        step = "pidfd_send_signal"
        pidfds.pidfd_send_signal(descriptor, 0, None, 0)
    except OSError as error:
        raise OSError(error.errno, f"Linux subprocess ownership requires working pidfd support: "
                                   f"{step} probe failed ({os.strerror(error.errno) if error.errno else error})"
                      ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return pidfds


def apply_descendant_signal(pidfds, sig, delivered):
    """Signal owned identities through pidfds, never recycled numeric PIDs."""
    for pid, identity in get_owned_descendants().items():
        key = (pid, identity, sig)
        if key in delivered:
            continue
        descriptor = None
        try:
            descriptor = pidfds.pidfd_open(pid, 0)
            if get_process_identity(pid) != identity:
                continue
            pidfds.pidfd_send_signal(descriptor, sig, None, 0)
            delivered.add(key)
        except (ProcessLookupError, FileNotFoundError):
            continue
        finally:
            if descriptor is not None:
                os.close(descriptor)


def ensure_owned_descendants_stopped(pidfds):
    """Retain ownership while exceptional shutdown reaps all remaining work."""
    delivered = set()
    reported = False
    while True:
        try:
            apply_descendant_signal(pidfds, signal.SIGCONT, delivered)
            apply_descendant_signal(pidfds, signal.SIGKILL, delivered)
        except OSError as error:
            if not reported:
                print(f"ERROR: Could not stop owned subprocess: {error}; retaining ownership", file=sys.stderr, flush=True)
                reported = True
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                break
        select.select([], [], [], .05)


def run_owned_command(control, command, *, disconnect_signal=None, stop_timeout=None, exit_notice_path=None):
    """Retain the command's lifecycle until every adopted descendant exits."""
    if disconnect_signal is None:
        disconnect_signal = signal.SIGKILL
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Could not establish subprocess ownership")
    pidfds = ensure_pidfd_support()
    ensure_procfs_descendant_support()
    received = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda value, frame: received.append(value))
    with mark_unlaunched_exec_errors():
        process = subprocess.Popen(command, start_new_session=True)
    buffer = b""
    root_result = None
    stopping = None
    stopping_started = None
    paused = False
    delivered = set()
    connected = True
    try:
        worker_identity = get_process_identity(process.pid)
        control.sendall(json.dumps({
            "started": process.pid,
            "started_identity": worker_identity,
        }).encode() + b"\n")
        while True:
            while True:
                try:
                    pid, result = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    return root_result
                if pid == 0:
                    break
                if pid == process.pid:
                    root_result = os.waitstatus_to_exitcode(result)
                    process.returncode = root_result
                    if exit_notice_path is not None:
                        save_owned_exit_notice(exit_notice_path, root_result)
            readable, _, _ = select.select([control] if connected else [], [], [], .05)
            if readable:
                data = control.recv(4096)
                if not data:
                    connected = False
                    received.append(disconnect_signal)
                buffer += data
                while b"\n" in buffer:
                    message, buffer = buffer.split(b"\n", 1)
                    received.append(int(message))
            for sig in received:
                if sig == signal.SIGSTOP:
                    paused = True
                    delivered.clear()
                elif sig == signal.SIGCONT:
                    paused = False
                    delivered.clear()
                    apply_descendant_signal(pidfds, sig, delivered)
                elif sig == signal.SIGKILL or stopping != signal.SIGKILL:
                    stopping = sig
                    delivered.clear()
            received.clear()
            if stopping is not None:
                if stopping_started is None:
                    stopping_started = time.monotonic()
                if (stop_timeout is not None and stopping != signal.SIGKILL
                        and time.monotonic() - stopping_started >= stop_timeout):
                    stopping = signal.SIGKILL
                    delivered.clear()
                apply_descendant_signal(pidfds, signal.SIGCONT, delivered)
                apply_descendant_signal(pidfds, stopping, delivered)
            elif paused:
                apply_descendant_signal(pidfds, signal.SIGSTOP, delivered)

    except BaseException:
        ensure_owned_descendants_stopped(pidfds)
        raise


# Standalone queue/remote launchers also deploy this module by itself. Missing
# optional evidence code must not disable process ownership; verification
# explicitly refuses an absent loaded-code identity.
try:
    from loaded_module_code import get_current_loaded_module_code_sha256 as _get_loaded_verification_code
except ModuleNotFoundError as error:
    if error.name != 'loaded_module_code':
        raise
    _LOADED_SPEECH_VERIFICATION_CODE_SHA256 = None
else:
    _LOADED_SPEECH_VERIFICATION_CODE_SHA256 = _get_loaded_verification_code()


def exit_with_owned_result(result):
    """End this owner process with the owned command's result.

    A command killed by a signal kills the owner with the same signal, so the
    caller sees -signal as the returncode on Linux and macOS alike.
    """
    if result < 0:
        if -result != signal.SIGKILL:
            signal.signal(-result, signal.SIG_DFL)
        os.kill(os.getpid(), -result)
    sys.exit(result)


if __name__ == "__main__":
    command = sys.argv[3:]
    stop_receipt_path = None
    disconnect_signal = signal.SIGKILL
    exit_notice_path = None
    stop_timeout = None
    has_options = False
    while command[:1] in (['--stop-receipt'], ['--disconnect-term'], ['--exit-notice'],
                          ['--stop-timeout']):
        has_options = True
        option = command.pop(0)
        if option == '--disconnect-term':
            disconnect_signal = signal.SIGTERM
        elif option == '--stop-receipt':
            stop_receipt_path = command.pop(0)
        elif option == '--stop-timeout':
            stop_timeout = float(command.pop(0))
            if not math.isfinite(stop_timeout) or stop_timeout < 0:
                raise ValueError('Invalid subprocess stop timeout')
        else:
            exit_notice_path = command.pop(0)
    if has_options:
        if len(command) < 2 or command[0] != '--':
            raise ValueError('Invalid subprocess ownership arguments')
        command = command[1:]
    with socket.socket(fileno=int(sys.argv[1])) as control:
        try:
            if sys.argv[2] != "-":
                from experiments.gpu_guard import is_queue_lock_held_by_us
                descriptor = int(sys.argv[2])
                if os.environ.get("ALEXANDRIA_GPU_LOCK_FD") != str(descriptor):
                    raise OSError("GPU lease descriptor does not match task environment")
                if not is_queue_lock_held_by_us():
                    raise OSError("GPU lease has no verified ancestor owner")
                os.environ["ALEXANDRIA_GPU_LOCK_PID"] = str(os.getpid())
            result = run_owned_command(control, command, disconnect_signal=disconnect_signal,
                                       stop_timeout=stop_timeout, exit_notice_path=exit_notice_path)
            if stop_receipt_path is not None:
                # run_owned_command returns only after waitpid proves there are
                # no remaining descendants, including adopted detached children.
                save_subprocess_stop_receipt(stop_receipt_path)
        except (OSError, RuntimeError) as error:
            control.sendall(json.dumps(get_worker_launch_error_message(error)).encode() + b"\n")
            raise
    exit_with_owned_result(result)
