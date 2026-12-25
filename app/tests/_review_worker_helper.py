"""Pre-warmed POSIX fork-server worker runner for native three-pass recovery tests.

Spawns one persistent fork-server child process per test interpreter (importing
``three_pass_generate`` and test fixtures once), then handles each worker
invocation by calling ``os.fork()`` to run ``three_pass_generate.main`` inside a
real OS child process with:

- real ``ALEXANDRIA_DATA_DIR`` and the real ``worker.get_runtime_data_dir()``;
- real ``os._exit(87)`` at checkpoint boundaries (no stack unwinding);
- real OS ``os.pipe()`` + ``os.dup2()`` capture of fd 1 (stdout) and fd 2 (stderr);
- bounded wait timeout with ``SIGKILL`` + reap on expiry;
- clean ``atexit`` shutdown with zero orphan processes or ``ResourceWarning``s.

Falls back to ``subprocess.run`` on non-POSIX platforms (Windows).
"""
import atexit
from contextlib import ExitStack, suppress
import copy
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1]
# Both waits end when the worker is done or ready. A run took over 25 s at a load
# of 52, and a start took 17 s on a third of a processor core (#3969).
DEFAULT_TIMEOUT = 180.0
STARTUP_TIMEOUT = 120.0


def _legacy_factory(fixtures, payloads, fail=(), calls=None, failover_used=False):
    """Content-addressed transport that classifies legacy SOURCE TEXT prompts first."""
    def create(**kwargs):
        messages = kwargs.get('messages', [])
        text = ' '.join(
            str(message.get('content', ''))
            for message in messages
            if isinstance(message, dict)
        )
        if messages and 'SOURCE TEXT:' in str(messages[-1].get('content', '')):
            tag = 'segment'
        elif fixtures.P3_MARK in text or 'instruct' in text.lower() or 'delivery' in text.lower():
            tag = 'instruct'
        elif 'speaker' in text.lower() or 'roster' in text.lower():
            tag = 'attribute'
        else:
            tag = 'segment'
        payload = fixtures._pick(tag, payloads, fail, calls, text)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload)),
                    finish_reason='stop',
                )
            ],
            usage=None,
        )

    def factory(*_args, **_kwargs):
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        if failover_used:
            client.secondary_model = 'matrix-failover-model'
            client.switched = True
        return client

    return factory


def _make_choose_by_window(fixtures, orig_pick):
    def choose(tag, payloads, fail, calls, text=''):
        response = orig_pick(tag, payloads, fail, calls, text)
        if tag == 'attribute' and len(fixtures._prompt_batch(text)) < 4:
            for row in response:
                row['speaker'] = {'MIRA': 'DANA', 'DANA': 'MIRA'}.get(row['speaker'], row['speaker'])
        return response

    return choose


def _make_earlier_instruct(orig_pick):
    def earlier(tag, payloads, fail, calls, text=''):
        rows = orig_pick(tag, payloads, fail, calls, text)
        if tag == 'instruct':
            for row in rows:
                row['instruct'] = 'Quiet and wary.'
        return rows

    return earlier


def _execute_worker_request(req, worker, llm_provider, fixtures):
    """Execute one worker request inside a dedicated OS child process."""
    env = req.get('env')
    if env is not None:
        os.environ.clear()
        os.environ.update(env)
    os.environ['ALEXANDRIA_DATA_DIR'] = req['root']
    core_mod = sys.modules.get('core')
    if core_mod is not None:
        core_mod.DATA_DIR = os.path.abspath(req['root'])
    sys.argv = ['three_pass_generate.py', *req['command_args']]

    failure = req.get('failure', '')
    boundary = req.get('boundary', 'settled')
    stage = req.get('stage')
    exit_on = req.get('exit_on')
    ensure_ideal_settings_rv = tuple(req.get('ensure_ideal_settings_rv', [None, {}, 'offline']))
    pick_override = req.get('pick_override')
    fail_second_on_prefix = bool(req.get('fail_second_on_prefix', False))
    failed_passes = req.get('failed_passes')
    run_three_pass_wrapper = req.get('run_three_pass_wrapper')
    sdk_wire = bool(req.get('sdk_wire', False))
    sdk_mode = req.get('sdk_mode')
    legacy_transport = bool(req.get('legacy_transport', False))

    orig_save = worker._save_three_pass_checkpoint
    orig_pick = fixtures._pick
    saved_prefix = [False]

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(worker, 'ensure_ideal_settings', return_value=ensure_ideal_settings_rv)
        )

        if sdk_wire:
            if sdk_mode in ('segment', 'segment_failed'):
                def _sdk_save_then_exit(*args, **kwargs):
                    orig_save(*args, **kwargs)
                    if args[2] == sdk_mode:
                        sys.stdout.flush()
                        sys.stderr.flush()
                        os._exit(87)

                stack.enter_context(
                    patch.object(worker, '_save_three_pass_checkpoint', side_effect=_sdk_save_then_exit)
                )
            if sdk_mode == 'segment_failed':
                factory = fixtures._factory(fixtures._payloads(), fail=('segment',))
            elif sdk_mode == 'offline':
                factory = fixtures._factory(fixtures._payloads())
            else:
                sdk = llm_provider.OpenAI
                stack.enter_context(
                    patch.object(llm_provider, 'OpenAI', side_effect=lambda **kw: sdk(**kw, max_retries=0))
                )
                factory = llm_provider.make_run_client
        else:
            if exit_on is not None or boundary != 'settled':
                target_stage = stage if stage is not None else failure + '_failed'

                def _save_then_exit(*args, **kwargs):
                    orig_save(*args, **kwargs)
                    if exit_on is None:
                        should_exit = args[2] == target_stage
                    elif exit_on == 'never':
                        should_exit = False
                    elif exit_on == 'instruct':
                        should_exit = args[2] == 'instruct'
                    elif exit_on == 'segment_2':
                        should_exit = args[2] == 'segment' and args[4] == 2
                    elif exit_on == 'instruct_nonempty':
                        should_exit = args[2] == 'instruct' and len(args[6]) > 0
                    elif exit_on == 'record_prefix':
                        if args[2] == 'segment' and args[4] == 1:
                            saved_prefix[0] = True
                        should_exit = False
                    else:
                        raise ValueError(f'Unknown exit_on mode: {exit_on!r}')
                    if should_exit:
                        sys.stdout.flush()
                        sys.stderr.flush()
                        os._exit(87)

                stack.enter_context(
                    patch.object(worker, '_save_three_pass_checkpoint', side_effect=_save_then_exit)
                )

            if pick_override == 'choose_by_window':
                stack.enter_context(
                    patch.object(fixtures, '_pick', side_effect=_make_choose_by_window(fixtures, orig_pick))
                )
            elif pick_override == 'earlier_instruct':
                stack.enter_context(
                    patch.object(fixtures, '_pick', side_effect=_make_earlier_instruct(orig_pick))
                )
            elif pick_override is not None:
                raise ValueError(f'Unknown pick_override mode: {pick_override!r}')
            elif boundary == 'after-prefix':
                def _fail_second(tag, payloads, fail, calls, text=''):
                    should_fail = (
                        saved_prefix[0]
                        if fail_second_on_prefix
                        else ('DANA walked' in text.split('SOURCE TEXT:')[-1])
                    )
                    if tag == 'segment' and should_fail:
                        raise RuntimeError('synthetic second chunk failure')
                    return orig_pick(tag, payloads, fail, calls, text)

                stack.enter_context(patch.object(fixtures, '_pick', side_effect=_fail_second))

            if failed_passes is None:
                resolved_failed = (failure,) if failure and boundary != 'after-prefix' else ()
            else:
                resolved_failed = tuple(failed_passes)
            if legacy_transport:
                factory = _legacy_factory(fixtures, fixtures._payloads(), fail=resolved_failed)
            else:
                factory = fixtures._factory(fixtures._payloads(), fail=resolved_failed)

        if run_three_pass_wrapper == 'observe_rescue_policy':
            orig_run = worker.run_three_pass

            def _observe_policy(*args, **kwargs):
                print(
                    'RESCUE POLICY',
                    json.dumps([kwargs['context_windows'], kwargs['context_rescue_retries']]),
                    flush=True,
                )
                return orig_run(*args, **kwargs)

            stack.enter_context(patch.object(worker, 'run_three_pass', side_effect=_observe_policy))
        elif run_three_pass_wrapper is not None:
            raise ValueError(f'Unknown run_three_pass_wrapper mode: {run_three_pass_wrapper!r}')

        try:
            worker.main(client_factory=factory)
        except SystemExit as exc:
            if isinstance(exc.code, int):
                return exc.code
            if exc.code is None:
                return 0
            sys.stderr.write(f'{exc.code}\n')
            return 1
        return 0


def _fork_and_run_request(req, worker, llm_provider, fixtures, ctrl_fds):
    """Fork a clean OS grandchild, capture fd 1 & fd 2 via pipes, and enforce timeout."""
    timeout = float(req.get('timeout', DEFAULT_TIMEOUT))
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()

    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            os.close(out_r)
            os.close(err_r)
            for fd in ctrl_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            os.dup2(out_w, 1)
            os.dup2(err_w, 2)
            os.close(out_w)
            os.close(err_w)
            code = _execute_worker_request(req, worker, llm_provider, fixtures)
        finally:
            if sys.exc_info()[0] is not None:
                traceback.print_exc()
            with suppress(OSError, ValueError):
                sys.stdout.flush()
            with suppress(OSError, ValueError):
                sys.stderr.flush()
            os._exit(code)

    os.close(out_w)
    os.close(err_w)
    os.set_blocking(out_r, False)
    os.set_blocking(err_r, False)

    out_chunks = []
    err_chunks = []
    deadline = time.monotonic() + timeout
    timed_out = False
    status = None

    selector = selectors.DefaultSelector()
    selector.register(out_r, selectors.EVENT_READ, out_chunks)
    selector.register(err_r, selectors.EVENT_READ, err_chunks)
    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            events = selector.select(timeout=min(remaining, 0.05))
            for key, _ in events:
                try:
                    chunk = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    selector.unregister(key.fd)
                    os.close(key.fd)
                else:
                    key.data.append(chunk)

        if not timed_out:
            while True:
                waited_pid, waited_status = os.waitpid(pid, os.WNOHANG)
                if waited_pid == pid:
                    status = waited_status
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                time.sleep(min(remaining, 0.005))

        if timed_out:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status = os.waitpid(pid, 0)
    finally:
        for key in list(selector.get_map().values()):
            selector.unregister(key.fd)
            try:
                os.close(key.fd)
            except OSError:
                pass
        selector.close()

    stdout_text = b''.join(out_chunks).decode('utf-8', errors='replace')
    stderr_text = b''.join(err_chunks).decode('utf-8', errors='replace')
    if timed_out:
        return {'timeout': True, 'stdout': stdout_text, 'stderr': stderr_text}
    code = os.waitstatus_to_exitcode(status)
    return {'timeout': False, 'returncode': code, 'stdout': stdout_text, 'stderr': stderr_text}


class _ForkWorkerServer:
    """Manages one persistent pre-warmed POSIX fork-server child process."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc = None
        self._parent_pid = None
        self._stderr_file = None

    @staticmethod
    def _read_stderr_tail(stderr_file, limit=2000):
        if stderr_file is None:
            return ''
        with suppress(OSError, ValueError):
            stderr_file.flush()
            stderr_file.seek(0)
            data = stderr_file.read()
            if len(data) > limit:
                return data[-limit:].strip()
            return data.strip()
        return ''

    @staticmethod
    def _cleanup_failed_start(proc, stderr_file):
        if proc.stdin is not None and not proc.stdin.closed:
            with suppress(OSError):
                proc.stdin.close()
        if proc.stdout is not None and not proc.stdout.closed:
            with suppress(OSError):
                proc.stdout.close()
        if proc.poll() is None:
            with suppress(OSError):
                proc.kill()
        with suppress(OSError, subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        if stderr_file is not None:
            with suppress(OSError):
                stderr_file.close()

    @staticmethod
    def _read_startup_line(stream, deadline, stderr_file):
        fd = stream.fileno()
        was_blocking = os.get_blocking(fd)
        raw_line = bytearray()
        selector = selectors.DefaultSelector()
        try:
            os.set_blocking(fd, False)
            selector.register(fd, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    err_tail = _ForkWorkerServer._read_stderr_tail(stderr_file)
                    suffix = f': {err_tail}' if err_tail else ''
                    raise RuntimeError(
                        f'Fork worker server timed out after {STARTUP_TIMEOUT:.0f}s during startup{suffix}'
                    )
                ready_events = selector.select(timeout=remaining)
                if not ready_events:
                    err_tail = _ForkWorkerServer._read_stderr_tail(stderr_file)
                    suffix = f': {err_tail}' if err_tail else ''
                    raise RuntimeError(
                        f'Fork worker server timed out after {STARTUP_TIMEOUT:.0f}s during startup{suffix}'
                    )
                try:
                    chunk = os.read(fd, 1)
                except BlockingIOError:
                    continue
                if not chunk:
                    break
                raw_line.extend(chunk)
                if chunk == b'\n':
                    break
        finally:
            selector.close()
            with suppress(OSError):
                os.set_blocking(fd, was_blocking)
        return raw_line.decode('utf-8', errors='replace')

    def _start_locked(self):
        self._shutdown_locked()
        env = dict(os.environ)
        env.pop('ALEXANDRIA_DATA_DIR', None)
        stderr_file = tempfile.TemporaryFile(mode='w+', encoding='utf-8', errors='replace')
        try:
            proc = subprocess.Popen(
                [sys.executable, '-m', 'tests._review_worker_helper', '--serve'],
                cwd=str(APP_DIR),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                encoding='utf-8',
                bufsize=1,
                env=env,
            )
        except Exception:
            with suppress(OSError):
                stderr_file.close()
            raise

        try:
            assert proc.stdout is not None
            deadline = time.monotonic() + STARTUP_TIMEOUT
            ready_line = self._read_startup_line(proc.stdout, deadline, stderr_file)
            if not ready_line:
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
                err_tail = self._read_stderr_tail(stderr_file)
                suffix = f': {err_tail}' if err_tail else ''
                raise RuntimeError(f'Fork worker server failed to start (rc={proc.returncode}){suffix}')
            try:
                ready = json.loads(ready_line)
            except json.JSONDecodeError as exc:
                err_tail = self._read_stderr_tail(stderr_file)
                suffix = f'\nstderr:\n{err_tail}' if err_tail else ''
                raise RuntimeError(
                    f'Fork worker server returned invalid startup JSON ({exc}): {ready_line!r}{suffix}'
                ) from exc
            if not ready.get('ready'):
                err = ready.get('error', 'unknown startup error')
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
                err_tail = self._read_stderr_tail(stderr_file)
                suffix = f'\nstderr:\n{err_tail}' if err_tail else ''
                raise RuntimeError(f'Fork worker server startup error: {err}{suffix}')
        except BaseException:
            self._cleanup_failed_start(proc, stderr_file)
            raise

        self._proc = proc
        self._parent_pid = os.getpid()
        self._stderr_file = stderr_file

    def _ensure_running_locked(self):
        if (
            self._proc is None
            or self._parent_pid != os.getpid()
            or self._proc.poll() is not None
        ):
            self._start_locked()

    def run(self, req):
        with self._lock:
            self._ensure_running_locked()
            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(req) + '\n')
            proc.stdin.flush()
            response_line = proc.stdout.readline()
            if not response_line:
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=2)
                err_tail = self._read_stderr_tail(self._stderr_file)
                rc = proc.returncode
                self._shutdown_locked()
                rc_part = f' (rc={rc})' if rc is not None else ''
                suffix = f': {err_tail}' if err_tail else ''
                raise RuntimeError(f'Fork worker server exited unexpectedly{rc_part}{suffix}')
            return json.loads(response_line)

    def _shutdown_locked(self):
        proc = self._proc
        owner_pid = self._parent_pid
        stderr_file = self._stderr_file
        self._proc = None
        self._parent_pid = None
        self._stderr_file = None
        if proc is None:
            if stderr_file is not None:
                with suppress(OSError):
                    stderr_file.close()
            return
        if owner_pid != os.getpid():
            proc._child_created = False
            if proc.stdin is not None and not proc.stdin.closed:
                with suppress(OSError):
                    proc.stdin.close()
            if proc.stdout is not None and not proc.stdout.closed:
                with suppress(OSError):
                    proc.stdout.close()
            if stderr_file is not None:
                with suppress(OSError):
                    stderr_file.close()
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                with suppress(OSError):
                    proc.stdin.write(json.dumps({'cmd': 'shutdown'}) + '\n')
                    proc.stdin.flush()
                with suppress(OSError):
                    proc.stdin.close()
        finally:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout is not None and not proc.stdout.closed:
                with suppress(OSError):
                    proc.stdout.close()
            if stderr_file is not None:
                with suppress(OSError):
                    stderr_file.close()

    def shutdown(self):
        with self._lock:
            self._shutdown_locked()


_SERVER = _ForkWorkerServer()
atexit.register(_SERVER.shutdown)


def shutdown_worker_server():
    """Explicitly shut down the pre-warmed fork server (if running)."""
    _SERVER.shutdown()


def run_worker(
    h,
    command_args,
    *,
    failure='',
    boundary='settled',
    stage=None,
    exit_on=None,
    ensure_ideal_settings_rv=(None, {}, 'offline'),
    pick_override=None,
    fail_second_on_prefix=False,
    failed_passes=None,
    run_three_pass_wrapper=None,
    sdk_wire=False,
    sdk_mode=None,
    legacy_transport=False,
    timeout=DEFAULT_TIMEOUT,
):
    """Run ``three_pass_generate.main`` in a real OS child process."""
    env = dict(os.environ, ALEXANDRIA_DATA_DIR=str(h.root))
    req = {
        'root': str(h.root),
        'env': env,
        'command_args': list(command_args),
        'failure': failure,
        'boundary': boundary,
        'stage': stage,
        'exit_on': exit_on,
        'ensure_ideal_settings_rv': list(ensure_ideal_settings_rv),
        'pick_override': pick_override,
        'fail_second_on_prefix': fail_second_on_prefix,
        'failed_passes': list(failed_passes) if failed_passes is not None else None,
        'run_three_pass_wrapper': run_three_pass_wrapper,
        'sdk_wire': sdk_wire,
        'sdk_mode': sdk_mode,
        'legacy_transport': legacy_transport,
        'timeout': timeout,
    }

    if os.name == 'posix' and hasattr(os, 'fork'):
        resp = _SERVER.run(req)
        if resp.get('timeout'):
            raise subprocess.TimeoutExpired(
                cmd=['three_pass_generate.py', *command_args],
                timeout=timeout,
                output=resp.get('stdout', ''),
                stderr=resp.get('stderr', ''),
            )
        return SimpleNamespace(
            returncode=resp['returncode'],
            stdout=resp['stdout'],
            stderr=resp['stderr'],
        )

    proc = subprocess.run(
        [sys.executable, '-m', 'tests._review_worker_helper', '--run-once'],
        input=json.dumps(req),
        cwd=str(APP_DIR),
        text=True,
        encoding='utf-8',
        capture_output=True,
        timeout=timeout,
        env=env,
    )
    return SimpleNamespace(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


def make_fast_review15_case(source=None):
    """Return a Review15Regressions case whose ``_worker`` and ``_fresh_control`` use the fork server."""
    from tests import test_recovery_validation_matrix as fixtures
    from tests import test_review15_regressions as review15

    if source is None:
        source = review15.gap.fixtures.SOURCE

    class _FastReview15Case(review15.Review15Regressions):
        def _harness(self, src=review15.gap.fixtures.SOURCE):
            super()._harness(src)
            self.native._fresh_control = self._fresh_control

        def _worker(self, command, *, failure='', boundary='settled', stage=None, exit_code=0):
            child = run_worker(
                self.h,
                command[3:],
                failure=failure,
                boundary=boundary,
                stage=stage,
            )
            self.assertEqual(exit_code, child.returncode, child.stderr + child.stdout)
            return child.stdout

        def _fresh_control(self):
            control = fixtures._Harness(
                {'case': 'undamaged-control'},
                config=copy.deepcopy(self.h.config),
                source_text=review15.gap.MULTI_SOURCE,
            )
            try:
                command, *_ = control.admit()
                proc = run_worker(control, command[3:])
                self.assertEqual(0, proc.returncode, proc.stderr + proc.stdout)
                rows = control.rows()
                self.assertEqual(20, len(rows))
                return rows
            finally:
                control.close()

    case = _FastReview15Case()
    case._harness(source)
    return case


def _serve_main():
    ctrl_in_fd = os.dup(0)
    ctrl_out_fd = os.dup(1)
    devnull_r = os.open(os.devnull, os.O_RDONLY)
    devnull_w = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_r, 0)
    os.dup2(devnull_w, 1)
    os.close(devnull_r)
    os.close(devnull_w)

    ctrl_in = os.fdopen(ctrl_in_fd, 'r', encoding='utf-8')
    ctrl_out = os.fdopen(ctrl_out_fd, 'w', encoding='utf-8', buffering=1)
    ctrl_fds = (ctrl_in_fd, ctrl_out_fd)

    ready_sent = False
    try:
        import llm_provider
        import three_pass_generate as worker
        from tests import test_recovery_validation_matrix as fixtures
        ctrl_out.write(json.dumps({'ready': True}) + '\n')
        ctrl_out.flush()
        ready_sent = True
    finally:
        if not ready_sent:
            ctrl_out.write(json.dumps({'ready': False, 'error': traceback.format_exc()}) + '\n')
            ctrl_out.flush()

    for line in ctrl_in:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get('cmd') == 'shutdown':
            break
        resp = _fork_and_run_request(req, worker, llm_provider, fixtures, ctrl_fds)
        ctrl_out.write(json.dumps(resp) + '\n')
        ctrl_out.flush()
    return 0


def _run_once_main():
    req = json.loads(sys.stdin.read())
    import llm_provider
    import three_pass_generate as worker
    from tests import test_recovery_validation_matrix as fixtures

    return _execute_worker_request(req, worker, llm_provider, fixtures)


if __name__ == '__main__':
    if '--serve' in sys.argv:
        raise SystemExit(_serve_main())
    if '--run-once' in sys.argv:
        raise SystemExit(_run_once_main())
    raise SystemExit('Usage: python -m tests._review_worker_helper [--serve|--run-once]')
