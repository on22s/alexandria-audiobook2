"""Shared synthetic fixtures and portable capability gates.

can_symlink() caches real file and directory link attempts once per process;
@skip_unless_symlink skips only when that probe fails, with its explicit reason.
can_fork() checks multiprocessing's available start methods, not the OS name.
get_fixture_process_context() defaults to spawn: targets must be module-level,
picklable callables with explicit arguments, not inherited globals or closures.
Use require_fork=True only for fixtures whose semantics need inherited state;
it raises SkipTest when fork is unavailable. Consumers opt in separately.
"""

from contextlib import ExitStack, contextmanager, nullcontext
import functools
import gc
from http.server import BaseHTTPRequestHandler
import inspect
import json
import locale
import logging
import os
from pathlib import Path
from pathlib import PurePosixPath
import pickle
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from unittest.mock import patch

from api_test_support import use_private_cpu_fixture_lock
from tests.lock_watch import HANG_SECONDS


logger = logging.getLogger(__name__)


def get_deep_json_array():
    """Valid JSON that exceeds the decoder stack even on Python 3.14 with a 64 MiB stack."""
    return b'[' * 1_000_000 + b'0' + b']' * 1_000_000


@contextmanager
def _time_started_threads():
    """Yield a list. Each thread that this one starts, or its helpers start, adds its CPU time when it ends."""
    seconds, inside, start = [], threading.local(), threading.Thread.start
    inside.on = True

    def start_timed(thread):
        if getattr(inside, 'on', False):
            run = thread.run

            def run_timed():
                inside.on = True
                try:
                    run()
                finally:
                    seconds.append(time.thread_time())   # the clock of a new thread starts at zero
            thread.run = run_timed
        start(thread)

    with patch.object(threading.Thread, 'start', start_timed):
        yield seconds


def get_cpu_seconds(call):
    """Return the CPU time of call(), which other programs and threads hardly change.

    A thread that call() starts and waits for counts too: on Windows a scan with a
    deadline runs in one. Any other thread of the process does not (#4523).

    The garbage collector stays off: a full collection takes longer the more a test
    process holds, and it would count for the call during which it happens to run.
    """
    was_on = gc.isenabled()
    gc.disable()
    try:
        if not hasattr(time, 'thread_time'):
            started = time.process_time()
            call()
            return time.process_time() - started
        with _time_started_threads() as helpers:
            started = time.thread_time()
            call()
            own = time.thread_time() - started
        return own + sum(helpers)
    finally:
        if was_on:
            gc.enable()


def assert_linear_time(case, read, get_text, count):
    """Fail if read() takes far longer than four times as long for four times the text.

    It takes 4 times as long if its time is linear, 16 times if it is quadratic, and 8
    times is the limit. A number of seconds would be a limit for the computer instead.
    """
    # A CPU clock on Windows moves in steps of 15.6 ms, so one short call can read as zero
    # (#4523). The average of three calls is at most 5.2 ms off. That error in `large` and
    # 8 times in `small` is 47 ms, which the .05 seconds cover.
    calls = 3 if sys.platform == 'win32' else 1

    def get_seconds(source):
        def repeat():
            for _ in range(calls):
                read(source)
        return get_cpu_seconds(repeat) / calls

    text, long_text = get_text(count), get_text(4 * count)
    small = large = float('inf')
    for _ in range(3):   # a disturbed run is only ever slower
        small = min(small, get_seconds(text))
        large = min(large, get_seconds(long_text))
        if large < 8 * small + .05:
            return
    case.fail(f'{small:.3f} s became {large:.3f} s for four times the text')


def keep_html5_helper():
    """Read all books of a test module with one HTML helper process. Call it in setUpModule.

    The app starts one for each book, which takes about 0.1 seconds. The tests of
    the helper itself (test_epub_html5_helper) do not use this.
    """
    import epub_html5

    start, kept, lock = epub_html5._Helper, [], threading.Lock()

    class KeptHelper:
        def __init__(self):
            if not kept:
                kept.append(start())

        def get_answer(self, *args):
            with lock:
                try:
                    return kept[0].get_answer(*args)
                except Exception:
                    kept.pop().close()
                    raise

        def close(self):
            """Keep the process for the next book."""

    patcher = patch.object(epub_html5, '_Helper', KeptHelper)
    patcher.start()
    unittest.addModuleCleanup(lambda: [helper.close() for helper in kept])
    unittest.addModuleCleanup(patcher.stop)


@contextmanager
def capture_script_worker_starts(callback=None):
    """Run real owner adoption and join each thread before fixture teardown."""
    import core
    from routers import script
    from tests.refactor_patch_helpers import patch_family
    from tests.script_router_family import SCRIPT_ROUTER_FAMILY

    start = core.start_claimed_task_thread
    workers = []

    def capture(*args, **kwargs):
        thread = start(*args, **kwargs)
        workers.append(thread)
        return thread

    with patch.object(core, 'start_claimed_task_thread', side_effect=capture), \
            patch_family(SCRIPT_ROUTER_FAMILY, 'run_process', side_effect=callback) as run:
        try:
            yield run
        finally:
            for thread in workers:
                thread.join(timeout=HANG_SECONDS)
                if thread.is_alive():
                    raise AssertionError('Script worker did not exit before fixture teardown')


def build_three_pass_completion_manifest(entries, *, status='publishing',
                                          run_id=None, **extra):
    """Build a genuine attempt- and staged-script-bound completion manifest."""
    import hashlib
    if isinstance(entries, (bytes, bytearray)):
        script = bytes(entries)
        count = len(json.loads(script))
    else:
        script = json.dumps(entries, ensure_ascii=False, indent=2,
                            allow_nan=False).encode('utf-8')
        count = len(entries)
    manifest = {
        'status': status, 'run_id': run_id,
        'passes': {}, 'diagnostic_failures': [],
        'completion': {'status': status, 'run_id': run_id,
                       'script_sha256': hashlib.sha256(script).hexdigest(),
                       'entries': count},
    }
    manifest.update(extra)
    return manifest


def write_three_pass_completion_manifest(path, entries, **kwargs):
    manifest = build_three_pass_completion_manifest(entries, **kwargs)
    Path(path).write_text(json.dumps(manifest), encoding='utf-8')
    return manifest


def get_isolated_git_environment(extra=None):
    """Keep fixture Git commands out of the caller's repository and index.

    Preserve HOME and global Git settings: portability fixtures exercise those
    settings explicitly. Only inherited repository/config injection is removed;
    fixtures needing neutral global settings can supply GIT_CONFIG_GLOBAL.
    """
    environment = os.environ.copy()
    if extra:
        environment.update(extra)
    excluded = {
        'GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'GIT_COMMON_DIR',
        'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES',
        'GIT_PREFIX', 'GIT_NAMESPACE', 'GIT_CEILING_DIRECTORIES',
        'GIT_CONFIG', 'GIT_CONFIG_PARAMETERS', 'GIT_CONFIG_COUNT',
    }
    for name in list(environment):
        normalized = name.upper()
        if normalized in excluded or normalized.startswith(('GIT_CONFIG_KEY_', 'GIT_CONFIG_VALUE_')):
            del environment[name]
    environment['GIT_CONFIG_NOSYSTEM'] = '1'
    return environment


def isolate_git_environment(test_case=None):
    """Scope fixture Git readers, or enter until a TestCase finishes cleanup.

    Apply deliberate adversarial Git overrides inside this scope. HOME and
    global settings follow get_isolated_git_environment's preservation policy.
    Optional TestCase ownership also supports Python without enterContext().
    """
    @contextmanager
    def scope():
        with patch.dict(os.environ, get_isolated_git_environment(), clear=True):
            yield

    context = scope()
    if test_case is not None:
        cleanup = ExitStack()
        test_case.addCleanup(cleanup.close)
        cleanup.enter_context(context)
    return context


@functools.lru_cache(maxsize=1)
def _probe_symlink():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        file_target = root / 'file'
        file_target.touch()
        directory_target = root / 'directory'
        directory_target.mkdir()
        try:
            os.symlink(file_target, root / 'file-link', target_is_directory=False)
            os.symlink(directory_target, root / 'directory-link', target_is_directory=True)
        except (OSError, NotImplementedError, AttributeError) as error:
            winerror = getattr(error, 'winerror', None)
            if winerror == 1314:
                detail = 'WinError 1314; enable Developer Mode or run elevated'
            elif winerror is not None:
                detail = f'WinError {winerror}'
            elif getattr(error, 'errno', None) is not None:
                detail = f'errno {error.errno}'
            else:
                detail = type(error).__name__
            return False, f'symlink creation not permitted ({detail})'
    return True, ''


def can_symlink():
    """Return the cached result of real file and directory symlink attempts."""
    return _probe_symlink()[0]


def skip_unless_symlink(test):
    """Decorate a test or TestCase with the cached capability and skip reason."""
    supported, reason = _probe_symlink()
    return unittest.skipUnless(supported, reason)(test)


def can_fork():
    """Return whether multiprocessing offers the fork start method."""
    import multiprocessing
    return 'fork' in multiprocessing.get_all_start_methods()


@functools.lru_cache(maxsize=1)
def _probe_full_write_device():
    """Probe a device whose open succeeds and whose write then fails.

    Reaching a queue-log WRITE failure needs /dev/full: a directory, a
    read-only file or a missing parent all fail at open instead, which is a
    different code path. No native Windows device refuses a write after a
    successful open, so that case is skipped there by this probe's reason.
    """
    if os.path.exists('/dev/full'):
        return True, ''
    return False, 'write failures after a successful open need /dev/full, which this host lacks'


def can_fail_write_after_open():
    """Return the cached result of the full-write-device probe."""
    return _probe_full_write_device()[0]


def skip_unless_full_write_device(test):
    """Skip a write-failure fixture with the probe's explicit reason."""
    supported, reason = _probe_full_write_device()
    return unittest.skipUnless(supported, reason)(test)


def get_fixture_process_context(*, require_fork=False):
    """Use portable spawn unless inherited-state semantics require fork."""
    import multiprocessing
    if require_fork and not can_fork():
        raise unittest.SkipTest('fork start method is unavailable; use a spawn-safe fixture')
    return multiprocessing.get_context('fork' if require_fork else 'spawn')


class FramedHttpFixtureHandler(BaseHTTPRequestHandler):
    """Let the client consume a framed response before ending its connection.

    Immediate close-delimited responses intermittently reset on native Windows.
    A full length and keep-alive avoid racing client reads against server close.
    Only a reset while awaiting the next request after a complete response is
    normal client teardown; resets during request/response handling still raise.
    """
    protocol_version = 'HTTP/1.1'

    def send_fixture_response(self, status, payload=b'', headers=()):
        self.send_response(status)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Connection', 'keep-alive')
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()
        self._fixture_response_complete = True

    def handle_one_request(self):
        completed = getattr(self, '_fixture_response_complete', False)
        self._fixture_response_complete = False
        self.raw_requestline = b''
        try:
            super().handle_one_request()
        except ConnectionResetError:
            if not completed or self.raw_requestline:
                raise
            self.close_connection = True


def assume_ample_free_disk(testcase):
    """Report 1 TiB free to every unpatched disk probe for this test.

    Tests of other behaviour must not fail on a host whose temp disk is low
    (a full /tmp RAM disk failed 15 of them). Tests of the disk floor itself
    still patch shutil.disk_usage locally, which takes precedence.
    """
    import shutil
    from types import SimpleNamespace
    free = 1024 ** 4
    probe = patch.object(shutil, 'disk_usage', return_value=SimpleNamespace(total=2 * free, used=free, free=free))
    probe.start()
    testcase.addCleanup(probe.stop)


def _run_windows_shell_probe(command, **kwargs):
    # A cold Git for Windows startup can time out. Retry the same read-only
    # probe once, keeping both attempts bounded and validating the result.
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10, **kwargs)
    except subprocess.TimeoutExpired:
        return subprocess.run(command, capture_output=True, text=True, timeout=10, **kwargs)


@functools.lru_cache(maxsize=1)
def get_bash_executable():
    """Prefer Git-for-Windows usr/bin Bash; reject WSL during fallback probing."""
    from experiments.manifest import _source_probe_shell
    if os.name == 'nt':
        git = shutil.which('git')
        if git:
            probe = _run_windows_shell_probe([git, '--exec-path'], env=get_isolated_git_environment())
            roots = list(Path(git).parents)
            if probe.returncode == 0:
                roots = list(Path(probe.stdout.strip()).parents) + roots
            for root in roots:
                for relative in ('usr/bin/bash.exe', 'bin/bash.exe'):
                    candidate = root / relative
                    uname = candidate.parent / 'uname.exe'
                    if not candidate.is_file() or not uname.is_file():
                        continue
                    result = _run_windows_shell_probe(
                        [str(candidate), '-c', '"$1" -s', 'fixture', get_bash_path(uname)])
                    if result.returncode == 0 and result.stdout.upper().startswith(('MINGW', 'MSYS')):
                        return str(candidate)
    executable, detail = _source_probe_shell()
    if executable is None:
        raise RuntimeError(detail)
    return executable


def get_bash_path(path):
    """Return a shell-facing path without exposing native backslash escapes."""
    value = os.fspath(path)
    if os.name != 'nt':
        return value
    value = value.replace('\\', '/')
    if len(value) >= 3 and value[1:3] == ':/':
        return '/' + value[0].lower() + value[2:]
    return value


def write_bash_fixture(path, source):
    """Write LF shell text or a Python payload with a space-safe Bash launcher."""
    path = Path(path)
    first, _, body = source.partition('\n')
    if first.startswith('#!') and 'python' in first.lower():
        return write_python_bash_fixture(path, body)
    path.write_text(source, encoding='utf-8', newline='\n')
    path.chmod(0o755)
    return path


def copy_bash_fixture(source, destination):
    """Copy shell fixtures as LF, retaining exact bytes for non-shell inputs."""
    if Path(source).suffix == '.sh':
        return write_bash_fixture(destination, Path(source).read_text(encoding='utf-8'))
    return shutil.copyfile(source, destination)


def run_bash_fixture(arguments, **kwargs):
    """Run native Bash with isolated Git and host-Python command fixtures.

    Shell snippets must quote get_bash_path() values themselves. Positional
    arguments are transported as individual argv entries, never shell text.
    Custom environment values retain their caller-selected host/shell contract.
    """
    supplied_environment = kwargs.pop('env', None)
    environment = get_isolated_git_environment(supplied_environment)
    if supplied_environment is not None:
        environment = {name: value for name, value in environment.items()
                       if name in supplied_environment or name == 'GIT_CONFIG_NOSYSTEM'}
    with tempfile.TemporaryDirectory(prefix='bash transport ') as directory:
        if os.name == 'nt':
            for name in ('python', 'python3'):
                write_python_bash_launcher(Path(directory) / name)
            shell = Path(get_bash_executable())
            path = environment.get('PATH', '')
            inherited = os.environ.get('PATH', '')
            prefix = path[:-len(inherited)].rstrip(os.pathsep) if inherited and path.endswith(inherited) else ''
            paths = prefix.split(os.pathsep) if prefix else []
            paths += [directory, str(shell.parent), str(shell.parent.parent / 'usr/bin')]
            paths.extend((inherited if prefix else path).split(os.pathsep))
            environment['PATH'] = ':'.join(get_bash_path(path) for path in paths if path)
        command = [get_bash_executable()]
        if os.name == 'nt':
            command += ['-o', 'igncr']
        for index, argument in enumerate(arguments):
            value = os.fspath(argument)
            snippet = index == 1 and arguments[0] == '-c'
            native_absolute = len(value) >= 3 and value[1] == ':' and value[2] in '/\\'
            if not snippet and (isinstance(argument, os.PathLike) or native_absolute
                                or (index == 0 and value != '-c')):
                value = get_bash_path(value)
            command.append(value)
        if os.name == 'nt':
            quoted = []
            for value in command:
                argument = subprocess.list2cmdline([value])
                if not argument.startswith('"'):
                    trailing = len(value) - len(value.rstrip('\\'))
                    argument = '"' + argument + '\\' * trailing + '"'
                quoted.append(argument)
            command = ' '.join(quoted)
        timeout = kwargs.pop('timeout', None)
        check = kwargs.pop('check', False)
        capture = kwargs.pop('capture_output', False)
        if capture and ('stdout' in kwargs or 'stderr' in kwargs):
            raise ValueError('stdout and stderr arguments may not be used with capture_output.')
        outputs = {}
        if capture:
            # Capture into files, never pipes: subprocess.run's reader threads
            # block on a pipe that a surviving grandchild keeps open, so its
            # timeout never returns on Windows.
            encoding = kwargs.get('encoding') or locale.getpreferredencoding(False)
            for name in ('stdout', 'stderr'):
                handle = tempfile.NamedTemporaryFile(prefix='bash transport ', delete=False)
                outputs[name] = (Path(handle.name), handle)
                kwargs[name] = handle
        if os.name != 'nt':
            # Its own session makes the shell a process-group leader, so a
            # timed-out fixture can be killed as a GROUP rather than leaving
            # grandchildren holding its pipes and files open.
            kwargs.setdefault('start_new_session', True)
        try:
            process = subprocess.Popen(command, env=environment, **kwargs)
        finally:
            for _, handle in outputs.values():
                handle.close()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            stop_bash_fixture_tree(process)
            remove_bash_fixture_outputs(outputs)
            raise
        captured = {}
        text = kwargs.get('text') or kwargs.get('universal_newlines')
        for name, (path, _) in outputs.items():
            captured[name] = (path.read_text(encoding=encoding, errors=kwargs.get('errors'))
                              if text else path.read_bytes())
        remove_bash_fixture_outputs(outputs)
        completed = subprocess.CompletedProcess(command, process.returncode,
                                                captured.get('stdout'), captured.get('stderr'))
        if check:
            completed.check_returncode()
        return completed


def remove_bash_fixture_outputs(outputs):
    """Remove captured output files, retrying while a closing child holds one."""
    for path, _ in outputs.values():
        for attempt in range(10):
            try:
                path.unlink()
                break
            except FileNotFoundError:
                break
            except OSError as error:
                if attempt == 9:
                    logger.warning('could not remove fixture output %s: %s', path, error)
                else:
                    time.sleep(0.1)


def stop_bash_fixture_tree(process):
    """Kill a timed-out fixture's tree so no descendant outlives the test.

    Windows kills the native job tree. POSIX kills the fixture's process GROUP,
    which is the session run_bash_fixture starts it in; a plain kill would leave
    a backgrounded grandchild running with the fixture's working files open.
    """
    if os.name == 'nt':
        from subprocess_ownership import terminate_windows_process_tree
        try:
            terminate_windows_process_tree(process, force=True, timeout=10)
        except OSError:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            process.kill()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


class RemoteFilesystemFixture:
    """Back synthetic POSIX remote names with a private native directory."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.created = set()

    def get_path(self, remote):
        parts = PurePosixPath(remote).relative_to('/tmp').parts
        if not parts or '..' in parts:
            raise ValueError('Remote fixture path must stay below /tmp')
        return self.root.joinpath(*parts)

    def create_directory(self, prefix):
        remote = prefix + '.' + uuid.uuid4().hex[:10]
        self.get_path(remote).mkdir(mode=0o700)
        self.created.add(remote)
        return remote

    def remove_directory(self, remote):
        if remote not in self.created:
            raise AssertionError('Refusing to remove an unowned remote fixture')
        shutil.rmtree(self.get_path(remote))
        self.created.remove(remote)

    def run(self, command, *, transfer_failure=False, **kwargs):
        import shlex
        from types import SimpleNamespace
        if command[0] == 'scp':
            if len(command) not in (3, 4) or (len(command) == 4 and command[1] != '--'):
                raise AssertionError(f'Unexpected fixture transport: {command}')
            target = command[-1].split(':', 1)[1]
            shutil.copyfile(command[-2], self.get_path(target))
            return SimpleNamespace(returncode=int(transfer_failure), stderr='transfer refused')
        if command[0] != 'ssh' or len(command) not in (3, 4) or (len(command) == 4 and command[1] != '--'):
            raise AssertionError(f'Unexpected fixture transport: {command}')
        arguments = shlex.split(command[-1])
        if arguments[:3] == ['mkdir', '-p', '--'] and len(arguments) == 4:
            if not any(arguments[3] == root or arguments[3].startswith(root + '/')
                       for root in self.created):
                raise AssertionError('Refusing to create an unowned remote fixture')
            self.get_path(arguments[3]).mkdir(parents=True, exist_ok=True)
            return SimpleNamespace(returncode=0, stdout='', stderr='')
        if arguments[:2] != ['mktemp', '-d'] or not arguments[2].endswith('.XXXXXXXXXX'):
            raise AssertionError(f'Unexpected fixture command: {arguments}')
        remote = self.create_directory(arguments[2][:-11])
        return SimpleNamespace(returncode=0, stdout='SSH banner\n' + remote + '\n', stderr='')


def assert_fixture_process_stopped(case, pid):
    """Use the native birth-identity probe, never Windows os.kill(pid, 0)."""
    from local_unit_shards import get_process_start_time
    case.assertIsNone(get_process_start_time(pid), f'Fixture PID {pid} is still live')
    if os.name != 'nt':
        # POSIX reports a zombie as having no start time; require it reaped too.
        with case.assertRaises(ProcessLookupError, msg=f'Fixture PID {pid} was not reaped'):
            os.kill(pid, 0)


def read_fixture_pipe(process, stream, reader, *, timeout=10):
    """Bound a pipe reader and reap the child before joining a stalled reader."""
    import queue
    import threading
    results = queue.Queue()

    def read():
        try:
            results.put((True, reader(stream)))
        except BaseException as error:
            results.put((False, error))

    thread = threading.Thread(target=read)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        process.kill()
        process.wait(timeout=5)
        thread.join(5)
        if thread.is_alive():
            raise AssertionError('Fixture pipe reader survived child reap')
        raise AssertionError('Fixture pipe reader timed out')
    success, value = results.get_nowait()
    if not success:
        raise value
    return value


def snapshot_fixture_files(root, *, lock_files=()):
    """Snapshot data bytes and exact identities of known held lock sidecars.

    Windows byte-range leases prohibit reading their lock byte. Never treat an
    arbitrary unreadable file as a lock: callers name the actual sidecars.
    """
    root = Path(root)
    result = {}
    for path in root.rglob('*'):
        if not path.is_file():
            continue
        name = path.relative_to(root).as_posix()
        if name in lock_files:
            info = path.stat()
            result[name] = ('lock', info.st_dev, info.st_ino, info.st_size)
        else:
            try:
                result[name] = path.read_bytes()
            except OSError as error:
                raise OSError(f"Could not snapshot fixture data file {name}") from error
    return result



# Adapter fixture children on Linux fork from one forkserver per test process.
# The server starts with the first child, and again with the next child after
# it dies. A child applies the caller's environment, cwd and sys.path, so it
# matches a spawned child except in what it copies from the server:
# - Importing PEFT and safetensors loads about 240 top-level modules here,
#   including Torch, Transformers, huggingface_hub, numpy, accelerate, scipy,
#   sklearn, pandas and sympy. They keep the values they read when the server
#   started. When a checked variable differs between the server and the caller,
#   the child exits with _STALE_PRELOAD_EXIT before ready and the helper
#   spawns that call instead, so the child never reads a stale value. Other
#   import-time variables are not checked: TORCHINDUCTOR_*, TORCHDYNAMO_*,
#   most XDG_*, OMP_* and similar. The preload itself sets KMP_INIT_AT_FORK,
#   KMP_DUPLICATE_LIB_OK and TORCHINDUCTOR_CACHE_DIR in the server, which a
#   spawned child would set on import, and the child drops them unless the
#   caller has them.
# - The numpy RNG state, the Torch seed and the str hash seed are the server's,
#   so every child draws the same numpy and Torch numbers and hashes alike.
#   `random` is reseeded after fork.
# - The umask and descriptors 1 and 2 are the ones the test process had when
#   the server started.
# - When the server dies, a child still running reports exit code 255, not its
#   own. The next start runs a new server.
# macOS and Windows spawn: a fork after macOS system frameworks load can crash,
# and Windows has no forkserver.
_ADAPTER_PLATFORM = sys.platform
_PRELOAD_ENVIRONMENT_NAMES = {'HOME', 'XDG_CACHE_HOME', 'DO_NOT_TRACK', 'DISABLE_TELEMETRY',
                              'USE_TORCH', 'USE_TF', 'USE_FLAX'}
_PRELOAD_ENVIRONMENT_PREFIXES = ('HF_', 'HUGGINGFACE_', 'TRANSFORMERS_', 'TORCH_', 'PYTORCH_',
                                 'PEFT_', 'SAFETENSORS_', 'CUDA_', 'HIP_', 'ROCR_', 'ROCM_',
                                 'ACCELERATE_')
_STALE_PRELOAD_EXIT = 75


def _get_adapter_forkserver_context():
    from tests.adapter_forkserver import AdapterForkServerContext
    return AdapterForkServerContext()


def ensure_adapter_fixture_context():
    """Return the one start method for adapter fixture children.

    Linux uses a forkserver: a child forks from a server process, never from
    the test process, so it inherits no test module state, open files or
    locks. Only the private adapter server preloads PEFT and safetensors.
    Every other platform spawns.
    """
    import multiprocessing
    if not _ADAPTER_PLATFORM.startswith('linux') or 'forkserver' not in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context('spawn')
    return _get_adapter_forkserver_context()


def get_stale_preload_variables(server_environment, caller_environment):
    """Name the preload-read variables whose server value differs from the caller's."""
    return sorted(name for name in server_environment.keys() | caller_environment.keys()
                  if (name in _PRELOAD_ENVIRONMENT_NAMES or name.startswith(_PRELOAD_ENVIRONMENT_PREFIXES))
                  and server_environment.get(name) != caller_environment.get(name))


def _run_adapter_fixture_process(ready, environment, target_payload, args, preload_peft: bool = True,
                                 check_stale_preload: bool = True):
    if check_stale_preload:
        stale = get_stale_preload_variables(os.environ, environment)
        if stale:
            # Names only: values can be tokens such as HF_TOKEN.
            print(f'Adapter fixture server started with different {", ".join(stale)}; '
                  'spawning this child instead', file=sys.stderr, flush=True)
            sys.exit(_STALE_PRELOAD_EXIT)
    # Spawn has no server preloads. Restore the caller's environment before
    # imports even when Windows dropped empty device masks at startup.
    os.environ.clear()
    os.environ.update(environment)
    tempfile.tempdir = None
    # Warm the actual structural-validator dependencies before starting the
    # transaction's existing hang deadline.
    if preload_peft:
        # Use the import statement's own hook. The startup tests replace
        # builtins.__import__ to pin this order, and importlib.import_module
        # never calls it.
        __import__('peft')
        __import__('safetensors')
    else:
        # An opted-out worker must never validate adapters, on any start method.
        sys.modules['peft'] = None
    target = pickle.loads(target_payload)
    ready.set()
    target(*args)


def _start_adapter_fixture_child(context, payload, args, deadline, attempt, preload_peft):
    """Start one child; return None when its forkserver read a stale environment."""
    ready = context.Event()
    process = context.Process(target=_run_adapter_fixture_process,
                              args=(ready, dict(os.environ), payload, args, preload_peft,
                                    context.get_start_method() != 'spawn'))
    process.start()
    while not ready.wait(min(0.1, max(0, deadline - time.monotonic()))):
        alive = process.is_alive()
        if not alive or time.monotonic() >= deadline:
            if alive:
                process.kill()
            process.join(5)
            if (not alive and process.exitcode == _STALE_PRELOAD_EXIT
                    and context.get_start_method() != 'spawn'):
                return None
            reason = ('timed out initializing' if alive
                      else 'exited before initialization')
            raise AssertionError(f'Adapter fixture {attempt} {reason} (exitcode={process.exitcode})')
    return process


def start_adapter_fixture_process(target, *args, startup_timeout=HANG_SECONDS, preload_peft: bool = True):
    """Start a real adapter worker process; bound imports separately from work.

    Full-suite discovery followed by a cold Windows spawn can spend over ten
    seconds importing PEFT/Transformers. Both attempts share one startup
    deadline. Callers still join with their original operation timeout after
    this handshake. Import failure and startup timeout
    are failures, never skips or successful transaction evidence. The target
    must be a module-level function; it is imported in the child only after
    the caller's environment is applied. Arguments must be plain data or
    synchronization objects from ensure_adapter_fixture_context(). See the
    comment above _PRELOAD_ENVIRONMENT_PREFIXES for what a Linux child shares
    with its forkserver.

    Only rollback and recovery workers that never validate adapters can
    skip the imports with preload_peft=False. Linux forkserver children
    still inherit the server's preloaded modules, except that an opted-out
    child blocks peft in sys.modules so adapter validation still fails loud.
    """
    import multiprocessing
    payload = pickle.dumps(target)
    context = ensure_adapter_fixture_context()
    deadline = time.monotonic() + startup_timeout
    process = _start_adapter_fixture_child(context, payload, args, deadline, context.get_start_method(), preload_peft)
    if process is None:
        if time.monotonic() >= deadline:
            raise AssertionError('Adapter fixture forkserver exhausted startup timeout before spawn fallback')
        process = _start_adapter_fixture_child(multiprocessing.get_context('spawn'), payload, args,
                                               deadline, 'spawn fallback after forkserver exit 75', preload_peft)
    return process


def write_python_bash_launcher(path, *arguments):
    """Launch the host Python with MSYS conversion replaced by explicit mapping.

    An argument that names an existing path in the MSYS mount view is mapped
    to its native form, because a shell script that derives its directory from
    `pwd` holds `/tmp/...`-style text that the host interpreter cannot open.
    Every other argument is transported verbatim, so a remote or foreign POSIX
    name that is only data is never rewritten by a path heuristic.
    """
    import shlex
    path = Path(path)
    prefix = '#!/bin/sh\n'
    if os.name == 'nt':
        prefix += ('for argument do\n'
                   '  case "$argument" in\n'
                   '    /[a-zA-Z]/*) argument=$(cygpath -m -- "$argument") || exit;;\n'
                   '    /*) if [ -e "$argument" ]; then argument=$(cygpath -m -- "$argument") || exit; fi;;\n'
                   '  esac\n'
                   '  shift\n  set -- "$@" "$argument"\ndone\n'
                   'export MSYS2_ARG_CONV_EXCL="*"\n')
    command = ' '.join(shlex.quote(Path(argument).as_posix())
                       for argument in (sys.executable, *arguments))
    path.write_text(prefix + 'exec ' + command + ' "$@"\n', encoding='utf-8', newline='\n')
    path.chmod(0o755)
    return path


def write_python_bash_fixture(path, source):
    """Write a Python payload with a launcher explicitly executed by native Bash."""
    path = Path(path)
    payload = path.with_name(path.name + '.py')
    payload.write_text(source, encoding='utf-8')
    return write_python_bash_launcher(path, payload)


def write_python_cli_fixture(path, source):
    """Return a real host-executable Python fixture, including Windows CMD.

    Keep the payload separate from its launcher so interpreter paths containing
    spaces work without relying on POSIX shebang support in CreateProcess.
    Use only trusted synthetic arguments: CMD shell metacharacters are not
    escaped by this test helper. Callers must wait for a running fixture before
    replacing its payload.
    """
    path = Path(path)
    if os.name != 'nt':
        return write_python_bash_fixture(path, source)
    payload = path.with_name(path.name + '.py')
    payload.write_text(source, encoding='utf-8')
    launcher = path.with_name(path.name + '.cmd')
    # CMD decodes batch contents using its console code page, even when
    # Python is in UTF-8 mode. Select UTF-8 before reading a Unicode path.
    launcher.write_text('@setlocal\n'
                        '@for /f "tokens=2 delims=:" %%c in (\'chcp\') do @set "_AA2_FIXTURE_CP=%%c"\n'
                        '@chcp 65001 >nul\n@"' + sys.executable + '" "' + str(payload) + '" %*\n'
                        '@set "_AA2_FIXTURE_EXIT=%errorlevel%"\n'
                        '@chcp %_AA2_FIXTURE_CP% >nul\n'
                        '@exit /b %_AA2_FIXTURE_EXIT%\n', encoding='utf-8')
    return launcher


def get_missing_linux_queue_tools():
    """Name what this host lacks of the GPU queue's Linux tooling.

    gpu_job.sh and run_chains/ rely on flock, bash 4 (declare -A, exec {fd})
    and /proc; macOS has none of them. Linux CI has all three, and the release
    verifier refuses skips, so these tests can only skip off Linux.
    """
    missing = [] if shutil.which('flock') else ['flock']
    if not os.path.isdir('/proc/self'):
        missing.append('/proc')
    try:
        newer = subprocess.run(['bash', '-c', '((BASH_VERSINFO[0] >= 4))'], capture_output=True,
                               timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        newer = False
    if not newer:
        missing.append('bash 4')
    return missing


_MISSING_LINUX_QUEUE_TOOLS = get_missing_linux_queue_tools()
requires_linux_queue_tools = unittest.skipIf(
    bool(_MISSING_LINUX_QUEUE_TOOLS),
    "needs the GPU queue's Linux tooling; missing " + ', '.join(_MISSING_LINUX_QUEUE_TOOLS))


def get_speechbrain_fetching_modules():
    """The part of speechbrain that names a fixed model revision, for a stand-in of the package."""
    from types import ModuleType, SimpleNamespace

    return {'speechbrain.utils': ModuleType('speechbrain.utils'),
            'speechbrain.utils.fetching': SimpleNamespace(FetchConfig=SimpleNamespace)}


@contextmanager
def apply_test_module_providers(providers):
    """Restore only replaced provider keys, retaining unrelated lazy imports."""
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in providers}
    sys.modules.update(providers)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class _Upload:
    def __init__(self, chunks):
        self._chunks = iter(chunks)

    async def read(self, _size):
        return next(self._chunks, b"")


def app_python_files(app_dir):
    """Delegate to the single source of truth in ``source_sweep``."""
    from source_sweep import app_python_files as _app_python_files
    return _app_python_files(app_dir)


def write_test_adapter(path, value=1.0):
    """Write a structurally real CPU LoRA artifact, without model inference."""
    import json
    from pathlib import Path
    import numpy as np
    from peft import LoraConfig
    from safetensors.numpy import save_file
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]).save_pretrained(path)
    save_file({"base_model.model.layer.q_proj.lora_A.weight": np.full((2, 3), value, dtype=np.float32),
               "base_model.model.layer.q_proj.lora_B.weight": np.full((4, 2), value, dtype=np.float32)},
              str(path / "adapter_model.safetensors"))
    (path / "training_meta.json").write_text(json.dumps({"best_loss":2.5, "final_loss":2.5, "num_samples":1}))


def write_test_serving_adapter(path, value=1.0):
    """Write all four real serving files, with known synthetic reference PCM."""
    import json
    from pathlib import Path
    import numpy as np
    import soundfile as sf
    from lora_evidence import get_file_sha256
    write_test_adapter(path, value)
    path = Path(path)
    sf.write(path / "ref_sample.wav", np.full(8000, value * .05), 16000)
    (path / "training_meta.json").write_text(json.dumps({
        "ref_sample_text": "Known synthetic reference.",
        "checkpoint_sha256": get_file_sha256(path / "adapter_model.safetensors")}))


class SyntheticEvaluationEngine:
    """Settings contract for bounded PCM callbacks, without a model backend."""
    def __init__(self, config=None):
        from lora_evidence import get_tts_model_settings
        self._settings = get_tts_model_settings(config or {})

    def get_model_settings(self):
        return dict(self._settings)

    def get_lora_serving_identity(self):
        return {"policy_version": 1, "device": "cpu", "dtype": "float32", "merge_mode": "merged"}


def assert_file_lock_released(path):
    """Verify ownership ended by taking the same lock immediately."""
    from utils import file_lock
    with file_lock(path, timeout=0):
        pass


def assert_directory_payload_names(case, directory, expected, *, lock_targets):
    """Permit only specified persistent lock inodes, proving each is released."""
    from pathlib import Path
    from utils import file_lock
    targets = {Path(str(target) + '.lock'): target for target in lock_targets}
    names = []
    for path in Path(directory).iterdir():
        if path not in targets:
            names.append(path.name)
            continue
        case.assertIn(path.read_bytes(), (b'', b'\0'))
        with file_lock(targets[path], timeout=0):
            pass
    case.assertEqual(sorted(expected), sorted(names))


PARENT_CHANGED_MESSAGE = 'Book artifact parent changed; recovery evidence was preserved'
MOVE_PARENT_CHANGED_MESSAGE = 'Book move parent changed; recovery evidence was preserved'
ORIGINAL_MISSING_MESSAGE = 'Active-book original artifact is missing or changed'
ROOT_CHANGED_MESSAGE = 'Book move root changed; recovery evidence was preserved'
ROOT_ADMISSION_MESSAGE = 'Book root changed during admission; alias scope no longer matches'
WORKSPACE_CHANGED_MESSAGE = 'Book transaction workspace changed; recovery evidence was preserved'


def assert_book_journal_fenced(case, root, *, content_check=None, expected_message, expected_cause_type=None):
    """Refuse recovery twice on the same frozen publishing journal.

    content_check, if given, is executed before the first refusal and
    after EACH refusal, so callers keep their per-iteration byte
    assertions at the exact observed state. expected_message is the
    complete ValueError message for the specific recovery refusal.
    expected_cause_type, if given, requires the refusal's explicit
    __cause__ to be that type on each refusal (e.g. OSError for the
    open-failure conversion, distinguishing it from a bare identity
    mismatch with the same message). Callers without a cause contract
    leave it None.
    """
    import json
    import book_state_transaction as books
    journal = root / books.JOURNAL
    case.assertTrue(journal.exists(), 'journal evidence must be preserved')
    with journal.open('r', encoding='utf-8') as handle:
        case.assertEqual('publishing', json.load(handle)['phase'])
    if content_check is not None:
        content_check()
    frozen = journal.read_bytes()
    for _ in range(2):
        with case.assertRaises(ValueError) as raised:
            with books.ensure_book_state(root):
                case.fail('Book journal recovery was admitted')
        case.assertEqual(expected_message, str(raised.exception))
        if expected_cause_type is not None:
            case.assertIsInstance(raised.exception.__cause__, expected_cause_type)
        case.assertEqual(frozen, journal.read_bytes())
        if content_check is not None:
            content_check()
    return frozen


def get_book_publication_target(source, destination, *, exchange=False):
    """-> the target a book publication primitive is replacing, else None.

    v3 replaces an existing target with two renames:
    _move(target, workspace/old-i), then _move(workspace/new-i, target).
    v4 (#1660) replaces it with one primitive: _exchange(target,
    workspace/new-i) for a replacement, _exchange(slot, target) for a
    creation, and _exchange(target, workspace/old-i) for a removal. Both
    protocols stage a row as new-<index> inside a .book-switch-* workspace,
    so the direction of the call names the same target; tests must intercept
    that primitive, not one rename of a protocol. A v3 backup move
    (target -> old-i) is not a publication, so only an exchange counts the
    old-i direction.
    """
    source, destination = Path(source), Path(destination)
    in_workspace = lambda path: path.parent.name.startswith('.book-switch-')
    if destination.name.startswith('new-') and in_workspace(destination):
        return source            # v4 replacement exchange: first name is the target
    if source.name.startswith('new-') and in_workspace(source):
        return destination       # v3 publication move or v4 creation exchange
    if exchange and destination.name.startswith('old-') and in_workspace(destination):
        return source            # v4 removal exchange: first name is the target
    return None


def _require_callback_arity(callback, count, label):
    """Fail at context entry when a hook cannot take its documented arguments.

    A wrong-arity callback otherwise raises TypeError at the first mutation,
    which a test that only checks "some exception" can mistake for the error it
    meant to inject (#1660 review).
    """
    if callback is None:
        return
    try:
        inspect.signature(callback).bind(*([None] * count))
    except (TypeError, ValueError) as error:
        raise TypeError(
            f'{label} must accept {count} positional argument(s); '
            f'got {callback!r}: {error}') from error


@contextmanager
def intercept_book_publications(module, before=None, after=None):
    """Intercept each row publication on whichever protocol is in use.

    before(target) runs before that row's target changes (raise to inject a
    failed publication). For a v4 creation the target already holds our
    64-byte placeholder at that point, not nothing; after(target) runs once the target holds the staged bytes
    (the v3 publish move returned, or the v4 exchange swapped). Targets are
    Paths. Callbacks that must fire once should guard themselves: the v4
    companion exchange that a rollback makes has the same direction, so after
    a deliberate abort the same target can be seen again.
    """
    from tests.refactor_patch_helpers import patch_family
    _require_callback_arity(before, 1, 'intercept_book_publications before')
    _require_callback_arity(after, 1, 'intercept_book_publications after')
    family = _book_mutation_family(module)
    original_move, original_exchange = module._move, module._exchange
    def wrap(original, exchange):
        def publication(source, destination, **kwargs):
            target = get_book_publication_target(source, destination, exchange=exchange)
            if target is not None and before is not None:
                before(target)
            result = original(source, destination, **kwargs)
            if target is not None and after is not None:
                after(target)
            return result
        return publication
    with patch_family(family, '_move', side_effect=wrap(original_move, False)), \
            patch_family(family, '_exchange', side_effect=wrap(original_exchange, True)):
        yield


def _book_mutation_family(module):
    if getattr(module, '__name__', None) != 'book_state_transaction':
        return (module,)
    import ghislaine_book_exchange
    import ghislaine_book_transaction_recovery
    return (ghislaine_book_exchange, ghislaine_book_transaction_recovery, module)


# Every post-journal mutation a book publication makes. A v3 row is a backup
# move plus a publish move; a v4 row is one exchange, a creation adds one
# no-overwrite placeholder publish, and a removal adds one proven delete. The
# placeholder publish calls _move internally, so a creation counts as TWO
# ordinals here (_create_book_placeholder_at, then its _move) -- count them
# when asserting an ordinal in a transaction that creates a file. Placeholders are staged in the workspace
# before the journal, like v3 staging, so their create is not among them.
BOOK_MUTATION_SEAMS = ('_move', '_exchange', '_create_book_placeholder_at',
                       '_delete_book_placeholder_at')


@contextmanager
def book_publication_mutations(module, *, before=None, after=None):
    """Intercept every post-journal name mutation a publication makes.

    before(ordinal, name, args) runs before that mutation (raise to inject a
    failed mutation at that exact point); after(ordinal, name, args) runs once
    it is done (raise or exit to emulate process death there). The yielded
    dict holds the running `count`, so a test can pin how many points the
    protocol has and sweep them all instead of naming one protocol's ordinals.
    """
    from tests.refactor_patch_helpers import patch_family
    _require_callback_arity(before, 3, 'book_publication_mutations before')
    _require_callback_arity(after, 3, 'book_publication_mutations after')
    family = _book_mutation_family(module)
    originals = {name: getattr(module, name) for name in BOOK_MUTATION_SEAMS}
    state = {'count': 0}
    def wrap(name, original):
        def call(*args, **kwargs):
            state['count'] += 1
            ordinal = state['count']
            if before is not None:
                before(ordinal, name, args)
            result = original(*args, **kwargs)
            if after is not None:
                after(ordinal, name, args)
            return result
        return call
    with ExitStack() as stack:
        for name, original in originals.items():
            stack.enter_context(patch_family(family, name, side_effect=wrap(name, original)))
        yield state


@functools.lru_cache(maxsize=1)
def exchange_protocol_available():
    """-> whether this host and its temp filesystem can run protocol v4.

    Windows has no exchange at all. Elsewhere the real capability probe over
    a private temp directory answers for the temp trees the tests build; an
    unsupported filesystem leaves only the legacy protocol to exercise.
    """
    import source_upload_publication as publication
    if os.name == 'nt' or os.open not in os.supports_dir_fd:
        return False
    with tempfile.TemporaryDirectory() as temporary:
        descriptor = os.open(temporary, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            return publication.probe_exchange_support(descriptor)
        finally:
            os.close(descriptor)


@contextmanager
def legacy_book_publication_protocol():
    """Pin the capability probe off so a replacement-only transaction is v3."""
    import source_upload_publication as publication
    with patch.object(publication, 'probe_exchange_support', return_value=False):
        yield


def book_protocol_cases(v3_only=False):
    """-> (name, context) for each protocol this host can run.

    Every behavioural promise runs under the legacy protocol and, where the
    exchange exists, under v4 as well. v3_only is for tests that assert a
    mechanism v4 deliberately does not have (old-N slots, the v3 move
    sequence, v3 journal fields).
    """
    yield 'v3', legacy_book_publication_protocol()
    if not v3_only and exchange_protocol_available():
        yield 'v4', nullcontext()


class BookProtocolCases:
    """Run each behavioural test under both book publication protocols.

    Behavioural promises (an abort restores exact bytes, a reader never sees
    a half switch, a parent/root swap is refused with evidence, foreign data
    survives, recovery is idempotent) must hold on both. A test that asserts
    a v3 mechanism names itself in v3_only_tests with the reason; only those
    pin the probe off, so the pin the reviewer complained about is now the
    documented exception rather than the default.
    """

    # test name -> why this test can only run on the v3 `_move` protocol
    v3_only_tests = {}

    def _callTestMethod(self, method):
        name = getattr(method, '__name__', '')
        for protocol, context in book_protocol_cases(name in self.v3_only_tests):
            self._book_protocol = protocol
            with self.subTest(protocol=protocol), context:
                super()._callTestMethod(method)


def prepare_book_worker(protocol):
    """Pin a worker script to the protocol its parent test selected."""
    import source_upload_publication as publication
    if protocol == 'v3':
        publication.probe_exchange_support = lambda _fd: False


def get_book_original_slot(root, index=0):
    """-> the workspace path holding a pending journal row's original.

    v3 saves it as old-<index>. v4 rotates the slots: a replacement's or
    creation's exchange leaves the original at new-<index>, a removal's at
    old-<index> (#1660 step 4).
    """
    import book_state_transaction as books
    document = json.loads((Path(root) / books.JOURNAL).read_text(encoding='utf-8'))
    row = document['entries'][index]
    if document.get('version') == 4 and row.get('new_sha256') is not None:
        slot = f'new-{index}'
    else:
        slot = f'old-{index}'
    return Path(root) / document['workspace'] / slot


def get_book_journal_version(root):
    """-> the pending journal's protocol version (4 is one exchange per row)."""
    import book_state_transaction as books
    return json.loads((Path(root) / books.JOURNAL).read_text(encoding='utf-8'))['version']


def create_test_api_server(app):
    """Create an embedded ASGI server without closing other tests' log handlers."""
    import uvicorn
    return uvicorn.Server(uvicorn.Config(app, loop='asyncio', lifespan='off',
                                        log_level='error', log_config=None))


def get_quarantined_path(case, root, path):
    """-> where auto-quarantine (#1660) moved `path`, a name inside a switch's
    workspace, after asserting exactly one completed quarantine holds the
    journal's exact bytes and that neither the journal nor the workspace is
    left in the book root."""
    import hashlib
    import json
    from pathlib import Path
    import book_state_transaction as books
    root, path = Path(root), Path(path)
    workspace_name, *rest = path.relative_to(root).parts
    quarantines = [entry for entry in root.iterdir() if entry.name.startswith(books.QUARANTINE_PREFIX)]
    case.assertEqual(1, len(quarantines), quarantines)
    receipt = json.loads((quarantines[0] / books.QUARANTINE_RECEIPT).read_text(encoding='utf-8'))
    case.assertEqual(('completed', workspace_name), (receipt['state'], receipt['workspace']['name']))
    raw = (quarantines[0] / books.QUARANTINE_JOURNAL).read_bytes()
    case.assertEqual(receipt['journal']['sha256'], hashlib.sha256(raw).hexdigest())
    case.assertFalse((root / books.JOURNAL).exists())
    case.assertFalse((root / workspace_name).exists())
    return quarantines[0].joinpath(books.QUARANTINE_WORKSPACE, *rest)


def create_test_symlink_or_skip(link, target, target_is_directory=False):
    try:
        Path(link).symlink_to(target, target_is_directory=target_is_directory)
    except OSError as exc:
        if os.name == 'nt' and getattr(exc, 'winerror', None) == 1314:
            raise unittest.SkipTest('Windows symlink creation requires privileges (WinError 1314)') from exc
        raise


class RemoteFilesystemFixtureTests(unittest.TestCase):
    def test_staging_and_cleanup_preserve_foreign_files_and_posix_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = RemoteFilesystemFixture(tmp)
            foreign = Path(tmp) / 'foreign'
            foreign.write_bytes(b'keep')
            result = transport.run(['ssh', 'fixture-host', 'mktemp -d /tmp/owned.XXXXXXXXXX'])
            remote = result.stdout.splitlines()[-1]
            self.assertTrue(remote.startswith('/tmp/owned.'))
            self.assertNotIn('\\', remote)
            copied = transport.run(['scp', str(foreign), 'fixture-host:' + remote + '/payload'],
                                   transfer_failure=True)
            self.assertEqual(1, copied.returncode)
            self.assertEqual(b'keep', transport.get_path(remote + '/payload').read_bytes())
            transport.remove_directory(remote)
            self.assertFalse(transport.get_path(remote).exists())
            self.assertEqual(b'keep', foreign.read_bytes())
            with self.assertRaisesRegex(AssertionError, 'unowned'):
                transport.remove_directory(remote)

    def test_remote_escape_and_unknown_commands_fail_before_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = RemoteFilesystemFixture(tmp)
            for remote in ('/elsewhere', '/tmp', '/tmp/../foreign', '/tmp/owned/../foreign'):
                with self.subTest(remote=remote), self.assertRaises(ValueError):
                    transport.get_path(remote)
            with self.assertRaisesRegex(AssertionError, 'Unexpected'):
                transport.run(['ssh', 'fixture-host', 'rm -rf /tmp'])
            self.assertEqual([], list(Path(tmp).iterdir()))

    def test_pipe_timeout_reaps_child_and_joins_reader(self):
        with subprocess.Popen([sys.executable, '-u', '-c', 'import time;time.sleep(30)'],
                              stdout=subprocess.PIPE) as process:
            with self.assertRaisesRegex(AssertionError, 'pipe reader timed out'):
                read_fixture_pipe(process, process.stdout, lambda stream: stream.read(), timeout=.1)
            self.assertIsNotNone(process.poll())


_WINDOWS_GIT_FORBIDDEN_CHARS = frozenset('<>:"/\\|?*\x7f')


def _is_git_for_windows_index_name(name):
    """Return True when Git for Windows allows name as a repository index entry (#4670)."""
    if not name or name.endswith((' ', '.')):
        return False
    return not any(ord(ch) < 32 or ch in _WINDOWS_GIT_FORBIDDEN_CHARS for ch in name)


class RouteCheckPathTests(unittest.TestCase):
    def test_a_changed_file_keeps_its_name_whatever_git_quotes(self):
        # tools/api_fuzz --changed-against missed app/é.json (#4432). On POSIX the files
        # are only in the index, so names the working tree refuses can be tested too. On
        # native Windows, Git for Windows also rejects quotes, backslashes, control chars,
        # and trailing spaces/dots in the index (#4670); parse_changed_lines covers those
        # on every platform below while real git tests non-ASCII names everywhere.
        from hypothesis import example, given, strategies as st
        import tests.hypothesis_profile  # noqa: F401 - registers and loads the profile
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[2]), *sys.path]):
            from tools.api_fuzz import hitogami_routes as routes
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)

        def run_git(*args, text=''):
            done = subprocess.run(['git', '-C', folder.name, *args], input=text.encode(), check=True, capture_output=True)
            return done.stdout.decode().strip()

        def get_tree(blobs):
            run_git('read-tree', '--empty')
            run_git('update-index', '-z', '--index-info', text=''.join(f'100644 {blobs[n]}\t{n}\0' for n in blobs))
            return run_git('write-tree')

        if os.name == 'nt':
            letters = (st.sampled_from("é日😀 'a1")
                       | st.characters(min_codepoint=32, exclude_categories=['Cs'],
                                       exclude_characters='<>:"/\\|?*\x7f'))
            names = st.text(letters, min_size=1, max_size=8).filter(_is_git_for_windows_index_name)
            examples = (('é', 'true'), ('é', 'false'), ('é 日 😀', 'true'), ('middle space', 'false'))
        else:
            letters = st.sampled_from('é日😀 "\\\t\n\r\x7f\'a1') | st.characters(exclude_categories=['Cs'], exclude_characters='/\0')
            names = st.text(letters, min_size=1, max_size=8)
            examples = (('é', 'true'), ('é', 'false'), ('é" b\\303', 'false'), ('ends with a space ', 'true'))

        def check(name, quote_path):
            run_git('config', 'core.quotePath', quote_path)
            base = get_tree({f'app/_{name}': old, f'app/old{name}.py': old})
            head = get_tree({f'app/_{name}': new, f'app/new{name}.py': new})
            self.assertEqual({f'app/_{name}': {2}, f'app/old{name}.py': set(), f'app/new{name}.py': {1, 2}},
                             routes.git_changed_lines(folder.name, base, head))

        for sample in examples:
            check = example(*sample)(check)
        check = given(names, st.sampled_from(('true', 'false')))(check)

        with patch.dict(os.environ, get_isolated_git_environment(), clear=True):
            run_git('init', '-q')
            old, new = (run_git('hash-object', '-w', '--stdin', text=text) for text in ('1\n2\n', '1\n3\n'))
            check()

    def test_parse_changed_lines_decodes_quoted_control_backslash_and_trailing_space_paths(self):
        """#4670: verify Windows-disallowed Git-quoted diff paths on every platform."""
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[2]), *sys.path]):
            from tools.api_fuzz import hitogami_routes as routes
        diff = '\n'.join([
            '--- "a/app/_\\303\\251\\" b\\\\303"',
            '+++ "b/app/_\\303\\251\\" b\\\\303"',
            '@@ -2 +2 @@',
            '-2',
            '+3',
            '--- "a/app/_ctrl\\t\\n\\r\\177.py"',
            '+++ /dev/null',
            '@@ -1,2 +0,0 @@',
            '-1',
            '-2',
            '--- /dev/null',
            '+++ b/app/_ends with a space \t',
            '@@ -0,0 +1,2 @@',
            '+1',
            '+2',
            '--- "a/app/_bad\\377.json"',
            '+++ "b/app/_bad\\377.json"',
            '@@ -1 +1 @@',
            '-1',
            '+2',
            '',
        ])
        self.assertEqual(
            {
                'app/_é" b\\303': {2},
                'app/_ctrl\t\n\r\x7f.py': set(),
                'app/_ends with a space ': {1, 2},
                'app/_bad\ufffd.json': {1},
            },
            routes.parse_changed_lines(diff),
        )

    def test_windows_index_name_filter_keeps_non_ascii_and_rejects_git_for_windows_chars(self):
        for allowed in ('é', '日', '😀', 'é 日 😀', "a'1", 'middle space', 'a.b'):
            with self.subTest(allowed=allowed):
                self.assertTrue(_is_git_for_windows_index_name(allowed))
        for disallowed in ('', 'a"b', 'a\\b', 'a/b', 'a<b', 'a>b', 'a:b', 'a|b', 'a?b', 'a*b',
                           'a\tb', 'a\nb', 'a\rb', 'a\x01b', 'a\x7fb', 'ends with a space ', 'dot.'):
            with self.subTest(disallowed=disallowed):
                self.assertFalse(_is_git_for_windows_index_name(disallowed))


class FixtureCapabilityTests(unittest.TestCase):
    def test_growth_and_not_the_speed_of_the_computer_decides_about_linear_time(self):
        from types import SimpleNamespace
        for power, seconds, disturbed in ((1, .001, 0), (1, 1, 0), (1, 1, 900), (2, .001, 0), (2, 1, 0)):
            now, delays = [0], [disturbed, 0]   # the longer text is the second one read
            def read(text, now=now, delays=delays, power=power, seconds=seconds):
                now[0] += seconds * (len(text) / 5) ** power + (delays.pop() if delays else 0)
            with self.subTest(power=power, seconds=seconds, disturbed=disturbed), \
                    patch(__name__ + '.time', SimpleNamespace(process_time=lambda now=now: now[0])):
                if power == 1:
                    assert_linear_time(self, read, 'word '.__mul__, 10)
                else:
                    with self.assertRaisesRegex(AssertionError, 'for four times the text'):
                        assert_linear_time(self, read, 'word '.__mul__, 10)
                self.assertTrue(gc.isenabled())

    def test_only_the_threads_that_the_call_starts_count_as_its_cpu_time(self):
        def burn(seconds=.2):
            end = time.thread_time() + seconds
            while time.thread_time() < end:
                pass

        def run_in_thread(target):
            worker = threading.Thread(target=target)
            worker.start()
            worker.join()

        started, burned = threading.Event(), threading.Event()
        stranger = threading.Thread(target=lambda: (started.wait(HANG_SECONDS), run_in_thread(burn), burned.set()))
        stranger.start()
        self.addCleanup(stranger.join)
        self.addCleanup(started.set)
        # A thread of another test works, through a thread that it starts, while the call only waits.
        self.assertLess(get_cpu_seconds(lambda: (started.set(), burned.wait(HANG_SECONDS))), .1)
        self.assertTrue(burned.is_set())
        # A Windows clock step is 15.6 ms, so .2 seconds can read as .18.
        for label, call in (('own', burn), ('started', lambda: run_in_thread(burn)),
                            ('nested', lambda: run_in_thread(lambda: run_in_thread(burn)))):
            with self.subTest(work=label):
                self.assertGreater(get_cpu_seconds(call), .18)

    def test_the_clock_steps_of_windows_do_not_decide_about_linear_time(self):
        from types import SimpleNamespace
        from hypothesis import example, given, strategies as st
        import tests.hypothesis_profile  # noqa: F401 - registers and loads the profile
        step = 1 / 64

        def compare(power, seconds, phase):
            now = [phase * step]

            def read(text):
                now[0] += seconds * (len(text) / 50) ** power

            def get_time():
                return now[0] // step * step
            with patch(__name__ + '.time', SimpleNamespace(thread_time=get_time, process_time=get_time)), \
                    patch.object(sys, 'platform', 'win32'):
                assert_linear_time(self, read, 'word '.__mul__, 10)

        phases = st.floats(0, 1, exclude_max=True)

        @given(st.floats(0, .2), phases)
        @example(.0155, 0)   # one call reads as 0.000 s and 0.062 s
        @example(.0052, 0)   # three calls read as 0.000 s and 0.062 s in total
        def pass_linear(seconds, phase):
            compare(1, seconds, phase)

        @given(st.floats(.0125, .2), phases)
        @example(.0125, .9)
        def fail_quadratic(seconds, phase):
            with self.assertRaisesRegex(AssertionError, 'for four times the text'):
                compare(2, seconds, phase)
        pass_linear()
        fail_quadratic()

    def test_windows_bash_cold_start_retries_once_and_caches_only_native_shell(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'Program Files' / 'Git'
            shell = root / 'usr/bin/bash.exe'
            shell.parent.mkdir(parents=True)
            shell.touch()
            (shell.parent / 'uname.exe').touch()
            git = str(root / 'cmd/git.exe')
            git_info = subprocess.CompletedProcess([git], 0, str(root / 'libexec/git-core'))
            slow = subprocess.TimeoutExpired(str(shell), 10)
            native = subprocess.CompletedProcess([str(shell)], 0, 'MSYS_NT\n')
            get_bash_executable.cache_clear()
            self.addCleanup(get_bash_executable.cache_clear)
            with patch(__name__ + '.os', SimpleNamespace(name='nt', fspath=os.fspath)), \
                 patch(__name__ + '.get_isolated_git_environment', return_value={'GIT_ISOLATED': '1'}), \
                 patch.object(shutil, 'which', return_value=git), \
                 patch.object(subprocess, 'run',
                              side_effect=[slow, git_info, slow, slow, git_info, slow, native]) as run:
                with self.assertRaises(subprocess.TimeoutExpired):
                    get_bash_executable()
                self.assertEqual(4, run.call_count)
                # The Git probe retry keeps the isolated environment.
                self.assertEqual(run.call_args_list[0], run.call_args_list[1])
                self.assertEqual({'GIT_ISOLATED': '1'}, run.call_args_list[1].kwargs['env'])
                self.assertEqual(str(shell), get_bash_executable())
                self.assertEqual(str(shell), get_bash_executable())
                self.assertEqual(7, run.call_count)
                self.assertEqual(run.call_args_list[-2], run.call_args_list[-1])
                self.assertEqual([10] * 7, [call.kwargs['timeout'] for call in run.call_args_list])

    def test_windows_shell_probe_retries_only_a_timeout(self):
        with patch.object(subprocess, 'run', side_effect=FileNotFoundError('git')) as run:
            with self.assertRaises(FileNotFoundError):
                _run_windows_shell_probe(['git', '--exec-path'])
        self.assertEqual(1, run.call_count)

    def setUp(self):
        _probe_symlink.cache_clear()
        self.addCleanup(_probe_symlink.cache_clear)

    def test_symlink_errors_are_cached_with_explicit_skip_reasons(self):
        privilege_error = OSError('privilege not held')
        privilege_error.winerror = 1314
        for error, detail in (
                (OSError(13, 'permission denied'), 'errno 13'),
                (privilege_error, 'WinError 1314; enable Developer Mode or run elevated'),
                (NotImplementedError(), 'NotImplementedError'),
                (AttributeError(), 'AttributeError')):
            with self.subTest(error=type(error).__name__, detail=detail):
                _probe_symlink.cache_clear()
                with patch.object(os, 'symlink', side_effect=error) as symlink:
                    self.assertFalse(can_symlink())
                    self.assertFalse(can_symlink())
                    decorated = skip_unless_symlink(lambda: self.fail('unsupported body ran'))
                    with self.assertRaises(unittest.SkipTest) as skipped:
                        decorated()
                    self.assertEqual(str(skipped.exception),
                                     f'symlink creation not permitted ({detail})')
                    symlink.assert_called_once()

    def test_missing_symlink_attribute_is_unsupported(self):
        with patch.object(os, 'symlink'):
            del os.symlink
            self.assertFalse(can_symlink())
            self.assertIn('AttributeError', _probe_symlink()[1])

    def test_supported_symlink_probe_is_cached_and_runs_body(self):
        with patch.object(os, 'symlink') as symlink:
            self.assertTrue(can_symlink())
            self.assertTrue(can_symlink())
            self.assertEqual(skip_unless_symlink(lambda: 'ran')(), 'ran')
            self.assertEqual(symlink.call_count, 2)
            self.assertEqual([call.kwargs['target_is_directory']
                              for call in symlink.call_args_list], [False, True])

    def test_directory_symlink_denial_is_not_hidden_by_file_support(self):
        with patch.object(os, 'symlink', side_effect=[None, OSError(13, 'denied')]) as symlink:
            self.assertFalse(can_symlink())
            self.assertFalse(can_symlink())
            self.assertEqual(symlink.call_count, 2)

    def test_unexpected_probe_failure_is_not_a_skip(self):
        with patch.object(os, 'symlink', side_effect=RuntimeError('unexpected')):
            with self.assertRaisesRegex(RuntimeError, 'unexpected'):
                can_symlink()

    def test_temp_setup_failure_is_not_a_capability_skip(self):
        with patch.object(tempfile, 'TemporaryDirectory', side_effect=OSError('no temp space')):
            with self.assertRaisesRegex(OSError, 'no temp space'):
                can_symlink()

    def test_temp_cleanup_failure_is_not_a_capability_skip(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with patch.object(tempfile, 'TemporaryDirectory', return_value=directory), \
                patch.object(directory, 'cleanup', side_effect=OSError('temp cleanup denied')):
            with self.assertRaisesRegex(OSError, 'temp cleanup denied'):
                can_symlink()
            self.assertEqual(_probe_symlink.cache_info().currsize, 0)

    def test_real_symlink_probe_cleans_its_temporary_directory(self):
        with patch.object(os, 'symlink', wraps=os.symlink) as symlink:
            supported = can_symlink()
            self.assertIsInstance(supported, bool)
            self.assertEqual(_probe_symlink()[1] == '', supported)
            for call in symlink.call_args_list:
                self.assertFalse(Path(call.args[1]).parent.exists())

    def test_fork_requirement_skips_but_spawn_remains_available(self):
        import multiprocessing
        with patch.object(multiprocessing, 'get_all_start_methods', return_value=['spawn']):
            self.assertFalse(can_fork())
            self.assertEqual(get_fixture_process_context().get_start_method(), 'spawn')
            with self.assertRaisesRegex(unittest.SkipTest, 'fork start method is unavailable'):
                get_fixture_process_context(require_fork=True)

    def test_available_fork_context_is_selected_explicitly(self):
        import multiprocessing
        with patch.object(multiprocessing, 'get_all_start_methods', return_value=['fork', 'spawn']), \
                patch.object(multiprocessing, 'get_context') as get_context:
            self.assertTrue(can_fork())
            self.assertIs(get_fixture_process_context(require_fork=True), get_context.return_value)
            get_context.assert_called_once_with('fork')

    def test_spawn_context_runs_a_real_picklable_worker(self):
        context = get_fixture_process_context()
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(target=_report_fixture_process, args=(sender,))
        try:
            process.start()
            sender.close()
            process.join(timeout=30)
            self.assertFalse(process.is_alive(), 'spawn fixture worker timed out')
            self.assertEqual(process.exitcode, 0)
            self.assertTrue(receiver.poll(5), 'spawn fixture worker sent no result')
            child_pid, method = receiver.recv()
            self.assertNotEqual(child_pid, os.getpid())
            self.assertEqual(method, 'spawn')
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)
            receiver.close()
            sender.close()
            process.close()


def _report_fixture_process(sender):
    import multiprocessing
    try:
        sender.send((os.getpid(), multiprocessing.get_start_method()))
    finally:
        sender.close()
