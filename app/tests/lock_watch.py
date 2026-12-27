"""Fail a test if the app gave up on a lock while the test ran.

The app waits for a lock for a limited time, mostly 10 seconds, and then refuses. So a
deadlock between two such waits ends by itself, and its late refusal looks like a healthy
one. A test sees the difference only if its own limit is the shorter one, and then it fails
on a slow computer (#3969). This module notes each wait that the app gave up, and the test
fails with the name of the lock and the line that waited, whatever the test itself checked.

`tests/__init__.py` installs it, so every test has it. A helper process that a test starts
joins with `import tests` before it imports the app. A test that wants the app to give up
says so with `expect_give_up`.

It also ends a loop of `subTest` cases at the first case that hung.
"""

import atexit
import contextlib
import functools
import math
import os
import sys
import tempfile
import threading
import traceback
import unittest
from time import monotonic   # a test that replaces time.monotonic must not count these calls

# How long a test waits for something that must happen before it calls it a hang.
# The wait ends when the event happens, so a passing test never needs this time.
# One helper process took 19 s at a load of 47 and 32 s on a third of a processor
# core (#3969), and this is over five times that. Don't use it to measure speed.
HANG_SECONDS = 180

# The app either asks if a lock is free, for 1 second at most, or waits 10 seconds or longer.
WAIT_SECONDS = 5
RECORD = 'AA2_TEST_GIVEN_UP_WAITS'   # the file that a test process and its helper processes write to
__unittest = True                    # unittest leaves the lines of this file out of a traceback

_open = open                         # a test may replace the built-in one
_record = None
_read_to = 0
_unanswered = []                     # notes that no test has failed for yet
_running = None                      # the test case that runs now
_refusals = (TimeoutError,)


def _get_place():
    hidden = {__file__, contextlib.__file__}
    frames = [frame for frame in traceback.extract_stack() if frame.filename not in hidden]
    return ' < '.join(f'{os.path.basename(frame.filename)}:{frame.lineno} {frame.name}' for frame in frames[:-6:-1])


class _WatchedWait:
    """The context manager of a lock, which also notes that the app gave up on it."""

    def __init__(self, real, name, limit):
        self.real, self.name, self.limit = real, name, limit

    def __enter__(self):
        began, test = monotonic(), _running
        try:
            return self.real.__enter__()
        except _refusals:
            seconds = monotonic() - began
            if min(seconds, self.limit) >= WAIT_SECONDS:
                note = f'{self.name!r} after {seconds:.0f} s, at {_get_place()}'
                if test is not None:   # a thread can outlive the test that started it
                    note += f'. The wait began in {test.id()}'
                with _open(_record, 'ab') as record:
                    record.write(note.encode(errors='backslashreplace') + b'\n')
            raise

    def __exit__(self, *error):
        return self.real.__exit__(*error)


def _watch(owner, function, get_name_and_limit):
    real = getattr(owner, function)
    if not hasattr(real, 'is_watched'):
        @functools.wraps(real)
        def watched(*args, **kwargs):
            return _WatchedWait(real(*args, **kwargs), *get_name_and_limit(*args, **kwargs))
        watched.is_watched = True
        setattr(owner, function, watched)


def _get_file_lock(target_path, timeout=10, *_, **__):
    return os.path.basename(os.fspath(target_path)), timeout


def _get_task_resources(*_, mutation_timeout=0, **__):
    return 'task resources', mutation_timeout


def _get_asset(target, *_, **__):
    return os.path.basename(os.fspath(target)), math.inf


# These try for 10 seconds by a clock of their own. Their modules are too heavy to import for
# every test, so each is watched from the first test that starts after something imported it.
_LOOPS = {
    'audio_take_history': ('AudioTakeHistory', '_locked', lambda *_, **__: ('take history', math.inf)),
    'export_publication': ('ExportSourceSnapshot', '_ensure_set_admission', lambda *_: ('export admission', math.inf)),
    'sound_design_assets': (None, 'ensure_sound_asset_lease', _get_asset),
    'sound_design_uploads': (None, 'ensure_sound_asset_lease', _get_asset),
    'sound_design_staging': (None, 'ensure_sound_asset_lease', _get_asset),
}


def _watch_loops():
    for name in _LOOPS.keys() & sys.modules.keys():
        owner, function, get_name_and_limit = _LOOPS[name]
        owner = getattr(sys.modules[name], owner, None) if owner else sys.modules[name]
        if hasattr(owner, function):   # a test may put an empty module in its place
            _watch(owner, function, get_name_and_limit)


def _take_notes():
    global _read_to
    with _open(_record, 'rb') as record:
        record.seek(_read_to)
        text = record.read()
    _read_to += len(text)
    notes = _unanswered + text.decode().splitlines()
    _unanswered.clear()
    return notes


@contextlib.contextmanager
def expect_give_up(name):
    """Say that the app must give up on the lock `name` in this block, and fail if it does not."""
    earlier = _take_notes()
    try:
        yield
    finally:
        notes = _take_notes()
        others = [note for note in notes if not note.startswith(f'{name!r} after ')]
        _unanswered.extend(earlier + others)
    if len(others) == len(notes):
        raise AssertionError(f'The app did not give up on the lock {name!r}')


def _watch_tests():
    real, real_sub_test = unittest.TestCase.run, unittest.TestCase.subTest

    @functools.wraps(real_sub_test)
    @contextlib.contextmanager
    def sub_test(self, *args, **kwargs):
        # A fault that hangs every case would hold the test for HANG_SECONDS times the
        # number of cases, and CI could stop the job before it reports.
        if getattr(self, '_has_hung', False):
            self.fail('A case hung, so the cases after it did not run')
        with real_sub_test(self, *args, **kwargs):
            began = monotonic()
            try:
                yield
            except Exception:
                self._has_hung = monotonic() - began >= HANG_SECONDS
                raise
    unittest.TestCase.subTest = sub_test

    @functools.wraps(real)
    def run(self, result=None):
        global _running
        _watch_loops()
        outer, _running = _running, self
        try:
            result = real(self, result)
        finally:
            _running = outer
        # After the test and all its cleanups. A cleanup would not do: some tests call doCleanups themselves.
        notes = _take_notes()
        if notes and result is not None:
            # `unittest -b` lets a result report only while it captures the output, so capture it again.
            getattr(result, '_setupStdout', lambda: None)()
            try:
                result.addFailure(self, (AssertionError, AssertionError('\n'.join(
                    [f'The app gave up on the lock {note}' for note in notes]
                    + ['If this test wants that, it says so with tests.lock_watch.expect_give_up.'])), None))
            finally:
                getattr(result, '_restoreStdout', lambda: None)()
        return result
    unittest.TestCase.run = run


def _remove_record():
    with contextlib.suppress(OSError):
        os.unlink(_record)


def install():
    """Watch the locks and the tests of this process."""
    global _record, _read_to, _refusals
    # First, because other modules import these functions by name.
    import utils
    _watch(utils, 'file_lock', _get_file_lock)
    import task_ownership
    _watch(task_ownership, 'ensure_task_resources_available', _get_task_resources)
    _refusals = (TimeoutError, task_ownership.TaskOwnershipBusy)
    _record = os.environ.get(RECORD)
    if not _record:
        handle, _record = tempfile.mkstemp(prefix='aa2-test-lock-watch-')
        os.close(handle)
        os.environ[RECORD] = _record
        atexit.register(_remove_record)
    with _open(_record, 'ab') as record:
        _read_to = record.tell()
    _watch_tests()


class LockOrder(threading.local):
    """Opt in by wrapping the real context managers at their lookup sites.

    Check before __enter__ can block. A zero-timeout try cannot wait on a
    holder. Keep successful tries on the held stack for later blocking waits.
    Each thread has its own held locks.
    """

    def __init__(self, *outer_to_inner):
        self.order = outer_to_inner
        self.acquisitions = []
        self._held = []

    @contextlib.contextmanager
    def watch(self, name, lock, *, timeout=None):
        held = [entry for entry, _ in self._held]
        rank = self.order.index(name)
        blocking = timeout != 0
        if blocking and any(other is lock or self.order.index(entry) >= rank for entry, other in self._held):
            raise AssertionError(f'Blocking lock order: {" -> ".join([*held, name])}')
        acquired = False
        try:
            with lock as result:
                # App admission can return False instead of raising on a failed try.
                if result is False:
                    yield result
                    return
                if blocking:
                    self.acquisitions.append((*held, name))
                self._held.append((name, lock))
                acquired = True
                yield result
        finally:
            # Cleanup can acquire another lock before releasing this one.
            if acquired:
                self._held.pop()
