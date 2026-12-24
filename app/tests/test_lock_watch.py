"""The lock watch fails the right test, and only that one."""

import contextlib
import itertools
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import task_ownership
import utils
from tests import lock_watch
from tests.test_support import HANG_SECONDS

APP = Path(__file__).resolve().parent.parent
REAL_WAIT_SECONDS = lock_watch.WAIT_SECONDS


def give_up(path, timeout):
    """Do what the app does: wait for a lock, and answer with a refusal."""
    try:
        with utils.file_lock(path, timeout=timeout):
            return 'saved'
    except TimeoutError:
        return 'busy'


class LockWatchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.book = self.root / 'book.json'
        # The app waits 10 seconds, and a wait counts from 5. These tests take a part of a second instead.
        shorter = patch.object(lock_watch, 'WAIT_SECONDS', .2)
        shorter.start()
        self.addCleanup(shorter.stop)

    def run_test(self, body, **others):
        """Run one test inside this one and return the texts of its failures."""
        case = type('Inner', (unittest.TestCase,), {'test_inner': lambda case: body(case), **others})('test_inner')
        result = case.run(unittest.TestResult())
        self.assertEqual([], result.errors)
        return [text for _, text in result.failures]

    def test_an_accepted_refusal_after_a_long_wait_fails_with_the_lock_and_the_line(self):
        def body(case):
            with utils.file_lock(self.book):
                case.assertIn(give_up(self.book, .25), ('saved', 'busy'))
        line = give_up.__code__.co_firstlineno + 3
        failure, = self.run_test(body)
        self.assertRegex(failure, rf"gave up on the lock 'book\.json' after \d+ s, at test_lock_watch\.py:{line} give_up < ")
        self.assertIn('The wait began in tests.test_lock_watch.Inner.test_inner', failure)

    def test_a_short_question_and_a_late_success_are_healthy(self):
        def body(case):
            with utils.file_lock(self.book):
                case.assertEqual('busy', give_up(self.book, .05))
                case.assertEqual('busy', give_up(self.book, 0))
            released = threading.Event()

            def hold():
                with utils.file_lock(self.book):
                    released.set()
                    time.sleep(.3)
            holder = threading.Thread(target=hold)
            holder.start()
            case.assertTrue(released.wait(HANG_SECONDS))
            case.assertEqual('saved', give_up(self.book, HANG_SECONDS))
            holder.join()
        self.assertEqual([], self.run_test(body))

    def test_a_short_question_on_a_slow_computer_is_healthy(self):
        def body(case):
            with utils.file_lock(self.book), patch.object(lock_watch, 'monotonic', iter([0, 60]).__next__):
                case.assertEqual('busy', give_up(self.book, .05))
        self.assertEqual([], self.run_test(body))

    def test_a_clock_that_the_test_moves_is_no_wait(self):
        def body(case):
            with utils.file_lock(self.book), patch.object(utils.time, 'monotonic', iter([0, 11]).__next__):
                case.assertEqual('busy', give_up(self.book, 10))
        self.assertEqual([], self.run_test(body))

    def test_a_wait_with_the_usual_limit_of_the_app_counts(self):
        def body(case):
            clock = itertools.count(0, 2).__next__   # 2 seconds pass at every look
            with utils.file_lock(self.book), patch.object(lock_watch, 'WAIT_SECONDS', REAL_WAIT_SECONDS), \
                    patch.object(utils.time, 'monotonic', clock), patch.object(lock_watch, 'monotonic', clock), \
                    case.assertRaises(TimeoutError), utils.file_lock(self.book):
                self.fail('the lock is not exclusive')
        failure, = self.run_test(body)
        self.assertIn("gave up on the lock 'book.json' after ", failure)

    def test_the_lock_still_excludes_and_passes_errors_on(self):
        with self.assertRaisesRegex(TimeoutError, 'written by the block'), utils.file_lock(self.book):
            self.assertEqual('busy', give_up(self.book, 0))
            raise TimeoutError('written by the block')
        lock = utils.file_lock(self.book)   # this name keeps the lock object alive after the block
        with lock:
            self.assertEqual('busy', give_up(self.book, 0))
        self.assertEqual('saved', give_up(self.book, 0))

    def test_a_wait_in_a_cleanup_counts_and_an_early_call_of_the_cleanups_hides_nothing(self):
        def body(case):
            case.addCleanup(give_up, self.book, .25)
            with utils.file_lock(self.book):
                case.doCleanups()
                give_up(self.book, .25)
        failure, = self.run_test(body)
        self.assertEqual(2, failure.count("gave up on the lock 'book.json'"))

    def test_the_inner_of_two_tests_takes_the_blame(self):
        failures = []

        def inner(case):
            give_up(self.book, .25)

        def outer(case):
            with utils.file_lock(self.book):
                failures.extend(self.run_test(inner, id=lambda case: 'the inner test'))
        self.assertEqual([], self.run_test(outer))
        self.assertIn('The wait began in the inner test', failures[0])

        def outer_too(case):
            outer(case)
            with utils.file_lock(self.book):
                give_up(self.book, .25)
        failure, = self.run_test(outer_too, id=lambda case: 'the outer test')
        self.assertEqual(1, failure.count('gave up'))
        self.assertIn('The wait began in the outer test', failure)

    def test_an_emptied_environment_and_a_replaced_open_hide_nothing(self):
        def open_other_files(path, *args, real_open=open):
            self.assertNotEqual(lock_watch._record, path)
            return real_open(path, *args)

        def body(case):
            with utils.file_lock(self.book):
                with patch.dict(os.environ, clear=True), patch('builtins.open', open_other_files):
                    case.assertEqual('busy', give_up(self.book, .25))
        failure, = self.run_test(body)
        self.assertIn("gave up on the lock 'book.json'", failure)

    def test_a_thread_that_outlives_its_test_names_that_test(self):
        waiters = []

        def first(case):
            waiters.append(threading.Thread(target=give_up, args=(self.book, .5)))
            waiters[0].start()
        with utils.file_lock(self.book):
            self.assertEqual([], self.run_test(first, id=lambda case: 'the first test'))
            failure, = self.run_test(lambda case: waiters[0].join())
        self.assertIn('The wait began in the first test', failure)

    def test_a_helper_process_joins_with_one_line(self):
        script = ('import sys, tests, utils\ntry:\n'
                  '    with utils.file_lock(sys.argv[1], timeout=.25): pass\nexcept TimeoutError: print("busy")')
        # The helper has the real limit, so give it one that this short wait reaches.
        script = script.replace('utils\n', 'utils\ntests.lock_watch.WAIT_SECONDS = .2\n', 1)

        def body(case):
            with utils.file_lock(self.book):
                done = subprocess.run([sys.executable, '-c', script, str(self.book)], cwd=APP,
                                      capture_output=True, text=True, timeout=HANG_SECONDS)
            case.assertEqual('busy\n', done.stdout, done.stderr)
        failure, = self.run_test(body)
        self.assertRegex(failure, r"gave up on the lock 'book\.json' after \d+ s, at <string>:4 <module>")

    def test_a_test_that_wants_the_app_to_give_up_says_so(self):
        def announced(case):
            with utils.file_lock(self.book), lock_watch.expect_give_up('book.json'):
                case.assertEqual('busy', give_up(self.book, .25))
        self.assertEqual([], self.run_test(announced))

        def another(case):
            with utils.file_lock(self.book), utils.file_lock(self.root / 'voices.json'):
                give_up(self.book, .25)   # too early to be the announced one
                with lock_watch.expect_give_up('book.json'):
                    give_up(self.book, .25)
                    give_up(self.root / 'voices.json', .25)
        failure, = self.run_test(another)
        self.assertEqual(1, failure.count("gave up on the lock 'book.json'"))
        self.assertEqual(1, failure.count("gave up on the lock 'voices.json'"))

        def announced_in_vain(case):
            with lock_watch.expect_give_up('book.json'):
                case.assertEqual('saved', give_up(self.book, .25))
        failure, = self.run_test(announced_in_vain)
        self.assertIn("did not give up on the lock 'book.json'", failure)

    def test_the_waits_with_their_own_clock_count(self):
        import audio_take_history
        import export_publication
        import sound_design_assets
        import sound_design_staging
        import sound_design_uploads
        history = audio_take_history.AudioTakeHistory(self.root)
        busy = SimpleNamespace(manager=SimpleNamespace(_chunks_lock=threading.Lock()), cancel_check=None)
        busy.manager._chunks_lock.acquire()
        waits = {
            'take history': (history.manifest, lambda: history._locked(cancel_check=lambda: False)),
            'export admission': (self.book, lambda: export_publication.ExportSourceSnapshot._ensure_set_admission(
                busy, (), lambda seconds: contextlib.nullcontext())),
            **{module.__name__: (self.root / module.__name__, lambda module=module: module.ensure_sound_asset_lease(
                self.root / module.__name__))
               for module in (sound_design_assets, sound_design_staging, sound_design_uploads)},
        }
        history.directory.mkdir(parents=True)
        for name, (path, wait) in waits.items():
            def body(case, path=path, wait=wait):
                clock = itertools.count(0, 2).__next__   # 2 seconds pass at every look
                with utils.file_lock(path), patch.object(time, 'monotonic', clock), \
                        patch.object(lock_watch, 'monotonic', clock), case.assertRaises(TimeoutError), wait():
                    self.fail('the lock is not exclusive')
            with self.subTest(name):
                failure, = self.run_test(body)
                self.assertIn(f'gave up on the lock {name!r} after ', failure)

    def test_a_run_that_captures_the_output_goes_on_after_a_give_up(self):
        def body(case):
            with utils.file_lock(self.book):
                give_up(self.book, .25)
        cases = [type('Inner', (unittest.TestCase,), {'test_inner': test})('test_inner')
                 for test in (body, lambda case: None, body)]
        result, output = unittest.TestResult(), (sys.stdout, sys.stderr)
        result.buffer = True   # as `unittest -b` does
        for case in cases:   # not as a suite, because a suite puts the output back itself
            case.run(result)
        self.assertEqual((3, 2, []), (result.testsRun, len(result.failures), result.errors))
        for _, text in result.failures:
            self.assertIn("gave up on the lock 'book.json'", text)
        self.assertEqual(output, (sys.stdout, sys.stderr))

    def test_a_result_object_that_captures_no_output_gets_the_failure(self):
        def body(case):
            with utils.file_lock(self.book):
                give_up(self.book, .25)
        failures = []
        result = SimpleNamespace(
            startTest=lambda case: None, addSuccess=lambda case: None, stopTest=lambda case: None,
            addDuration=lambda case, seconds: None, addFailure=lambda case, error: failures.append(str(error[1])))
        type('Inner', (unittest.TestCase,), {'test_inner': body})('test_inner').run(result)
        self.assertEqual(1, len(failures))
        self.assertIn("gave up on the lock 'book.json'", failures[0])

    def test_the_error_of_the_test_itself_stays(self):
        def body(case):
            with utils.file_lock(self.book):
                give_up(self.book, .25)
            case.fail('a wrong chapter')
        own, noted = self.run_test(body)
        self.assertIn('a wrong chapter', own)
        self.assertIn("gave up on the lock 'book.json'", noted)

    def test_a_test_run_inside_a_test_answers_only_for_its_own_waits(self):
        script = 'import unittest, tests\nclass Healthy(unittest.TestCase):\n    def test_it(self): pass\nunittest.main()'

        def body(case):
            with utils.file_lock(self.book):
                give_up(self.book, .25)   # so the shared file has a note before the other run starts
            done = subprocess.run([sys.executable, '-c', script], cwd=APP, capture_output=True, text=True, timeout=HANG_SECONDS)
            case.assertEqual(0, done.returncode, done.stderr)
        self.assertEqual(1, len(self.run_test(body)))

    def test_a_test_process_leaves_no_file_behind(self):
        env = {name: value for name, value in os.environ.items() if name != lock_watch.RECORD}
        done = subprocess.run([sys.executable, '-c', 'import tests; print(tests.lock_watch._record)'], cwd=APP, env=env,
                              capture_output=True, text=True, timeout=HANG_SECONDS)
        self.assertRegex(done.stdout, 'aa2-test-lock-watch-', done.stderr)
        self.assertFalse(os.path.exists(done.stdout.strip()))

    def test_an_empty_module_in_the_place_of_a_watched_one_stops_no_test(self):
        for name in lock_watch._LOOPS:
            for stub in (ModuleType(name), None):
                with self.subTest(name, stub=stub), patch.dict(sys.modules, {name: stub}):
                    self.assertEqual([], self.run_test(lambda case: None))

    def test_a_long_wait_for_task_resources_counts(self):
        def body(case, seconds):
            with task_ownership.ensure_task_resources_available(self.root, ['review'], [self.book]), \
                    case.assertRaises(task_ownership.TaskOwnershipBusy), \
                    task_ownership.ensure_task_resources_available(
                        self.root, ['review'], [self.book], mutation_timeout=seconds):
                self.fail('the first one does not hold the book')
        failure, = self.run_test(partial(body, seconds=.25))
        self.assertIn("gave up on the lock 'task resources' after ", failure)
        self.assertEqual([], self.run_test(partial(body, seconds=.05)))

    def test_a_loop_of_cases_ends_at_the_first_that_hung(self):
        seen = []

        def body(case):
            for name in ('slow but fine', 'wrong at once', 'hangs', 'never reached', 'nor this'):
                with case.subTest(name):
                    seen.append(name)
                    case.assertEqual('slow but fine', name)
        # The first case takes 200 seconds, but nothing looks at the clock again if a case passes.
        with patch.object(lock_watch, 'monotonic', iter([0, 200, 201, 300, 300 + HANG_SECONDS]).__next__):
            failures = self.run_test(body)
        self.assertEqual(['slow but fine', 'wrong at once', 'hangs'], seen)
        self.assertEqual(3, len(failures))
        self.assertIn('A case hung, so the cases after it did not run', failures[2])
