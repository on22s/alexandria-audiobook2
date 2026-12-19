"""Unit tests for _ForkWorkerServer startup timeout and mid-run exit diagnostics (#3538)."""
import os
import signal
import sys
import time
import unittest
from unittest.mock import patch

from tests import _review_worker_helper as helper


def _popen_script(orig_popen, code):
    def fake_popen(*_args, **kwargs):
        clean_kwargs = {key: value for key, value in kwargs.items() if key != 'cwd'}
        return orig_popen([sys.executable, '-c', code], **clean_kwargs)

    return fake_popen


@unittest.skipIf(os.name == 'nt', 'POSIX fork worker server only')
class ForkWorkerServerTests(unittest.TestCase):
    def test_startup_timeout_enforced_when_stdout_stalls_without_newline(self):
        script = (
            "import sys, time; "
            "sys.stderr.write('PARTIAL_STALL_STDERR\\n'); sys.stderr.flush(); "
            "sys.stdout.write('{\"ready\":'); sys.stdout.flush(); "
            "time.sleep(5)"
        )
        server = helper._ForkWorkerServer()
        orig_popen = helper.subprocess.Popen
        start = time.monotonic()
        with patch.object(helper, 'STARTUP_TIMEOUT', 0.35), \
                patch.object(helper.subprocess, 'Popen', side_effect=_popen_script(orig_popen, script)):
            with self.assertRaisesRegex(RuntimeError, r'timed out.*during startup.*PARTIAL_STALL_STDERR'):
                server._start_locked()
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 2.5, f'startup hung past deadline: {elapsed:.2f}s')
        self.assertIsNone(server._proc)
        self.assertIsNone(server._stderr_file)

    def test_startup_timeout_is_cumulative_across_dripping_partial_reads(self):
        script = (
            "import sys, time; "
            "sys.stderr.write('DRIP_STDERR\\n'); sys.stderr.flush(); "
            "\nfor _ in range(40):\n"
            " sys.stdout.write('x'); sys.stdout.flush(); time.sleep(0.12)"
        )
        server = helper._ForkWorkerServer()
        orig_popen = helper.subprocess.Popen
        start = time.monotonic()
        with patch.object(helper, 'STARTUP_TIMEOUT', 0.4), \
                patch.object(helper.subprocess, 'Popen', side_effect=_popen_script(orig_popen, script)):
            with self.assertRaisesRegex(RuntimeError, r'timed out.*during startup.*DRIP_STDERR'):
                server._start_locked()
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 2.5, f'drip startup exceeded cumulative deadline: {elapsed:.2f}s')

    def test_startup_timeout_enforced_when_stdout_floods_without_newline(self):
        script = (
            "import sys; "
            "sys.stderr.write('FLOOD_STDERR\\n'); sys.stderr.flush(); "
            "\ntry:\n"
            " while True:\n"
            "  sys.stdout.write('z' * 256); sys.stdout.flush()\n"
            "except BrokenPipeError:\n"
            " pass"
        )
        server = helper._ForkWorkerServer()
        orig_popen = helper.subprocess.Popen
        start = time.monotonic()

        def _fail_on_alarm(_signum, _frame):
            raise TimeoutError('flood startup ignored remaining <= 0 deadline')

        prev_handler = signal.signal(signal.SIGALRM, _fail_on_alarm)
        signal.setitimer(signal.ITIMER_REAL, 5.0)
        try:
            with patch.object(helper, 'STARTUP_TIMEOUT', 0.35), \
                    patch.object(helper.subprocess, 'Popen', side_effect=_popen_script(orig_popen, script)):
                with self.assertRaisesRegex(RuntimeError, r'timed out.*during startup.*FLOOD_STDERR'):
                    server._start_locked()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 2.5, f'flood startup exceeded deadline: {elapsed:.2f}s')
        self.assertIsNone(server._proc)
        self.assertIsNone(server._stderr_file)

    def test_read_startup_line_passes_remaining_deadline_to_selector(self):
        timeouts = []

        class _FakeStream:
            def fileno(self):
                return 123

        class _FakeSelector:
            def register(self, _fd, _events):
                pass

            def select(self, timeout=None):
                timeouts.append(timeout)
                return [object()]

            def close(self):
                pass

        monotonic_times = [100.0, 104.0, 104.8]
        deadline = 105.0
        with patch.object(helper, 'STARTUP_TIMEOUT', 10.0), \
                patch.object(helper.time, 'monotonic', side_effect=monotonic_times), \
                patch.object(helper.selectors, 'DefaultSelector', _FakeSelector), \
                patch.object(helper.os, 'get_blocking', return_value=True), \
                patch.object(helper.os, 'set_blocking'), \
                patch.object(helper.os, 'read', side_effect=[b'a', b'b', b'\n']):
            line = helper._ForkWorkerServer._read_startup_line(_FakeStream(), deadline, None)

        self.assertEqual(line, 'ab\n')
        expected = [deadline - t for t in monotonic_times]
        self.assertEqual(len(timeouts), len(expected))
        for got, exp in zip(timeouts, expected, strict=True):
            self.assertAlmostEqual(got, exp, places=6)
            self.assertLessEqual(got, exp)
            self.assertLess(got, 10.0)
        self.assertTrue(all(timeouts[i] > timeouts[i + 1] for i in range(len(timeouts) - 1)))

    def test_read_startup_line_sets_nonblocking_retries_blocking_io_and_restores_mode(self):
        class _FakeStream:
            def fileno(self):
                return 123

        class _FakeSelector:
            def register(self, _fd, _events):
                pass

            def select(self, timeout=None):
                return [object()]

            def close(self):
                pass

        def _run_case(initial_blocking):
            events = []

            def _record_set_blocking(fd, blocking):
                events.append(('set_blocking', fd, blocking))

            reads = iter([BlockingIOError(), b'o', b'k', b'\n'])

            def _fake_read(fd, size):
                events.append(('read', fd, size))
                value = next(reads)
                if isinstance(value, Exception):
                    raise value
                return value

            with patch.object(helper.time, 'monotonic', return_value=100.0), \
                    patch.object(helper.selectors, 'DefaultSelector', _FakeSelector), \
                    patch.object(helper.os, 'get_blocking', return_value=initial_blocking), \
                    patch.object(helper.os, 'set_blocking', side_effect=_record_set_blocking), \
                    patch.object(helper.os, 'read', side_effect=_fake_read):
                line = helper._ForkWorkerServer._read_startup_line(_FakeStream(), 105.0, None)

            self.assertEqual(line, 'ok\n')
            self.assertEqual(
                events,
                [
                    ('set_blocking', 123, False),
                    ('read', 123, 1),
                    ('read', 123, 1),
                    ('read', 123, 1),
                    ('read', 123, 1),
                    ('set_blocking', 123, initial_blocking),
                ],
            )

        for initial_blocking in (True, False):
            with self.subTest(initial_blocking=initial_blocking):
                _run_case(initial_blocking)

    def test_startup_succeeds_across_delayed_partial_chunks_within_deadline(self):
        script = (
            "import json, sys, time; "
            "sys.stdout.write('{\"ready\":'); sys.stdout.flush(); "
            "time.sleep(0.1); "
            "sys.stdout.write(' true}\\n'); sys.stdout.flush(); "
            "req = json.loads(sys.stdin.readline()); "
            "sys.stdout.write(json.dumps({'ok': req['cmd']}) + '\\n'); sys.stdout.flush(); "
            "sys.stdin.readline()"
        )
        server = helper._ForkWorkerServer()
        orig_popen = helper.subprocess.Popen
        try:
            with patch.object(helper, 'STARTUP_TIMEOUT', 2.0), \
                    patch.object(helper.subprocess, 'Popen', side_effect=_popen_script(orig_popen, script)):
                response = server.run({'cmd': 'ping'})
            self.assertEqual({'ok': 'ping'}, response)
        finally:
            server.shutdown()

    def test_mid_run_exit_includes_exit_code_and_stderr_tail(self):
        script = (
            "import json, sys; "
            "sys.stdout.write(json.dumps({'ready': True}) + '\\n'); sys.stdout.flush(); "
            "sys.stdin.readline(); "
            "sys.stderr.write('MID_RUN_BOOM_DIAG\\n'); sys.stderr.flush(); "
            "sys.exit(42)"
        )
        server = helper._ForkWorkerServer()
        orig_popen = helper.subprocess.Popen
        with patch.object(helper, 'STARTUP_TIMEOUT', 2.0), \
                patch.object(helper.subprocess, 'Popen', side_effect=_popen_script(orig_popen, script)):
            with self.assertRaises(RuntimeError) as caught:
                server.run({'cmd': 'crash'})
        message = str(caught.exception)
        self.assertIn('Fork worker server exited unexpectedly', message)
        self.assertIn('rc=42', message)
        self.assertIn('MID_RUN_BOOM_DIAG', message)
        self.assertIsNone(server._proc)
        self.assertIsNone(server._stderr_file)

    def test_startup_timeout_handles_eof_after_partial_invalid_json_with_stderr(self):
        script = (
            "import sys; "
            "sys.stderr.write('INVALID_JSON_STDERR\\n'); sys.stderr.flush(); "
            "sys.stdout.write('{\"ready\":'); sys.stdout.flush()"
        )
        server = helper._ForkWorkerServer()
        orig_popen = helper.subprocess.Popen
        with patch.object(helper, 'STARTUP_TIMEOUT', 2.0), \
                patch.object(helper.subprocess, 'Popen', side_effect=_popen_script(orig_popen, script)):
            with self.assertRaisesRegex(RuntimeError, r'(?s)invalid startup JSON.*INVALID_JSON_STDERR'):
                server._start_locked()

    def test_startup_timeout_handles_ready_false_with_stderr(self):
        script = (
            "import json, sys; "
            "sys.stderr.write('READY_FALSE_STDERR\\n'); sys.stderr.flush(); "
            "sys.stdout.write(json.dumps({'ready': False, 'error': 'boom'}) + '\\n'); sys.stdout.flush()"
        )
        server = helper._ForkWorkerServer()
        orig_popen = helper.subprocess.Popen
        with patch.object(helper, 'STARTUP_TIMEOUT', 2.0), \
                patch.object(helper.subprocess, 'Popen', side_effect=_popen_script(orig_popen, script)):
            with self.assertRaisesRegex(RuntimeError, r'(?s)startup error: boom.*READY_FALSE_STDERR'):
                server._start_locked()


if __name__ == '__main__':
    unittest.main()
