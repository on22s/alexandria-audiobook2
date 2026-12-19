"""Unit tests for _ForkWorkerServer startup timeout and mid-run exit diagnostics (#3538)."""
import os
import subprocess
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
