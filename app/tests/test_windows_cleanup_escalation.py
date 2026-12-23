"""Cross-platform policy and failure routing for qualification cleanup."""
from pathlib import Path
from types import SimpleNamespace
import builtins
import logging
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import core
import verify_release as verifier
import subprocess_ownership as ownership
from windows_subprocess_owner import WindowsOwnerControl
import windows_subprocess_job as jobs
from tests.test_windows_subprocess_job import JobApiFixture


class GracefulRefusalTests(unittest.TestCase):
    def test_windows_review_cancel_signals_private_file_without_taskkill(self):
        with tempfile.TemporaryDirectory() as temporary:
            cancel = Path(temporary) / 'cancel'
            process = SimpleNamespace(pid=123, _alexandria_cancel_path=str(cancel),
                                      _alexandria_windows_owner=Mock(), _alexandria_control=Mock())
            with patch.object(ownership, 'sys', SimpleNamespace(platform='win32')), \
                 patch.object(ownership.subprocess, 'run') as taskkill:
                ownership.send_subprocess_signal(process, ownership.signal.SIGTERM)
                ownership.send_subprocess_signal(process, ownership.signal.SIGTERM)
            self.assertTrue(cancel.is_file())
            process._alexandria_control.sendall.assert_not_called()
            taskkill.assert_not_called()

    def test_posix_cancel_keeps_signal_channel_without_creating_windows_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            cancel = Path(temporary) / 'cancel'
            process = SimpleNamespace(pid=123, _alexandria_cancel_path=str(cancel),
                                      _alexandria_windows_owner=Mock(), _alexandria_control=Mock())
            with patch.object(ownership, 'sys', SimpleNamespace(platform='linux')):
                ownership.send_subprocess_signal(process, ownership.signal.SIGTERM)
            self.assertFalse(cancel.exists())
            process._alexandria_control.sendall.assert_called_once_with(
                f'{int(ownership.signal.SIGTERM)}\n'.encode())

    def test_legacy_force_still_targets_only_the_recorded_pid_and_tree(self):
        process = SimpleNamespace(pid=123)
        with patch.object(ownership.subprocess, 'run') as taskkill:
            ownership.terminate_windows_process_tree(process, force=True, timeout=.2)
        taskkill.assert_called_once_with(['taskkill', '/PID', '123', '/T', '/F'],
            check=True, capture_output=True, encoding='oem', errors='replace', timeout=.2)

    def taskkill_refusal(self):
        api = JobApiFixture()
        api.counts = [1]
        with patch.object(jobs, 'get_windows_job_api', return_value=api):
            job = jobs.WindowsSubprocessJob()
        self.addCleanup(job.close)
        process = Mock(pid=100)
        control = WindowsOwnerControl(job, process, Mock(), termination_grace=10)
        process._alexandria_control = process._alexandria_windows_owner = control
        return process, job, api

    def test_taskkill_refusal_reports_pending_without_a_warning_traceback(self):
        process, job, api = self.taskkill_refusal()
        state = dict(running=True, cancel=False, process=process, pid=100, logs=[])
        reason = 'requires force\n' + 'detail ' * 200
        refusal = subprocess.CalledProcessError(1, ['taskkill'], stderr=reason)
        changed = subprocess.CalledProcessError(1, ['taskkill'], stderr='access denied')
        taskkill = SimpleNamespace(run=Mock(side_effect=[refusal, changed, refusal]),
            CalledProcessError=subprocess.CalledProcessError, TimeoutExpired=subprocess.TimeoutExpired)
        with patch.dict(core.process_state, {'_refusal': state}), \
             patch.object(core, 'sys', SimpleNamespace(platform='win32')), \
             patch.object(ownership, 'sys', SimpleNamespace(platform='win32')), \
             patch.object(jobs, 'subprocess', taskkill), \
             self.assertLogs('AlexandriaUI', level='DEBUG') as captured:
            result = core._cancel_task('_refusal', 'idle', 'exited')
            self.assertEqual(result, core._cancel_task('_refusal', 'idle', 'exited'))
        self.assertEqual({'status': 'cancel requested', 'pid': 100}, result)
        self.assertTrue(state['running'])
        self.assertTrue(state['cancel'])
        self.assertTrue(job.get_active_process_count())
        self.assertIsNotNone(job.handle)
        self.assertTrue(state['logs'], 'pending cleanup must be visible in the task log')
        self.assertEqual(1, len(state['logs']))
        self.assertIn('waiting for the worker to stop', state['logs'][-1])
        self.assertIn('taskkill exit 1', '\n'.join(captured.output))
        warnings = [record for record in captured.records if record.levelno == logging.WARNING
                    and record.getMessage().startswith('Cancellation requested;')]
        self.assertEqual(2, len(warnings))
        self.assertIn('requires force', warnings[0].getMessage())
        self.assertNotIn('\n', warnings[0].getMessage())
        self.assertLessEqual(len(warnings[0].getMessage()), 800)
        self.assertIn('access denied', warnings[1].getMessage())
        self.assertTrue(all(record.exc_info is None for record in warnings))
        details = [record for record in captured.records
                   if record.getMessage() == 'Windows graceful-stop refusal details']
        self.assertEqual(2, len(details))
        for record, cause in zip(details, (refusal, changed)):
            self.assertEqual(logging.DEBUG, record.levelno)
            self.assertIs(cause, record.exc_info[1].__cause__)
            self.assertEqual(cause.stderr, record.exc_info[1].stderr)
        self.assertFalse(any(call[0] == 'terminate' for call in api.calls))
        with patch.object(core, 'sys', SimpleNamespace(platform='win32')), \
             patch.object(jobs, 'subprocess', taskkill), \
             patch.object(core, 'time', SimpleNamespace(monotonic=Mock(side_effect=[1, 10.99, 11]))):
            stamp, killed = core.apply_cancel_escalation(process, None, False)
            self.assertEqual((1, False), (stamp, killed))
            stamp, killed = core.apply_cancel_escalation(process, stamp, killed)
            self.assertFalse(killed)
            self.assertFalse(any(call[0] == 'terminate' for call in api.calls))
            stamp, killed = core.apply_cancel_escalation(process, stamp, killed)
        self.assertTrue(killed)
        self.assertEqual(1, sum(call[0] == 'terminate' for call in api.calls))

    def test_shared_stop_reports_taskkill_refusal_and_still_forces_cleanup(self):
        process, job, api = self.taskkill_refusal()
        taskkill = SimpleNamespace(run=Mock(side_effect=subprocess.CalledProcessError(1, ['taskkill'])),
            CalledProcessError=subprocess.CalledProcessError, TimeoutExpired=subprocess.TimeoutExpired)
        with patch.object(ownership, 'sys', SimpleNamespace(platform='win32')), \
             patch.object(jobs, 'subprocess', taskkill), \
             patch.object(ownership, 'time', SimpleNamespace(monotonic=Mock(side_effect=[0, 2]))), \
             self.assertLogs('AlexandriaUI', level='WARNING') as captured:
            ownership.stop_owned_subprocess(process, timeout=1)
        warnings = [record for record in captured.records
                    if record.getMessage().startswith('Graceful subprocess stop unavailable;')]
        self.assertEqual(1, len(warnings))
        self.assertIsNone(warnings[0].exc_info)
        self.assertIn('taskkill exit 1', '\n'.join(captured.output))
        self.assertEqual(1, sum(call[0] == 'terminate' for call in api.calls))
        process.wait.assert_called_once_with(timeout=1)
        self.assertIsNotNone(job.handle, 'cleanup ownership is released by its owner')

    def test_posix_stop_diagnostics_do_not_require_the_windows_module(self):
        original_import = builtins.__import__
        def import_without_windows(name, *args, **kwargs):
            if name == 'windows_subprocess_job':
                raise ModuleNotFoundError(name)
            return original_import(name, *args, **kwargs)
        with patch.object(ownership, 'sys', SimpleNamespace(platform='linux')), \
             patch('builtins.__import__', side_effect=import_without_windows), \
             self.assertLogs('AlexandriaUI', level='WARNING') as captured:
            try:
                raise OSError('signal race')
            except OSError as error:
                ownership.log_subprocess_stop_fallback(error, 'Forced cleanup remains pending')
        self.assertIn('signal race', '\n'.join(captured.output))
        self.assertIsNotNone(captured.records[0].exc_info)

    def test_unexpected_owned_stop_error_retains_its_warning_traceback(self):
        process, _ = self.owned_process()
        state = dict(running=True, cancel=False, process=process, pid=123)
        with patch.dict(core.process_state, {'_refusal': state}), \
             patch.object(core, 'sys', SimpleNamespace(platform='win32')), \
             self.assertLogs('AlexandriaUI', level='WARNING') as captured:
            result = core._cancel_task('_refusal', 'idle', 'exited')
            core._cancel_task('_refusal', 'idle', 'exited')
        self.assertEqual('cancel requested', result['status'])
        self.assertEqual(2, len(captured.records))
        self.assertTrue(all(record.exc_info is not None for record in captured.records))
        self.assertIn('graceful refusal', '\n'.join(captured.output))

    def owned_process(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        job = Mock(handle=456)
        job.get_active_process_count.return_value = 1
        job.request_termination.side_effect = OSError('graceful refusal')
        job.terminate.side_effect = lambda: setattr(job.get_active_process_count, 'return_value', 0)
        job.close.side_effect = lambda: setattr(job, 'handle', None)
        control = WindowsOwnerControl(job, process, Mock(), termination_grace=0)
        process._alexandria_control = process._alexandria_windows_owner = control
        return process, job

    def test_owned_windows_graceful_refusal_still_forces_and_waits(self):
        process, job = self.owned_process()
        with patch.object(ownership.sys, 'platform', 'win32'):
            ownership.stop_owned_subprocess(process, timeout=0)
        job.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(timeout=0)
        self.assertFalse(ownership.is_subprocess_tree_running(process))

    def test_capture_preserves_timeout_after_refused_graceful_stop(self):
        process, job = self.owned_process()
        original = subprocess.TimeoutExpired('fixture', .01)
        process.communicate.side_effect = original
        with patch.object(ownership.sys, 'platform', 'win32'), \
             patch.object(ownership, 'start_owned_subprocess', return_value=process), \
             patch.object(ownership.time, 'sleep'), \
             patch.object(ownership.time, 'monotonic', side_effect=[0, 0, 2, 2]):
            with self.assertRaises(subprocess.TimeoutExpired) as raised:
                ownership.run_owned_capture(['fixture'], timeout=.01)
        self.assertIs(original, raised.exception)
        job.terminate.assert_called_once_with()
        job.close.assert_called_once_with()
        process.stdout.close.assert_called_once_with()
        process.stderr.close.assert_called_once_with()

    def test_refused_graceful_stop_does_not_hide_force_failure(self):
        process, job = self.owned_process()
        job.terminate.side_effect = OSError('force failed')
        with patch.object(ownership.sys, 'platform', 'win32'):
            with self.assertRaisesRegex(OSError, 'force failed'):
                ownership.stop_owned_subprocess(process, timeout=0)
        process.wait.assert_not_called()

    def test_unowned_graceful_failure_remains_visible(self):
        process = Mock(_alexandria_windows_owner=None)
        with patch.object(ownership.sys, 'platform', 'win32'), \
             patch.object(ownership, 'is_subprocess_tree_running', return_value=True), \
             patch.object(ownership, 'send_subprocess_signal', side_effect=OSError('unowned refusal')), \
             patch.object(ownership, 'terminate_windows_process_tree') as force:
            with self.assertRaisesRegex(OSError, 'unowned refusal'):
                ownership.stop_owned_subprocess(process, timeout=0)
        force.assert_called_once_with(process, force=True, timeout=0)

    def test_cancel_acknowledges_refusal_only_for_live_owned_job(self):
        for active, owned in ((1, True), (0, True), (1, False)):
            with self.subTest(active=active, owned=owned):
                process, job = self.owned_process()
                job.get_active_process_count.return_value = active
                if not owned:
                    process._alexandria_windows_owner = None
                state = dict(running=True, cancel=False, process=process, pid=123)
                with patch.dict(core.process_state, {'_refusal': state}), \
                     patch.object(core.sys, 'platform', 'win32'), \
                     patch.object(core, '_send_signal_tree', side_effect=OSError('graceful refusal')):
                    if active and owned:
                        result = core._cancel_task('_refusal', 'idle', 'exited')
                        self.assertEqual({'status': 'cancel requested', 'pid': 123}, result)
                    else:
                        with self.assertRaises(core.HTTPException) as raised:
                            core._cancel_task('_refusal', 'idle', 'exited')
                        self.assertEqual(400, raised.exception.status_code)
                        self.assertEqual('exited', raised.exception.detail)
                self.assertTrue(state['cancel'])

    def test_cancel_does_not_hide_owned_job_query_failure(self):
        process, job = self.owned_process()
        job.get_active_process_count.side_effect = OSError('query failed')
        state = dict(running=True, cancel=False, process=process, pid=123)
        with patch.dict(core.process_state, {'_refusal': state}), \
             patch.object(core.sys, 'platform', 'win32'):
            with self.assertRaisesRegex(OSError, 'query failed'):
                core._cancel_task('_refusal', 'idle', 'exited')
        self.assertTrue(state['cancel'])

    def test_refused_cancel_still_arms_force_escalation(self):
        process, job = self.owned_process()
        with patch.object(core.sys, 'platform', 'win32'), \
             patch.object(core.time, 'monotonic', side_effect=[1, 11]):
            stamp, killed = core.apply_cancel_escalation(process, None, False)
            self.assertEqual((1, False), (stamp, killed))
            stamp, killed = core.apply_cancel_escalation(process, stamp, killed)
        self.assertTrue(killed)
        job.terminate.assert_called_once_with()


class CancellationForceFailureTests(unittest.TestCase):
    def test_closed_posix_force_channel_requires_confirmed_owner_exit(self):
        for platform in ('linux', 'darwin'):
            with self.subTest(platform=platform):
                process = Mock()
                process._alexandria_control = object()
                process.wait.return_value = -9
                with patch.object(core.sys, 'platform', platform), \
                     patch.object(core.signal, 'SIGKILL', 9, create=True), \
                     patch.object(core.time, 'monotonic', return_value=20), \
                     patch.object(core, '_send_signal_tree', side_effect=BrokenPipeError('owner closed')) as force:
                    stamp, killed = core.apply_cancel_escalation(process, 0, False)
                    self.assertEqual((0, True), (stamp, killed))
                    self.assertEqual((0, True), core.apply_cancel_escalation(process, stamp, killed))
                process.wait.assert_called_once_with(timeout=core.CANCEL_TERMINATE_GRACE_SECONDS)
                force.assert_called_once_with(process, 9)

    def test_closed_force_channel_does_not_hide_live_or_unowned_targets(self):
        for platform, owned in (('win32', True), ('linux', False), ('darwin', False),
                                ('linux', True), ('darwin', True)):
            with self.subTest(platform=platform, owned=owned):
                process = Mock()
                process._alexandria_control = object() if owned else None
                failure = BrokenPipeError('owner closed')
                timeout = subprocess.TimeoutExpired('owner', core.CANCEL_TERMINATE_GRACE_SECONDS)
                process.wait.side_effect = timeout
                dispatch = 'terminate_windows_process_tree' if platform == 'win32' else '_send_signal_tree'
                expected = timeout if owned and platform != 'win32' else failure
                with patch.object(core.sys, 'platform', platform), \
                     patch.object(core.signal, 'SIGKILL', 9, create=True), \
                     patch.object(core.time, 'monotonic', return_value=20), \
                     patch.object(core, dispatch, side_effect=failure):
                    with self.assertRaises(type(expected)) as raised:
                        core.apply_cancel_escalation(process, 0, False)
                self.assertIs(expected, raised.exception)
                if expected is timeout:
                    process.wait.assert_called_once_with(timeout=core.CANCEL_TERMINATE_GRACE_SECONDS)
                else:
                    process.wait.assert_not_called()

    def test_failed_force_is_not_marked_sent_and_a_later_retry_can_succeed(self):
        for platform in ('win32', 'linux', 'darwin'):
            with self.subTest(platform=platform):
                process = Mock()
                failure = OSError('force refused')
                dispatch = 'terminate_windows_process_tree' if platform == 'win32' else '_send_signal_tree'
                with patch.object(core.sys, 'platform', platform), \
                     patch.object(core.signal, 'SIGKILL', 9, create=True), \
                     patch.object(core.time, 'monotonic', side_effect=[10, 20]), \
                     patch.object(core, dispatch, side_effect=[failure, None]) as force:
                    stamp, killed = 0, False
                    with self.assertRaises(OSError) as raised:
                        stamp, killed = core.apply_cancel_escalation(process, stamp, killed)
                    self.assertIs(failure, raised.exception)
                    self.assertFalse(killed)
                    stamp, killed = core.apply_cancel_escalation(process, stamp, killed)
                self.assertEqual((0, True), (stamp, killed))
                self.assertEqual(2, force.call_count)

    def test_repeated_force_errors_remain_visible_without_releasing_owner(self):
        process = Mock()
        process._alexandria_windows_owner.job.handle = 456
        with patch.object(core.sys, 'platform', 'win32'), \
             patch.object(core.time, 'monotonic', side_effect=[10, 20]), \
             patch.object(core, 'terminate_windows_process_tree', side_effect=OSError('force refused')) as force:
            stamp, killed = 0, False
            for _ in range(2):
                with self.assertRaisesRegex(OSError, 'force refused'):
                    stamp, killed = core.apply_cancel_escalation(process, stamp, killed)
                self.assertFalse(killed)
                self.assertEqual(456, process._alexandria_windows_owner.job.handle)
        self.assertEqual(2, force.call_count)
        process._alexandria_windows_owner.close.assert_not_called()

    def test_already_gone_force_target_does_not_retry_or_fail(self):
        with patch.object(core.sys, 'platform', 'win32'), \
             patch.object(core.time, 'monotonic', side_effect=[10, 20]), \
             patch.object(core, 'terminate_windows_process_tree', side_effect=ProcessLookupError) as force:
            stamp, killed = core.apply_cancel_escalation(Mock(), 0, False)
            self.assertEqual((0, True), (stamp, killed))
            self.assertEqual((stamp, killed), core.apply_cancel_escalation(Mock(), stamp, killed))
        force.assert_called_once()


class CleanupForceFailureTests(unittest.TestCase):
    def test_force_failure_propagates_before_wait_on_both_platforms(self):
        for platform in ('win32', 'linux'):
            with self.subTest(platform=platform):
                process = Mock()
                with patch.object(ownership.sys, 'platform', platform), \
                     patch.object(ownership.signal, 'SIGKILL', 9, create=True), \
                     patch.object(ownership, 'is_subprocess_tree_running', return_value=False), \
                     patch.object(ownership, 'terminate_windows_process_tree', side_effect=OSError('kernel force failed')), \
                     patch.object(ownership, 'send_subprocess_signal', side_effect=OSError('kernel force failed')):
                    with self.assertRaisesRegex(OSError, 'kernel force failed'):
                        ownership.stop_owned_subprocess(process, force_after_grace=True)
                process.wait.assert_not_called()

    def test_closed_posix_owner_channel_requires_bounded_exit(self):
        for platform in ('linux', 'darwin'):
            with self.subTest(platform=platform):
                process = Mock()
                process._alexandria_control = object()
                with patch.object(ownership.sys, 'platform', platform), \
                     patch.object(ownership.signal, 'SIGKILL', 9, create=True), \
                     patch.object(ownership, 'is_subprocess_tree_running', return_value=False), \
                     patch.object(ownership, 'send_subprocess_signal', side_effect=BrokenPipeError('owner closed')):
                    ownership.stop_owned_subprocess(process, timeout=.2, force_after_grace=True)
                process.wait.assert_called_once_with(timeout=.2)

    def test_closed_owner_channel_does_not_hide_unconfirmed_cleanup(self):
        for case in ('live_posix_owner', 'unowned_posix', 'windows_owner'):
            with self.subTest(case=case):
                process = Mock()
                process._alexandria_control = None if case == 'unowned_posix' else object()
                process.wait.side_effect = subprocess.TimeoutExpired('owned supervisor', .2)
                platform = 'win32' if case == 'windows_owner' else 'linux'
                expected = subprocess.TimeoutExpired if case == 'live_posix_owner' else BrokenPipeError
                with patch.object(ownership.sys, 'platform', platform), \
                     patch.object(ownership.signal, 'SIGKILL', 9, create=True), \
                     patch.object(ownership, 'is_subprocess_tree_running', return_value=False), \
                     patch.object(ownership, 'terminate_windows_process_tree', side_effect=BrokenPipeError('force fault')), \
                     patch.object(ownership, 'send_subprocess_signal', side_effect=BrokenPipeError('owner closed')):
                    with self.assertRaises(expected):
                        ownership.stop_owned_subprocess(process, timeout=.2, force_after_grace=True)
                if case == 'live_posix_owner':
                    process.wait.assert_called_once_with(timeout=.2)
                else:
                    process.wait.assert_not_called()

    def test_reaped_owner_does_not_replace_original_shutdown_error(self):
        process = Mock()
        process._alexandria_control = object()
        with patch.object(ownership.sys, 'platform', 'linux'), \
             patch.object(ownership.signal, 'SIGKILL', 9, create=True), \
             patch.object(ownership, 'is_subprocess_tree_running', side_effect=RuntimeError('inspection failed')), \
             patch.object(ownership, 'send_subprocess_signal', side_effect=BrokenPipeError('owner closed')):
            with self.assertRaisesRegex(RuntimeError, 'inspection failed'):
                ownership.stop_owned_subprocess(process, timeout=.2, force_after_grace=True)
        process.wait.assert_called_once_with(timeout=.2)

    def test_verifier_retains_posix_policy_and_escalates_only_on_windows(self):
        for platform in ('win32', 'linux', 'darwin'):
            with self.subTest(platform=platform):
                process = Mock()
                with patch.object(verifier.sys, 'platform', platform), \
                     patch.object(verifier, 'stop_owned_subprocess') as stop:
                    verifier.stop_process_group(process, timeout=2)
                stop.assert_called_once_with(process, interrupt=False, timeout=2,
                                             force_after_grace=platform == 'win32')

    def test_native_runner_is_explicitly_wired_and_refuses_other_hosts(self):
        root = Path(__file__).resolve().parents[2]
        script = root / 'app/tests/native_windows_cleanup_checks.py'
        workflow = (root / '.github/workflows/tests.yml').read_text(encoding='utf-8')
        self.assertIn('run: python tests/native_windows_cleanup_checks.py', workflow)
        requirements = (root / 'app/requirements.txt').read_text(encoding='utf-8').splitlines()
        requests_pin = next(line for line in requirements if line.startswith('requests=='))
        windows_setup = workflow.split('  windows-owner:', 1)[1].split(
            '      - name: Verify native Windows qualification cleanup', 1)[0]
        self.assertIn(requests_pin, windows_setup)
        probe = "import runpy,sys; sys.platform='darwin'; runpy.run_path(sys.argv[1],run_name='__main__')"
        result = subprocess.run([sys.executable, '-B', '-c', probe, str(script)],
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(2, result.returncode, result.stderr)
        self.assertIn('nothing was verified', result.stderr)
        self.assertNotIn('OK', result.stderr)


if __name__ == '__main__':
    unittest.main()
