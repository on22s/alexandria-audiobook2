"""Import and dispatch boundaries when POSIX-only signals are unavailable."""
import errno
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import shutil


class SubprocessStopReceiptTests(unittest.TestCase):
    def test_receipt_first_appears_complete_after_sync(self):
        from subprocess_ownership import save_subprocess_stop_receipt

        syncing = threading.Event()
        resume = threading.Event()
        fsync = os.fsync

        def pause_sync(fd):
            self.assertEqual(len(b'stopped\n'), os.fstat(fd).st_size)
            syncing.set()
            self.assertTrue(resume.wait(5))
            fsync(fd)

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as worker:
            path = Path(tmp, 'stopped')
            with patch('os.fsync', side_effect=pause_sync):
                writer = worker.submit(save_subprocess_stop_receipt, str(path))
                try:
                    self.assertTrue(syncing.wait(5))
                    self.assertFalse(path.exists(), 'Readers must not see an unsynced receipt')
                    staged, = path.parent.iterdir()
                    self.assertEqual(b'stopped\n', staged.read_bytes())
                finally:
                    resume.set()
                    writer.result(timeout=5)
            self.assertEqual(b'stopped\n', path.read_bytes())
            self.assertEqual([path], list(path.parent.iterdir()))

    def test_receipt_never_replaces_an_existing_file_even_without_hard_links(self):
        from subprocess_ownership import save_subprocess_stop_receipt
        import source_upload_publication

        fsync = os.fsync
        for link in (os.link, OSError(errno.EOPNOTSUPP, 'no hard links'),
                     PermissionError(errno.EPERM, 'no links'), OSError(errno.EXDEV, 'no cross-device links')):
            with self.subTest(link=link), tempfile.TemporaryDirectory() as tmp, patch('os.link', side_effect=link):
                path = Path(tmp, 'stopped')
                save_subprocess_stop_receipt(path)
                self.assertEqual(b'stopped\n', path.read_bytes())
                path.unlink()

                def other_owner_publishes_first(fd, path=path):
                    path.write_bytes(b'other owner')
                    fsync(fd)

                with (patch('os.fsync', side_effect=other_owner_publishes_first),
                      self.assertRaises(FileExistsError)):
                    save_subprocess_stop_receipt(path)
                self.assertEqual(b'other owner', path.read_bytes())
                self.assertEqual([path], list(path.parent.iterdir()))

        # Exercise the os.link fallback when exclusive move is unsupported (#4642).
        for move_error in (OSError(errno.ENOTSUP, 'no noreplace'), OSError(errno.EINVAL, 'unsupported')):
            with (self.subTest(move_error=move_error), tempfile.TemporaryDirectory() as tmp,
                  patch.object(source_upload_publication, 'move_source_upload_exclusively', side_effect=move_error)):
                path = Path(tmp, 'stopped')
                save_subprocess_stop_receipt(path)
                self.assertEqual(b'stopped\n', path.read_bytes())
                self.assertEqual([path], list(path.parent.iterdir()))
                path.unlink()

                def other_owner_publishes_first(fd, path=path):
                    path.write_bytes(b'other owner')
                    fsync(fd)

                with (patch('os.fsync', side_effect=other_owner_publishes_first),
                      self.assertRaises(FileExistsError)):
                    save_subprocess_stop_receipt(path)
                self.assertEqual(b'other owner', path.read_bytes())
                self.assertEqual([path], list(path.parent.iterdir()))

    def test_posix_receipt_prefers_exclusive_move_with_no_post_publish_temp_entry(self):
        """#4642: exclusive move removes the temp entry atomically on publish."""
        from subprocess_ownership import save_subprocess_stop_receipt
        import source_upload_publication

        real_move = source_upload_publication.move_source_upload_exclusively
        observed_after_move = []

        def check_after_move(source, destination):
            real_move(source, destination)
            observed_after_move.append(list(Path(destination).parent.iterdir()))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'stopped')
            with (patch.object(sys, 'platform', 'linux'),
                  patch.object(source_upload_publication, 'move_source_upload_exclusively',
                               side_effect=check_after_move),
                  patch('os.link', side_effect=AssertionError('os.link should not run when exclusive move succeeds'))):
                save_subprocess_stop_receipt(path)
            self.assertEqual([[path]], observed_after_move)
            self.assertEqual(b'stopped\n', path.read_bytes())

            # Standalone deployments without source_upload_publication still publish via os.link.
            path.unlink()
            with (patch.object(sys, 'platform', 'linux'),
                  patch.dict(sys.modules, {'source_upload_publication': None})):
                save_subprocess_stop_receipt(path)
            self.assertEqual(b'stopped\n', path.read_bytes())
            self.assertEqual([path], list(path.parent.iterdir()))

            # A collision from exclusive move must not fall back to os.link.
            path.unlink()
            fsync = os.fsync

            def other_owner_publishes_first(fd):
                path.write_bytes(b'other owner')
                fsync(fd)

            with (patch.object(sys, 'platform', 'linux'),
                  patch('os.fsync', side_effect=other_owner_publishes_first),
                  patch('os.link', side_effect=AssertionError('collision must not fall back to os.link')),
                  self.assertRaises(FileExistsError)):
                save_subprocess_stop_receipt(path)
            self.assertEqual(b'other owner', path.read_bytes())
            self.assertEqual([path], list(path.parent.iterdir()))

    def test_windows_rename_collision_preserves_the_other_receipt(self):
        from subprocess_ownership import save_subprocess_stop_receipt

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'stopped')

            def other_owner_publishes_first(stage, destination):
                Path(destination).write_bytes(b'other owner')
                raise FileExistsError

            with (patch.object(sys, 'platform', 'win32'),
                  patch('os.rename', side_effect=other_owner_publishes_first) as rename):
                with self.assertRaises(FileExistsError):
                    save_subprocess_stop_receipt(path)
            rename.assert_called_once()
            self.assertEqual(b'other owner', path.read_bytes())
            self.assertEqual([path], list(path.parent.iterdir()))

    def test_existing_receipt_collision_does_not_attempt_to_sync(self):
        from subprocess_ownership import save_subprocess_stop_receipt

        with tempfile.TemporaryDirectory() as tmp, patch('os.fsync', side_effect=OSError('sync failed')) as sync:
            path = Path(tmp, 'stopped')
            path.write_bytes(b'other owner')
            with self.assertRaises(FileExistsError):
                save_subprocess_stop_receipt(path)
            sync.assert_not_called()
            self.assertEqual([path], list(path.parent.iterdir()))
            self.assertEqual(b'other owner', path.read_bytes())

    def test_receipt_sync_failure_leaves_no_files(self):
        from subprocess_ownership import save_subprocess_stop_receipt

        with tempfile.TemporaryDirectory() as tmp, patch('os.fsync', side_effect=OSError('sync failed')):
            with self.assertRaisesRegex(OSError, 'sync failed'):
                save_subprocess_stop_receipt(Path(tmp, 'stopped'))
            self.assertEqual([], list(Path(tmp).iterdir()))


class SubprocessOwnerPortabilityTests(unittest.TestCase):
    def test_exec_rejection_is_distinct_from_uncertain_io_failure(self):
        from subprocess_ownership import mark_unlaunched_exec_errors

        for code, rejected in ((getattr(errno, 'ETXTBSY', errno.ENOEXEC), True),
                               (errno.EIO, False)):
            with self.subTest(code=code):
                error = OSError(code, 'Synthetic start failure')
                with self.assertRaises(OSError), mark_unlaunched_exec_errors():
                    raise error
                self.assertEqual(rejected, getattr(error, 'worker_not_launched', False))

    def test_standalone_deployment_runs_owned_child_without_optional_identity_helper(self):
        app_dir=Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('subprocess_ownership.py','windows_subprocess_owner.py','windows_subprocess_job.py',
                         'macos_subprocess_owner.py','macos_subprocess_kernel.py', 'json_depth.py', 'json_metadata.py'):
                shutil.copy2(app_dir/name,Path(tmp)/name)
            script=r"""
import subprocess,sys
sys.path.insert(0,sys.argv[1])
import subprocess_ownership as owned
assert owned._LOADED_SPEECH_VERIFICATION_CODE_SHA256 is None
result=owned.run_owned_capture([sys.executable,'-c',"print('owned-child')"],timeout=5)
assert result.returncode == 0,result.stderr
assert result.stdout.strip() == b'owned-child',result.stdout
"""
            result=subprocess.run([sys.executable,'-I','-c',script,tmp],capture_output=True,text=True,timeout=10)
            self.assertEqual(0,result.returncode,result.stdout+result.stderr)

    def test_missing_sigkill_does_not_break_non_linux_worker_admission(self):
        app_dir = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            runner = r"""
import signal
import subprocess
import sys
from types import SimpleNamespace
# Windows Python does not export this POSIX signal. Remove it before import,
# rather than merely mocking the platform after function defaults are evaluated.
if hasattr(signal, 'SIGKILL'):
    del signal.SIGKILL
import subprocess_ownership as ownership
ownership.sys = SimpleNamespace(platform=sys.argv[1], executable=sys.executable)
if sys.argv[1] == 'win32':
    # Native Win32 APIs are unavailable in this isolated Linux interpreter.
    # Exercise the Windows dispatch/import boundary, with the native launcher
    # explicitly replaced by a CPU Popen shim (containment tested separately).
    import windows_subprocess_owner
    def start_windows_shim(command, *, exit_notice_path=None, termination_grace=None, **kwargs):
        assert exit_notice_path is None and termination_grace is None
        return subprocess.Popen(command, **kwargs)
    windows_subprocess_owner.start_windows_owned_subprocess = start_windows_shim
options = {} if sys.argv[1] == 'win32' else dict(
    gpu_lease_fd=12345, task_lease_fd=12346, stop_receipt_path='unused')
worker = ownership.start_owned_subprocess(
    [sys.executable, '-c', 'import os;print(os.environ["OWNER_FIXTURE"]);print(os.getcwd())'],
    **options, cwd=sys.argv[2], env={**__import__('os').environ, 'OWNER_FIXTURE':'worker-started'},
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
stdout, stderr = worker.communicate(timeout=5)
assert worker.returncode == 0, (worker.returncode, stderr)
assert stdout.splitlines() == ['worker-started', sys.argv[2]], stdout
assert not hasattr(worker, '_alexandria_control')
"""
            for platform in ('win32', 'freebsd'):
                with self.subTest(platform=platform):
                    result = subprocess.run(
                        [sys.executable, '-c', runner, platform, tmp],
                        env={**os.environ, 'PYTHONPATH': str(app_dir)},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(0, result.returncode, result.stderr)
