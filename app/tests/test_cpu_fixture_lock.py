"""CPU mocks use real private leases without taking another job's GPU lease."""
import errno
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from alexandria_file_lock import acquire_exclusive_file_lock
from experiments.gpu_guard import acquire_gpu_lock, release_gpu_lock
from tests.test_support import use_private_cpu_fixture_lock


class CpuFixtureLockTests(unittest.TestCase):
    def test_private_lease_is_native_and_external_lease_stays_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            external = Path(tmp) / 'external.lock'
            with external.open('a+b') as held, patch.dict(
                    os.environ, {'GPU_LOCK': str(external), 'ALEXANDRIA_GPU_LOCK_HELD': '0'}):
                acquire_exclusive_file_lock(held.fileno())
                with self.assertRaisesRegex(RuntimeError, 'held by another job'):
                    acquire_gpu_lock()
                with use_private_cpu_fixture_lock() as private:
                    self.assertNotEqual(external, private)
                    lease = acquire_gpu_lock()
                    self.assertIsNotNone(lease)
                    try:
                        with private.open('a+b') as probe:
                            with self.assertRaises(OSError) as blocked:
                                acquire_exclusive_file_lock(probe.fileno())
                            self.assertIn(blocked.exception.errno, (errno.EACCES, errno.EAGAIN))
                        with external.open('a+b') as probe:
                            with self.assertRaises(OSError) as blocked:
                                acquire_exclusive_file_lock(probe.fileno())
                            self.assertIn(blocked.exception.errno, (errno.EACCES, errno.EAGAIN))
                    finally:
                        release_gpu_lock(lease)
                    with private.open('a+b') as probe:
                        acquire_exclusive_file_lock(probe.fileno())
                self.assertFalse(private.exists())
                self.assertEqual(str(external), os.environ['GPU_LOCK'])
                with self.assertRaisesRegex(RuntimeError, 'held by another job'):
                    acquire_gpu_lock()

    def test_exception_restores_the_callers_inherited_claim_without_borrowing_it(self):
        original = {'GPU_LOCK': '/caller/lock', 'ALEXANDRIA_GPU_LOCK_HELD': '1',
                    'ALEXANDRIA_GPU_LOCK_PID': '999999', 'ALEXANDRIA_GPU_LOCK_FD': '9'}
        with patch.dict(os.environ, original):
            with self.assertRaisesRegex(ValueError, 'fixture failed'):
                with use_private_cpu_fixture_lock() as private:
                    self.assertEqual('0', os.environ['ALEXANDRIA_GPU_LOCK_HELD'])
                    lease = acquire_gpu_lock()
                    release_gpu_lock(lease)
                    raise ValueError('fixture failed')
            self.assertFalse(private.exists())
            self.assertEqual(original, {key: os.environ[key] for key in original})

    def test_each_test_process_has_its_own_data_folder(self):
        import subprocess
        app_dir = Path(__file__).resolve().parents[1]
        code = "import tests, core, os; assert os.path.isdir(core.DATA_DIR); print(core.DATA_DIR)"

        def get_data_dir(**extra):
            env = {key: value for key, value in os.environ.items() if key != 'ALEXANDRIA_DATA_DIR'}
            result = subprocess.run([sys.executable, '-c', code], cwd=app_dir, env=dict(env, **extra),
                                    capture_output=True, text=True, timeout=120)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            return Path(result.stdout.splitlines()[-1])

        first, second = get_data_dir(), get_data_dir()
        self.assertNotEqual(first, second)
        self.assertNotIn(app_dir.parent, (first, second))
        self.assertEqual([False, False], [first.exists(), second.exists()])
        with tempfile.TemporaryDirectory() as chosen:
            self.assertEqual(Path(chosen).resolve(), get_data_dir(ALEXANDRIA_DATA_DIR=chosen).resolve())

    def test_private_fixture_lock_marks_env_so_child_tests_keep_it(self):
        import subprocess
        app_dir = str(Path(__file__).resolve().parents[1])
        child_code = (
            "import os, tests\n"
            "assert os.environ['GPU_LOCK'] == os.environ['EXPECTED_LOCK'], os.environ['GPU_LOCK']\n"
            "assert os.environ.get('AA2_TEST_GPU_LOCK_SET') == '1'\n"
            "extra = [n for n in os.listdir(os.environ['TMPDIR']) if n.startswith('aa2-test-gpu-lock-')]\n"
            "assert extra == [], extra\n"
            "print('FIXTURE_LOCK_INHERITED')\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            clean_env = dict(os.environ, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
            clean_env.pop('AA2_TEST_GPU_LOCK_SET', None)
            clean_env.pop('GPU_LOCK', None)
            with patch.dict(os.environ, clean_env, clear=True):
                with use_private_cpu_fixture_lock() as private:
                    self.assertEqual('1', os.environ.get('AA2_TEST_GPU_LOCK_SET'))
                    env = dict(os.environ, EXPECTED_LOCK=str(private))
                    result = subprocess.run([sys.executable, '-c', child_code], cwd=app_dir,
                                            env=env, capture_output=True, text=True, timeout=60)
                    self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                    self.assertIn('FIXTURE_LOCK_INHERITED', result.stdout)
                self.assertNotIn('AA2_TEST_GPU_LOCK_SET', os.environ)
                self.assertNotIn('GPU_LOCK', os.environ)
            leftovers = [n for n in os.listdir(tmp) if n.startswith('aa2-test-gpu-lock-')]
            self.assertEqual([], leftovers)
