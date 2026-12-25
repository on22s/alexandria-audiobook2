"""Work must not step around the queue by accident.

An experiment's result looked wrong, so I ran LLM calls by hand to see what
the model was replying. A book generation held the GPU; the calls queued
against the same server, took attention from the job that had properly
acquired the lock, and timed out after two minutes having diagnosed nothing.

Nothing prevented that, and "remember not to" is not a mechanism.
"""
import glob
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest.mock import patch

from experiments.gpu_guard import (acquire_gpu_lock, gpu_is_busy,
                                   release_gpu_lock, require_free_gpu)
from tests.test_support import requires_linux_queue_tools, get_bash_executable
from tests.test_support import get_bash_path


def wait_for_fixture_lock_release(lock_path, timeout=10):
    """Wait until no process holds the fixture's lock.

    A killed fixture's byte-range lease is released as its process exits, and
    Windows refuses to unlink a file that still has an open handle, so the
    temporary directory cannot be removed until the release is observable.
    """
    deadline = time.monotonic() + timeout
    while gpu_is_busy(lock_path) and time.monotonic() < deadline:
        time.sleep(0.02)


class GpuGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.lock = os.path.join(self.tmp.name, "gpu.lock")
        open(self.lock, "a").close()
        for name in ("ALEXANDRIA_GPU_LOCK_HELD", "ALEXANDRIA_ALLOW_CONTENTION"):
            os.environ.pop(name, None)

    def _hold(self):
        """A separate process holding the lock, as a real job does."""
        code = textwrap.dedent(f"""
            import sys, time
            sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))!r})
            from alexandria_file_lock import acquire_exclusive_file_lock
            h = open({self.lock!r}, "a")
            acquire_exclusive_file_lock(h.fileno())
            print("held", flush=True)
            time.sleep(30)
        """)
        proc = subprocess.Popen([sys.executable, "-c", code],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        def cleanup():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            wait_for_fixture_lock_release(self.lock)
        self.addCleanup(cleanup)
        deadline = time.time() + 20
        while time.time() < deadline:
            if proc.stdout.readline().strip() == "held":
                return proc
            if proc.poll() is not None:
                self.fail(f'Native lock fixture exited {proc.returncode}: {proc.stderr.read()}')
            time.sleep(0.05)
        self.fail('fixture process did not acquire the native test lock')

    def test_a_free_gpu_is_not_busy(self):
        self.assertFalse(gpu_is_busy(self.lock))

    def test_a_held_lock_reads_as_busy(self):
        self._hold()
        self.assertTrue(gpu_is_busy(self.lock))

    def test_acquired_lease_excludes_other_processes_until_release(self):
        lease = acquire_gpu_lock(self.lock)
        try:
            self.assertTrue(gpu_is_busy(self.lock))
            with self.assertRaisesRegex(RuntimeError, 'held by another job'):
                acquire_gpu_lock(self.lock)
        finally:
            release_gpu_lock(lease)
        self.assertFalse(gpu_is_busy(self.lock))

    def test_api_claim_holds_queue_lock_until_task_finishes(self):
        import core
        data_dir_patch = patch.object(core, 'DATA_DIR', self.tmp.name)
        data_dir_patch.start()
        self.addCleanup(data_dir_patch.stop)
        key = '_test_api_gpu_lease'
        core.process_state[key] = {'running': False, 'logs': []}
        core.GPU_TASKS.add(key)
        self.addCleanup(core.GPU_TASKS.discard, key)
        self.addCleanup(core.process_state.pop, key, None)
        with patch.object(core, 'llm_is_on_this_gpu', return_value=True), \
             patch.object(core, 'acquire_gpu_lock', side_effect=lambda: acquire_gpu_lock(self.lock)):
            token = core.claim_gpu_task(key)
            self.addCleanup(core.release_gpu_task_claim, key, token)
        self.assertTrue(gpu_is_busy(self.lock))
        core.process_state[key]['running'] = False
        deadline = time.monotonic() + 2
        while gpu_is_busy(self.lock) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(gpu_is_busy(self.lock))

    def test_failed_worker_start_releases_claim_immediately(self):
        import core
        data_dir_patch = patch.object(core, 'DATA_DIR', self.tmp.name)
        data_dir_patch.start()
        self.addCleanup(data_dir_patch.stop)
        key = '_test_failed_gpu_worker_start'
        core.process_state[key] = {'running': False, 'logs': []}
        core.GPU_TASKS.add(key)
        self.addCleanup(core.GPU_TASKS.discard, key)
        self.addCleanup(core.process_state.pop, key, None)
        with patch.object(core, 'llm_is_on_this_gpu', return_value=True), \
             patch.object(core, 'acquire_gpu_lock', side_effect=lambda: acquire_gpu_lock(self.lock)):
            core.claim_gpu_task(key)
        self.assertTrue(gpu_is_busy(self.lock))
        core.release_gpu_task_claim(key)
        self.assertFalse(core.process_state[key]['running'])
        self.assertFalse(gpu_is_busy(self.lock))

    def test_api_claim_refuses_a_queued_job_without_reserving_task(self):
        import core
        data_dir_patch = patch.object(core, 'DATA_DIR', self.tmp.name)
        data_dir_patch.start()
        self.addCleanup(data_dir_patch.stop)
        self._hold()
        key = '_test_api_gpu_collision'
        core.process_state[key] = {'running': False, 'logs': []}
        core.GPU_TASKS.add(key)
        self.addCleanup(core.GPU_TASKS.discard, key)
        self.addCleanup(core.process_state.pop, key, None)
        with patch.object(core, 'llm_is_on_this_gpu', return_value=True), \
             patch.object(core, 'acquire_gpu_lock', side_effect=lambda: acquire_gpu_lock(self.lock)):
            with self.assertRaises(core.HTTPException) as caught:
                core.claim_gpu_task(key)
        self.assertEqual(400, caught.exception.status_code)
        self.assertFalse(core.process_state[key]['running'])

    def test_a_hand_run_call_is_refused_while_a_job_runs(self):
        """THE DEFECT, in one line."""
        self._hold()
        with self.assertRaises(SystemExit) as caught:
            require_free_gpu("a probe", self.lock)
        message = str(caught.exception)
        self.assertIn("gpu_job.sh", message, "the refusal must say how to queue it")

    @requires_linux_queue_tools
    def test_the_queued_job_itself_is_allowed_through(self):
        from tests.test_gpu_lock_owner import OWNER_WORKER, ROOT
        import json
        result = subprocess.run([sys.executable, "-c", OWNER_WORKER, str(ROOT),
                                 self.tmp.name, "exclusive", "yes"],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        observed = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(0, observed[0]["rc"], observed)
        self.assertEqual(0, observed[1]["guard_rc"], observed)
        self.assertIn("GUARD_ACCEPTED_FD9_CLOSED", observed[1]["stdout"])

    def test_the_override_exists_for_a_deliberate_exception(self):
        self._hold()
        os.environ["ALEXANDRIA_ALLOW_CONTENTION"] = "1"
        self.addCleanup(os.environ.pop, "ALEXANDRIA_ALLOW_CONTENTION", None)
        require_free_gpu("a deliberate exception", self.lock)

    def test_a_missing_lock_file_is_not_a_reason_to_refuse(self):
        # No queue on this machine is not the same as a busy one; refusing
        # would break every clone that has never run a job.
        require_free_gpu("anything", os.path.join(self.tmp.name, "absent.lock"))

    def test_the_probe_does_not_hold_the_lock_it_tests(self):
        """Checking must not delay the job that owns the card."""
        self.assertFalse(gpu_is_busy(self.lock))
        self.assertFalse(gpu_is_busy(self.lock))


class LockPathAgreementTest(unittest.TestCase):
    """One lock, or the queue does not serialise at all.

    Measured 2026-08-19 with a chain job running: the repo lock was HELD while
    both $HOME/.gpu.lock and $HOME/.alexandria_gpu.lock were FREE. gpu_job.sh
    defaulted to the first of those, so a hand-run job would have taken a
    different lock, found it free, and run a second job on the card.
    """

    def test_the_guard_and_gpu_job_agree_on_the_default_lock(self):
        """Not by parsing - by running the shell and taking its answer."""
        from experiments.gpu_guard import default_lock
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        with patch.dict(os.environ):
            os.environ.pop("GPU_LOCK", None)
            default_lock.cache_clear()
            try:
                spoken = subprocess.run(
                    [get_bash_executable(), os.path.join(repo, 'gpu_job.sh'), '--print-lock'],
                    env=dict(os.environ, GPU_OWNER_PYTHON=sys.executable),
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(0, spoken.returncode, spoken.stderr)
                self.assertEqual(spoken.stdout.strip(), default_lock())
                self.assertTrue(os.path.isabs(default_lock()), default_lock())
                self.assertTrue(default_lock().endswith(os.path.join(
                    'ab_test_runtime', 'logs', 'alexandria_gpu.lock')), default_lock())
            finally:
                default_lock.cache_clear()

    def test_default_lock_is_private_during_a_test_run(self):
        from experiments import gpu_guard
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        queue_lock = os.path.realpath(os.path.join(
            repo, 'ab_test_runtime', 'logs', 'alexandria_gpu.lock'))
        self.assertIn('GPU_LOCK', os.environ)
        env_lock = os.path.realpath(os.environ['GPU_LOCK'])
        self.assertNotEqual(queue_lock, env_lock)
        self.assertTrue(
            os.path.basename(os.path.dirname(env_lock)).startswith('aa2-test-gpu-lock-'),
            env_lock)
        gpu_guard.default_lock.cache_clear()
        try:
            if sys.platform != 'win32':
                self.assertNotEqual(queue_lock, os.path.realpath(gpu_guard.default_lock()))
                self.assertEqual(env_lock, os.path.realpath(gpu_guard.default_lock()))
            handle = gpu_guard.acquire_gpu_lock()
            try:
                self.assertNotEqual(queue_lock, os.path.realpath(handle.name))
                self.assertEqual(env_lock, os.path.realpath(handle.name))
            finally:
                gpu_guard.release_gpu_lock(handle)
        finally:
            gpu_guard.default_lock.cache_clear()

    def test_importing_tests_after_gpu_guard_clears_cached_default_lock(self):
        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = textwrap.dedent("""
            import os, sys
            from experiments import gpu_guard
            before = os.path.realpath(gpu_guard.default_lock())
            import tests
            after = os.path.realpath(gpu_guard.default_lock())
            assert after != before, (before, after)
            assert os.path.basename(os.path.dirname(after)).startswith('aa2-test-gpu-lock-'), after
            assert os.path.realpath(os.environ['GPU_LOCK']) == after
            print('CACHE_CLEARED_OK')
        """)
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
            env.pop('GPU_LOCK', None)
            env.pop('AA2_TEST_GPU_LOCK_SET', None)
            result = subprocess.run([sys.executable, '-c', code], cwd=app_dir,
                                    env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertIn('CACHE_CLEARED_OK', result.stdout)
            leftovers = [name for name in os.listdir(tmp)
                         if name.startswith('aa2-test-gpu-lock-')]
            self.assertEqual([], leftovers)

    def test_inherited_test_lock_is_preserved_without_extra_dir(self):
        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = textwrap.dedent("""
            import os, sys
            import tests
            expected = os.environ['EXPECTED_PARENT_LOCK']
            tmpdir = os.environ['TMPDIR']
            assert os.environ['GPU_LOCK'] == expected, (os.environ['GPU_LOCK'], expected)
            extra = [n for n in os.listdir(tmpdir) if n.startswith('aa2-test-gpu-lock-')]
            assert extra == [], extra
            print('INHERITED_LOCK_OK')
        """)
        with tempfile.TemporaryDirectory() as tmp:
            parent_lock = os.path.join(tmp, 'parent.lock')
            env = dict(os.environ, TMPDIR=tmp, TEMP=tmp, TMP=tmp,
                       GPU_LOCK=parent_lock, AA2_TEST_GPU_LOCK_SET='1',
                       EXPECTED_PARENT_LOCK=parent_lock)
            result = subprocess.run([sys.executable, '-c', code], cwd=app_dir,
                                    env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertIn('INHERITED_LOCK_OK', result.stdout)
            leftovers = [name for name in os.listdir(tmp)
                         if name.startswith('aa2-test-gpu-lock-')]
            self.assertEqual([], leftovers)

    def test_parent_sets_marker_and_grandchild_inherits_lock_without_extra_dir(self):
        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = textwrap.dedent("""
            import os, subprocess, sys
            import tests
            assert os.environ.get('AA2_TEST_GPU_LOCK_SET') == '1', os.environ.get('AA2_TEST_GPU_LOCK_SET')
            parent_lock = os.environ['GPU_LOCK']
            assert os.path.basename(os.path.dirname(os.path.realpath(parent_lock))).startswith(
                'aa2-test-gpu-lock-'), parent_lock
            tmpdir = os.environ['TMPDIR']
            before = sorted(n for n in os.listdir(tmpdir) if n.startswith('aa2-test-gpu-lock-'))
            assert len(before) == 1, before
            grandchild = (
                "import os, tests\\n"
                "expected = os.environ['EXPECTED_PARENT_LOCK']\\n"
                "tmpdir = os.environ['TMPDIR']\\n"
                "before = os.environ['BEFORE_LOCK_DIRS'].split(',')\\n"
                "assert os.environ['GPU_LOCK'] == expected, (os.environ['GPU_LOCK'], expected)\\n"
                "assert os.environ.get('AA2_TEST_GPU_LOCK_SET') == '1'\\n"
                "after = sorted(n for n in os.listdir(tmpdir) if n.startswith('aa2-test-gpu-lock-'))\\n"
                "assert after == before, (before, after)\\n"
                "print('GRANDCHILD_LOCK_OK')\\n"
            )
            env = dict(os.environ, EXPECTED_PARENT_LOCK=parent_lock,
                       BEFORE_LOCK_DIRS=','.join(before))
            res = subprocess.run([sys.executable, '-c', grandchild], cwd=os.getcwd(),
                                 env=env, capture_output=True, text=True, timeout=60)
            assert res.returncode == 0, res.stdout + res.stderr
            assert 'GRANDCHILD_LOCK_OK' in res.stdout, res.stdout
            print('PARENT_AND_GRANDCHILD_OK')
        """)
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, TMPDIR=tmp, TEMP=tmp, TMP=tmp)
            env.pop('GPU_LOCK', None)
            env.pop('AA2_TEST_GPU_LOCK_SET', None)
            result = subprocess.run([sys.executable, '-c', code], cwd=app_dir,
                                    env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertIn('PARENT_AND_GRANDCHILD_OK', result.stdout)
            leftovers = [name for name in os.listdir(tmp)
                         if name.startswith('aa2-test-gpu-lock-')]
            self.assertEqual([], leftovers)

    def test_marker_without_private_lock_still_privatizes(self):
        app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        repo_dir = os.path.dirname(app_dir)
        from alexandria_file_lock import get_default_gpu_lock_path
        queue_lock = get_default_gpu_lock_path(repo_dir)
        code = textwrap.dedent("""
            import os
            import tests
            lock = os.environ.get('GPU_LOCK', '')
            assert lock, repr(lock)
            real_lock = os.path.realpath(lock)
            assert real_lock != os.path.realpath(os.environ['QUEUE_LOCK']), real_lock
            assert os.path.basename(os.path.dirname(real_lock)).startswith(
                'aa2-test-gpu-lock-'), real_lock
            assert os.environ.get('AA2_TEST_GPU_LOCK_SET') == '1'
            print('PRIVATIZED_OK')
        """)
        for label, value in [('unset', None), ('empty', ''), ('queue', queue_lock)]:
            with self.subTest(gpu_lock=label), tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, TMPDIR=tmp, TEMP=tmp, TMP=tmp,
                           AA2_TEST_GPU_LOCK_SET='1', QUEUE_LOCK=queue_lock)
                if value is None:
                    env.pop('GPU_LOCK', None)
                else:
                    env['GPU_LOCK'] = value
                result = subprocess.run([sys.executable, '-c', code], cwd=app_dir,
                                        env=env, capture_output=True, text=True, timeout=60)
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                self.assertIn('PRIVATIZED_OK', result.stdout)
                leftovers = [name for name in os.listdir(tmp)
                             if name.startswith('aa2-test-gpu-lock-')]
                self.assertEqual([], leftovers)

    def test_windows_default_task_admission_needs_no_bash_and_still_holds_a_lock(self):
        from experiments import gpu_guard
        with tempfile.TemporaryDirectory(prefix='TTS Story Work ') as root, \
                patch.object(gpu_guard, 'REPO', root), \
                patch.object(gpu_guard.sys, 'platform', 'win32'), \
                patch.dict(os.environ, {}, clear=True), \
                patch.object(gpu_guard.subprocess, 'run', side_effect=AssertionError('Bash unavailable')):
            gpu_guard.default_lock.cache_clear()
            try:
                expected = os.path.join(root, 'ab_test_runtime', 'logs', 'alexandria_gpu.lock')
                self.assertEqual(expected, gpu_guard.default_lock())
                self.assertFalse(os.path.exists(os.path.dirname(expected)))
                self.assertFalse(gpu_guard.gpu_is_busy())
                self.assertFalse(os.path.exists(os.path.dirname(expected)))
                lease = gpu_guard.acquire_gpu_lock()
                try:
                    self.assertEqual(expected, lease.name)
                    self.assertTrue(gpu_guard.gpu_is_busy())
                    with self.assertRaisesRegex(RuntimeError, 'held by another job'):
                        gpu_guard.acquire_gpu_lock()
                finally:
                    gpu_guard.release_gpu_lock(lease)
                self.assertFalse(gpu_guard.gpu_is_busy())
            finally:
                gpu_guard.default_lock.cache_clear()

    def test_the_default_is_the_same_from_any_working_directory(self):
        """`dirname "$0"` is relative when invoked as ./gpu_job.sh, and a
        relative lock is a different FILE for a caller elsewhere."""
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        answers = set()
        for cwd in (repo, tempfile.gettempdir()):
            answers.add(subprocess.run(
                [get_bash_executable(), os.path.join(repo, 'gpu_job.sh'), '--print-lock'],
                env=dict(os.environ, GPU_OWNER_PYTHON=sys.executable),
                capture_output=True, text=True, cwd=cwd,
                timeout=60).stdout.strip())
        self.assertEqual(1, len(answers), answers)

    def test_the_queue_log_default_is_the_repo_one_too(self):
        """The lock and the queue log had the SAME split, one file over: 14 of
        51 chains left GPU_QLOG unset, and their provenance went to
        $HOME/gpu_jobq.log where gpu_pause.sh cannot see it. 110 lines of
        history accumulated there, including whole ASR benchmark runs.
        """
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        spoken = subprocess.run(
            [get_bash_executable(), os.path.join(repo, 'gpu_job.sh'), '--print-qlog'],
            env=dict(os.environ, GPU_OWNER_PYTHON=sys.executable),
            capture_output=True, text=True, timeout=60)
        self.assertEqual(0, spoken.returncode, spoken.stderr)
        qlog = spoken.stdout.strip()
        self.assertTrue(qlog.startswith("/"), qlog)
        if os.name == 'nt':
            qlog = subprocess.check_output([get_bash_executable(), '-c',
                'cygpath -w "$1"', 'fixture', qlog], text=True).strip()
        self.assertEqual(os.path.normpath(os.path.join(repo, "ab_test_runtime", "logs",
                                      "gpu_jobq.log")), os.path.normpath(qlog))
        self.assertNotIn(os.path.expanduser("~") + "/gpu_jobq.log", qlog)

    def test_no_chain_writes_its_queue_log_outside_the_repo(self):
        """Chains spell the repo root four different ways ($runtime, $REPO/...,
        $L, $runtime_root) and all four are fine - they name the same file.
        What is NOT fine is a path under $HOME, which is where the 110 stray
        lines went. Check the basename and the absence of a home reference -
        expanding shell variables here would just be a second, worse copy of
        bash.
        """
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        wrong = []
        for path in sorted(glob.glob(os.path.join(repo, "run_chains", "*.sh"))
                           + glob.glob(os.path.join(repo, "*.sh"))):
            with open(path, encoding="utf-8") as handle:
                for number, line in enumerate(handle, 1):
                    if "GPU_QLOG=" not in line or line.lstrip().startswith("#"):
                        continue
                    value = line.split("GPU_QLOG=", 1)[1].split()[0].strip('"')
                    if "$HOME" in value or value.startswith("~"):
                        wrong.append("%s:%d %s" % (os.path.basename(path),
                                                   number, value))
                    elif os.path.basename(value.rstrip('"}')) != "gpu_jobq.log":
                        wrong.append("%s:%d %s" % (os.path.basename(path),
                                                   number, value))
        self.assertEqual([], wrong,
                         "these write queue provenance somewhere nothing "
                         "reads:\n  " + "\n  ".join(wrong))

    def test_an_unreadable_gpu_job_raises_instead_of_guessing(self):
        """The old parser returned a plausible path when it could not read the
        script. A guessed lock is the exact failure this module exists to
        prevent, so not knowing must be an error."""
        import experiments.gpu_guard as guard
        default_lock_fn = guard.default_lock
        default_lock_fn.cache_clear()
        original = guard.GPU_JOB
        guard.GPU_JOB = os.path.join(self.tmp.name if hasattr(self, "tmp")
                                     else tempfile.gettempdir(), "absent.sh")
        try:
            with patch.object(guard.sys, 'platform', 'linux'), self.assertRaises(Exception):
                default_lock_fn()
        finally:
            guard.GPU_JOB = original
            default_lock_fn.cache_clear()

    def test_no_chain_names_a_lock_other_than_the_shared_one(self):
        """The first version of this test asked only that the FILENAME was not
        `gpu.lock`, which let $HOME/.alexandria_gpu.lock through - and 15
        chains were exporting exactly that. Compare the resolved path.
        """
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        shared = subprocess.run(
            [get_bash_executable(), get_bash_path(os.path.join(repo, "gpu_job.sh")),
             "--print-lock"],
            capture_output=True, text=True, timeout=60).stdout.strip()
        runtime = os.path.join(repo, "ab_test_runtime")
        wrong = []
        for path in sorted(glob.glob(os.path.join(repo, "run_chains", "*.sh"))
                           + glob.glob(os.path.join(repo, "*.sh"))):
            with open(path, encoding="utf-8") as fh:
                for number, line in enumerate(fh, 1):
                    if "GPU_LOCK=" not in line or "ALEXANDRIA_GPU_LOCK" in line:
                        continue
                    if line.lstrip().startswith("#"):
                        continue
                    # $runtime is the only variable these lines use.
                    resolved = (line.split("GPU_LOCK=", 1)[1].split()[0]
                                .strip('"').replace("$runtime", runtime))
                    if os.path.realpath(resolved) != os.path.realpath(shared):
                        wrong.append("%s:%d %s" % (os.path.basename(path),
                                                   number, resolved))
        self.assertEqual([], wrong,
                         "these name a lock that does not serialise against "
                         "the one the queue holds:\n  " + "\n  ".join(wrong))

class FailClosedTest(unittest.TestCase):
    """An unopenable lock is a configuration error, not an idle GPU."""

    def test_an_unreadable_lock_reads_as_busy(self):
        from experiments.gpu_guard import gpu_is_busy
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "locked", "gpu.lock")
            os.makedirs(os.path.dirname(path))
            open(path, "a").close()
            os.chmod(os.path.dirname(path), 0o500)
            os.chmod(path, 0o000)
            try:
                if os.access(path, os.W_OK):
                    self.skipTest("running as a user that ignores file modes")
                self.assertTrue(gpu_is_busy(path))
            finally:
                os.chmod(os.path.dirname(path), 0o700)
                os.chmod(path, 0o600)

    def test_a_lock_that_does_not_exist_is_not_busy(self):
        from experiments.gpu_guard import gpu_is_busy
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(gpu_is_busy(os.path.join(tmp, "absent.lock")))


class StaleSentinelTest(unittest.TestCase):
    """The exemption belongs to a job, not to a terminal.

    Chains re-exec under ALEXANDRIA_GPU_LOCK_HELD=1, so a shell opened from
    inside one inherits it for the rest of its life - including after that job
    ends and another takes the card.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.lock = os.path.join(self.tmp.name, "gpu.lock")
        open(self.lock, "a").close()
        for name in ("ALEXANDRIA_GPU_LOCK_HELD", "ALEXANDRIA_GPU_LOCK_PID",
                     "ALEXANDRIA_ALLOW_CONTENTION"):
            os.environ.pop(name, None)
            self.addCleanup(os.environ.pop, name, None)

    def _hold(self):
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        code = ("import sys,time;sys.path.insert(0,%r);"
                "from alexandria_file_lock import acquire_exclusive_file_lock;"
                "h=open(%r,'a');acquire_exclusive_file_lock(h.fileno());"
                "print('held',flush=True);time.sleep(30)" % (repo, self.lock))
        proc = subprocess.Popen([sys.executable, "-c", code],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        def cleanup():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            wait_for_fixture_lock_release(self.lock)
        self.addCleanup(cleanup)
        deadline = time.time() + 20
        while time.time() < deadline:
            if proc.stdout.readline().strip() == "held":
                return proc
            if proc.poll() is not None:
                self.fail(f'Native lock fixture exited {proc.returncode}: {proc.stderr.read()}')
            time.sleep(0.05)
        self.fail('fixture process did not acquire the native test lock')

    def test_a_sentinel_from_a_dead_job_no_longer_exempts(self):
        from experiments.gpu_guard import require_free_gpu
        self._hold()
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        os.environ["ALEXANDRIA_GPU_LOCK_HELD"] = "1"
        os.environ["ALEXANDRIA_GPU_LOCK_PID"] = str(dead.pid)
        with self.assertRaisesRegex(RuntimeError, "inherited GPU lock"):
            require_free_gpu("a shell that outlived its chain", self.lock)

    @requires_linux_queue_tools
    def test_a_live_job_is_still_exempt(self):
        from tests.test_gpu_lock_owner import OWNER_WORKER, ROOT
        import json
        result = subprocess.run([sys.executable, "-c", OWNER_WORKER, str(ROOT),
                                 self.tmp.name, "exclusive", "no"],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        observed = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(0, observed[1]["guard_rc"], observed)
        self.assertIn("GUARD_ACCEPTED_FD9_CLOSED", observed[1]["stdout"])
