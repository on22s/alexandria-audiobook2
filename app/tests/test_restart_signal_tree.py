"""Signal only the restart wrapper while a real CPU tree owns a temporary lease."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
from tests import test_preparer_restart_lock as restart_fixtures
from tests.test_support import requires_linux_queue_tools


def is_live(pid):
    try:
        state=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
        return state not in ('Z','X')
    except (FileNotFoundError, ProcessLookupError):return False


def prepare_cpu_tree(root):
    env=restart_fixtures.PreparerRestartLockTests().fixture(root)
    child=root/'app/env/bin/python'
    child.write_text('#!/usr/bin/env python3\n'+r'''
import json,os,signal,subprocess,sys,time
from pathlib import Path
root=Path(os.environ['FIXTURE_ROOT'])
descendant=subprocess.Popen([sys.executable,'-c','import time;time.sleep(40)'])
def stop(sig,frame):
 (root/'stopped').write_text(str(sig))
 try:descendant.wait(timeout=2)
 except subprocess.TimeoutExpired:descendant.terminate();descendant.wait(timeout=2)
 raise SystemExit(128+sig)
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
(root/'pids.tmp').write_text(json.dumps({'wrapper':os.getppid(),'worker':os.getpid(),
 'descendant':descendant.pid,'group':os.getpgrp(),'argv':sys.argv[1:]}))
os.replace(root/'pids.tmp', root/'pids.json')
while True:time.sleep(.1)
''')
    child.chmod(0o755)
    return env


def restore_default_signals():
    """Undo HUP, TERM and INT dispositions inherited from nohup or a shell.

    Bash cannot trap a signal ignored on entry, for example HUP under nohup.
    This runs in the child before exec, so no external `env` option is needed.
    """
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_DFL)


def start_cpu_owner(root, env, *, ignore_hup=False):
    owner='exec 9>"$GPU_LOCK"; flock -x 9; export ALEXANDRIA_GPU_LOCK_PID=$$; "$@" 9>&-; rc=$?; exit "$rc"'
    def prepare_signals():
        restore_default_signals()
        if ignore_hup:
            signal.signal(signal.SIGHUP, signal.SIG_IGN)

    return subprocess.Popen(
        ['bash', '-c', owner, 'CPU-owner', 'bash', str(root/'run_with_restart.sh')],
        env=env, cwd=root, start_new_session=True, preexec_fn=prepare_signals,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@requires_linux_queue_tools
class RestartSignalTreeTests(unittest.TestCase):
    def test_proc_exit_during_read_is_dead_but_unreadable_live_state_is_not_hidden(self):
        # Linux can return ESRCH after /proc/PID/stat was opened if that PID
        # exits before read(). This was observed in the native CI signal test.
        for error in (FileNotFoundError(2, 'gone'), ProcessLookupError(3, 'gone')):
            with self.subTest(error=type(error).__name__), \
                    patch.object(Path, 'read_text', side_effect=error):
                self.assertFalse(is_live(12345))
        with patch.object(Path, 'read_text', side_effect=PermissionError(13, 'denied')):
            with self.assertRaises(PermissionError):
                is_live(12345)
        self.assertTrue(is_live(os.getpid()), 'a real live process must remain live')

    def test_term_and_hup_to_wrapper_stop_owned_descendants_and_keep_other_process(self):
        for sig, expected, ignored in ((signal.SIGTERM, 143, False), (signal.SIGHUP, 129, False),
                                       (signal.SIGHUP, 129, True)):
            with self.subTest(signal=sig, ignored=ignored), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);env=prepare_cpu_tree(root)
                env.update(ALEXANDRIA_GPU_LOCK_HELD='1')
                process=start_cpu_owner(root, env, ignore_hup=ignored)
                unrelated=subprocess.Popen(['sleep', '40'],start_new_session=True,
                                           preexec_fn=restore_default_signals)
                pids=None
                try:
                    # A ceiling, not a wait: the loop returns once the worker starts.
                    deadline=time.monotonic()+30
                    while time.monotonic()<deadline:
                        if (root/'pids.json').exists():
                            pids=json.loads((root/'pids.json').read_text());break
                        time.sleep(.01)
                    self.assertIsNotNone(pids);self.assertTrue(is_live(pids['worker']));self.assertTrue(is_live(pids['descendant']))
                    os.kill(pids['wrapper'],sig)
                    # Allow the wrapper's 20 s TERM grace plus 10 s for scheduling.
                    # Both descendants must already be gone when the owner exits.
                    process.wait(timeout=30)
                    self.assertEqual(expected,process.returncode)
                    # The worker must get TERM, so it can finish checkpoint writes;
                    # the 20 s KILL fallback alone would also clear it (T1 score 1).
                    self.assertTrue((root/'stopped').exists(),'preparer was killed without TERM')
                    self.assertEqual(str(int(signal.SIGTERM)),(root/'stopped').read_text())
                    self.assertFalse(is_live(pids['worker']),'preparer survived wrapper shutdown')
                    self.assertFalse(is_live(pids['descendant']),'preparer descendant survived wrapper shutdown')
                    self.assertIsNone(unrelated.poll())
                finally:
                    if pids is not None:
                        for pid in (pids['worker'],pids['descendant']):
                            if is_live(pid):
                                try:os.kill(pid,signal.SIGKILL)
                                except ProcessLookupError:pass
                    if process.poll() is None:os.killpg(process.pid,signal.SIGKILL)
                    process.communicate(timeout=3)
                    unrelated.terminate();unrelated.wait(timeout=3)

    def test_pid_only_int_restarts_once_then_double_int_aborts_and_cleans_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);env=prepare_cpu_tree(root);env.update(ALEXANDRIA_GPU_LOCK_HELD='1')
            process=start_cpu_owner(root, env)
            rows=[]
            try:
                for attempt in range(2):
                    deadline=time.monotonic()+3
                    while time.monotonic()<deadline:
                        try:row=json.loads((root/'pids.json').read_text())
                        except (FileNotFoundError,json.JSONDecodeError):time.sleep(.01);continue
                        if not rows or row['worker']!=rows[-1]['worker']:break
                        time.sleep(.01)
                    else:self.fail('preparer did not start/restart')
                    rows.append(row)
                    if attempt:
                        self.assertFalse(is_live(rows[0]['worker']));self.assertFalse(is_live(rows[0]['descendant']))
                        self.assertEqual(1,row['argv'].count('--resume'))
                    os.kill(row['wrapper'],signal.SIGINT)
                # Shorter than the 20 s grace, so an abort that waits for it fails.
                process.wait(timeout=15);self.assertEqual(130,process.returncode)
                for row in rows:
                    self.assertFalse(is_live(row['worker']));self.assertFalse(is_live(row['descendant']))
            finally:
                for row in rows:
                    for pid in (row['worker'],row['descendant']):
                        if is_live(pid):
                            try:os.kill(pid,signal.SIGKILL)
                            except ProcessLookupError:pass
                if process.poll() is None:os.killpg(process.pid,signal.SIGKILL)
                process.communicate(timeout=3)

    def test_term_ignoring_worker_is_killed_after_grace_before_owner_exits(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);env=prepare_cpu_tree(root);env.update(ALEXANDRIA_GPU_LOCK_HELD='1')
            child=root/'app/env/bin/python';child.write_text(child.read_text().replace(
                'signal.signal(signal.SIGTERM,stop)','signal.signal(signal.SIGTERM,signal.SIG_IGN)'))
            process=start_cpu_owner(root, env)
            row=None
            try:
                deadline=time.monotonic()+4
                while time.monotonic()<deadline:
                    try:row=json.loads((root/'pids.json').read_text());break
                    except (FileNotFoundError,json.JSONDecodeError):time.sleep(.01)
                self.assertIsNotNone(row);started=time.monotonic();os.kill(row['wrapper'],signal.SIGTERM)
                with self.assertRaises(subprocess.TimeoutExpired):process.wait(timeout=.2)
                self.assertTrue(is_live(row['worker']))
                os.kill(row['wrapper'],signal.SIGHUP);os.kill(row['wrapper'],signal.SIGINT)
                self.assertIsNone(process.poll(),'another signal interrupted required cleanup')
                with open(env['GPU_LOCK'],'a') as lock,self.assertRaises(BlockingIOError):
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                process.wait(timeout=25);self.assertGreaterEqual(time.monotonic()-started,19)
                self.assertEqual(143,process.returncode);self.assertFalse(is_live(row['worker']))
                self.assertFalse(is_live(row['descendant']))
                with open(env['GPU_LOCK'],'a') as lock:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            finally:
                if row is not None:
                    for pid in (row['worker'],row['descendant']):
                        if is_live(pid):
                            try:os.kill(pid,signal.SIGKILL)
                            except ProcessLookupError:pass
                if process.poll() is None:os.killpg(process.pid,signal.SIGKILL)
                process.communicate(timeout=3)
