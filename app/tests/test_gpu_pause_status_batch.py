"""Disposable native Bash processes and command fixtures, no GPU work."""
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from subprocess_ownership import start_owned_subprocess, stop_owned_subprocess
from tests.test_gpu_job import isolated_env, GPU_JOB
from tests.test_support import HANG_SECONDS, requires_linux_queue_tools, get_bash_executable

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(os.environ.get('GPU_PAUSE_BASELINE_FILE', ROOT/'gpu_pause.sh'))
LIB = ROOT/'run_chains/lib/gpu_pending.sh'


@contextmanager
def status_environment():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = {**os.environ, 'READY':str(root/'ready'), 'GPU_QLOG':str(root/'q.log'),
               'GPU_PAUSE_FLAG':str(root/'flag'), 'GPU_PENDING_DIR':str(root/'pending'),
               'PATH':tmp+os.pathsep+os.environ['PATH']}
        for name, body in (('rocm-smi','exit 1'),('nvidia-smi','exit 1')):
            p=root/name;p.write_text('#!/bin/sh\n'+body+'\n');p.chmod(0o755)
        yield root, env


class PauseStatusBatchTests(unittest.TestCase):
    @contextmanager
    def fixture(self):
        with status_environment() as (root, env):
            wrapper = root/'gpu_job.sh'
            # Retain wrapper argv in the native shell until signalled.
            wrapper.write_text('#!/bin/bash\nprintf ready > "$READY"\nwhile :; do read -r -t 1 ignored || :; done\n')
            child=start_owned_subprocess([get_bash_executable(),str(wrapper),'long job'],env=env,
                                   stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                deadline=time.monotonic()+3
                while not (root/'ready').exists() and child.poll() is None and time.monotonic()<deadline:time.sleep(.01)
                self.assertTrue((root/'ready').exists());self.assertIsNone(child.poll())
                (root/'q.log').write_text('2026-10-01T00:00:00Z START    long job\n')
                yield root, env, child
            finally:
                original = sys.exc_info()[1]
                failure = None
                for cleanup in (lambda: stop_owned_subprocess(child,timeout=3),
                                child.stdin.close, child._alexandria_control.close):
                    try:
                        cleanup()
                    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
                        if original is None and failure is None:
                            failure = error
                        else:
                            print(f'Queue fixture cleanup failed: {error}', file=sys.stderr)
                if failure is not None:
                    raise failure

    def status(self,env):
        result=subprocess.run([get_bash_executable(),str(SCRIPT),'status'],env=env,text=True,capture_output=True,timeout=HANG_SECONDS)
        self.assertEqual(0,result.returncode,result.stderr);return result.stdout

    def test_stop_failure_still_closes_both_handles_and_keeps_first_error(self):
        child = Mock()
        child.poll.return_value = None
        child.stdin.close.side_effect = OSError('stdin failed')
        failure = RuntimeError('stop failed')

        def launch(command, **kwargs):
            Path(kwargs['env']['READY']).touch()
            return child

        with patch(__name__ + '.start_owned_subprocess', side_effect=launch), \
             patch(__name__ + '.get_bash_executable', return_value='bash'), \
             patch(__name__ + '.stop_owned_subprocess', side_effect=failure), \
             patch.object(sys, 'stderr') as errors, self.assertRaises(RuntimeError) as caught:
            with self.fixture():
                pass
        self.assertIs(failure, caught.exception)
        child.stdin.close.assert_called_once_with()
        child._alexandria_control.close.assert_called_once_with()
        self.assertIn('stdin failed', str(errors.write.call_args_list))

    @requires_linux_queue_tools
    def test_start_survives_more_than_200_queued_records_but_terminal_still_clears(self):
        with self.fixture() as (root,env,child):
            with (root/'q.log').open('a') as out:
                out.writelines('2026-10-01T00:00:01Z QUEUED   waiting '+str(i)+'\n' for i in range(501))
            before=(root/'q.log').read_bytes()
            self.assertIn('running job: long job\n',self.status(env))
            self.assertEqual(before,(root/'q.log').read_bytes())
            with (root/'q.log').open('a') as out:out.write('2026-10-01T00:00:02Z OK       long job\n')
            self.assertIn('running job: none\n',self.status(env))

    @requires_linux_queue_tools
    def test_live_job_reports_explicit_unknown_eta_without_inventing_a_rate(self):
        with self.fixture() as (root, env, child):
            # A previous whole-job duration does not establish this run's unit rate.
            (root/'q.log').write_text(
                '2026-09-30T00:00:00Z START    long job\n'
                '2026-09-30T00:01:00Z OK       long job\n'
                '2026-10-01T00:00:00Z START    long job\n')
            before = (root/'q.log').read_bytes()
            output = self.status(env)
            self.assertIn('running job: long job\n', output)
            self.assertIn('ETA: unavailable (no unique current-owner progress report)\n', output)
            self.assertEqual(before, (root/'q.log').read_bytes())
            with (root/'q.log').open('a') as log:
                log.write('2026-10-01T00:00:02Z OK       long job\n')
            output = self.status(env)
            self.assertIn('running job: none\n', output)
            self.assertNotIn('ETA:', output)

    def test_nvidia_memory_query_uses_visible_selector_and_failure_does_not_report_number(self):
        # An idle queue needs no wrapper, process scan or ETA reader under Git Bash.
        with status_environment() as (root,env):
            p=root/'nvidia-smi';p.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$QUERY_ARGS"\nprintf "4096\\n2048\\n"\n')
            env.update(CUDA_VISIBLE_DEVICES='GPU-fixture',QUERY_ARGS=str(root/'args'))
            self.assertIn('VRAM in use: 6144 MiB',self.status(env))
            self.assertEqual(['-i','GPU-fixture','--query-gpu=memory.used','--format=csv,noheader,nounits'],(root/'args').read_text().splitlines())
            p.write_text('#!/bin/sh\nprintf "999\\n"\nexit 1\n')
            self.assertIn('VRAM in use: unknown MiB',self.status(env))

    @requires_linux_queue_tools
    def test_pending_native_start_token_rejects_reused_pid_and_legacy_marker(self):
        with self.fixture() as (root,env,child):
            pending=root/'pending';pending.mkdir();marker=pending/'waiting'
            result=subprocess.run([get_bash_executable(),'-c','source "$1"; save_pending_marker "$2" waiting "$3" now','fixture',str(LIB),str(marker),str(child.pid)],capture_output=True,text=True)
            self.assertEqual(0,result.returncode,result.stderr)
            self.assertIn('waiting: waiting',self.status(env))
            fields=marker.read_text().rstrip().split('\t');self.assertEqual(4,len(fields))
            fields[3]='wrong-boot:1';marker.write_text('\t'.join(fields)+'\n')
            output=self.status(env);self.assertIn('STALE:',output);self.assertNotIn('waiting: waiting',output)
            marker.write_text('\t'.join(fields[:3])+'\n')
            output=self.status(env);self.assertIn('STALE:',output);self.assertNotIn('waiting: waiting',output)

    @requires_linux_queue_tools
    def test_idle_notification_counts_verified_markers_and_ignores_reused_pid(self):
        with self.fixture() as (root,env,child):
            pending=root/'pending';pending.mkdir();marker=pending/'waiting'
            result=subprocess.run([get_bash_executable(),'-c','source "$1"; save_pending_marker "$2" waiting "$3" now','fixture',str(LIB),str(marker),str(child.pid)],capture_output=True,text=True)
            self.assertEqual(0,result.returncode,result.stderr)
            notifier=root/'pterm';notifier.write_text('#!/bin/sh\nprintf notified >> "$NOTIFICATIONS"\n');notifier.chmod(0o755)
            source=Path(GPU_JOB).read_text();start=source.index('notify_if_idle() {');end=source.index('\n}',start)+2
            script=root/'notify.sh';script.write_text('source "$LIB"\n'+source[start:end]+'\nnotify_if_idle finished\n')
            env.update(LIB=str(LIB),PENDING_DIR=str(pending),PENDING_FILE=str(pending/'current'),
                       GPU_NOTIFY='1',GPU_NOTIFY_COOLDOWN='0',NAME='fixture',NOTIFICATIONS=str(root/'notifications'))
            first=subprocess.run([get_bash_executable(),str(script)],env=env,capture_output=True,text=True,timeout=3)
            self.assertEqual(0,first.returncode,first.stderr);self.assertFalse((root/'notifications').exists())
            fields=marker.read_text().rstrip().split('\t');fields[3]='wrong-boot:1';marker.write_text('\t'.join(fields)+'\n')
            second=subprocess.run([get_bash_executable(),str(script)],env=env,capture_output=True,text=True,timeout=3)
            self.assertEqual(0,second.returncode,second.stderr)
            self.assertEqual('notified',(root/'notifications').read_text())

    @requires_linux_queue_tools
    def test_actual_paused_wrapper_writes_its_kernel_identity_before_waiting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);env=isolated_env(tmp,ALLOW_DIRTY_TREE='1',GPU_NOTIFY='0',REQUIRE_LLM='0')
            Path(env['GPU_PAUSE_FLAG']).write_text('held')
            child=subprocess.Popen([get_bash_executable(),GPU_JOB,'marker fixture','true'],env=env,
                                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
            try:
                deadline=time.monotonic()+5;fields=[]
                while time.monotonic()<deadline and child.poll() is None:
                    markers=list(Path(env['GPU_PENDING_DIR']).glob('*')) if Path(env['GPU_PENDING_DIR']).exists() else []
                    if markers:
                        fields=markers[0].read_text().rstrip().split('\t')
                        if len(fields)==4:break
                    time.sleep(.01)
                self.assertIsNone(child.poll());self.assertEqual(4,len(fields))
                self.assertEqual(['marker fixture',str(child.pid)],fields[:2])
                proof=subprocess.run([get_bash_executable(),'-c','source "$1"; get_pending_process_token "$2"','fixture',str(LIB),str(child.pid)],text=True,capture_output=True)
                self.assertEqual(0,proof.returncode,proof.stderr);self.assertEqual(proof.stdout.strip(),fields[3])
                self.assertNotIn('START',Path(env['GPU_QLOG']).read_text())
            finally:
                if child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
                child.wait(timeout=5)
            self.assertEqual([],list(Path(env['GPU_PENDING_DIR']).iterdir()))
