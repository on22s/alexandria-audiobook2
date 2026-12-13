"""Native wrapper death must not free a lease over live CPU descendants."""
import ctypes
try:
    import fcntl
except ImportError:
    fcntl = None
HAVE_FCNTL = globals().get('fcntl') is not None
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from tests.test_gpu_job import GPU_JOB, isolated_env
from tests.test_subprocess_finally import is_live
from tests.test_support import requires_linux_queue_tools


@requires_linux_queue_tools
@unittest.skipIf(not HAVE_FCNTL, "POSIX kernel locks (fcntl) are unavailable on this host")
class GpuOwnerDeathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.libc = ctypes.CDLL(None, use_errno=True)
        previous = ctypes.c_int()
        self.assertEqual(0, self.libc.prctl(37, ctypes.byref(previous), 0, 0, 0))
        self.assertEqual(0, self.libc.prctl(36, 1, 0, 0, 0))
        self.addCleanup(self.libc.prctl, 36, previous.value, 0, 0, 0)

    def check_death(self, sig, stubborn=False, check_records=True, hup_window=None):
        # The queue-owner fixture also borrows this helper with a trapless launcher.
        before_wait = hup_window == "before_wait"
        provider = self.root / "bin"
        provider.mkdir()
        for name in ("rocm-smi", "nvidia-smi"):
            path = provider / name
            path.write_text("#!/bin/sh\nexit 1\n")
            path.chmod(0o755)
        pids_path = self.root / "worker-pids.json"
        ready = self.root / "heartbeat"
        child_code = "import pathlib,sys,time; p=pathlib.Path(sys.argv[1]); p.write_text('ready'); time.sleep(30)"
        worker_code = "import json,os,pathlib,subprocess,sys,time; child=subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[3]]); pathlib.Path(sys.argv[2]).write_text(json.dumps([os.getpid(),child.pid])); child.wait()"
        if hup_window:
            worker_code = """import json,os,pathlib,signal,subprocess,sys,time
ready = pathlib.Path(sys.argv[3])
def hold_cleanup(sig, frame):
    ready.with_suffix(".hup").touch()
    while not ready.with_suffix(".release").exists():
        time.sleep(.01)
    raise SystemExit(0)
signal.signal(signal.SIGHUP, hold_cleanup)
""" + worker_code
        if stubborn:
            child_code = child_code.replace("import pathlib,sys,time;", "import pathlib,signal,sys,time; signal.signal(signal.SIGTERM,lambda *_: pathlib.Path(sys.argv[1]+'.childterm').write_text('term'));")
            worker_code = worker_code.replace("import json,os,pathlib,subprocess,sys,time;", "import json,os,pathlib,signal,subprocess,sys,time; signal.signal(signal.SIGTERM,lambda *_: pathlib.Path(sys.argv[3]+'.parentterm').write_text('term'));")
        env = isolated_env(self.tmp.name, ALLOW_DIRTY_TREE="1", GPU_NOTIFY="0",
                           PATH=str(provider) + os.pathsep + os.environ["PATH"])
        if before_wait:
            # A HUP interrupting builtin wait makes wait itself return 129.
            # Hold the shell just before wait so a missing trap exit cannot
            # borrow that status. The worker exits zero after cleanup.
            hook = self.root / "before_wait.sh"
            hook.write_text("""unset BASH_ENV
wait() {
    if [[ -n ${JOB_PGID:-} && ! -e $WAIT_MARKER ]]; then
        touch "$WAIT_MARKER"
        while [[ ! -e $WAIT_RELEASE ]]; do sleep .01; done
    fi
    builtin wait "$@"
}
""")
            env.update(BASH_ENV=str(hook), WAIT_MARKER=str(self.root / "waiting"),
                       WAIT_RELEASE=str(ready.with_suffix(".release")))
        # Bash cannot trap a signal that was ignored when it started, so a runner
        # under nohup would hand the wrapper an untrappable SIGHUP (#2669). Start
        # the wrapper with the default disposition, as a terminal session does.
        owner = subprocess.Popen(["bash", GPU_JOB, "owner-death", sys.executable, "-c", worker_code,
                                  child_code, str(pids_path), str(ready)], env=env,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                                 preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL))
        unrelated = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"])
        pids = []
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if ready.exists() and (not before_wait or (self.root / "waiting").exists()):
                    break
                time.sleep(.01)
            self.assertTrue(ready.exists(), "actual worker descendants must be running")
            if before_wait:
                self.assertTrue((self.root / "waiting").exists())
            pids = json.loads(pids_path.read_text())
            pgid = os.getpgid(pids[0])
            self.assertEqual(pids[0], pgid, "fixture worker must own its setsid group")
            self.assertTrue(all(is_live(pid) for pid in pids))
            if stubborn:
                for pid in pids:
                    os.kill(pid, signal.SIGSTOP)
            started = time.monotonic()
            owner.send_signal(sig)
            if hup_window:
                deadline = time.monotonic() + 30
                while not ready.with_suffix(".hup").exists() and time.monotonic() < deadline:
                    if owner.poll() is not None:
                        break
                    time.sleep(.01)
                self.assertTrue(ready.with_suffix(".hup").exists())
                with open(env["GPU_LOCK"], "a") as lock, self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                owner.send_signal(signal.SIGTERM)
                with self.assertRaises(subprocess.TimeoutExpired):
                    owner.wait(timeout=.1)
                ready.with_suffix(".release").touch()
            owner.wait(timeout=26 if stubborn else 5)
            if hup_window:
                self.assertEqual(129, owner.returncode)
            violation = False
            deadline = time.monotonic() + (25 if stubborn else 5)
            with open(env["GPU_LOCK"], "a") as lock:
                while time.monotonic() < deadline:
                    live = any(is_live(pid) for pid in pids)
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        lease_free = True
                        fcntl.flock(lock, fcntl.LOCK_UN)
                    except BlockingIOError:
                        lease_free = False
                    if stubborn and time.monotonic() - started < 19:
                        self.assertTrue(all(is_live(pid) for pid in pids), "full checkpoint grace was shortened")
                    if live and lease_free:
                        violation = True
                        break
                    if not live and lease_free:
                        break
                    time.sleep(.01)
            self.assertFalse(violation, "wrapper released the kernel GPU lease over live descendants")
            self.assertFalse(any(is_live(pid) for pid in pids), "owned worker tree was orphaned")
            self.assertIsNone(unrelated.poll(), "unrelated CPU sentinel must survive")
            if stubborn:
                self.assertGreaterEqual(time.monotonic() - started, 19.9)
                self.assertTrue(Path(str(ready)+".childterm").exists())
                self.assertTrue(Path(str(ready)+".parentterm").exists())
            if check_records:
                text = Path(env["GPU_QLOG"]).read_text()
                terminal = [line for line in text.splitlines() if line.split()[1] in ("OK", "FAILED", "INTERRUPTED")]
                self.assertEqual(1, len(terminal), text)
                if hup_window:
                    self.assertIn("INTERRUPTED owner-death rc=129", terminal[0])
                    self.assertEqual(1, sum("owner reaped" in line for line in text.splitlines()))
                self.assertEqual([], list(Path(env["GPU_PENDING_DIR"]).iterdir()))
        finally:
            ready.with_suffix(".release").touch()
            if owner.poll() is None:
                owner.kill()
            owner.wait(timeout=5)
            if pids:
                try:
                    os.killpg(pids[0], signal.SIGKILL)
                except ProcessLookupError:
                    pass
                for pid in pids:
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        try:
                            reaped, _ = os.waitpid(pid, os.WNOHANG)
                        except ChildProcessError:
                            break
                        if reaped:
                            break
                        time.sleep(.01)
            unrelated.kill()
            unrelated.wait(timeout=5)

    def test_hup_keeps_lease_until_worker_tree_stops(self):
        self.check_death(signal.SIGHUP, hup_window="during_wait")

    def test_hup_before_wait_exits_129_even_when_worker_exits_zero(self):
        self.check_death(signal.SIGHUP, hup_window="before_wait")

    def test_sigkill_keeps_lease_until_worker_tree_stops(self):
        self.check_death(signal.SIGKILL)

    def test_sigkill_preserves_full_grace_for_paused_term_refusing_tree(self):
        self.check_death(signal.SIGKILL, stubborn=True)
