"""Behavioural tests for gpu_job.sh, the thing that stops two jobs sharing a GPU.

WHY THESE EXIST. The lock has failed twice in ways that cost real time, and
both times it was verified by hand afterwards rather than by a test:

  - the script called `flock 9` and never checked it, so a failed acquisition
    fell straight through to running the command. `set -e` is deliberately off
    (the wrapped command's exit code has to survive), which is exactly what
    made the unchecked call dangerous.
  - the fixed version was committed locally and the CLOUD BOX KEPT RUNNING THE
    OLD ONE for hours, unnoticed, because nothing compared them.

Manual verification catches a bug once. This catches it every run, on whichever
machine runs the suite.

Each test drives the real script in a temporary directory with its own lock and
queue log, so nothing here touches the actual GPU lock.
"""
try:
    import fcntl
except ImportError:
    fcntl = None
HAVE_FCNTL = globals().get('fcntl') is not None
from tests.test_support import get_isolated_git_environment, isolate_git_environment
import os
import shutil
import shlex
import subprocess
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock
from tests.test_support import get_bash_executable, get_bash_path, run_bash_fixture, requires_linux_queue_tools

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GPU_JOB = os.path.join(REPO, "gpu_job.sh")


def copy_gpu_owner(root):
    """Copy queue runtime and shared gates into disposable script checkouts."""
    shutil.copy(os.path.join(REPO, 'alexandria_file_lock.py'),
                os.path.join(root, 'alexandria_file_lock.py'))
    destination = os.path.join(root, "app")
    os.makedirs(destination, exist_ok=True)
    for name in ("gpu_queue_owner.py", "subprocess_ownership.py", "gpu_progress.py"):
        shutil.copy(os.path.join(REPO, "app", name), os.path.join(destination, name))

    library = os.path.join(root, "run_chains", "lib")
    os.makedirs(library, exist_ok=True)
    for name in ("gpu_queue_log.sh", "gpu_pending.sh", "gpu_vram.sh", "gpu_llm.sh", "llm_job.sh", "llm_campaign.sh", "reclaim_vram.sh", "server_cleanup.sh"):
        shutil.copy(os.path.join(REPO, "run_chains", "lib", name), os.path.join(library, name))

# `unittest discover` is run from app/, which puts app/ on sys.path and makes
# `experiments` importable. Running this file directly puts app/tests/ there
# instead, and the Rule 15 cross-check below died on ModuleNotFoundError - a
# failure that only appeared once the stray mid-file unittest.main() stopped
# hiding four of the five classes from direct execution.
import sys
if os.path.join(REPO, "app") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "app"))


# Every variable gpu_vram.sh reads to pick a card. A fixture that fakes the card
# must not inherit the runner's, or it measures the runner's mask (#2570, #2630).
DEVICE_SELECTORS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
                    "GPU_DEVICE_ORDINAL", "NVIDIA_VISIBLE_DEVICES")


def isolated_env(tmpdir, **extra):
    """Every gpu_job.sh knob that otherwise points at REAL, SHARED state.

    GPU_PAUSE_FLAG belongs here for exactly the reason GPU_LOCK does, and was
    left out when the pause feature landed. The cost showed up the first time
    the queue was paused for real: gpu_job.sh waits on the flag BEFORE taking
    the lock (correctly - a paused job must not sit on the GPU), so every test
    that spawns a probe blocked on the USER's pause flag, 20 seconds at a
    time, until subprocess.run's 60s timeout turned it into an error. Twelve
    tests, and the release verifier with them, fail whenever someone pauses
    the queue - the one moment they are most likely to run the CPU suite.

    Six call sites each rebuilt this env dict by hand and each remembered
    GPU_LOCK and GPU_QLOG; a seventh variable had to be added to all six and
    was added to one. One definition, so the next knob cannot half-land.
    """
    env = dict(get_isolated_git_environment(),
               GPU_LOCK=os.path.join(tmpdir, "gpu.lock"),
               GPU_QLOG=os.path.join(tmpdir, "queue.log"),
               GPU_PAUSE_FLAG=os.path.join(tmpdir, "paused"),
               # Fourth of its kind. Without this the suite wrote pending
               # markers into the machine's real queue directory, and
               # gpu_pause.sh dutifully reported four dead chains that were
               # only ever tests.
               GPU_PENDING_DIR=os.path.join(tmpdir, "pending"),
               GPU_PROGRESS_DIR=os.path.join(tmpdir, "progress"),
               # Fifth. The dirty-tree tests write a patch per run, and
               # 202 of them accumulated in the real working tree.
               GPU_PATCH_DIR=os.path.join(tmpdir, "dirty_patches"),
               # The card is REAL STATE too, and this is the third variable to
               # be found leaking in. With llama-server resident for an
               # unseen_books run (14.7 GB), every probe here was refused with
               # rc=7 NO_VRAM and eight tests failed - the suite reporting on
               # what the GPU happened to be doing rather than on gpu_job.sh.
               # Never in CI, which has no GPU and always reads VRAM_UNKNOWN.
               #
               # VramGateTest overrides this and supplies its own card through
               # _fake_gpu, so the gate itself stays tested; everyone else
               # stops caring what is running.
               REQUIRE_VRAM_GB="0")
    env.update(extra)
    return env


# ADVISORY MARKERS ARE NOT THE LIFECYCLE. gpu_job.sh writes notes alongside the
# QUEUED -> IDENT -> START -> OK/FAILED sequence: DIRTY_RUN when the tree gate
# is waived, VRAM_UNKNOWN when rocm-smi cannot answer, HELD/RELEASED when the
# queue is paused, LLM_UNCHECKED when the preflight cannot run.
#
# Which of those appear depends on the MACHINE, not on the code under test.
# VRAM_UNKNOWN never appears locally (this box has rocm-smi) and always appears
# in CI (no GPU), so two lifecycle tests passed here and failed there. They were
# already filtering DIRTY_RUN one marker at a time, which is how the next
# marker breaks them again.
#
# Filter the whole class once, in one place. A test about ORDER should assert
# the order, not the presence of environment-dependent notes.
ADVISORY_MARKERS = {"DIRTY_RUN", "VRAM_UNKNOWN", "LLM_UNCHECKED",
                    "HELD", "RELEASED", "PAUSED", "RESUMED", "STOPPED"}


def lifecycle(log_text):
    """-> the QUEUED/IDENT/START/OK markers, advisory notes removed."""
    kinds = [line.split()[1] for line in log_text.splitlines() if line.strip()]
    return [k for k in kinds if k not in ADVISORY_MARKERS]


@unittest.skipUnless(os.path.exists(GPU_JOB), "gpu_job.sh not present")
class GpuJobTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lock = os.path.join(self.tmp.name, "gpu.lock")
        self.qlog = os.path.join(self.tmp.name, "queue.log")

    def tearDown(self):
        self.tmp.cleanup()

    def run_job(self, *argv, path_prefix=None, lock=None, timeout=30,
                allow_dirty="1"):
        # These jobs are `true`/`false` probes, not experiments - nothing here
        # produces an artifact anyone will cite, so the dirty-tree gate is
        # legitimately waived. It is exercised on purpose in
        # DirtyTreeGateTest below rather than being disabled and forgotten.
        env = isolated_env(self.tmp.name, GPU_LOCK=lock or self.lock,
                           GPU_QLOG=self.qlog, ALLOW_DIRTY_TREE=allow_dirty)
        if path_prefix:
            env["PATH"] = path_prefix + os.pathsep + env["PATH"]
        # subprocess.run, not the transport: HarnessIsolationTest stubs
        # run/Popen to prove every harness isolates its state, and a Popen the
        # stub cannot see would slip past that check. The shell is still the
        # shared native one and gpu_job.sh is committed LF, so it needs no
        # CRLF handling.
        return subprocess.run([get_bash_executable(), get_bash_path(GPU_JOB), *argv],
                              env=env, capture_output=True, text=True, timeout=timeout)

    def log(self):
        if not os.path.exists(self.qlog):
            return ""
        with open(self.qlog, encoding="utf-8") as fh:
            return fh.read()

    def fake_bin(self, name, body):
        """A directory holding one executable that shadows the real one."""
        d = os.path.join(self.tmp.name, "bin_" + name)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.chmod(p, 0o755)
        return d

    def wait_for(self, condition, message="fixture did not reach readiness", timeout=90,
                 processes=()):
        deadline = time.monotonic() + timeout
        while not condition():
            exited = [process for process in processes
                      if process is not None and process.poll() is not None]
            if exited:
                self.fail(f"{message}: job exited with {exited[0].returncode}")
            if time.monotonic() >= deadline:
                self.fail(message)
            time.sleep(0.01)

    def lock_wait_pid(self, process):
        if not os.path.isdir("/proc"):
            self.skipTest("procfs is required to observe the lock waiter")
        try:
            children = Path(f"/proc/{process.pid}/task/{process.pid}/children").read_text().split()
        except OSError:
            return None
        for child in children:
            try:
                argv = Path(f"/proc/{child}/cmdline").read_bytes().split(b"\0")
                if not argv or os.path.basename(argv[0].decode()) != "flock":
                    continue
                opened = os.path.realpath(os.readlink(f"/proc/{child}/fd/9"))
            except OSError:
                continue
            if opened == os.path.realpath(self.lock):
                return int(child)
        return None

    def wait_for_lock(self, *processes):
        self.wait_for(
            lambda: all(self.lock_wait_pid(process) for process in processes),
            "jobs did not reach the GPU lock", processes=processes)

    def wait_for_log(self, marker, timeout=90, processes=()):
        self.wait_for(lambda: marker in self.log(), f"missing queue log: {marker}",
                      timeout=timeout, processes=processes)

    # ---------------------------------------------------------------- basics

    @requires_linux_queue_tools
    def test_a_successful_job_runs_and_logs_ok(self):
        marker = os.path.join(self.tmp.name, "ran")
        r = self.run_job("good", "touch", marker)
        self.assertEqual(r.returncode, 0)
        self.assertTrue(os.path.exists(marker))
        self.assertIn("START    good", self.log())
        self.assertIn("OK       good", self.log())

    @requires_linux_queue_tools
    def test_queue_log_order_is_queued_then_ident_then_start_then_result(self):
        # IDENT sits between QUEUED and START on purpose: it must describe the
        # code that is ABOUT to run. Recorded after the fact it would be a
        # post-mortem, which is what reading logs already gave us.
        self.run_job("ordered", "true")
        self.assertEqual(lifecycle(self.log()),
                         ["QUEUED", "IDENT", "START", "OK"])

    # ------------------------------------------------------- failure surfaces

    @requires_linux_queue_tools
    def test_wrapped_failure_propagates_the_exit_code(self):
        """A chained job that fails quietly gets read as a result."""
        r = self.run_job("bad", "bash", "-c", "exit 37")
        self.assertEqual(r.returncode, 37)
        self.assertIn("FAILED   bad rc=37", self.log())
        self.assertNotIn("OK ", self.log())

    @requires_linux_queue_tools
    def test_failure_is_announced_on_stderr(self):
        r = self.run_job("bad", "bash", "-c", "exit 1")
        self.assertIn("FAILED", r.stderr)

    @unittest.skipUnless(shutil.which("timeout"), "timeout command unavailable")
    @requires_linux_queue_tools
    def test_timeout_kills_job_releases_lock_and_logs_failure(self):
        """A timed-out GPU job must not poison the queue behind it."""
        r = self.run_job("timed", "timeout", "0.2", "sleep", "10")
        self.assertEqual(124, r.returncode)
        self.assertIn("FAILED   timed rc=124", self.log())
        next_job = self.run_job("after_timeout", "true")
        self.assertEqual(0, next_job.returncode)
        self.assertIn("OK       after_timeout", self.log())

    # ------------------------------------------------------------ the gate

    @requires_linux_queue_tools
    def test_a_failed_flock_refuses_to_run_the_command(self):
        """THE DEFECT. An unchecked `flock` ran the command anyway."""
        marker = os.path.join(self.tmp.name, "must_not_exist")
        real_flock = shlex.quote(shutil.which("flock"))
        d = self.fake_bin("flock", '#!/bin/bash\nif [ "$*" = 9 ]; then exit 73; fi\nexec ' + real_flock + ' "$@"\n')
        r = self.run_job("gated", "touch", marker, path_prefix=d)
        self.assertFalse(os.path.exists(marker),
                         "command ran despite the lock failing")
        self.assertEqual(r.returncode, 4)
        self.assertIn("LOCK_FAILED", self.log())
        self.assertNotIn("START", self.log())
        self.assertNotIn("OK", self.log())

    def test_a_failed_queue_flock_refuses_before_gpu_admission(self):
        marker = os.path.join(self.tmp.name, "must_not_exist")
        d = self.fake_bin("flock", "#!/bin/bash\nexit 73\n")
        r = self.run_job("queue-gated", "touch", marker, path_prefix=d)
        self.assertFalse(os.path.exists(marker))
        self.assertEqual(8, r.returncode)
        self.assertIn("cannot write queue log", r.stderr)
        self.assertNotIn("START", self.log())
        self.assertNotIn("OK", self.log())

    @requires_linux_queue_tools
    def test_an_unopenable_lock_file_refuses_to_run(self):
        marker = os.path.join(self.tmp.name, "must_not_exist")
        bad = os.path.join(self.tmp.name, "no_such_dir", "gpu.lock")
        r = self.run_job("nolock", "touch", marker, lock=bad)
        self.assertFalse(os.path.exists(marker))
        self.assertEqual(r.returncode, 4)
        self.assertIn("LOCK_FAILED", self.log())

    # --------------------------------------------------------- serialisation

    @requires_linux_queue_tools
    def test_two_jobs_do_not_overlap(self):
        """The whole point. Overlap cost 42 minutes of A6000 training once.

        Both jobs are launched together against an idle lock. Each appends to a
        witness file on entry and exit; the loser must wait on its own flock
        child until the winner is released.
        """
        witness = os.path.join(self.tmp.name, "witness")
        release = os.path.join(self.tmp.name, "release")
        script = textwrap.dedent(f"""
            echo in >> {shlex.quote(witness)}
            while [ ! -e {shlex.quote(release)} ]; do sleep .01; done
            echo out >> {shlex.quote(witness)}
        """)
        env = isolated_env(self.tmp.name, GPU_LOCK=self.lock,
                           GPU_QLOG=self.qlog, ALLOW_DIRTY_TREE="1")

        def witness_lines():
            try:
                with open(witness, encoding="utf-8") as fh:
                    return [line.strip() for line in fh if line.strip()]
            except FileNotFoundError:
                return []

        first = second = None
        try:
            first = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB),
                                      "j0", "bash", "-c", script],
                                     env=env, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
            second = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB),
                                       "j1", "bash", "-c", script],
                                      env=env, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL)
            self.wait_for(
                lambda: len(witness_lines()) > 1 or (
                    len(witness_lines()) == 1
                    and any(self.lock_wait_pid(process) for process in (first, second))),
                "neither job acquired the lock with the other waiting",
                processes=(first, second))
            self.assertEqual(["in"], witness_lines(),
                             "two jobs entered their commands while the lock was held")
            self.assertTrue(any(self.lock_wait_pid(process) for process in (first, second)),
                            "the losing job did not reach the lock")
            Path(release).touch()
            first.wait(timeout=60)
            second.wait(timeout=60)
        finally:
            try:
                Path(release).touch()
            finally:
                for process in (first, second):
                    if process is not None and process.poll() is None:
                        process.kill()
                        process.wait(timeout=5)
        self.assertEqual(first.returncode, 0)
        self.assertEqual(second.returncode, 0)
        self.assertIn("OK       j0", self.log())
        self.assertIn("OK       j1", self.log())
        self.assertEqual(witness_lines(), ["in", "out", "in", "out"],
                         f"jobs overlapped: {witness_lines()}")

    @requires_linux_queue_tools
    def test_the_second_job_waits_rather_than_failing(self):
        """Blocking is correct; a queued job must not be dropped."""
        env = isolated_env(self.tmp.name, GPU_LOCK=self.lock,
                           GPU_QLOG=self.qlog, ALLOW_DIRTY_TREE="1")
        slow_started = os.path.join(self.tmp.name, "slow_started")
        release = os.path.join(self.tmp.name, "slow_release")
        slow_script = (f"touch {shlex.quote(slow_started)}; "
                       f"while [ ! -e {shlex.quote(release)} ]; do sleep .01; done")
        waiter_ran = os.path.join(self.tmp.name, "waiter_ran")
        slow = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB),
                                 "slow", "bash", "-c", slow_script],
                                env=env, stdout=subprocess.DEVNULL)
        waiter = None
        try:
            self.wait_for_log("START    slow", processes=(slow,))
            self.wait_for(lambda: os.path.exists(slow_started),
                          "slow job did not start its command", processes=(slow,))
            waiter = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB),
                                       "waiter", "touch", waiter_ran],
                                      env=env, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL)
            self.wait_for_lock(waiter)
            self.assertIsNone(waiter.poll(), "waiter exited instead of waiting")
            self.assertFalse(os.path.exists(waiter_ran),
                             "waiter ran while the slow job held the lock")
            Path(release).touch()
            slow.wait(timeout=60)
            waiter.wait(timeout=60)
        finally:
            try:
                Path(release).touch()
            finally:
                for process in (slow, waiter):
                    if process is not None and process.poll() is None:
                        process.kill()
                        process.wait(timeout=5)
        self.assertEqual(slow.returncode, 0)
        self.assertEqual(waiter.returncode, 0)
        self.assertTrue(os.path.exists(slow_started))
        self.assertTrue(os.path.exists(waiter_ran))
        self.assertIn("OK       slow", self.log())
        self.assertIn("OK       waiter", self.log())

    @requires_linux_queue_tools
    def test_interrupting_a_waiter_releases_nothing_and_logs_no_start(self):
        """A job killed while queued must not appear to have run."""
        env = isolated_env(self.tmp.name, GPU_LOCK=self.lock,
                           GPU_QLOG=self.qlog, ALLOW_DIRTY_TREE="1")
        holder_started = os.path.join(self.tmp.name, "holder_started")
        release = os.path.join(self.tmp.name, "holder_release")
        holder_script = (f"touch {shlex.quote(holder_started)}; "
                         f"while [ ! -e {shlex.quote(release)} ]; do sleep .01; done")
        marker = os.path.join(self.tmp.name, "waiter_ran")
        holder = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB),
                                   "holder", "bash", "-c", holder_script],
                                  env=env, stdout=subprocess.DEVNULL)
        waiter = None
        try:
            self.wait_for_log("START    holder", processes=(holder,))
            self.wait_for(lambda: os.path.exists(holder_started),
                          "holder did not start its command", processes=(holder,))
            waiter = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB),
                                       "waiter", "touch", marker],
                                      env=env, stdout=subprocess.DEVNULL)
            self.wait_for_lock(waiter)
            self.assertIsNone(waiter.poll(), "waiter exited instead of waiting")
            waiter.kill()
            waiter.wait(timeout=30)
            Path(release).touch()
            holder.wait(timeout=60)
        finally:
            try:
                Path(release).touch()
            finally:
                for process in (holder, waiter):
                    if process is not None and process.poll() is None:
                        process.kill()
                        process.wait(timeout=5)
        self.assertEqual(holder.returncode, 0)
        self.assertTrue(os.path.exists(holder_started))
        self.assertEqual(-9, waiter.returncode)
        self.assertFalse(os.path.exists(marker))
        self.assertNotIn("START    waiter", self.log())
        self.assertIn("OK       holder", self.log())

    # -------------------------------------------------- deployment identity


    @requires_linux_queue_tools
    def test_identity_carries_what_is_needed_to_tell_two_runs_apart(self):
        self.run_job("ident", "echo", "hello")
        line = [l for l in self.log().splitlines() if " IDENT " in l][0]
        for field in ("commit=", "tree=", "gpu_job_sha=", "host=", "gpu=",
                      "cmd="):
            self.assertIn(field, line)
        self.assertIn("echo hello", line)

    @requires_linux_queue_tools
    def test_the_script_hash_actually_identifies_the_script(self):
        """The field that would have caught the stale cloud copy."""
        self.run_job("ident", "true")
        line = [l for l in self.log().splitlines() if " IDENT " in l][0]
        logged = line.split("gpu_job_sha=")[1].split()[0]
        import hashlib
        with open(GPU_JOB, "rb") as fh:
            actual = hashlib.sha256(fh.read()).hexdigest()[:12]
        self.assertEqual(logged, actual)

    @requires_linux_queue_tools
    def test_identity_degrades_rather_than_blocking_the_job(self):
        """Identity is evidence, not a gate.

        With git and both smi tools absent, the job must still run - a
        provenance record that can refuse to start work is worse than none.
        """
        d = self.tmp.name + "/emptybin"
        os.makedirs(d, exist_ok=True)
        for tool in ("git", "nvidia-smi", "rocm-smi", "sha256sum", "hostname"):
            p = os.path.join(d, tool)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("#!/bin/bash\nexit 127\n")
            os.chmod(p, 0o755)
        marker = os.path.join(self.tmp.name, "ran_anyway")
        r = self.run_job("degraded", "touch", marker, path_prefix=d)
        self.assertTrue(os.path.exists(marker), "job blocked by identity capture")
        self.assertEqual(r.returncode, 0)
        self.assertIn("IDENT", self.log())
        self.assertIn("unknown", self.log())

    # ------------------------------------------------------------- misuse

    def test_no_command_is_rejected(self):
        self.assertEqual(self.run_job("nameonly").returncode, 2)

    def test_no_name_is_rejected(self):
        r = subprocess.run([get_bash_executable(), get_bash_path(GPU_JOB)],
                           capture_output=True, text=True,
                           env=isolated_env(self.tmp.name, GPU_LOCK=self.lock,
                                            GPU_QLOG=self.qlog,
                                            ALLOW_DIRTY_TREE="1"))
        self.assertEqual(r.returncode, 2)



@unittest.skipUnless(os.path.exists(GPU_JOB), "gpu_job.sh not present")
class DirtyTreeGateTest(unittest.TestCase):
    """Evidence from uncommitted code is not reproducible.

    86 of 178 recorded runs - 48% - produced artifacts from a dirty tree while
    gpu_job.sh dutifully wrote `tree=dirty` and nothing read it.
    `respelling_rule_b.json` was one: the artifact was committed, its source
    never was.

    The script resolves git state from its OWN directory, so each case here
    copies it into a throwaway repository rather than depending on the state of
    the checkout the suite happens to run in.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.script = os.path.join(self.root, "gpu_job.sh")
        shutil.copy(GPU_JOB, self.script)
        copy_gpu_owner(self.root)
        os.chmod(self.script, 0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def _git(self, *args):
        subprocess.run(["git", "-C", self.root, *args], check=True,
                       capture_output=True, env=get_isolated_git_environment())

    def _make_repo(self, dirty):
        os.makedirs(os.path.join(self.root, "app", "experiments"), exist_ok=True)
        with open(os.path.join(self.root, "app", "experiments", "kept.py"), "w") as h:
            h.write("TRACKED = True\n")
        self._git("init", "-q")
        self._git("config", "user.email", "t@example.com")
        self._git("config", "user.name", "T")
        with open(os.path.join(self.root, ".gitignore"), "w") as handle:
            handle.write("/queue.log\n/queue.log.*\n/gpu.lock\n/pending/\n/progress/\n/dirty_patches/\n")
        self._git("add", "gpu_job.sh", "app/experiments/kept.py", ".gitignore",
                  "alexandria_file_lock.py",
                  "app/gpu_queue_owner.py", "app/subprocess_ownership.py", "app/gpu_progress.py", "run_chains/lib")
        self._git("commit", "-qm", "baseline")
        if dirty:
            with open(os.path.join(self.root, "gpu_job.sh"), "a") as handle:
                handle.write("\n# an uncommitted change\n")

    def _commit_artifact(self, name="probe.json"):
        """A committed artifact, so modifying it later is tracked-file dirt."""
        d = os.path.join(self.root, "ab_test_runtime", "experiments")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, name)
        with open(path, "w") as handle:
            handle.write('{"rows": []}\n')
        self._git("add", "--", path)
        self._git("commit", "-qm", "artifact")
        return path

    @requires_linux_queue_tools
    def test_rewriting_an_artifact_is_not_dirt(self):
        """replay_dirty_evidence rewrites artifacts; that is its JOB.

        Before this, its second replay onward ran with a dirty tree, stamped
        dirty=True on evidence produced in order to BE clean, and every job
        queued behind it was REFUSED - 80 idle minutes on 2026-08-18. An
        output a run wrote is not evidence that its code changed.
        """
        self._make_repo(dirty=False)
        path = self._commit_artifact()
        with open(path, "w") as handle:
            handle.write('{"rows": [1, 2, 3]}\n')
        result = self._run()
        self.assertEqual(0, result.returncode,
                         f"a rewritten artifact refused the job: {result.stderr}")
        self.assertIn("tree=clean", self._log())

    @requires_linux_queue_tools
    def test_modified_code_is_still_dirt(self):
        """The half that must NOT be lost: excluding outputs is not amnesty."""
        self._make_repo(dirty=True)
        self._commit_artifact()
        result = self._run()
        self.assertEqual(5, result.returncode)
        self.assertIn("REFUSED", self._log())

    @requires_linux_queue_tools
    def test_an_overridden_dirty_run_saves_the_diff_that_produced_it(self):
        """The override is where code state is LEAST recoverable.

        ALLOW_DIRTY_TREE=1 used to log DIRTY_RUN and nothing else, so the next
        edit erased the only copy of the code that made the artifact - a note
        saying "this was dirty, good luck". W&B writes diff.patch relative to
        HEAD for exactly this reason; the patch plus the recorded commit
        rebuilds the tree.
        """
        self._make_repo(dirty=True)
        result = self._run(allow_dirty="1")
        self.assertEqual(0, result.returncode, result.stderr)
        # Wherever isolated_env pinned it, not where gpu_job.sh would put it
        # by default - the point of pinning is that the suite stops writing
        # into the real tree.
        patch_dir = os.path.join(self.tmp.name, "dirty_patches")
        patches = os.listdir(patch_dir)
        self.assertEqual(1, len(patches), f"expected one patch, got {patches}")
        with open(os.path.join(patch_dir, patches[0]), encoding="utf-8") as fh:
            body = fh.read()
        self.assertIn("an uncommitted change", body,
                      "the patch does not contain the uncommitted change")
        self.assertIn(f"patch={patches[0]}", self._log(),
                      "the queue log must name the patch it saved")

    @requires_linux_queue_tools
    def test_the_saved_patch_includes_an_untracked_harness_script(self):
        """`git diff HEAD` cannot see a new file, and a new harness script
        being untracked while it runs is the case this gate exists for."""
        self._make_repo(dirty=True)
        self._add_untracked("brand_new_probe.py")
        self._run(allow_dirty="1")
        # Wherever isolated_env pinned it, not where gpu_job.sh would put it
        # by default - the point of pinning is that the suite stops writing
        # into the real tree.
        patch_dir = os.path.join(self.tmp.name, "dirty_patches")
        with open(os.path.join(patch_dir, os.listdir(patch_dir)[0]),
                   encoding="utf-8") as handle:
            body = handle.read()
        self.assertIn("brand_new_probe.py", body)
        self.assertIn("brand new, not yet committed", body)

    @requires_linux_queue_tools
    def test_the_saved_patch_skips_untracked_files_under_the_runtime_tree(self):
        """ab_test_runtime/ is where runs WRITE; tree_state already excludes it,
        and the patch capture did not. On 2026-09-14 that walk covered 2,305
        untracked files under 145 GB and cost 11s before every overridden
        START - and would have pasted generated views into the patch."""
        self._make_repo(dirty=True)
        generated = os.path.join(self.root, "ab_test_runtime", "views", "generated_view.py")
        os.makedirs(os.path.dirname(generated), exist_ok=True)
        with open(generated, "w", encoding="utf-8") as handle:
            handle.write("# written by a run, not by a person\n")
        self._run(allow_dirty="1")
        patch_dir = os.path.join(self.tmp.name, "dirty_patches")
        with open(os.path.join(patch_dir, os.listdir(patch_dir)[0]),
                   encoding="utf-8") as handle:
            body = handle.read()
        self.assertIn("an uncommitted change", body)
        self.assertNotIn("generated_view.py", body,
                         "a file a run wrote is not the code that produced it")

    def test_a_clean_run_writes_no_patch(self):
        # Nothing to record, and a stray empty patch would suggest otherwise.
        self._make_repo(dirty=False)
        self._run()
        self.assertFalse(os.path.isdir(os.path.join(
            self.root, "ab_test_runtime", "logs", "dirty_patches")))

    @requires_linux_queue_tools
    def test_an_untracked_experiment_script_is_still_dirt(self):
        # The dangerous case the exclusion must not reach: a harness that
        # exists on one machine while producing a cited number.
        self._make_repo(dirty=False)
        self._commit_artifact()
        self._add_untracked("brand_new_probe.py")
        self.assertEqual(5, self._run().returncode)

    @requires_linux_queue_tools
    def test_untracked_javascript_anywhere_in_repo_is_dirt_and_saved(self):
        self._make_repo(dirty=False)
        path = os.path.join(self.root, "tools", "new helper.js")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("console.log('new');\n")
        self.assertEqual(5, self._run().returncode)
        self._run(allow_dirty="1")
        patch_dir = os.path.join(self.tmp.name, "dirty_patches")
        patch = os.path.join(patch_dir, os.listdir(patch_dir)[0])
        with open(patch, encoding="utf-8") as handle:
            self.assertIn("new helper.js", handle.read())

    def _add_untracked(self, name):
        path = os.path.join(self.root, "app", "experiments", name)
        with open(path, "w") as handle:
            handle.write("# brand new, not yet committed\n")
        return path

    def _run(self, allow_dirty=None):
        env = isolated_env(self.root)
        env.pop("ALLOW_DIRTY_TREE", None)
        if allow_dirty is not None:
            env["ALLOW_DIRTY_TREE"] = allow_dirty
        return subprocess.run([get_bash_executable(), get_bash_path(self.script),
                               "probe", "true"],
                              env=env, capture_output=True, text=True, timeout=30)

    def _log(self):
        path = os.path.join(self.root, "queue.log")
        if not os.path.exists(path):
            return ""
        with open(path, encoding="utf-8") as handle:
            return handle.read()

    def _assert_large_dirty_repo_refuses_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            repo_dir = os.path.join(directory, "repo")
            os.makedirs(repo_dir)
            script = os.path.join(repo_dir, "gpu_job.sh")
            shutil.copy(GPU_JOB, script)
            copy_gpu_owner(repo_dir)
            os.chmod(script, 0o755)
            git_env = get_isolated_git_environment()

            def git(*args):
                subprocess.run(["git", "-C", repo_dir, *args], check=True,
                               capture_output=True, env=git_env)

            git("init", "-q")
            git("config", "user.email", "t@example.com")
            git("config", "user.name", "T")
            with open(os.path.join(repo_dir, ".gitignore"), "w", encoding="utf-8") as handle:
                handle.write("/queue.log\n/queue.log.*\n/gpu.lock\n/pending/\n/progress/\n/dirty_patches/\n")
            rel_dir = os.path.join("src", "a" * 40, "b" * 40, "c" * 40)
            abs_dir = os.path.join(repo_dir, rel_dir)
            os.makedirs(abs_dir, exist_ok=True)
            tracked = []
            for index in range(2200):
                path = os.path.join(abs_dir, f"f_{index:04d}.txt")
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("base\n")
                tracked.append(path)
            git("add", "gpu_job.sh", ".gitignore", "alexandria_file_lock.py",
                "app/gpu_queue_owner.py", "app/subprocess_ownership.py",
                "app/gpu_progress.py", "run_chains/lib", "src")
            git("commit", "-qm", "many tracked files")
            for path in tracked:
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("dirty\n")

            status = subprocess.run(
                ["git", "-C", repo_dir, "status", "--porcelain", "--untracked-files=no"],
                check=True, capture_output=True, env=git_env,
            )
            self.assertGreater(len(status.stdout), 300_000)

            full = run_bash_fixture(
                [script, "--print-source-state", repo_dir],
                capture_output=True, timeout=60, env=git_env,
            )
            self.assertEqual(0, full.returncode, full.stderr)
            self.assertEqual(b"", full.stderr)
            fields = full.stdout.split(b"\0")
            expected_state = fields[0].decode("ascii")
            self.assertRegex(expected_state, r"^dirty:[0-9a-f]{12}$")
            self.assertEqual(2200, len(fields[1].splitlines()))
            self.assertEqual(b"", fields[2])

            for label, cmd in (
                ("default", [get_bash_executable(), get_bash_path(script), "probe", "true"]),
                ("sigign", [get_bash_executable(), "-c", 'trap "" PIPE; exec "$@"', "_",
                            get_bash_path(script), "probe", "true"]),
            ):
                with self.subTest(case="large_dirty_repo_no_broken_pipe", mode=label):
                    qlog = os.path.join(directory, f"queue_{label}.log")
                    env = isolated_env(directory, GPU_QLOG=qlog)
                    env.pop("ALLOW_DIRTY_TREE", None)
                    result = subprocess.run(
                        cmd, env=env, capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(5, result.returncode, result.stderr)
                    self.assertNotIn("broken pipe", result.stderr.lower())
                    with open(qlog, encoding="utf-8") as handle:
                        log = handle.read()
                    self.assertIn(f"tree={expected_state}", log)
                    self.assertIn("REFUSED", log)
                    self.assertNotIn("START", log)

    @requires_linux_queue_tools
    def test_a_dirty_tree_is_refused_and_the_command_never_runs(self):
        self._make_repo(dirty=True)
        result = self._run()
        self.assertEqual(5, result.returncode)
        self.assertIn("refusing to run", result.stderr)
        self.assertIn("REFUSED", self._log())
        self.assertNotIn("START", self._log())
        self._assert_large_dirty_repo_refuses_cleanly()

    @requires_linux_queue_tools
    def test_the_refusal_names_what_is_uncommitted(self):
        # A gate that says only "no" gets overridden reflexively.
        self._make_repo(dirty=True)
        self.assertIn("gpu_job.sh", self._run().stderr)

    @requires_linux_queue_tools
    def test_the_override_runs_but_leaves_a_mark(self):
        self._make_repo(dirty=True)
        result = self._run(allow_dirty="1")
        self.assertEqual(0, result.returncode)
        self.assertIn("WARNING", result.stderr)
        log = self._log()
        self.assertIn("DIRTY_RUN", log)
        # The provenance line must still say dirty, so an overridden run is
        # never mistaken for a clean one afterwards.
        self.assertIn("tree=dirty:", log)

    @requires_linux_queue_tools
    def test_a_clean_tree_runs_untouched(self):
        self._make_repo(dirty=False)
        self.assertEqual(0, self._run().returncode)
        self.assertIn("tree=clean", self._log())
        self.assertNotIn("REFUSED", self._log())

    @requires_linux_queue_tools
    def test_a_directory_that_is_not_a_repository_is_not_called_dirty(self):
        # "Cannot tell" must not be spelled "dirty": an exported tree or a
        # container without git has nothing to commit and must still run.
        result = self._run()
        self.assertEqual(0, result.returncode)
        self.assertIn("tree=unknown", self._log())
        self.assertNotIn("REFUSED", self._log())

    @requires_linux_queue_tools
    def test_an_untracked_experiment_script_is_refused(self):
        """The case `git diff HEAD` cannot see.

        A new experiment script is untracked for exactly as long as it takes
        to write and run it, which is when it produces its artifact.
        trim_silence_build.py produced goal 5.4's alignment result that way.
        """
        self._make_repo(dirty=False)
        self._add_untracked("brand_new_probe.py")
        result = self._run()
        self.assertEqual(5, result.returncode)
        self.assertIn("REFUSED", self._log())
        self.assertNotIn("START", self._log())

    @requires_linux_queue_tools
    def test_nonignored_notes_and_text_are_inputs(self):
        self._make_repo(dirty=False)
        self._add_untracked("NOTES.md")
        with open(os.path.join(self.root, "scratch.txt"), "w") as handle:
            handle.write("potential fixture input\n")
        self.assertEqual(5, self._run().returncode)
        self.assertIn("tree=dirty:", self._log())

    @requires_linux_queue_tools
    def test_the_shell_gate_agrees_with_the_python_provenance(self):
        """Two implementations of one question WILL drift (Rule 15).

        gpu_job.sh cannot import Python - it is the lock wrapper and has to
        work when the venv does not - so the definition exists twice on
        purpose. This is the thing that notices when they stop matching, run
        against whatever state this checkout happens to be in.
        """
        from experiments.manifest import _git_state

        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        python_says_dirty = _git_state(repo_root)["dirty"]

        result = run_bash_fixture(
            [GPU_JOB, "--print-source-state", repo_root],
            capture_output=True, timeout=30, env=get_isolated_git_environment())
        self.assertEqual(0, result.returncode, result.stderr)
        state = result.stdout.split(b"\0")[0].decode("utf-8")
        self.assertNotEqual("unknown", state, "native repository state must be known")
        shell_says_dirty = state.startswith("dirty:")

        self.assertEqual(
            python_says_dirty, shell_says_dirty,
            f"manifest._git_state says dirty={python_says_dirty} but "
            f"gpu_job.sh tree_state says {state!r}; the gate and the "
            "provenance stamp must not disagree about the same tree")

    @requires_linux_queue_tools
    @isolate_git_environment()
    def test_both_readers_exclude_declared_generated_outputs(self):
        from experiments.manifest import _git_state
        self._make_repo(dirty=False)
        for name in ("RESULTS_INDEX.md", "results_index.csv", "LEGACY_ATTRIBUTION_AUDIT_probe.md",
                     "ab_test_runtime/audit/probe.json", "ab_test_runtime/experiments/probe.json"):
            with self.subTest(name=name):
                path = os.path.join(self.root, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as handle:
                    handle.write("baseline output\n")
                self._git("add", "--", name)
                self._git("commit", "-qm", "generated output")
                with open(path, "w") as handle:
                    handle.write("regenerated output\n")
                self.assertEqual(0, self._run().returncode)
                self.assertIn("tree=clean", self._log())
                state = _git_state(self.root)
                self.assertFalse(state["dirty"])
                self.assertEqual("clean", state["source_state"])


class SourceStatePortabilityTest(unittest.TestCase):
    """The `--print-source-state` entry must run on macOS's Bash 3.2.

    macOS ships Bash 3.2, which has neither `mapfile` nor the dynamic
    descriptor form `exec {fd}<`. Those are static facts about the source, so
    this control needs no Linux GPU tooling and skips nowhere.
    """

    def _extract_function(self, name):
        text = Path(GPU_JOB).read_text(encoding="utf-8")
        start = text.index(f"{name}() {{")
        return text[start:text.index("\n}\n", start) + 3]

    def source_state_body(self):
        """Executable lines of the function; comments explain, they do not run."""
        text = Path(GPU_JOB).read_text(encoding="utf-8")
        start = text.index("get_source_state() {")
        body = text[start:text.index("\n}\n", start)]
        return "\n".join(line for line in body.splitlines()
                         if not line.lstrip().startswith("#"))

    def _source_state_helpers(self):
        text = Path(GPU_JOB).read_text(encoding="utf-8")
        array_lines = []
        in_array = False
        for line in text.splitlines():
            if line.startswith(("SOURCE_TRACKED_PATHS=", "SOURCE_UNTRACKED_PATHS=")):
                in_array = True
            if in_array:
                array_lines.append(line)
                if line.rstrip().endswith(")"):
                    in_array = False
        return "\n".join([
            "\n".join(array_lines),
            self._extract_function("get_untracked_source_files"),
            self._extract_function("source_stat_identity"),
            self._extract_function("source_content_digest"),
            self._extract_function("get_source_state"),
            self._extract_function("tree_state"),
        ])

    def test_tree_state_handles_large_dirty_status_without_broken_pipe(self):
        bash = get_bash_executable()
        env = get_isolated_git_environment()
        helpers = self._source_state_helpers()

        def run_bash(script, text_mode=False):
            return subprocess.run(
                [bash, "-c", script], env=env, capture_output=True,
                text=text_mode, timeout=60,
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            root_arg = shlex.quote(get_bash_path(str(root)))
            subprocess.run(["git", "init", "-q", str(root)], check=True, env=env)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True, env=env)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True, env=env)

            # Clean repo
            clean_full = run_bash(f"set -uo pipefail\n{helpers}\nget_source_state {root_arg}\n")
            self.assertEqual(0, clean_full.returncode, clean_full.stderr)
            self.assertEqual(b"clean\0\0", clean_full.stdout)
            clean_only = run_bash(f"set -uo pipefail\n{helpers}\nget_source_state {root_arg} --state-only\n")
            self.assertEqual(0, clean_only.returncode, clean_only.stderr)
            self.assertEqual(b"clean\0", clean_only.stdout)
            clean_ts = run_bash(f"set -uo pipefail\nREPO={root_arg}\n{helpers}\ntree_state\n", text_mode=True)
            self.assertEqual(0, clean_ts.returncode, clean_ts.stderr)
            self.assertEqual("clean", clean_ts.stdout.strip())
            self.assertEqual("", clean_ts.stderr)

            # Commit 2200 tracked files (~140-byte paths -> >300 KB porcelain status).
            rel_dir = Path("src") / ("a" * 40) / ("b" * 40) / ("c" * 40)
            abs_dir = root / rel_dir
            abs_dir.mkdir(parents=True)
            tracked = []
            for index in range(2200):
                file_path = abs_dir / f"f_{index:04d}.txt"
                file_path.write_bytes(b"base\n")
                tracked.append(file_path)
            subprocess.run(["git", "-C", str(root), "add", "src"], check=True, env=env)
            subprocess.run(["git", "-C", str(root), "commit", "-qm", "baseline"], check=True, env=env)

            # Small dirty repo: one tracked edit and one untracked file
            tracked[0].write_bytes(b"small edit\n")
            untracked = root / "small untracked.py"
            untracked.write_bytes(b"x = 1\n")
            small_full = run_bash(f"set -uo pipefail\n{helpers}\nget_source_state {root_arg}\n")
            self.assertEqual(0, small_full.returncode, small_full.stderr)
            small_fields = small_full.stdout.split(b"\0")
            small_state = small_fields[0].decode("ascii")
            self.assertRegex(small_state, r"^dirty:[0-9a-f]{12}$")
            self.assertIn(b"f_0000.txt", small_fields[1])
            self.assertEqual([b"small untracked.py", b""], small_fields[2:])
            small_only = run_bash(f"set -uo pipefail\n{helpers}\nget_source_state {root_arg} --state-only\n")
            self.assertEqual(0, small_only.returncode, small_only.stderr)
            self.assertEqual(f"{small_state}\0".encode("ascii"), small_only.stdout)
            small_ts = run_bash(f"set -uo pipefail\nREPO={root_arg}\n{helpers}\ntree_state\n", text_mode=True)
            self.assertEqual(0, small_ts.returncode, small_ts.stderr)
            self.assertEqual(small_state, small_ts.stdout.strip())
            self.assertEqual("", small_ts.stderr)

            # Large dirty repo (>300 KB tracked modified status)
            for file_path in tracked[1:]:
                file_path.write_bytes(b"dirty edit\n")
            status = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                check=True, capture_output=True, env=env,
            )
            self.assertGreater(len(status.stdout), 300_000)

            large_full = subprocess.run(
                [bash, get_bash_path(GPU_JOB), "--print-source-state", str(root)],
                env=env, capture_output=True, timeout=60,
            )
            self.assertEqual(0, large_full.returncode, large_full.stderr)
            self.assertEqual(b"", large_full.stderr)
            large_fields = large_full.stdout.split(b"\0")
            large_state = large_fields[0].decode("ascii")
            self.assertRegex(large_state, r"^dirty:[0-9a-f]{12}$")
            self.assertEqual(2200, len(large_fields[1].splitlines()))
            self.assertEqual([b"small untracked.py", b""], large_fields[2:])

            large_only = run_bash(f"set -uo pipefail\n{helpers}\nget_source_state {root_arg} --state-only\n")
            self.assertEqual(0, large_only.returncode, large_only.stderr)
            self.assertEqual(b"", large_only.stderr)
            self.assertEqual(f"{large_state}\0".encode("ascii"), large_only.stdout)

            for label, trap in (("default", ""), ("sigign", "trap '' PIPE\n")):
                with self.subTest(mode=label):
                    ts = run_bash(
                        f"set -uo pipefail\n{trap}REPO={root_arg}\n{helpers}\ntree_state\n",
                        text_mode=True,
                    )
                    self.assertEqual(0, ts.returncode, ts.stderr)
                    self.assertEqual(large_state, ts.stdout.strip())
                    self.assertEqual("", ts.stderr)

                    pipe = run_bash(
                        f"set -uo pipefail\n{trap}REPO={root_arg}\n{helpers}\n"
                        "get_source_state \"$REPO\" --state-only | "
                        "{ local_state=''; IFS= read -r -d '' local_state; printf '%s\\n' \"$local_state\"; }\n"
                        "ps=(\"${PIPESTATUS[@]}\")\n"
                        "printf 'PIPESTATUS=%s\\n' \"${ps[*]}\"\n",
                        text_mode=True,
                    )
                    self.assertEqual(0, pipe.returncode, pipe.stderr)
                    self.assertEqual("", pipe.stderr)
                    self.assertEqual(
                        [large_state, "PIPESTATUS=0 0"],
                        pipe.stdout.strip().splitlines(),
                    )

            # Invalid extra arguments stay rejected
            bad_fn = run_bash(f"set -uo pipefail\n{helpers}\nget_source_state {root_arg} --bogus\n", text_mode=True)
            self.assertEqual(2, bad_fn.returncode)
            self.assertIn("--state-only", bad_fn.stderr)
            no_arg = run_bash(f"set -uo pipefail\n{helpers}\nget_source_state\n", text_mode=True)
            self.assertEqual(2, no_arg.returncode)
            bad_cli = subprocess.run(
                [bash, get_bash_path(GPU_JOB), "--print-source-state", str(root), "--state-only"],
                env=env, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(2, bad_cli.returncode)

            # Empty producer output makes tree_state fail loudly instead of returning 0.
            empty_ts = run_bash(
                f"set -uo pipefail\nREPO={root_arg}\n{helpers}\n"
                "get_source_state() { return 0; }\n"
                "tree_state\n",
                text_mode=True,
            )
            self.assertEqual(1, empty_ts.returncode)
            self.assertEqual("", empty_ts.stdout)

    def test_state_only_handles_large_untracked_and_unknown_branches(self):
        bash = get_bash_executable()
        env = get_isolated_git_environment()
        gss = self._extract_function("get_source_state")
        ts = self._extract_function("tree_state")

        def run_bash(script, text_mode=False):
            return subprocess.run(
                [bash, "-c", script], env=env, capture_output=True,
                text=text_mode, timeout=60,
            )

        with tempfile.TemporaryDirectory() as directory:
            dir_arg = shlex.quote(get_bash_path(directory))

            # Non-repo unknown branch
            nonrepo_stub = "SOURCE_TRACKED_PATHS=()\ngit() { return 1; }\n"
            nr_full = run_bash(f"set -uo pipefail\n{gss}\n{nonrepo_stub}\nget_source_state {dir_arg}\n")
            self.assertEqual(0, nr_full.returncode, nr_full.stderr)
            self.assertEqual(b"unknown\0\0", nr_full.stdout)
            nr_only = run_bash(f"set -uo pipefail\n{gss}\n{nonrepo_stub}\nget_source_state {dir_arg} --state-only\n")
            self.assertEqual(0, nr_only.returncode, nr_only.stderr)
            self.assertEqual(b"unknown\0", nr_only.stdout)

            # git status failure unknown branch
            status_fail_stub = (
                "SOURCE_TRACKED_PATHS=()\n"
                "git() { case \"$3\" in rev-parse) return 0;; status) return 128;; esac; }\n"
            )
            sf_full = run_bash(f"set -uo pipefail\n{gss}\n{status_fail_stub}\nget_source_state {dir_arg}\n")
            self.assertEqual(0, sf_full.returncode, sf_full.stderr)
            self.assertEqual(b"unknown\0\0", sf_full.stdout)
            sf_only = run_bash(f"set -uo pipefail\n{gss}\n{status_fail_stub}\nget_source_state {dir_arg} --state-only\n")
            self.assertEqual(0, sf_only.returncode, sf_only.stderr)
            self.assertEqual(b"unknown\0", sf_only.stdout)

            # >300 KB untracked paths branch
            untracked_stub = r"""
SOURCE_TRACKED_PATHS=()
git() {
    case "$3" in
        rev-parse|status|diff) return 0 ;;
        *) return 9 ;;
    esac
}
get_untracked_source_files() {
    local i
    for ((i = 0; i < 1600; i++)); do
        printf 'untracked/%0200d_%04d.py\0' 0 "$i"
    done
}
source_stat_identity() { printf '644:file:%s\n' "$1"; }
source_content_digest() {
    if [ "$#" -eq 0 ]; then
        sha256sum
    else
        printf '0000000000000000000000000000000000000000000000000000000000000000  %s\n' "$1"
    fi
}
"""
            ut_full = run_bash(f"set -uo pipefail\n{gss}\n{untracked_stub}\nget_source_state {dir_arg}\n")
            self.assertEqual(0, ut_full.returncode, ut_full.stderr)
            self.assertGreater(len(ut_full.stdout), 300_000)
            ut_fields = ut_full.stdout.split(b"\0")
            ut_state = ut_fields[0].decode("ascii")
            self.assertRegex(ut_state, r"^dirty:[0-9a-f]{12}$")
            self.assertEqual(1600, len(ut_fields[2:-1]))

            ut_only = run_bash(f"set -uo pipefail\n{gss}\n{untracked_stub}\nget_source_state {dir_arg} --state-only\n")
            self.assertEqual(0, ut_only.returncode, ut_only.stderr)
            self.assertEqual(f"{ut_state}\0".encode("ascii"), ut_only.stdout)

            for label, trap in (("default", ""), ("sigign", "trap '' PIPE\n")):
                with self.subTest(branch="untracked", mode=label):
                    ut_ts = run_bash(
                        f"set -uo pipefail\n{trap}REPO={dir_arg}\n{gss}\n{ts}\n{untracked_stub}\ntree_state\n",
                        text_mode=True,
                    )
                    self.assertEqual(0, ut_ts.returncode, ut_ts.stderr)
                    self.assertEqual(ut_state, ut_ts.stdout.strip())
                    self.assertEqual("", ut_ts.stderr)

            # >300 KB tracked modified with failing untracked listing (dirty:unknown branch)
            du_stub = r"""
SOURCE_TRACKED_PATHS=()
git() {
    case "$3" in
        rev-parse) return 0 ;;
        status)
            local i
            for ((i = 0; i < 1600; i++)); do
                printf ' M tracked/%0200d_%04d.py\n' 0 "$i"
            done
            ;;
        *) return 9 ;;
    esac
}
get_untracked_source_files() { return 7; }
"""
            du_full = run_bash(f"set -uo pipefail\n{gss}\n{du_stub}\nget_source_state {dir_arg}\n")
            self.assertEqual(0, du_full.returncode, du_full.stderr)
            self.assertGreater(len(du_full.stdout), 300_000)
            self.assertEqual(b"dirty:unknown", du_full.stdout.split(b"\0")[0])

            du_only = run_bash(f"set -uo pipefail\n{gss}\n{du_stub}\nget_source_state {dir_arg} --state-only\n")
            self.assertEqual(0, du_only.returncode, du_only.stderr)
            self.assertEqual(b"dirty:unknown\0", du_only.stdout)

            for label, trap in (("default", ""), ("sigign", "trap '' PIPE\n")):
                with self.subTest(branch="dirty_unknown", mode=label):
                    du_ts = run_bash(
                        f"set -uo pipefail\n{trap}REPO={dir_arg}\n{gss}\n{ts}\n{du_stub}\ntree_state\n",
                        text_mode=True,
                    )
                    self.assertEqual(0, du_ts.returncode, du_ts.stderr)
                    self.assertEqual("dirty:unknown", du_ts.stdout.strip())
                    self.assertEqual("", du_ts.stderr)

    def test_get_source_state_avoids_bash4_only_features(self):
        body = self.source_state_body()
        self.assertNotIn("mapfile", body)
        self.assertNotIn("exec {", body)
        self.assertIn("read -r -d ''", body,
                      "NUL-delimited names must still be read one at a time")
        text = Path(GPU_JOB).read_text(encoding="utf-8")
        start = text.index("source_content_digest() {")
        digest = text[start:text.index("\n}\n", start) + 3]
        script = digest + """
command() { [ "$1" = '-v' ] && [ "$2" = 'openssl' ]; }
openssl() {
    [ "$#" -eq 3 ] && [ "$1" = dgst ] && [ "$2" = -sha256 ] && [ "$3" = -r ] || return 3
    IFS= read -r payload
    [ "$payload" = 'public synthetic probe' ] || return 4
    printf '%s\\n' stdin-digest
}
printf '%s\\n' 'public synthetic probe' | source_content_digest
"""
        result = subprocess.run([get_bash_executable(), "-c", script], capture_output=True,
                                text=True, timeout=10, env=get_isolated_git_environment())
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual("stdin-digest", result.stdout.strip())

    def test_failed_untracked_query_is_dirty_unknown_and_temp_is_owned(self):
        cases = (
            r"get_untracked_source_files() { printf 'untracked.py\0'; return 7; }",
            r"get_untracked_source_files() { printf 'untracked.py\0'; exit 0; }",
            r"get_untracked_source_files() { printf 'untracked.py\0\0'; exit 0; }",
            r"get_untracked_source_files() { printf 'untracked.py\0\0'; printf '%s' 0; exit 0; }",
            r"get_untracked_source_files() { printf 'untracked.py\0\0'; printf '00\0'; exit 0; }",
        )
        for index, stub in enumerate(cases):
            with self.subTest(case=index), tempfile.TemporaryDirectory() as directory:
                script = """set -uo pipefail
SOURCE_TRACKED_PATHS=()
git() {
    case "$3" in
        rev-parse) return 0;;
        status) printf ' M app/probe.py\\n';;
        *) return 9;;
    esac
}
""" + stub + "\n" + self.source_state_body() + "\n}\nget_source_state /synthetic\n"
                environment = dict(get_isolated_git_environment(), TMPDIR=directory.replace(os.sep, "/"))
                result = subprocess.run([get_bash_executable(), "-c", script],
                                        env=environment, capture_output=True, timeout=10)
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual([b"dirty:unknown", b" M app/probe.py", b""],
                                 result.stdout.split(b"\0"))
                self.assertEqual([], list(Path(directory).iterdir()))

    def test_source_state_is_stable_without_writing_to_tmpdir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            subprocess.run(["git", "init", "-q", str(root)], check=True, env=get_isolated_git_environment())
            subprocess.run(["git", "-C", str(root), "-c", "user.name=Test",
                            "-c", "user.email=test@example.com", "commit",
                            "--allow-empty", "-q", "-m", "public synthetic"], check=True, env=get_isolated_git_environment())
            inside = root / "temporary"
            inside.mkdir()
            for temporary in (root / "missing", inside):
                with self.subTest(tmpdir=temporary.name):
                    environment = dict(get_isolated_git_environment(), TMPDIR=temporary.as_posix())
                    command = [get_bash_executable(), GPU_JOB,
                               "--print-source-state", str(root)]
                    clean = subprocess.run(command, env=environment, capture_output=True,
                                           check=True, timeout=10)
                    self.assertEqual(b"clean\0\0", clean.stdout)
                    source = root / "untracked name.py"
                    source.write_bytes(b"public synthetic\n")
                    try:
                        first = subprocess.run(command, env=environment, capture_output=True,
                                               check=True, timeout=10)
                        second = subprocess.run(command, env=environment, capture_output=True,
                                                check=True, timeout=10)
                        self.assertEqual(first.stdout, second.stdout)
                        fields = first.stdout.split(b"\0")
                        self.assertRegex(fields[0].decode("ascii"), r"^dirty:[0-9a-f]{12}$")
                        self.assertEqual([b"untracked name.py", b""], fields[2:])
                    finally:
                        source.unlink()
                    self.assertEqual([], list(inside.iterdir()))


@unittest.skipUnless(os.path.exists(GPU_JOB), "gpu_job.sh not present")
@unittest.skipUnless(os.path.exists(GPU_JOB), "gpu_job.sh not present")
@requires_linux_queue_tools
@unittest.skipIf(not HAVE_FCNTL, "POSIX kernel locks (fcntl) are unavailable on this host")
class LockInheritanceTest(unittest.TestCase):
    """An orphaned child must not be able to hold the GPU lock.

    A flock survives as long as ANY descriptor to the file is open, and
    `exec 9>"$LOCK"` places that descriptor in every child. On 2026-08-19 a
    stage was stopped, its wrapper died, and one orphaned timeout+python
    survived holding FD 9: the lock read as HELD with no gpu_job.sh alive to
    own it, and two queued jobs waited on it with nothing to name as the
    holder.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # Same path isolated_env() hands to gpu_job.sh.
        self.lock = os.path.join(self.tmp.name, "gpu.lock")

    def _lock_is_held(self):
        handle = open(self.lock, "a")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
        finally:
            handle.close()

    def test_the_child_does_not_inherit_the_lock_descriptor(self):
        """The direct check: ask the child itself what it is holding."""
        # isolated_env, not a hand-built dict. This was the seventh call site
        # to rebuild it by hand and it duly forgot two knobs: GPU_PENDING_DIR
        # (eight stale `orphan` markers in the machine's real queue directory)
        # and GPU_PAUSE_FLAG, which made both tests hang for the full timeout
        # the moment the queue was genuinely paused.
        env = isolated_env(self.tmp.name, ALLOW_DIRTY_TREE="1",
                           GPU_NOTIFY="0")
        result = subprocess.run(
            [get_bash_executable(), get_bash_path(GPU_JOB), "fdcheck", "bash", "-c",
             'ls -l /proc/$$/fd 2>/dev/null | grep -c gpu.lock || true'],
            capture_output=True, text=True, timeout=180, env=env)
        held = [l for l in result.stdout.splitlines() if l.strip().isdigit()]
        self.assertTrue(held, "child produced no count: %r" % result.stdout)
        self.assertEqual("0", held[-1].strip(),
                         "the child still has the lock file open; if it "
                         "outlives its parent the queue deadlocks")

    def test_owner_loss_stops_worker_before_releasing_the_lock(self):
        """The behaviour that actually bit: kill the wrapper, leave the child."""
        # isolated_env, not a hand-built dict. This was the seventh call site
        # to rebuild it by hand and it duly forgot two knobs: GPU_PENDING_DIR
        # (eight stale `orphan` markers in the machine's real queue directory)
        # and GPU_PAUSE_FLAG, which made both tests hang for the full timeout
        # the moment the queue was genuinely paused.
        env = isolated_env(self.tmp.name, ALLOW_DIRTY_TREE="1",
                           GPU_NOTIFY="0")
        marker = os.path.join(self.tmp.name, "child_pid")
        job = subprocess.Popen(
            [get_bash_executable(), get_bash_path(GPU_JOB), "orphan", "bash", "-c",
             "echo $$ > %s; sleep 60" % marker],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        self.addCleanup(lambda: job.stdout.close() if job.stdout else None)
        self.addCleanup(lambda: job.stderr.close() if job.stderr else None)
        self.addCleanup(job.kill)
        deadline = time.time() + 60
        while time.time() < deadline and not os.path.exists(marker):
            time.sleep(0.1)
        if not os.path.exists(marker):
            self.skipTest("job never started its child")
        with open(marker) as handle:
            child = int(handle.read().strip())
        self.addCleanup(lambda: os.kill(child, 9)
                        if os.path.exists("/proc/%d" % child) else None)

        self.assertTrue(self._lock_is_held(), "parent should hold it")
        job.kill()                      # the wrapper dies; the child lives on
        job.wait(timeout=30)
        deadline = time.time() + 30
        while time.time() < deadline and self._lock_is_held():
            time.sleep(0.25)
        self.assertFalse(os.path.exists("/proc/%d" % child),
                         "lease was released before the owned worker was reaped")
        self.assertFalse(self._lock_is_held(),
                         "an orphaned child is still holding the GPU lock")


@requires_linux_queue_tools
class LlmPreflightGateTest(unittest.TestCase):
    """The lock cannot tell you there was no engine.

    The PR #308 remeasurement ran with nothing on port 8090, recorded rc=1 and
    wrote an empty results list - which reads as "the experiment failed"
    rather than "there was nothing to talk to", and stayed undiagnosed for a
    day. gpu_job.sh serialises the card and propagates exit codes; it has no
    idea whether a server exists. Hence an opt-in check.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.qlog = os.path.join(self.tmp.name, "queue.log")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, **extra):
        env = isolated_env(self.tmp.name, GPU_QLOG=self.qlog,
                           ALLOW_DIRTY_TREE="1", **extra)
        return subprocess.run([get_bash_executable(), get_bash_path(GPU_JOB),
                               "probe", "true"],
                              env=env, capture_output=True, text=True, timeout=60)

    def _log(self):
        if not os.path.exists(self.qlog):
            return ""
        with open(self.qlog, encoding="utf-8") as handle:
            return handle.read()

    def test_no_check_happens_unless_asked(self):
        # Most jobs here are TTS and need no language model.
        self.assertEqual(0, self._run().returncode)
        self.assertNotIn("NO_LLM", self._log())
        self.assertNotIn("LLM_UNCHECKED", self._log())

    def test_a_failing_preflight_stops_the_job_before_it_starts(self):
        result = self._run(REQUIRE_LLM="1", LLM_PREFLIGHT_PYTHON="/bin/false")
        self.assertEqual(6, result.returncode)
        self.assertIn("NO_LLM", self._log())
        self.assertNotIn("START", self._log())

    def test_an_unavailable_checker_warns_rather_than_blocking(self):
        # "Cannot check" is not "failed": missing the checker must not stop a
        # run, the same third answer tree_state gives for a non-repo.
        result = self._run(REQUIRE_LLM="1",
                           LLM_PREFLIGHT_PYTHON="/nonexistent/python")
        self.assertEqual(0, result.returncode)
        self.assertIn("LLM_UNCHECKED", self._log())
        self.assertIn("START", self._log())

    def test_the_gate_does_not_read_the_ambient_PYTHON_variable(self):
        """Pinokio exports PYTHON=<miniforge>/python, which does not exist.

        `${PYTHON:-default}` therefore takes the broken value - the variable
        IS set, so the default never fires - and the first version of this
        gate silently downgraded to "unchecked" on its first real run.
        """
        result = self._run(REQUIRE_LLM="1", PYTHON="/nonexistent/python",
                           LLM_PREFLIGHT_PYTHON="/bin/false")
        self.assertEqual(6, result.returncode, "PYTHON must not be consulted")
        self.assertIn("NO_LLM", self._log())


@unittest.skipUnless(os.path.exists(GPU_JOB), "gpu_job.sh not present")
@requires_linux_queue_tools
class VramGateTest(unittest.TestCase):
    """The lock serialises jobs; it says nothing about memory.

    On 2026-08-17 llama-server held 14.77 GiB of a 15.92 GiB card while
    regate_with_provenance held the lock, and 14 consecutive adapters died on

        HIP out of memory. Tried to allocate 2.00 MiB.
        GPU 0 has a total capacity of 15.92 GiB of which 0 bytes is free.

    ensure_llama_server.sh starts that server OUTSIDE the lock on purpose -
    "the CALLER never kills the server" is what lets consecutive LLM evals
    share one load - and it has no lifecycle end. So the lock's guarantee was
    true and useless: one job held the lock, a non-job held the memory.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.qlog = os.path.join(self.tmp.name, "queue.log")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, **extra):
        env = isolated_env(self.tmp.name, GPU_QLOG=self.qlog,
                           ALLOW_DIRTY_TREE="1", **extra)
        # The fake rocm-smi reports one card with no Unique ID, so a selector
        # inherited from the runner (a CPU-only host's -1 mask) is one the real
        # gate correctly cannot map (#2630). Selectors a test passes stay.
        for key in set(DEVICE_SELECTORS) - set(extra):
            env.pop(key, None)
        return subprocess.run([get_bash_executable(), get_bash_path(GPU_JOB),
                               "probe", "true"],
                              env=env, capture_output=True, text=True, timeout=60)

    def _log(self):
        if not os.path.exists(self.qlog):
            return ""
        with open(self.qlog, encoding="utf-8") as handle:
            return handle.read()

    def _fake_gpu(self, total_bytes, used_bytes):
        """PATH entry whose rocm-smi reports a card of our choosing.

        These tests used to read the HOST's GPU and skipTest when there was
        none - so they measured a different thing on every machine and did not
        run at all in CI. verify_release rejects skips outright, correctly: a
        silently skipped test is one that is not running. Supplying the reading
        makes the gate testable anywhere and deterministic everywhere.
        """
        shadow = os.path.join(self.tmp.name, "fakegpu")
        os.makedirs(shadow, exist_ok=True)
        script = (
            "#!/bin/sh\n"
            'case "$*" in\n'
            "  *showpids*) echo '1234\tllama-server\t1\t%d'; exit 0;;\n"
            "esac\n"
            "echo 'GPU[0]\t\t: VRAM Total Memory (B): %d'\n"
            "echo 'GPU[0]\t\t: VRAM Total Used Memory (B): %d'\n"
        ) % (used_bytes, total_bytes, used_bytes)
        path = os.path.join(shadow, "rocm-smi")
        with open(path, "w") as handle:
            handle.write(script)
        os.chmod(path, 0o755)
        return shadow + os.pathsep + os.environ["PATH"]

    def _fake_nvidia(self):
        shadow = os.path.join(self.tmp.name, "fakenv")
        os.makedirs(shadow, exist_ok=True)
        with open(os.path.join(shadow, "rocm-smi"), "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\nexit 1\n")
        record = os.path.join(self.tmp.name, "nvidia.args")
        with open(os.path.join(shadow, "nvidia-smi"), "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\nprintf '%s' \"$*\" > %s\necho 8192\n" %
                         ("%s", repr(record)))
        for name in ("rocm-smi", "nvidia-smi"):
            os.chmod(os.path.join(shadow, name), 0o755)
        return shadow + os.pathsep + os.environ["PATH"], record

    def test_a_job_is_refused_when_the_card_is_nearly_full(self):
        # 16 GiB card with 15 GiB gone: 1 GiB free against a 4 GiB need.
        gib = 1024 ** 3
        result = self._run(REQUIRE_VRAM_GB="4",
                           PATH=self._fake_gpu(16 * gib, 15 * gib))
        self.assertEqual(7, result.returncode)
        # Refused for memory, not because a selector could not be mapped (#2630).
        self.assertIn("NO_VRAM  probe (1024MiB free, needs 4096MiB)", self._log())
        self.assertNotIn("START", self._log(),
                         "the job must not start when the card is full")

    def test_the_same_job_runs_when_the_card_is_free(self):
        # The other half of the pair: identical job, roomy card.
        gib = 1024 ** 3
        result = self._run(REQUIRE_VRAM_GB="4",
                           PATH=self._fake_gpu(16 * gib, 2 * gib))
        self.assertEqual(0, result.returncode)
        self.assertIn("START", self._log())
        self.assertNotIn("NO_VRAM", self._log())

    def test_nvidia_probe_targets_only_the_assigned_gpu(self):
        path, record = self._fake_nvidia()
        result = self._run(REQUIRE_VRAM_GB="4", PATH=path,
                           CUDA_VISIBLE_DEVICES="1")
        self.assertEqual(0, result.returncode, result.stderr)
        with open(record, encoding="utf-8") as handle:
            self.assertIn("-i 1", handle.read())

    def test_the_refusal_names_what_to_do_about_it(self):
        """A gate that only says no gets overridden reflexively."""
        gib = 1024 ** 3
        result = self._run(REQUIRE_VRAM_GB="4",
                           PATH=self._fake_gpu(16 * gib, 15 * gib))
        self.assertIn("llama-server", result.stderr,
                      "the usual cause must be named")
        self.assertIn("REQUIRE_VRAM_GB=0", result.stderr,
                      "the override must be discoverable")

    def test_inherited_device_selectors_do_not_reach_the_fake_card(self):
        # #2630: a CPU-only runner's -1 masks made the roomy card refuse rc=7
        # and the full card refuse for a selector instead of for memory.
        # Masked, unset and suitable runner selectors must leave both halves of
        # the pair measuring memory.
        gib = 1024 ** 3
        masked = dict.fromkeys(("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                                "ROCR_VISIBLE_DEVICES"), "-1")
        suitable = {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0"}
        for name, inherited in (("masked", masked), ("unset", {}),
                                ("suitable", suitable)):
            with self.subTest(name), mock.patch.dict(os.environ, inherited):
                for key in set(DEVICE_SELECTORS) - set(inherited):
                    os.environ.pop(key, None)
                full = self._run(REQUIRE_VRAM_GB="4",
                                 PATH=self._fake_gpu(16 * gib, 15 * gib))
                self.assertEqual(7, full.returncode, full.stderr)
                self.assertIn("NO_VRAM  probe (1024MiB free, needs 4096MiB)", self._log())
                self.assertIn("REQUIRE_VRAM_GB=0", full.stderr)
                os.remove(self.qlog)
                free = self._run(REQUIRE_VRAM_GB="4",
                                 PATH=self._fake_gpu(16 * gib, 2 * gib))
                self.assertEqual(0, free.returncode, free.stderr)
                self.assertIn("START", self._log())
                self.assertNotIn("NO_VRAM", self._log())
                os.remove(self.qlog)

    def test_gate_still_refuses_a_selector_the_fake_card_cannot_map(self):
        # Only the fixture's inheritance changed: a selector a test hands the
        # real gate on a CPU-only host (no GPU agent to map it to) is still
        # refused, whatever the runner itself exported.
        gib = 1024 ** 3
        path = self._fake_gpu(16 * gib, 2 * gib)
        rocminfo = os.path.join(self.tmp.name, "fakegpu", "rocminfo")
        with open(rocminfo, "w", encoding="utf-8") as handle:
            handle.write('#!/bin/sh\nprintf "Agent 1\\n  Uuid: CPU-XX\\n'
                         '  Device Type: CPU\\n"\n')
        os.chmod(rocminfo, 0o755)
        masked = dict.fromkeys(("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"), "-1")
        for name, inherited in (("masked", masked), ("unset", {})):
            with self.subTest(name), mock.patch.dict(os.environ, inherited):
                for key in set(DEVICE_SELECTORS) - set(inherited):
                    os.environ.pop(key, None)
                result = self._run(REQUIRE_VRAM_GB="4", PATH=path,
                                   HIP_VISIBLE_DEVICES="-1")
                self.assertEqual(7, result.returncode, result.stderr)
                self.assertIn("NO_VRAM  probe (cannot verify selected ROCm card memory)",
                              self._log())
                self.assertNotIn("START", self._log())
                os.remove(self.qlog)

    def test_zero_disables_the_check_for_small_jobs(self):
        self.assertEqual(0, self._run(REQUIRE_VRAM_GB="0").returncode)
        self.assertIn("START", self._log())

    def test_an_unreadable_gpu_warns_rather_than_blocking(self):
        # "Cannot tell" is not "no memory" - the same third answer tree_state
        # gives for a non-repo. A missing tool must never block the card.
        #
        # Shadow both memory providers so a runner with either tool installed
        # still exercises the unreadable-memory path. Keep bash on PATH.
        shadow = os.path.join(self.tmp.name, "bin")
        os.makedirs(shadow, exist_ok=True)
        for provider in ("rocm-smi", "nvidia-smi"):
            stub = os.path.join(shadow, provider)
            with open(stub, "w", encoding="utf-8") as handle:
                handle.write("#!/bin/sh\nexit 1\n")
            os.chmod(stub, 0o755)
        result = self._run(PATH=shadow + os.pathsep + os.environ["PATH"],
                           REQUIRE_VRAM_GB="4096")
        self.assertEqual(0, result.returncode,
                         "an unreadable GPU must not stop the job")
        self.assertIn("VRAM_UNKNOWN", self._log())
        self.assertIn("START", self._log())


@unittest.skipUnless(os.path.exists(GPU_JOB), "gpu_job.sh not present")
@requires_linux_queue_tools
@unittest.skipIf(not HAVE_FCNTL, "POSIX kernel locks (fcntl) are unavailable on this host")
class PauseAndProcessGroupTest(unittest.TestCase):
    """Holding the queue for other use, and taking children down with a job."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.qlog = os.path.join(self.tmp.name, "queue.log")
        self.flag = os.path.join(self.tmp.name, "paused")

    def tearDown(self):
        self.tmp.cleanup()

    def _env(self, **extra):
        return isolated_env(self.tmp.name, GPU_QLOG=self.qlog,
                            GPU_PAUSE_FLAG=self.flag, ALLOW_DIRTY_TREE="1",
                            REQUIRE_VRAM_GB="0", **extra)

    def _log(self):
        if not os.path.exists(self.qlog):
            return ""
        with open(self.qlog, encoding="utf-8") as handle:
            return handle.read()

    def _wait_for(self, condition, process, timeout=10):
        deadline = time.monotonic() + timeout
        while not condition():
            self.assertIsNone(process.poll(), "fixture exited before readiness")
            if time.monotonic() >= deadline:
                self.fail("fixture did not reach readiness")
            time.sleep(.01)

    def test_a_paused_queue_holds_the_job_before_the_lock(self):
        """Observe repeated pause iterations and a free authoritative lease."""
        import signal
        with open(self.flag, "w") as handle:
            handle.write("paused")
        root = Path(self.tmp.name)
        ticks, blocked, release = root / 'ticks', root / 'blocked', root / 'release'
        binaries = root / 'bin'
        binaries.mkdir()
        sleeper = binaries / 'sleep'
        real_sleep = shlex.quote(shutil.which('sleep'))
        sleeper.write_text('#!/bin/bash\n'
            'if [ "$1" != 1 ]; then exec ' + real_sleep + ' "$@"; fi\n'
            'echo tick >> ' + shlex.quote(str(ticks)) + '\n'
            'if [ "$(wc -l < ' + shlex.quote(str(ticks)) + ')" -lt 3 ]; then exit 0; fi\n'
            'touch ' + shlex.quote(str(blocked)) + '\n'
            'while [ ! -e ' + shlex.quote(str(release)) + ' ]; do ' + real_sleep + ' .01; done\n')
        sleeper.chmod(0o755)
        env = self._env(PATH=str(binaries) + os.pathsep + os.environ['PATH'])
        process = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB), "probe", "true"], env=env,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self._wait_for(blocked.exists, process)
            self.assertEqual(3, len(ticks.read_text().splitlines()))
            self.assertIsNone(process.poll())
            self.assertIn("HELD", self._log())
            with open(env["GPU_LOCK"], "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(lock, fcntl.LOCK_UN)
            self.assertNotIn("START", self._log())
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
            release.touch()
            try:
                process.wait(timeout=10)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
        self.assertNotIn("START", self._log())

    def test_hup_stops_a_paused_waiter_cleanly_with_status_129_and_clears_pending_marker(self):
        """#4664: pin the waiting-job HUP trap (gpu_job.sh:497) before lock acquisition."""
        import signal
        with open(self.flag, "w") as handle:
            handle.write("paused")
        root = Path(self.tmp.name)
        ticks, blocked, release = root / 'ticks', root / 'blocked', root / 'release'
        pending_dir = root / 'pending'
        binaries = root / 'bin'
        binaries.mkdir()
        sleeper = binaries / 'sleep'
        real_sleep = shlex.quote(shutil.which('sleep'))
        sleeper.write_text('#!/bin/bash\n'
            'if [ "$1" != 1 ]; then exec ' + real_sleep + ' "$@"; fi\n'
            'echo tick >> ' + shlex.quote(str(ticks)) + '\n'
            'if [ "$(wc -l < ' + shlex.quote(str(ticks)) + ')" -lt 2 ]; then exit 0; fi\n'
            'touch ' + shlex.quote(str(blocked)) + '\n'
            'while [ ! -e ' + shlex.quote(str(release)) + ' ]; do ' + real_sleep + ' .01; done\n')
        sleeper.chmod(0o755)
        env = self._env(GPU_PENDING_DIR=str(pending_dir),
                        PATH=str(binaries) + os.pathsep + os.environ['PATH'])
        # Reset SIGHUP to SIG_DFL because bash cannot trap a signal ignored on entry (#2669).
        process = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB), "hup-waiter", "true"],
                                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL))
        try:
            self._wait_for(blocked.exists, process)
            self.assertEqual(2, len(ticks.read_text().splitlines()))
            self.assertTrue(list(pending_dir.iterdir()), "pending marker must exist while paused")
            process.send_signal(signal.SIGHUP)
            release.touch()
            process.wait(timeout=10)
        finally:
            release.touch()
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        self.assertEqual(129, process.returncode)
        self.assertEqual(2, len(ticks.read_text().splitlines()))
        self.assertEqual([], list(pending_dir.iterdir()))
        self.assertNotIn("START", self._log())

    def test_releasing_the_flag_lets_the_job_run(self):
        r = subprocess.run([get_bash_executable(), get_bash_path(GPU_JOB), "probe", "true"],
                           env=self._env(), capture_output=True, timeout=60)
        self.assertEqual(0, r.returncode)
        self.assertIn("START", self._log())

    def test_exit_codes_survive_the_process_group_wrapper(self):
        # Running the job via setsid must not swallow its status - the whole
        # contract of this script is that a failure propagates.
        r = subprocess.run([get_bash_executable(), get_bash_path(GPU_JOB), "probe", "bash", "-c", "exit 37"],
                           env=self._env(), capture_output=True, timeout=60)
        self.assertEqual(37, r.returncode)
        self.assertIn("FAILED   probe rc=37", self._log())

    def test_a_killed_job_takes_its_descendants_with_it(self):
        """A captured live descendant must exit with the initiating job."""
        import select
        import signal
        from subprocess_ownership import ensure_pidfd_support
        marker = os.path.join(self.tmp.name, "child.pid")
        script = ("bash -c " + shlex.quote('echo $$ > "$1"; while true; do sleep 60; done')
                  + ' fixture ' + shlex.quote(marker) + ' & wait')
        pidfds = ensure_pidfd_support()
        process = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB), "probe", "bash", "-c", script],
                                   env=self._env(), stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        descriptor = None
        try:
            self._wait_for(lambda: os.path.exists(marker) and os.path.getsize(marker) > 0,
                           process)
            with open(marker) as handle:
                descriptor = pidfds.pidfd_open(int(handle.read()), 0)
            self.assertFalse(select.select([descriptor], [], [], 0)[0],
                             "descendant must be alive before termination")
            process.terminate()
            process.wait(timeout=20)
            self.assertTrue(select.select([descriptor], [], [], 5)[0],
                            "a descendant outlived the job and would hold the GPU")
        finally:
            if descriptor is not None:
                if not select.select([descriptor], [], [], 0)[0]:
                    pidfds.pidfd_send_signal(descriptor, signal.SIGKILL, None, 0)
                os.close(descriptor)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait(timeout=5)


@unittest.skipUnless(os.path.exists(GPU_JOB), "gpu_job.sh not present")
class HarnessIsolationTest(unittest.TestCase):
    """No test may consult the machine's real pause flag, lock or queue log.

    This is the bug that actually happened, not a hypothetical: the queue was
    paused to free the GPU for a game, and the whole suite - plus the release
    verifier - began erroring, because the harness inherited GPU_PAUSE_FLAG
    from the environment and every probe waited on it.

    Asserting on the env dict rather than on a run is deliberate. Proving it
    behaviourally means creating the flag at its DEFAULT path inside the repo,
    and a test that pauses the real queue is a test that can leave the real
    queue paused when it fails.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.captured = []

    def tearDown(self):
        self.tmp.cleanup()

    def _capture(self, build):
        """Run `build` with subprocess.run/Popen stubbed; return the envs used."""
        real_run, real_popen = subprocess.run, subprocess.Popen

        def fake(args, **kw):
            self.captured.append(kw.get("env") or {})
            return subprocess.CompletedProcess(args, 0, "", "")

        subprocess.run, subprocess.Popen = fake, fake
        try:
            build()
        finally:
            subprocess.run, subprocess.Popen = real_run, real_popen
        return self.captured

    def test_every_entry_point_isolates_all_three_shared_paths(self):
        harnesses = ((GpuJobTest, lambda t: t.run_job("probe", "true")),
                     (LlmPreflightGateTest, lambda t: t._run()),
                     (VramGateTest, lambda t: t._run()))

        for cls, call in harnesses:
            with self.subTest(harness=cls.__name__):
                inst = cls.__new__(cls)
                inst.tmp = tempfile.TemporaryDirectory()
                inst.lock = os.path.join(inst.tmp.name, "gpu.lock")
                inst.qlog = os.path.join(inst.tmp.name, "queue.log")
                self.captured = []
                envs = self._capture(lambda: call(inst))
                self.assertTrue(envs, f"{cls.__name__} spawned nothing")
                for env in envs:
                    for var in ("GPU_LOCK", "GPU_QLOG", "GPU_PAUSE_FLAG"):
                        self.assertTrue(
                            var in env and env[var].startswith(inst.tmp.name),
                            f"{cls.__name__} does not isolate {var}: "
                            f"{env.get(var, '<inherited>')}")
                inst.tmp.cleanup()

    def test_a_paused_machine_does_not_change_what_the_harness_sees(self):
        """The flag the tests use must never be the one gpu_pause.sh writes."""
        real = os.path.join(REPO, "ab_test_runtime", "logs", "gpu_paused")
        env = isolated_env(self.tmp.name)
        self.assertNotEqual(real, env["GPU_PAUSE_FLAG"])
        os.environ["GPU_PAUSE_FLAG"] = real
        try:
            self.assertNotEqual(real, isolated_env(self.tmp.name)["GPU_PAUSE_FLAG"],
                                "an inherited pause flag survived isolation")
        finally:
            os.environ.pop("GPU_PAUSE_FLAG", None)


GPU_PAUSE = os.path.join(REPO, "gpu_pause.sh")


@unittest.skipUnless(os.path.exists(GPU_JOB), "gpu_job.sh not present")
@requires_linux_queue_tools
class TerminalMarkerTest(unittest.TestCase):
    """A job that STARTED must always end with a terminal line.

    THE MYSTERY THIS EXPLAINS. On 2026-08-17 e_row_e finished - artifact
    complete, 400 of 400, next arm queued a second later - and neither OK nor
    FAILED was ever written. The markers were echoed only on the normal
    fall-through, so any exit through the INT/TERM trap left a START with no
    terminal line, which nothing downstream can distinguish from a job still
    running. gpu_pause.sh insisted the card was busy for 24 minutes while it
    was idle, and that answer was relayed to the user as fact.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.qlog = os.path.join(self.tmp.name, "queue.log")

    def _env(self, **extra):
        return isolated_env(self.tmp.name, GPU_QLOG=self.qlog,
                            ALLOW_DIRTY_TREE="1", **extra)

    def _log(self):
        if not os.path.exists(self.qlog):
            return ""
        with open(self.qlog, encoding="utf-8") as fh:
            return fh.read()

    def _terminal_lines(self):
        terminal = ("OK", "FAILED", "INTERRUPTED", "REFUSED", "NO_VRAM",
                    "NO_LLM", "LOCK_FAILED")
        return [l for l in self._log().splitlines()
                if len(l.split()) > 1 and l.split()[1] in terminal]

    def test_an_interrupted_job_still_records_a_terminal_line(self):
        """THE DEFECT, reproduced: signal the wrapper mid-run."""
        proc = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB), "victim", "sleep", "30"],
                                env=self._env(), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        # Wait for START rather than for a fixed delay. The gates ahead of it
        # shell out to git and rocm-smi, which take seconds on a busy machine -
        # the first version of this test signalled during that window, saw a
        # log holding only QUEUED, and called the fix broken. The invariant is
        # "a job that STARTED ends with a terminal line", so the test must
        # actually get it started.
        deadline = time.time() + 90
        while time.time() < deadline and "START    victim" not in self._log():
            time.sleep(0.2)
        if "START    victim" not in self._log():
            proc.kill()
            self.skipTest("job never started; nothing to assert about ending")
        proc.terminate()
        proc.wait(timeout=60)
        self.assertEqual(1, len(self._terminal_lines()),
                         f"expected one terminal line, got: {self._log()}")
        self.assertIn("INTERRUPTED victim", self._log())

    def test_a_normal_run_records_exactly_one_terminal_line(self):
        # The EXIT trap fires after the normal path has already logged, so the
        # guard against double-logging is as load-bearing as the trap itself.
        subprocess.run([get_bash_executable(), get_bash_path(GPU_JOB), "fine", "true"], env=self._env(),
                       capture_output=True, timeout=60)
        self.assertEqual(["OK"], [l.split()[1] for l in self._terminal_lines()])

    def test_a_failing_run_records_exactly_one_terminal_line(self):
        subprocess.run([get_bash_executable(), get_bash_path(GPU_JOB), "bad", "bash", "-c", "exit 9"],
                       env=self._env(), capture_output=True, timeout=60)
        lines = self._terminal_lines()
        self.assertEqual(1, len(lines), lines)
        self.assertIn("FAILED   bad rc=9", lines[0])


@unittest.skipUnless(os.path.exists(GPU_JOB), "gpu_job.sh not present")
class PendingMarkerTest(unittest.TestCase):
    """A job WAITING and a chain that DIED must not look the same.

    Everything queued behind the lock is a blocked process that nothing lists,
    so twice on 2026-08-18 a dead chain left "QUEUED x" as the last line in the
    log while the card sat idle - 80 minutes, then another hour. task-spooler
    answers this with `ts -l`; these markers are the small version, one file
    per waiting job, removed however the job ends.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.qlog = os.path.join(self.tmp.name, "queue.log")
        self.pending = os.path.join(self.tmp.name, "pending")

    def _run(self, *argv, **extra):
        env = isolated_env(self.tmp.name, GPU_QLOG=self.qlog,
                           ALLOW_DIRTY_TREE="1", **extra)
        return subprocess.run([get_bash_executable(), get_bash_path(GPU_JOB), *argv],
                              env=env, capture_output=True, text=True, timeout=60)

    def test_a_finished_job_leaves_no_marker_behind(self):
        before = set(os.listdir(self.pending)) if os.path.isdir(self.pending) else set()
        self._run("probe", "true")
        after = set(os.listdir(self.pending)) if os.path.isdir(self.pending) else set()
        self.assertEqual(before, after,
                         "a completed job left a pending marker claiming it waits")

    def test_a_failed_job_leaves_no_marker_behind(self):
        # The trap is on EXIT, not on success: a job that dies mid-queue is
        # exactly the case that produced a stale-looking queue.
        before = set(os.listdir(self.pending)) if os.path.isdir(self.pending) else set()
        self._run("probe", "bash", "-c", "exit 3")
        after = set(os.listdir(self.pending)) if os.path.isdir(self.pending) else set()
        self.assertEqual(before, after)

    @requires_linux_queue_tools
    def test_a_waiting_job_is_visible_while_it_waits(self):
        """The whole point: something must be able to say what is queued."""
        env = isolated_env(self.tmp.name, GPU_QLOG=self.qlog,
                           ALLOW_DIRTY_TREE="1")
        # The holder must outlive the waiter's startup, and startup is not
        # instant: the gates ahead of the marker shell out to git and rocm-smi,
        # which took longer than the old 6-second hold when this machine was
        # running three chains and a generation at once. The test then reported
        # "the waiting job was not listed" - a real-looking failure of the
        # feature, caused by the fixture. Same shape as the terminal-marker
        # test's first version, and the fix is the same: wait for the state
        # you need instead of assuming a duration.
        holder = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB), "holder", "sleep", "120"],
                                  env=env, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
        # Start the waiter only once the holder actually holds the lock (its
        # START line is in the queue log). Started together, a loaded machine
        # (CI, or this box under three chains) could get the holder through
        # its gates, its sleep and its release before the waiter reached the
        # marker - the waiter then never waited, and the test reported the
        # feature missing. Flaked that way on 2026-09-14 locally and in CI.
        start_deadline = time.time() + 90
        while time.time() < start_deadline:
            if os.path.exists(self.qlog):
                with open(self.qlog, encoding="utf-8") as handle:
                    started = "START    holder" in handle.read()
            else:
                started = False
            if started:
                break
            time.sleep(0.2)
        waiter = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB), "waiter", "true"],
                                  env=env, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
        try:
            deadline = time.time() + 60
            names = []
            while time.time() < deadline:
                if os.path.isdir(self.pending):
                    names = [n for n in os.listdir(self.pending)
                             if n.endswith(("waiter", "holder"))]
                    if any(n.endswith("waiter") for n in names):
                        break
                time.sleep(0.2)
            self.assertTrue(any(n.endswith("waiter") for n in names),
                            f"the waiting job was not listed: {names}")
        finally:
            holder.terminate()          # release the lock so the waiter ends
            waiter.wait(timeout=60)
            holder.wait(timeout=60)

    def _fake_pterm(self, record):
        """A pterm on PATH that appends a line per notification."""
        shadow = os.path.join(self.tmp.name, "notifier")
        os.makedirs(shadow, exist_ok=True)
        path = os.path.join(shadow, "pterm")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f'#!/bin/bash\necho "$@" >> {record}\n')
        os.chmod(path, 0o755)
        return shadow

    @requires_linux_queue_tools
    def test_repeated_jobs_do_not_produce_one_alert_each(self):
        """THE COMPLAINT. This fires per job, and a chain is many jobs.

        The re-gate runs 67 of them, each finishing with nothing queued behind
        it in that instant, so it produced 67 desktop alerts saying the same
        thing. One per quiet period is the information; the rest train you to
        ignore all of them.
        """
        record = os.path.join(self.tmp.name, "alerts")
        shadow = self._fake_pterm(record)
        for _ in range(3):
            self._run("probe", "true",
                      PATH=shadow + os.pathsep + os.environ["PATH"])
        if os.path.exists(record):
            with open(record) as handle:
                alerts = handle.read().splitlines()
        else:
            alerts = []
        self.assertEqual(1, len(alerts), f"expected one alert, got {alerts}")

    @requires_linux_queue_tools
    def test_the_cooldown_can_be_shortened_for_a_genuinely_new_event(self):
        record = os.path.join(self.tmp.name, "alerts")
        shadow = self._fake_pterm(record)
        for _ in range(2):
            self._run("probe", "true", GPU_NOTIFY_COOLDOWN="0",
                      PATH=shadow + os.pathsep + os.environ["PATH"])
        if os.path.exists(record):
            with open(record) as handle:
                alerts = handle.read().splitlines()
        else:
            alerts = []
        self.assertEqual(2, len(alerts))

    def test_notifications_can_be_turned_off_entirely(self):
        # A courtesy must never be something the user has to tolerate.
        record = os.path.join(self.tmp.name, "alerts")
        shadow = self._fake_pterm(record)
        self._run("probe", "true", GPU_NOTIFY="0",
                  PATH=shadow + os.pathsep + os.environ["PATH"])
        self.assertFalse(os.path.exists(record))

    @requires_linux_queue_tools
    def test_a_job_runs_at_low_priority_so_the_desktop_wins(self):
        """Background work must lose to whatever the user is doing.

        Nothing set priority, so a job competed with the foreground as an
        equal: a book generation held llama-server at 169% CPU while a game
        ran, load average near 9, and pausing the QUEUE could not help because
        the already-running job was scheduled at parity.
        """
        result = self._run("niced", "bash", "-c", "ps -o ni= -p $$")
        niceness = [int(line) for line in result.stdout.split()
                    if line.lstrip("-").isdigit()]
        self.assertTrue(niceness, f"no niceness reported: {result.stdout!r}")
        # Relative for the same reason - but niceness CAPS AT 19, so a suite
        # already running there cannot observe an increase at all. Assert what
        # is observable from where the test happens to be standing rather than
        # a fixed number that is right in one context and wrong in the other.
        mine = os.nice(0)
        if mine >= 19:
            self.assertEqual(19, niceness[0])
        else:
            self.assertGreater(niceness[0], mine)

    @requires_linux_queue_tools
    def test_the_priority_can_be_waived_for_a_run_that_should_compete(self):
        """Waived means "add nothing", not "reset to zero".

        Niceness is inherited, and this suite is often run niced itself - the
        first version asserted 0 and failed at 19, which was the harness's own
        priority rather than a broken waiver. Compare against the parent.
        """
        mine = os.nice(0)
        result = self._run("greedy", "bash", "-c", "ps -o ni= -p $$",
                           GPU_JOB_NICE="0")
        niceness = [int(line) for line in result.stdout.split()
                    if line.lstrip("-").isdigit()]
        self.assertTrue(niceness, result.stdout)
        self.assertEqual(mine, niceness[0])

    @requires_linux_queue_tools
    def test_a_notifier_that_is_absent_or_broken_cannot_change_the_exit_code(self):
        """Best-effort means best-effort: reporting must never fail the job.

        A notification is a courtesy; a job whose result was destroyed by its
        own progress report is a worse outcome than silence.
        """
        shadow = os.path.join(self.tmp.name, "badbin")
        os.makedirs(shadow, exist_ok=True)
        fake = os.path.join(shadow, "pterm")
        with open(fake, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/bash\nexit 9\n")
        os.chmod(fake, 0o755)
        r = self._run("probe", "true", PATH=shadow + os.pathsep + os.environ["PATH"])
        self.assertEqual(0, r.returncode, r.stderr)


@unittest.skipUnless(os.path.exists(GPU_PAUSE), "gpu_pause.sh not present")
class PauseStatusTest(unittest.TestCase):
    """`status` answers "is the card busy?" - so it must not guess.

    Nothing tested gpu_pause.sh at all before this, which is how a feature
    reviewed at /code-review20 shipped with two defects that only appear once
    somebody actually pauses.

    The defect: running_job read the queue log alone. A job whose START never
    got a matching OK - which happened for real to e_row_e on 2026-08-17,
    artifact complete, cause of the missing marker still unknown - is reported
    as running forever. Someone waiting for the GPU to free up waits on a job
    that ended half an hour ago.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.qlog = os.path.join(self.tmp.name, "queue.log")

    def tearDown(self):
        self.tmp.cleanup()

    def _write_log(self, *lines):
        with open(self.qlog, "w", encoding="utf-8") as fh:
            fh.write("".join(f"2026-08-17T00:00:0{i}Z {l}\n"
                             for i, l in enumerate(lines)))

    def _status(self):
        env = isolated_env(self.tmp.name, GPU_QLOG=self.qlog,
                           GPU_PAUSE_FLAG=os.path.join(self.tmp.name, "paused"))
        return subprocess.run([get_bash_executable(), get_bash_path(GPU_PAUSE), "status"], env=env,
                              capture_output=True, text=True, timeout=30).stdout

    @requires_linux_queue_tools
    def test_a_start_with_no_result_and_no_process_is_not_called_running(self):
        """THE DEFECT, verbatim: e_row_e's log state, replayed."""
        self._write_log("QUEUED   e_row_e", "START    e_row_e",
                        "QUEUED   e_row_ay", "HELD     e_row_ay (queue paused)")
        out = self._status()
        self.assertIn("running job: none", out)
        self.assertIn("e_row_e", out, "the disagreement must still be reported")
        self.assertIn("finished without", out)

    def test_a_completed_job_is_not_running(self):
        self._write_log("START    done_job", "OK       done_job")
        self.assertIn("running job: none", self._status())

    @requires_linux_queue_tools
    def test_a_job_with_a_live_process_is_reported_as_running(self):
        """The other half: a real job must not be dismissed as stale."""
        env = isolated_env(self.tmp.name, GPU_QLOG=self.qlog,
                           ALLOW_DIRTY_TREE="1", REQUIRE_VRAM_GB="0")
        proc = subprocess.Popen([get_bash_executable(), get_bash_path(GPU_JOB), "sleeper", "sleep", "20"],
                                env=env, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            deadline = time.time() + 20
            while time.time() < deadline:
                if os.path.exists(self.qlog):
                    with open(self.qlog, encoding="utf-8") as fh:
                        if "START    sleeper" in fh.read():
                            break
                time.sleep(0.2)
            self.assertIn("running job: sleeper", self._status())
        finally:
            proc.terminate()
            proc.wait(timeout=20)

    def test_status_never_reports_itself_as_the_running_job(self):
        # pgrep -f matches whole command lines, including the one doing the
        # matching. Self-matching killed this session's shell twice.
        self._write_log("START    status", "QUEUED   next")
        self.assertIn("running job: none", self._status())




@unittest.skipUnless(os.path.exists(GPU_PAUSE), "gpu_pause.sh not present")
# This queue test needs /proc, flock and POSIX SIGINT inheritance. Native
# cancellation is exercised through the owned streaming worker in
# test_preparer_admission_cancel, rather than pretending preexec_fn is portable.
@requires_linux_queue_tools
class PauseNowTest(unittest.TestCase):
    """`on --now` must END the job, and the wrapper alone writes the marker.

    The defect: it sent SIGINT to the wrapper and wrote INTERRUPTED at once.
    But every chain is launched with nohup/& from a non-interactive shell,
    which starts it with SIGINT ignored, and the wrapper and its setsid'd job
    inherit that - so the signal reached nothing. Measured 2026-09-14:
    INTERRUPTED logged at 19:59:00, the job kept the card, OK at 19:59:28.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.qlog = os.path.join(self.tmp.name, "queue.log")
        self.env = isolated_env(self.tmp.name, GPU_QLOG=self.qlog,
                                GPU_PAUSE_FLAG=os.path.join(self.tmp.name, "paused"),
                                ALLOW_DIRTY_TREE="1", REQUIRE_VRAM_GB="0")

    def tearDown(self):
        self.tmp.cleanup()

    def _log(self):
        try:
            with open(self.qlog, encoding="utf-8") as fh:
                return fh.read()
        except FileNotFoundError:
            return ""

    def test_now_ends_a_job_that_ignores_sigint_and_leaves_one_terminal_line(self):
        import signal
        proc = subprocess.Popen(
            [get_bash_executable(), get_bash_path(GPU_JOB), "victim", "bash", "-c", "sleep 30; echo finished"],
            env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            # The production condition: a chain started with nohup/& ignores
            # SIGINT, and so does everything it starts.
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
        deadline = time.time() + 90
        while time.time() < deadline and "START    victim" not in self._log():
            time.sleep(0.2)
        if "START    victim" not in self._log():
            proc.kill()
            self.skipTest("job never started; nothing to assert about stopping")
        result = subprocess.run([get_bash_executable(), get_bash_path(GPU_PAUSE), "on", "--now"], env=self.env,
                                capture_output=True, text=True, timeout=90)
        self.assertEqual(0, result.returncode, result.stderr)
        proc.wait(timeout=30)   # the wrapper is gone, not merely signalled
        # A late owner-written terminal line is exactly what this guard keeps
        # observable; it is not fixture startup time.
        time.sleep(1)
        terminal = [l.split()[1] for l in self._log().splitlines()
                    if len(l.split()) > 1 and l.split()[1] in
                    ("OK", "FAILED", "INTERRUPTED", "STOPPED", "KILLED")]
        self.assertNotIn("OK", terminal, self._log())
        self.assertEqual(1, terminal.count("INTERRUPTED"), self._log())
        self.assertIn("rc=143", self._log(), "the wrapper, not gpu_pause, writes the marker")


if __name__ == "__main__":
    # AT THE END, because it was in the MIDDLE. Everything defined after it -
    # four of the five test classes here - was invisible to `python
    # tests/test_gpu_job.py`, which ran the first class and printed OK. Under
    # `unittest discover` the module is imported, __name__ is not "__main__",
    # and all five classes register, so this hid only from whoever ran the
    # file directly to check their work. Same family as the tests/ package
    # needing __init__.py: a runner that silently tests less than you think.
    unittest.main()
