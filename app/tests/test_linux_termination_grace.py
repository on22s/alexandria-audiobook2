"""#1116: an explicit termination_grace is honoured on Linux.

WHAT THIS VERIFIES, with real processes on Linux. start_owned_subprocess used
to drop termination_grace before launching the owner, so a graceful stop never
escalated however long the work ignored TERM. Now: with an explicit grace, a
TERM-ignoring child is escalated to KILL after the grace, both for TERM sent
through the control channel and for TERM on disconnect; with no grace the
cooperative behaviour is unchanged (TERM alone never escalates); invalid
graces are refused before anything starts.
"""
import concurrent.futures
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import subprocess_ownership as ownership

IGNORE_TERM = [sys.executable, "-c",
               "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
               "print('ready', flush=True); time.sleep(60)"]


def start(**kwargs):
    process = ownership.start_owned_subprocess(IGNORE_TERM, stdout=subprocess.PIPE, **kwargs)
    assert process.stdout.readline().strip() == b"ready"
    return process


def stopped_within(process, seconds):
    try:
        process.wait(timeout=seconds)
        return True
    except subprocess.TimeoutExpired:
        return False


def wait_until(predicate, timeout=5.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def pid_is_live(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return fields[0] not in (b"Z", b"X", b"x")


def cleanup_pid(pid):
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def cleanup_owned_process(process, *extra_pids):
    if process.poll() is None:
        try:
            ownership.send_subprocess_signal(process, signal.SIGKILL)
        except OSError:
            pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
            process.wait(timeout=5)
        except OSError:
            pass
    for pid in extra_pids:
        if pid is not None:
            cleanup_pid(pid)
    control = getattr(process, "_alexandria_control", None)
    if control is not None:
        try:
            control.close()
        except OSError:
            pass
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


@unittest.skipUnless(sys.platform == "linux", "Linux subprocess owner")
class LinuxTerminationGraceTest(unittest.TestCase):
    def cleanup(self, process):
        self.addCleanup(lambda: process.poll() is None and (
            ownership.send_subprocess_signal(process, signal.SIGKILL), process.wait(10)))
        self.addCleanup(process.stdout.close)

    def test_explicit_grace_escalates_a_term_ignoring_child(self):
        process = start(termination_grace=0.5)
        self.cleanup(process)
        started = time.monotonic()
        ownership.send_subprocess_signal(process, signal.SIGTERM)
        self.assertTrue(stopped_within(process, 10), "TERM was never escalated")
        self.assertGreaterEqual(time.monotonic() - started, 0.4)  # waited for the grace first

    def test_omitted_grace_keeps_cooperative_term(self):
        process = start()
        self.cleanup(process)
        ownership.send_subprocess_signal(process, signal.SIGTERM)
        self.assertFalse(stopped_within(process, 2), "TERM escalated without an explicit grace")

    def test_explicit_grace_applies_to_term_on_disconnect(self):
        process = start(termination_grace=0.5, disconnect_signal=signal.SIGTERM)
        self.cleanup(process)
        process._alexandria_control.close()
        self.assertTrue(stopped_within(process, 10), "disconnect TERM was never escalated")

    def test_invalid_grace_is_refused_before_launch(self):
        with patch.object(ownership.subprocess, "Popen") as popen:
            for grace in (-1, float("inf"), float("nan"), True, "5"):
                with self.subTest(grace=grace), self.assertRaises(ValueError):
                    ownership.start_owned_subprocess(["true"], termination_grace=grace)
        popen.assert_not_called()

    def test_non_utf8_comm_name_with_parentheses_does_not_break_proc_stat_or_stop(self):
        """#4059: arbitrary non-UTF-8 Linux comm bytes never raise UnicodeDecodeError."""
        code = (
            "import ctypes, os, sys, time; "
            "libc = ctypes.CDLL(None, use_errno=True); "
            "assert libc.prctl(15, b'bad\\xff) (x\\x00', 0, 0, 0) == 0; "
            "print(os.getpid(), flush=True); "
            "time.sleep(60)"
        )
        process = ownership.start_owned_subprocess(
            [sys.executable, "-c", code],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        worker_pid = None
        self.addCleanup(lambda: cleanup_owned_process(process, worker_pid))
        worker_pid = int(process.stdout.readline())
        raw_stat = Path(f"/proc/{worker_pid}/stat").read_bytes()
        self.assertIn(b"\xff", raw_stat)

        ppid, birth = ownership.get_process_record(worker_pid)
        self.assertEqual(process.pid, ppid)
        self.assertEqual(birth, ownership.get_process_identity(worker_pid))
        self.assertEqual((worker_pid, birth), process._alexandria_worker_group)

        ownership.stop_owned_subprocess(process, timeout=2)
        self.assertFalse(ownership.is_subprocess_tree_running(process))
        self.assertFalse(pid_is_live(worker_pid))

    def test_non_utf8_comm_in_descendant_does_not_crash_owner_exceptional_cleanup(self):
        """#4059: ensure_owned_descendants_stopped reaps a non-UTF-8 comm child under LC_ALL=C."""
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "nonutf8.pid"
            child_code = (
                "import ctypes, os, pathlib, sys, time; "
                "libc = ctypes.CDLL(None, use_errno=True); "
                "assert libc.prctl(15, b'bad\\xff) (z\\x00', 0, 0, 0) == 0; "
                "p = pathlib.Path(sys.argv[1]); tmp = p.with_suffix('.tmp'); "
                "tmp.write_text(str(os.getpid()), encoding='utf-8'); os.replace(tmp, p); "
                "time.sleep(60)"
            )
            owner_code = (
                "import pathlib, socket, sys, time\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "import subprocess_ownership as own\n"
                "real_select = own.select.select\n"
                "pid_path = pathlib.Path(sys.argv[3])\n"
                "def trigger_cleanup(r, w, e, t):\n"
                "    if r:\n"
                "        deadline = time.monotonic() + 5\n"
                "        while not pid_path.exists() and time.monotonic() < deadline:\n"
                "            time.sleep(0.01)\n"
                "        raise RuntimeError('trigger exceptional cleanup')\n"
                "    return real_select(r, w, e, t)\n"
                "own.select.select = trigger_cleanup\n"
                "with socket.socket(fileno=int(sys.argv[2])) as ch:\n"
                "    try:\n"
                "        own.run_owned_command(ch, [sys.executable, '-c', sys.argv[4], str(pid_path)])\n"
                "    except RuntimeError as err:\n"
                "        assert str(err) == 'trigger exceptional cleanup'\n"
                "        sys.exit(29)\n"
            )
            control, child_control = socket.socketpair()
            env = {**os.environ, "LC_ALL": "C", "LANG": "C"}
            owner_proc = subprocess.Popen(
                [
                    sys.executable, "-c", owner_code,
                    str(Path(ownership.__file__).resolve().parent),
                    str(child_control.fileno()), str(pid_path), child_code,
                ],
                pass_fds=(child_control.fileno(),),
                start_new_session=True,
                env=env,
                stderr=subprocess.PIPE,
            )
            child_control.close()
            child_pid = None

            def teardown():
                control.close()
                if owner_proc.poll() is None:
                    owner_proc.kill()
                try:
                    owner_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                owner_proc.stderr.close()
                if child_pid is not None:
                    cleanup_pid(child_pid)

            self.addCleanup(teardown)
            self.assertEqual(29, owner_proc.wait(timeout=10), owner_proc.stderr.read().decode("utf-8", "replace"))
            self.assertTrue(pid_path.exists())
            child_pid = int(pid_path.read_text(encoding="utf-8"))
            self.assertFalse(pid_is_live(child_pid), "ensure_owned_descendants_stopped leaked non-UTF-8 child")

    def test_external_sigkill_to_owner_still_tracks_and_stops_worker(self):
        """#4005: exact repro — external SIGKILL to owner does not orphan the worker."""
        code = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
        process = ownership.start_owned_subprocess(
            [sys.executable, "-c", code],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        worker_pid = None
        self.addCleanup(lambda: cleanup_owned_process(process, worker_pid))
        worker_pid = int(process.stdout.readline())
        self.assertEqual(worker_pid, process._alexandria_worker_group[0])

        os.kill(process.pid, signal.SIGKILL)
        self.assertEqual(-signal.SIGKILL, process.wait(timeout=5))

        self.assertTrue(ownership.is_subprocess_tree_running(process))
        ownership.stop_owned_subprocess(process, timeout=2)
        self.assertFalse(ownership.is_subprocess_tree_running(process))
        self.assertFalse(pid_is_live(worker_pid))

        def is_reaped():
            try:
                os.kill(worker_pid, 0)
                return False
            except ProcessLookupError:
                return True

        self.assertTrue(wait_until(is_reaped, timeout=5.0), "killed worker lingered as a zombie")
        with self.assertRaises(ProcessLookupError):
            os.kill(worker_pid, 0)

    def test_external_sigkill_to_owner_without_prior_wait_and_direct_signal(self):
        """#4005: stop and direct send_subprocess_signal work even before caller calls wait()."""
        code = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
        process = ownership.start_owned_subprocess(
            [sys.executable, "-c", code],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        worker_pid = None
        self.addCleanup(lambda: cleanup_owned_process(process, worker_pid))
        worker_pid = int(process.stdout.readline())

        os.kill(process.pid, signal.SIGKILL)
        # Wait until kernel marks owner reapable, without calling process.wait().
        self.assertTrue(wait_until(lambda: not pid_is_live(process.pid)))
        self.assertIsNone(process.returncode)

        self.assertTrue(ownership.is_subprocess_tree_running(process))
        ownership.send_subprocess_signal(process, signal.SIGTERM)
        self.assertTrue(wait_until(lambda: not pid_is_live(worker_pid)))
        self.assertFalse(ownership.is_subprocess_tree_running(process))

    def test_external_sigkill_to_owner_stops_reparented_same_pgrp_grandchild(self):
        """#4005: reparented same-PGID grandchild whose parent exited is still stopped."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grand_pid_path = root / "reparented_grand.pid"
            grand_ready = root / "reparented_grand.ready"
            mid_done = root / "mid.done"
            grand_code = (
                "import os, pathlib, signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8'); "
                "pathlib.Path(sys.argv[2]).write_text('ready', encoding='utf-8'); "
                "time.sleep(60)"
            )
            mid_code = (
                "import pathlib, subprocess, sys, time\n"
                "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3]])\n"
                "deadline = time.monotonic() + 5\n"
                "while not pathlib.Path(sys.argv[3]).exists() and time.monotonic() < deadline:\n"
                "    time.sleep(0.01)\n"
            )
            worker_code = (
                "import os, pathlib, subprocess, sys, time; "
                "mid = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]]); "
                "mid.wait(); "
                "pathlib.Path(sys.argv[5]).write_text('done', encoding='utf-8'); "
                "print(os.getpid(), flush=True); "
                "time.sleep(60)"
            )
            process = ownership.start_owned_subprocess(
                [
                    sys.executable, "-c", worker_code,
                    mid_code, grand_code, str(grand_pid_path), str(grand_ready), str(mid_done),
                ],
                start_new_session=True,
                stdout=subprocess.PIPE,
            )
            worker_pid = grand_pid = None
            self.addCleanup(lambda: cleanup_owned_process(process, worker_pid, grand_pid))
            worker_pid = int(process.stdout.readline())
            self.assertTrue(wait_until(lambda: mid_done.exists() and grand_ready.exists()))
            grand_pid = int(grand_pid_path.read_text(encoding="utf-8"))

            os.kill(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
            # Confirm grandchild was reparented away from worker while staying in worker's PGID.
            _state, grand_ppid, grand_pgrp, _birth = ownership._get_process_stat(grand_pid)
            self.assertNotEqual(worker_pid, grand_ppid)
            self.assertEqual(worker_pid, grand_pgrp)

            self.assertTrue(ownership.is_subprocess_tree_running(process))
            ownership.stop_owned_subprocess(process, timeout=0.3)
            self.assertFalse(ownership.is_subprocess_tree_running(process))
            self.assertFalse(pid_is_live(worker_pid))
            self.assertFalse(pid_is_live(grand_pid))

    def test_external_sigkill_to_owner_stops_post_leader_reparented_same_pgrp_grandchild(self):
        """#4005: same-PGID grandchild reparented after leader exit is still discovered and stopped."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grand_pid_path = root / "grand.pid"
            grand_ready = root / "grand.ready"
            trigger = root / "trigger"
            gg_pid_path = root / "gg.pid"
            gg_ready = root / "gg.ready"
            gg_code = (
                "import os, pathlib, signal, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()), encoding='utf-8')\n"
                "pathlib.Path(sys.argv[2]).write_text('ready', encoding='utf-8')\n"
                "time.sleep(60)\n"
            )
            mid_code = (
                "import pathlib, subprocess, sys, time\n"
                "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3]])\n"
                "deadline = time.monotonic() + 5\n"
                "while not pathlib.Path(sys.argv[3]).exists() and time.monotonic() < deadline:\n"
                "    time.sleep(0.01)\n"
            )
            grand_code = (
                "import pathlib, signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "pathlib.Path(sys.argv[1]).write_text('ready', encoding='utf-8')\n"
                "deadline = time.monotonic() + 10\n"
                "while not pathlib.Path(sys.argv[2]).exists() and time.monotonic() < deadline:\n"
                "    time.sleep(0.01)\n"
                "mid = subprocess.Popen([sys.executable, '-c', sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]])\n"
                "mid.wait()\n"
                "time.sleep(60)\n"
            )
            worker_code = (
                "import os, pathlib, subprocess, sys, time\n"
                "grand = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3], "
                "sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]])\n"
                "pathlib.Path(sys.argv[8]).write_text(str(grand.pid), encoding='utf-8')\n"
                "print(os.getpid(), flush=True)\n"
                "time.sleep(60)\n"
            )
            process = ownership.start_owned_subprocess(
                [
                    sys.executable, "-c", worker_code, grand_code,
                    str(grand_ready), str(trigger), mid_code, gg_code,
                    str(gg_pid_path), str(gg_ready), str(grand_pid_path),
                ],
                start_new_session=True,
                stdout=subprocess.PIPE,
            )
            worker_pid = grand_pid = gg_pid = None
            self.addCleanup(lambda: cleanup_owned_process(process, worker_pid, grand_pid, gg_pid))
            worker_pid = int(process.stdout.readline())
            self.assertTrue(wait_until(grand_ready.exists))
            grand_pid = int(grand_pid_path.read_text(encoding="utf-8"))

            os.kill(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
            self.assertTrue(ownership.is_subprocess_tree_running(process))
            ownership.send_subprocess_signal(process, signal.SIGTERM)
            self.assertTrue(wait_until(lambda: not pid_is_live(worker_pid)))
            trigger.write_text("go", encoding="utf-8")
            self.assertTrue(wait_until(gg_ready.exists))
            gg_pid = int(gg_pid_path.read_text(encoding="utf-8"))
            self.assertTrue(wait_until(lambda: ownership._get_process_stat(gg_pid)[1] != grand_pid))
            self.assertEqual(worker_pid, ownership._get_process_stat(gg_pid)[2])

            ownership.stop_owned_subprocess(process, timeout=0.3)
            self.assertFalse(ownership.is_subprocess_tree_running(process))
            self.assertFalse(pid_is_live(grand_pid))
            self.assertFalse(pid_is_live(gg_pid))

    def test_external_sigkill_to_owner_stops_term_ignoring_worker_and_grandchildren(self):
        """#4005: orphaned TERM-ignoring worker, same-group grandchild, and detached grandchild."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            grand_pid_path = root / "grand.pid"
            detached_pid_path = root / "detached.pid"
            grand_ready = root / "grand.ready"
            detached_ready = root / "detached.ready"
            grand_code = (
                "import pathlib, signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "pathlib.Path(sys.argv[1]).write_text('ready', encoding='utf-8'); "
                "time.sleep(60)"
            )
            worker_code = (
                "import os, pathlib, subprocess, sys, time; "
                "g = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
                "d = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[3]], "
                "start_new_session=True); "
                "pathlib.Path(sys.argv[4]).write_text(str(g.pid), encoding='utf-8'); "
                "pathlib.Path(sys.argv[5]).write_text(str(d.pid), encoding='utf-8'); "
                "print(os.getpid(), flush=True); "
                "time.sleep(60)"
            )
            process = ownership.start_owned_subprocess(
                [
                    sys.executable, "-c", worker_code, grand_code,
                    str(grand_ready), str(detached_ready),
                    str(grand_pid_path), str(detached_pid_path),
                ],
                start_new_session=True,
                stdout=subprocess.PIPE,
            )
            worker_pid = grand_pid = detached_pid = None
            self.addCleanup(lambda: cleanup_owned_process(process, worker_pid, grand_pid, detached_pid))
            worker_pid = int(process.stdout.readline())
            self.assertTrue(wait_until(lambda: grand_ready.exists() and detached_ready.exists()))
            grand_pid = int(grand_pid_path.read_text(encoding="utf-8"))
            detached_pid = int(detached_pid_path.read_text(encoding="utf-8"))

            os.kill(process.pid, signal.SIGKILL)
            process.wait(timeout=5)

            self.assertTrue(ownership.is_subprocess_tree_running(process))
            # Worker handles SIGTERM and exits first while both grandchildren ignore SIGTERM;
            # stop_owned_subprocess must keep tracking both and escalate to SIGKILL.
            ownership.stop_owned_subprocess(process, timeout=0.3)
            self.assertFalse(ownership.is_subprocess_tree_running(process))
            self.assertFalse(pid_is_live(worker_pid))
            self.assertFalse(pid_is_live(grand_pid))
            self.assertFalse(pid_is_live(detached_pid))

    def test_external_sigkill_to_owner_wakes_paused_worker_and_stops_it(self):
        """#4005: a SIGSTOP-paused worker is woken and stopped cleanly after owner SIGKILL."""
        code = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
        process = ownership.start_owned_subprocess(
            [sys.executable, "-c", code],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        worker_pid = None
        self.addCleanup(lambda: cleanup_owned_process(process, worker_pid))
        worker_pid = int(process.stdout.readline())

        ownership.send_subprocess_signal(process, signal.SIGSTOP)
        self.assertTrue(wait_until(
            lambda: Path(f"/proc/{worker_pid}/stat").read_bytes().rsplit(b")", 1)[1].split()[0] == b"T"
        ))
        os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=5)

        self.assertTrue(ownership.is_subprocess_tree_running(process))
        ownership.stop_owned_subprocess(process, timeout=2)
        self.assertFalse(ownership.is_subprocess_tree_running(process))
        self.assertFalse(pid_is_live(worker_pid))

    def test_external_sigkill_to_owner_is_cleaned_up_by_capture_and_release(self):
        """#4005: run_owned_capture and release_owned_subprocess both stop orphaned workers."""
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "capture_worker.pid"
            code = (
                "import os, pathlib, sys, time; "
                "p = pathlib.Path(sys.argv[1]); tmp = p.with_suffix('.tmp'); "
                "tmp.write_text(str(os.getpid()), encoding='utf-8'); os.replace(tmp, p); "
                "time.sleep(60)"
            )
            real_start = ownership.start_owned_subprocess
            started = []

            def start_and_kill_owner(command, **kwargs):
                proc = real_start(command, **kwargs)
                started.append(proc)
                self.assertTrue(wait_until(pid_path.exists))
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
                return proc

            with patch.object(ownership, "start_owned_subprocess", side_effect=start_and_kill_owner):
                with self.assertRaises(subprocess.TimeoutExpired):
                    ownership.run_owned_capture([sys.executable, "-c", code, str(pid_path)], timeout=0.2)
            capture_worker = int(pid_path.read_text(encoding="utf-8"))
            self.addCleanup(lambda: cleanup_pid(capture_worker))
            self.assertFalse(pid_is_live(capture_worker))
            self.assertFalse(ownership.is_subprocess_tree_running(started[0]))

            # Early-EOF variant: worker closes stdout/stderr so communicate() returns without TimeoutExpired.
            eof_pid_path = Path(tmp) / "eof_worker.pid"
            eof_code = (
                "import os, pathlib, sys, time; "
                "p = pathlib.Path(sys.argv[1]); tmp = p.with_suffix('.tmp'); "
                "tmp.write_text(str(os.getpid()), encoding='utf-8'); os.replace(tmp, p); "
                "os.close(1); os.close(2); time.sleep(60)"
            )
            eof_started = []

            def start_and_kill_owner_eof(command, **kwargs):
                proc = real_start(command, **kwargs)
                eof_started.append(proc)
                self.assertTrue(wait_until(eof_pid_path.exists))
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
                return proc

            with patch.object(ownership, "start_owned_subprocess", side_effect=start_and_kill_owner_eof):
                completed = ownership.run_owned_capture(
                    [sys.executable, "-c", eof_code, str(eof_pid_path)], timeout=2)
            eof_worker = int(eof_pid_path.read_text(encoding="utf-8"))
            self.addCleanup(lambda: cleanup_pid(eof_worker))
            self.assertEqual(-signal.SIGKILL, completed.returncode)
            self.assertFalse(pid_is_live(eof_worker))
            self.assertFalse(ownership.is_subprocess_tree_running(eof_started[0]))

        # release_owned_subprocess also cleans up an orphaned worker when owner already died.
        release_code = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
        proc = ownership.start_owned_subprocess(
            [sys.executable, "-c", release_code],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        release_worker = None
        self.addCleanup(lambda: cleanup_owned_process(proc, release_worker))
        release_worker = int(proc.stdout.readline())
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
        ownership.release_owned_subprocess(proc)
        self.assertFalse(ownership.is_subprocess_tree_running(proc))
        self.assertFalse(pid_is_live(release_worker))

    def start_with_killed_owner(self, body, tmp, names=("worker",)):
        """Start a worker that writes one PID file per name, then SIGKILL its owner alone."""
        code = ("import os, pathlib, signal, sys, time\n"
                "def note(name):\n"
                "    path = pathlib.Path(sys.argv[1], name)\n"
                "    path.with_suffix('.tmp').write_text(str(os.getpid()), encoding='utf-8')\n"
                "    path.with_suffix('.tmp').rename(path)\n") + body
        process = ownership.start_owned_subprocess(
            [sys.executable, "-c", code, tmp], start_new_session=True, stdout=subprocess.DEVNULL)
        self.addCleanup(cleanup_owned_process, process)
        self.assertTrue(wait_until(lambda: all(Path(tmp, name).exists() for name in names)))
        pids = [int(Path(tmp, name).read_text(encoding="utf-8")) for name in names]
        for pid in pids:
            self.addCleanup(cleanup_pid, pid)
        os.kill(process.pid, signal.SIGKILL)
        self.assertEqual(-signal.SIGKILL, process.wait(timeout=5))
        return process, pids

    def test_closing_the_channel_stops_a_worker_whose_owner_was_killed(self):
        """#4005: exports and benchmarks stop work only while poll() is None, then close."""
        with tempfile.TemporaryDirectory() as tmp:
            process, (worker,) = self.start_with_killed_owner(
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); note('worker'); time.sleep(60)", tmp)
            self.assertIsInstance(process._alexandria_control, ownership._OwnerControl)
            self.assertIsNotNone(process.poll())
            self.assertTrue(pid_is_live(worker))
            process._alexandria_control.close()
            self.assertFalse(pid_is_live(worker))
            process._alexandria_control.close()

    def test_member_that_left_the_group_but_not_the_session_is_stopped(self):
        """#4005: setpgid() and a dead parent hide a helper from the group and the tree."""
        body = ("def helper():\n"
                "    os.setpgid(0, 0); note('helper'); time.sleep(60)\n"
                "middle = os.fork()\n"
                "if middle == 0:\n"
                "    if os.fork() == 0: helper()\n"
                "    os._exit(0)\n"
                "os.waitpid(middle, 0); note('worker'); time.sleep(60)")
        with tempfile.TemporaryDirectory() as tmp:
            process, pids = self.start_with_killed_owner(body, tmp, ("worker", "helper"))
            ownership.stop_owned_subprocess(process, timeout=1)
            self.assertEqual([False, False], [pid_is_live(pid) for pid in pids])

    def test_interrupt_wakes_a_paused_worker_whose_owner_was_killed(self):
        body = ("signal.signal(signal.SIGINT, lambda *_: (note('interrupted'), os._exit(0)))\n"
                "note('worker'); time.sleep(60)")
        with tempfile.TemporaryDirectory() as tmp:
            process, (worker,) = self.start_with_killed_owner(body, tmp)
            ownership.send_subprocess_signal(process, signal.SIGSTOP)
            self.assertTrue(wait_until(
                lambda: Path(f"/proc/{worker}/stat").read_bytes().rsplit(b")", 1)[1].split()[0] == b"T"
            ))
            ownership.stop_owned_subprocess(process, interrupt=True, timeout=3)
            self.assertTrue(Path(tmp, "interrupted").exists())

    def test_forced_stop_waits_for_the_orphans_even_without_a_caller_grace(self):
        for timeout, force, expected in ((0, True, 10.0), (2, False, 2)):
            with self.subTest(timeout=timeout, force=force), \
                 patch.object(ownership, "is_subprocess_tree_running", return_value=False), \
                 patch.object(ownership, "send_subprocess_signal"), \
                 patch.object(ownership, "_is_orphaned_worker_group_running", return_value=True), \
                 patch.object(ownership, "_wait_for_orphaned_worker_group_exit") as waited:
                process = Mock()
                ownership.stop_owned_subprocess(process, timeout=timeout, force_after_grace=force)
            waited.assert_called_once_with(process, timeout=expected)

    def test_group_scan_continues_past_a_process_that_vanished(self):
        me = os.getpid()
        real = ownership._read_proc_stat_fields

        def only_me(pid):
            if pid != me:
                raise ProcessLookupError(pid)
            return real(pid)

        with patch.object(ownership, "_read_proc_stat_fields", side_effect=only_me):
            self.assertEqual({me: ownership.get_process_identity(me)},
                             ownership._get_live_pgrp_members(os.getpgid(0)))

    def test_group_members_get_a_signal_once(self):
        process = Mock(_alexandria_worker_group=(555, "100"), poll=Mock(return_value=-9))
        stats = {555: (b"S", 1, 555, "100"), 666: (b"S", 555, 555, "200"), 777: (b"S", 555, 777, "300")}
        with patch.object(ownership, "_refresh_orphaned_worker_members",
                          return_value=(True, 555, {555: "100", 666: "200", 777: "300"})), \
             patch.object(ownership, "_get_process_stat", side_effect=stats.get), \
             patch.object(ownership.os, "killpg"), \
             patch.object(ownership, "_send_verified_pid_signal", return_value=True) as direct:
            self.assertTrue(ownership._signal_orphaned_worker_group(process, signal.SIGTERM))
        direct.assert_called_once_with(777, "300", signal.SIGTERM)

    def test_worker_sigkill_and_recycled_pid_never_signal_unrelated_processes(self):
        """#4005: worker killed with SIGKILL (owner exits -9) and stale birth time stay safe."""
        unrelated = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        self.addCleanup(lambda: (
            unrelated.poll() is None and (unrelated.kill(), unrelated.wait(timeout=5))
        ))

        code = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
        process = ownership.start_owned_subprocess(
            [sys.executable, "-c", code],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        worker_pid = None
        self.addCleanup(lambda: cleanup_owned_process(process, worker_pid))
        worker_pid = int(process.stdout.readline())

        # Kill the worker (NOT the owner): owner reaps worker and exits -9 cleanly.
        os.kill(worker_pid, signal.SIGKILL)
        self.assertEqual(-signal.SIGKILL, process.wait(timeout=5))
        self.assertFalse(ownership.is_subprocess_tree_running(process))
        ownership.stop_owned_subprocess(process, timeout=1)
        self.assertFalse(ownership.is_subprocess_tree_running(process))

        # Simulate PID recycling: tracked PID now points to an unrelated live process
        # whose kernel birth time does not match the recorded identity.
        process._alexandria_worker_group = (unrelated.pid, "0")
        self.assertFalse(ownership.is_subprocess_tree_running(process))
        ownership.stop_owned_subprocess(process, timeout=1, force_after_grace=True)
        self.assertIsNone(unrelated.poll(), "unrelated process with mismatched birth time was signaled")

    def test_parallel_tasks_with_sigkill_owners_have_no_zombies_hangs_or_crosstalk(self):
        """#4005: parallel owned tasks stay isolated with zero zombie or hang regressions."""
        worker_with_child = (
            "import os, pathlib, signal, subprocess, sys, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "child = subprocess.Popen([sys.executable, '-c', "
            "\"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)\"]); "
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8'); "
            "print(os.getpid(), flush=True); "
            "time.sleep(60)"
        )
        healthy_code = "import time; print('ok', flush=True); time.sleep(0.35); print('done', flush=True)"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def run_orphaned_task(index):
                child_file = root / f"child_{index}.pid"
                proc = ownership.start_owned_subprocess(
                    [sys.executable, "-c", worker_with_child, str(child_file)],
                    start_new_session=True,
                    stdout=subprocess.PIPE,
                )
                w_pid = c_pid = None
                try:
                    w_pid = int(proc.stdout.readline())
                    assert wait_until(child_file.exists)
                    c_pid = int(child_file.read_text(encoding="utf-8"))
                    os.kill(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
                    assert ownership.is_subprocess_tree_running(proc)
                    ownership.stop_owned_subprocess(proc, timeout=0.15, force_after_grace=True)
                    assert not ownership.is_subprocess_tree_running(proc)
                    assert not pid_is_live(w_pid)
                    assert not pid_is_live(c_pid)
                    return ("orphaned", w_pid, c_pid)
                finally:
                    cleanup_owned_process(proc, w_pid, c_pid)

            def run_healthy_task(_index):
                completed = ownership.run_owned_capture(
                    [sys.executable, "-c", healthy_code],
                    timeout=10,
                )
                assert completed.returncode == 0
                assert completed.stdout.splitlines() == [b"ok", b"done"]
                return ("healthy", completed.returncode)

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                futures = [
                    pool.submit(run_orphaned_task, i) for i in range(3)
                ] + [
                    pool.submit(run_healthy_task, i) for i in range(3)
                ]
                results = [future.result(timeout=15) for future in futures]

            self.assertEqual(6, len(results))
            for result in results:
                if result[0] == "orphaned":
                    _, w_pid, c_pid = result
                    self.assertFalse(pid_is_live(w_pid))
                    self.assertFalse(pid_is_live(c_pid))
                else:
                    self.assertEqual(("healthy", 0), result)


@unittest.skipUnless(sys.platform == "linux", "Linux subprocess owner")
class ClosedOwnerChannelTest(unittest.TestCase):
    """#3821: an owner closes its channel shortly before it exits, and a stop signal can hit that gap.

    No test here depends on speed: each one waits for the closed channel, and decides itself when the owner ends.
    """

    def make_owner_with_closed_channel(self):
        """A live process that ends when its input closes, with a channel that the other side has closed."""
        process = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        process._alexandria_control, other_side = socket.socketpair()
        other_side.close()
        for cleanup in (process._alexandria_control.close, process.stdin.close, process.wait, process.kill):
            self.addCleanup(cleanup)
        return process

    def test_a_command_that_ends_at_its_limit_is_a_timeout(self):
        started = []
        start, is_running = ownership.start_owned_subprocess, ownership.is_subprocess_tree_running

        def start_and_end_at_the_limit(command, **kwargs):
            process = start(command, **kwargs)
            started.append(process)

            def communicate(timeout):
                self.assertEqual(b"", process._alexandria_control.recv(1))  # the owner has closed its channel
                raise subprocess.TimeoutExpired(command, timeout)
            process.communicate = communicate
            return process
        last_look = iter([True])  # the owner had not exited yet
        with patch.object(ownership, "start_owned_subprocess", side_effect=start_and_end_at_the_limit), \
             patch.object(ownership, "is_subprocess_tree_running", side_effect=lambda process: next(last_look, False) or is_running(process)):
            with self.assertRaises(subprocess.TimeoutExpired):
                ownership.run_owned_capture(["true"], timeout=1)
        self.assertEqual(0, started[0].wait(60))

    def test_only_the_exit_of_a_closing_owner_ends_the_stop(self):
        for force in (False, True):
            with self.subTest(force_after_grace=force):
                process = self.make_owner_with_closed_channel()
                with patch.object(ownership.time, "sleep", side_effect=lambda _seconds, owner=process: owner.stdin.close()), \
                     self.assertNoLogs(ownership.logger):
                    ownership.stop_owned_subprocess(process, timeout=60, force_after_grace=force)
                self.assertIsNotNone(process.returncode)
                # An owner that stays alive is never reported as ended.
                for send in (ownership.send_subprocess_signal, Mock(side_effect=ConnectionResetError)):
                    process = self.make_owner_with_closed_channel()
                    with patch.object(ownership, "send_subprocess_signal", send), \
                         self.assertRaises(subprocess.TimeoutExpired), self.assertNoLogs(ownership.logger):
                        ownership.stop_owned_subprocess(process, timeout=.1, force_after_grace=force)
                    self.assertIsNone(process.poll())


if __name__ == "__main__":
    unittest.main()
