"""Cross-platform unit tests for /proc stat parsing and orphan group guards (#4059, #4005)."""
import errno
import json
from pathlib import Path
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import subprocess_ownership as ownership


def make_stat_bytes(comm: bytes, *, pid: int = 1234, state: bytes = b"S",
                    ppid: int = 42, pgrp: int = 1234, starttime: str = "987654") -> bytes:
    """Build a realistic Linux /proc/{pid}/stat byte payload."""
    after_comm = [
        state,
        str(ppid).encode("ascii"),
        str(pgrp).encode("ascii"),
        b"1234",  # session
        b"0", b"-1", b"4194304",  # tty_nr, tpgid, flags
        b"10", b"0", b"0", b"0",  # faults
        b"1", b"2", b"0", b"0",   # times
        b"20", b"0", b"1", b"0",  # priority, nice, num_threads, itrealvalue
        starttime.encode("ascii"),
        b"1024", b"50",           # vsize, rss
    ]
    return f"{pid} (".encode("ascii") + comm + b") " + b" ".join(after_comm) + b"\n"


class _FakeStatPath:
    """Mimics Path.read_bytes / Path.read_text over raw bytes."""

    def __init__(self, payload: bytes):
        self._payload = payload

    def read_bytes(self) -> bytes:
        return self._payload

    def read_text(self, encoding=None, errors="strict") -> str:
        return self._payload.decode(encoding or "utf-8", errors=errors)


class ProcStatParsingTests(unittest.TestCase):
    def test_non_utf8_and_special_comm_names_parse_cleanly(self):
        cases = [
            b"bad\xffname",
            b"\x80\x81\xfe\xff",
            b"latin1-\xe9-proc",
            b"space name (inner) tail)",
            b"))(( \t\n\xff))",
            b"null\x00byte\xff",
            b"",
        ]
        for comm in cases:
            with self.subTest(comm=comm):
                payload = make_stat_bytes(comm, ppid=777, pgrp=888, starttime="5551234")
                fake = _FakeStatPath(payload)
                with patch.object(ownership, "Path", return_value=fake) as mock_path:
                    self.assertEqual((777, "5551234"), ownership.get_process_record(1234))
                    self.assertEqual("5551234", ownership.get_process_identity(1234))
                    self.assertEqual((b"S", 777, 888, "5551234"), ownership._get_process_stat(1234))
                    mock_path.assert_called_with("/proc/1234/stat")

    def test_malformed_proc_stat_raises_value_error(self):
        bad_payloads = [
            b"",
            b"1234 (no_closing_paren S 1 2 3",
            b"1234 (short) S 1 2 3 4 5",
            b"1234 (nineteen) " + b" ".join([b"S"] + [b"1"] * 18) + b"\n",
            b"1234 (non_int_ppid) S notanint " + b"0 " * 20,
            b"1234 (bad_starttime) S 1 2 " + b"0 " * 16 + b"\xff\n",
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with patch.object(ownership, "Path", return_value=_FakeStatPath(payload)):
                    with self.assertRaises(ValueError):
                        ownership.get_process_record(1234)

    def test_children_reads_specify_utf8_with_safe_error_handling(self):
        with patch.object(ownership.os, "getpid", return_value=7), \
             patch.object(ownership, "Path") as mock_path:
            mock_path.return_value.read_bytes.return_value = b"NStgid:\t7\n"
            mock_path.return_value.read_text.return_value = ""
            ownership.ensure_procfs_descendant_support()
            mock_path.return_value.read_text.assert_called_once_with(
                encoding="utf-8", errors="replace")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            thread_dir = root / "task7"
            thread_dir.mkdir()
            (thread_dir / "children").write_bytes(b"99 \xff \xc2\xb2 \xd9\xa1 100\n")
            root_stat = _FakeStatPath(make_stat_bytes(b"owner\xff", pid=7, ppid=1, pgrp=7, starttime="100"))
            child_99 = _FakeStatPath(make_stat_bytes(b"child) \xff", pid=99, ppid=7, pgrp=99, starttime="200"))
            child_100 = _FakeStatPath(make_stat_bytes(b"other\x80", pid=100, ppid=7, pgrp=100, starttime="300"))
            empty_task = root / "empty_task"
            empty_task.mkdir()

            def fake_path(value):
                if value == "/proc/7/stat":
                    return root_stat
                if value == "/proc/99/stat":
                    return child_99
                if value == "/proc/100/stat":
                    return child_100
                if value == "/proc/7/task":
                    task_dir = Mock()
                    task_dir.iterdir.return_value = [thread_dir]
                    return task_dir
                if value in ("/proc/99/task", "/proc/100/task"):
                    return empty_task
                raise AssertionError(f"Unexpected path {value}")

            with patch.object(ownership.os, "getpid", return_value=7), \
                 patch.object(ownership, "Path", side_effect=fake_path):
                descendants = ownership.get_owned_descendants()
            self.assertEqual({99: "200", 100: "300"}, descendants)


class OrphanWorkerGroupUnitTests(unittest.TestCase):
    def test_tracked_worker_group_validation_rejects_invalid_values(self):
        invalid = [
            None,
            Mock(),
            (0, "100"),
            (-5, "100"),
            (True, "100"),
            ("123", "100"),
            (123, ""),
            (123, 456),
            (123,),
            (123, "100", "extra"),
        ]
        for value in invalid:
            with self.subTest(value=value):
                proc = SimpleNamespace(_alexandria_worker_group=value)
                self.assertIsNone(ownership._get_tracked_worker_group(proc))
        valid = SimpleNamespace(_alexandria_worker_group=(123, "100"))
        self.assertEqual((123, "100"), ownership._get_tracked_worker_group(valid))

    def test_non_linux_and_normal_exits_skip_proc_orphan_checks(self):
        proc = SimpleNamespace(
            _alexandria_control=Mock(),
            _alexandria_worker_group=(555, "100"),
            poll=Mock(return_value=-9),
        )
        for platform in ("win32", "darwin", "freebsd"):
            with self.subTest(platform=platform), \
                 patch.object(ownership.sys, "platform", platform), \
                 patch.object(ownership, "_get_process_stat",
                              side_effect=AssertionError("proc read on non-Linux")):
                self.assertFalse(ownership._is_orphaned_worker_group_running(proc))
                self.assertFalse(ownership._signal_orphaned_worker_group(proc, 15))

        for code in (None, 0, 1, True):
            with self.subTest(returncode=code), \
                 patch.object(ownership.sys, "platform", "linux"), \
                 patch.object(ownership, "_get_process_stat",
                              side_effect=AssertionError("proc read for non-signal exit")):
                proc.poll.return_value = code
                self.assertFalse(ownership._is_orphaned_worker_group_running(proc))
                self.assertFalse(ownership._signal_orphaned_worker_group(proc, 15))

    def test_zombie_and_mismatched_identity_are_never_treated_as_live_or_signaled(self):
        cases = (
            (b"Z", 555, "100"),
            (b"X", 555, "100"),
            (b"x", 555, "100"),
            (b"S", 555, "999"),
            (b"S", 888, "999"),
        )
        for state, pgrp, identity in cases:
            with self.subTest(state=state, pgrp=pgrp, identity=identity):
                proc = SimpleNamespace(
                    _alexandria_control=Mock(),
                    _alexandria_worker_group=(555, "100"),
                    poll=Mock(return_value=-9),
                )
                with patch.object(ownership.sys, "platform", "linux"), \
                     patch.object(ownership, "_get_process_stat",
                                  return_value=(state, 1, pgrp, identity)), \
                     patch.object(ownership.os, "killpg", create=True) as killpg:
                    self.assertFalse(ownership.is_subprocess_tree_running(proc))
                    self.assertFalse(ownership._signal_orphaned_worker_group(proc, 15))
                killpg.assert_not_called()

    def test_permission_error_on_worker_stat_propagates_loudly(self):
        proc = SimpleNamespace(
            _alexandria_control=Mock(),
            _alexandria_worker_group=(555, "100"),
            poll=Mock(return_value=-9),
        )
        with patch.object(ownership.sys, "platform", "linux"), \
             patch.object(ownership, "_get_process_stat",
                          side_effect=PermissionError(errno.EACCES, "denied")):
            with self.assertRaises(PermissionError):
                ownership.is_subprocess_tree_running(proc)

    def test_a_process_group_that_refuses_the_probe_is_running(self):
        # #4549: EPERM says the group exists. It is neither an exit nor a failed task.
        worker = SimpleNamespace(pid=555, poll=Mock(return_value=0), wait=Mock(return_value=0), send_signal=Mock())
        denied = PermissionError(errno.EPERM, "Operation not permitted")
        gone = ProcessLookupError(errno.ESRCH, "No such process")
        for answer, running in ((None, True), (denied, True), (gone, False)):
            with self.subTest(answer=answer), patch.object(ownership.os, "name", "posix"), \
                    patch.object(ownership.os, "killpg", create=True, side_effect=[answer]) as killpg:
                try:
                    result = ownership.is_subprocess_tree_running(worker)
                except PermissionError as error:
                    result = error
                self.assertIs(running, result)
                killpg.assert_called_once_with(555, 0)
        with patch.object(ownership.os, "name", "posix"), \
                patch.object(ownership.os, "killpg", create=True, side_effect=OSError(errno.EINVAL, "invalid")):
            with self.assertRaises(OSError):
                ownership.is_subprocess_tree_running(worker)

    def test_stopping_a_group_that_refuses_signals_ends_after_its_grace(self):
        worker = SimpleNamespace(pid=555, _alexandria_pgid=555, wait=Mock(return_value=0), send_signal=Mock())
        calls = []

        def refuse(group, sig):
            calls.append((group, int(sig)))
            raise PermissionError(errno.EPERM, "Operation not permitted")

        with patch.object(ownership.os, "name", "posix"), patch.object(ownership.sys, "platform", "linux"), \
                patch.object(ownership.os, "killpg", create=True, side_effect=refuse), \
                patch.object(ownership.signal, "SIGKILL", 9, create=True):
            try:
                ownership.stop_owned_subprocess(worker, timeout=.05, force_after_grace=True)
            except PermissionError as error:
                self.fail(f"the stop gave up at the probe: {error}")
        self.assertEqual([15, 9], [sig for _, sig in calls if sig])
        self.assertEqual([15, 9], [int(call.args[0]) for call in worker.send_signal.call_args_list])
        worker.wait.assert_called_once_with()

    def test_send_subprocess_signal_falls_back_on_broken_pipe_to_orphaned_worker(self):
        control = Mock()
        control.sendall.side_effect = BrokenPipeError("owner killed")
        proc = SimpleNamespace(
            _alexandria_control=control,
            _alexandria_worker_group=(555, "100"),
            poll=Mock(return_value=-9),
        )
        with patch.object(ownership.sys, "platform", "linux"), \
             patch.object(ownership, "_is_orphaned_worker_group_running", return_value=False), \
             patch.object(ownership, "_signal_orphaned_worker_group", return_value=True) as fallback:
            ownership.send_subprocess_signal(proc, signal.SIGTERM)
        control.sendall.assert_called_once()
        fallback.assert_called_once_with(proc, signal.SIGTERM)

    def test_stop_owned_subprocess_handles_graceful_and_force_channel_close_races(self):
        sigkill = getattr(signal, "SIGKILL", 9)
        # Graceful race: BrokenPipeError while owner is mid-exit, then owner becomes dead with orphan.
        proc = SimpleNamespace(
            _alexandria_control=Mock(),
            _alexandria_worker_group=(555, "100"),
            poll=Mock(return_value=-9),
            wait=Mock(return_value=-9),
        )
        with patch.object(ownership.sys, "platform", "linux"), \
             patch.object(ownership.signal, "SIGKILL", sigkill, create=True), \
             patch.object(ownership, "is_subprocess_tree_running", side_effect=[True, True, False, False]), \
             patch.object(ownership, "send_subprocess_signal", side_effect=BrokenPipeError("owner closing")), \
             patch.object(ownership, "_is_orphaned_worker_group_running", side_effect=[True, False, False]), \
             patch.object(ownership, "_signal_orphaned_worker_group", return_value=True) as signaled, \
             patch.object(ownership.time, "sleep"):
            ownership.stop_owned_subprocess(proc, timeout=1)
        signaled.assert_called_once_with(proc, signal.SIGTERM)
        proc.wait.assert_called_once_with(timeout=1)

        # Force race: BrokenPipeError in finally -> wait() reaps owner -> orphan still signaled with SIGKILL.
        proc2 = SimpleNamespace(
            _alexandria_control=Mock(),
            _alexandria_worker_group=(555, "100"),
            poll=Mock(return_value=-9),
            wait=Mock(return_value=-9),
        )
        with patch.object(ownership.sys, "platform", "linux"), \
             patch.object(ownership.signal, "SIGKILL", sigkill, create=True), \
             patch.object(ownership, "is_subprocess_tree_running", side_effect=[False, False, True]), \
             patch.object(ownership, "send_subprocess_signal", side_effect=BrokenPipeError("owner closing")), \
             patch.object(ownership, "_is_orphaned_worker_group_running", side_effect=[True, False]), \
             patch.object(ownership, "_signal_orphaned_worker_group", return_value=True) as signaled2:
            ownership.stop_owned_subprocess(proc2, timeout=1)
        proc2.wait.assert_called_once_with(timeout=1)
        signaled2.assert_called_once_with(proc2, sigkill)

    def test_verified_pid_signal_rejects_recycled_pid_and_closes_fd(self):
        sent = Mock()
        pidfds = SimpleNamespace(pidfd_open=Mock(return_value=77), pidfd_send_signal=sent)
        with patch.object(ownership, "ensure_pidfd_support", return_value=pidfds), \
             patch.object(ownership, "_get_process_stat", return_value=(b"S", 1, 555, "wrong")), \
             patch.object(ownership.os, "close") as closed:
            self.assertFalse(ownership._send_verified_pid_signal(555, "expected", signal.SIGTERM))
        sent.assert_not_called()
        closed.assert_called_once_with(77)

        # Matching live identity receives SIGCONT before SIGTERM, and only SIGSTOP when pausing.
        sigstop = getattr(signal, "SIGSTOP", 19)
        sigcont = getattr(signal, "SIGCONT", 18)
        sent.reset_mock()
        with patch.object(ownership, "ensure_pidfd_support", return_value=pidfds), \
             patch.object(ownership, "_get_process_stat", return_value=(b"T", 1, 555, "expected")), \
             patch.object(ownership.signal, "SIGCONT", sigcont, create=True), \
             patch.object(ownership.os, "close") as closed2:
            self.assertTrue(ownership._send_verified_pid_signal(555, "expected", signal.SIGTERM))
            self.assertTrue(ownership._send_verified_pid_signal(555, "expected", sigstop))
        self.assertEqual(
            [(77, sigcont, None, 0), (77, signal.SIGTERM, None, 0), (77, sigstop, None, 0)],
            [call.args for call in sent.call_args_list],
        )
        self.assertEqual(2, closed2.call_count)

    def test_wait_for_orphaned_worker_group_raises_timeout_if_worker_stays_live(self):
        proc = SimpleNamespace(
            args=["worker"],
            _alexandria_control=Mock(),
            _alexandria_worker_group=(555, "100"),
            poll=Mock(return_value=-9),
        )
        sigkill = getattr(signal, "SIGKILL", 9)
        with patch.object(ownership.sys, "platform", "linux"), \
             patch.object(ownership.signal, "SIGKILL", sigkill, create=True), \
             patch.object(ownership, "_is_orphaned_worker_group_running", return_value=True), \
             patch.object(ownership, "_signal_orphaned_worker_group", return_value=True) as signaled, \
             patch.object(ownership.time, "monotonic", side_effect=[0.0, 0.01, 0.2]), \
             patch.object(ownership.time, "sleep"):
            with self.assertRaises(subprocess.TimeoutExpired):
                ownership._wait_for_orphaned_worker_group_exit(proc, timeout=0.1)
        signaled.assert_called_once_with(proc, sigkill)

    def test_start_owned_subprocess_rejects_bool_and_zero_worker_pids(self):
        for started in (True, 0):
            with self.subTest(started=started):
                payload = json.dumps({"started": started, "started_identity": "100"}).encode() + b"\n"
                control = Mock()
                control.recv.side_effect = [bytes([b]) for b in payload]
                child_control = Mock()
                child_control.fileno.return_value = 9
                fake_proc = SimpleNamespace(pid=10, stdin=None, stdout=None, stderr=None, wait=Mock(return_value=0))
                with patch.object(ownership.sys, "platform", "linux"), \
                     patch.object(ownership.signal, "SIGKILL", 9, create=True), \
                     patch.object(ownership.socket, "socketpair", return_value=(control, child_control)), \
                     patch.object(ownership.subprocess, "Popen", return_value=fake_proc):
                    proc = ownership.start_owned_subprocess(["true"])
                self.assertFalse(hasattr(proc, "_alexandria_worker_group"))

    def test_send_subprocess_signal_routes_live_orphan_before_control_and_raises_esrch(self):
        control = Mock()
        proc = SimpleNamespace(
            _alexandria_control=control,
            _alexandria_worker_group=(555, "100"),
            poll=Mock(return_value=-9),
        )
        with patch.object(ownership, "_is_orphaned_worker_group_running", return_value=True), \
             patch.object(ownership, "_signal_orphaned_worker_group", return_value=False):
            with self.assertRaises(ProcessLookupError) as ctx:
                ownership.send_subprocess_signal(proc, signal.SIGTERM)
        self.assertEqual(errno.ESRCH, ctx.exception.errno)
        control.sendall.assert_not_called()

    def test_killpg_rechecks_leader_identity_and_wakes_group_before_term(self):
        sigcont = getattr(signal, "SIGCONT", 18)
        proc = SimpleNamespace(
            _alexandria_control=Mock(),
            _alexandria_worker_group=(555, "100"),
            poll=Mock(return_value=-9),
        )
        with patch.object(ownership.sys, "platform", "linux"), \
             patch.object(ownership, "_refresh_orphaned_worker_members", return_value=(True, 555, {555: "100"})), \
             patch.object(ownership, "_get_process_stat", return_value=(b"S", 1, 555, "reused")), \
             patch.object(ownership.os, "killpg", create=True) as killpg, \
             patch.object(ownership, "_send_verified_pid_signal", return_value=False) as pidfd_sig:
            self.assertFalse(ownership._signal_orphaned_worker_group(proc, signal.SIGTERM))
        killpg.assert_not_called()
        pidfd_sig.assert_called_once_with(555, "100", signal.SIGTERM)

        with patch.object(ownership.sys, "platform", "linux"), \
             patch.object(ownership.signal, "SIGCONT", sigcont, create=True), \
             patch.object(ownership, "_refresh_orphaned_worker_members", return_value=(True, 555, {555: "100"})), \
             patch.object(ownership, "_get_process_stat", return_value=(b"T", 1, 555, "100")), \
             patch.object(ownership.os, "killpg", create=True) as killpg2:
            self.assertTrue(ownership._signal_orphaned_worker_group(proc, signal.SIGTERM))
        self.assertEqual([(555, sigcont), (555, signal.SIGTERM)], [c.args for c in killpg2.call_args_list])

        # Leader moved to a different PGID -> skip group recheck/killpg and use verified pidfd.
        with patch.object(ownership.sys, "platform", "linux"), \
             patch.object(ownership, "_refresh_orphaned_worker_members", return_value=(True, 999, {555: "100"})), \
             patch.object(ownership, "_get_process_stat",
                          side_effect=AssertionError("leader_pgrp != worker_pid should skip killpg stat")), \
             patch.object(ownership.os, "killpg", create=True) as killpg3, \
             patch.object(ownership, "_send_verified_pid_signal", return_value=True) as pidfd_sig2:
            self.assertTrue(ownership._signal_orphaned_worker_group(proc, signal.SIGTERM))
        killpg3.assert_not_called()
        pidfd_sig2.assert_called_once_with(555, "100", signal.SIGTERM)

    def test_refresh_discovers_same_pgrp_members_after_leader_exit_only_with_live_witness(self):
        # Witness still live in worker PGID 555 -> new reparented member 777 is discovered.
        proc = SimpleNamespace(
            _alexandria_worker_group=(555, "100"),
            _alexandria_orphaned_members={666: "200"},
        )
        stats = {
            555: FileNotFoundError(errno.ENOENT, "leader reaped"),
            666: (b"S", 1, 555, "200"),
            777: (b"S", 1, 555, "300"),
        }

        def fake_stat(pid):
            value = stats[pid]
            if isinstance(value, Exception):
                raise value
            return value

        with patch.object(ownership, "_get_process_stat", side_effect=fake_stat), \
             patch.object(ownership, "_get_descendants_of", return_value={}), \
             patch.object(ownership, "_get_live_pgrp_members", return_value={666: "200", 777: "300"}) as scan:
            leader_live, leader_pgrp, verified = ownership._refresh_orphaned_worker_members(proc)
        self.assertFalse(leader_live)
        self.assertIsNone(leader_pgrp)
        self.assertEqual({666: "200", 777: "300"}, verified)
        scan.assert_called_once_with(555)

        # Witness left PGID 555 -> PGID 555 must not be scanned (reuse safety).
        proc2 = SimpleNamespace(
            _alexandria_worker_group=(555, "100"),
            _alexandria_orphaned_members={666: "200"},
        )
        stats2 = {
            555: FileNotFoundError(errno.ENOENT, "leader reaped"),
            666: (b"S", 1, 888, "200"),
        }
        with patch.object(ownership, "_get_process_stat", side_effect=lambda pid: (_ for _ in ()).throw(stats2[pid]) if isinstance(stats2[pid], Exception) else stats2[pid]), \
             patch.object(ownership, "_get_descendants_of", return_value={}), \
             patch.object(ownership, "_get_live_pgrp_members") as scan2:
            _l, _p, verified2 = ownership._refresh_orphaned_worker_members(proc2)
        self.assertEqual({666: "200"}, verified2)
        scan2.assert_not_called()

        # Witness vanished/reused during the scan -> witness pruned and discovered PIDs discarded.
        proc3 = SimpleNamespace(
            _alexandria_worker_group=(555, "100"),
            _alexandria_orphaned_members={666: "200"},
        )
        with patch.object(ownership, "_get_process_stat", side_effect=[
            FileNotFoundError(errno.ENOENT, "leader reaped"),
            (b"S", 1, 555, "200"),
            (b"S", 1, 555, "reused"),
        ]), \
             patch.object(ownership, "_get_descendants_of", return_value={}), \
             patch.object(ownership, "_get_live_pgrp_members", return_value={777: "300"}) as scan3:
            _l, _p, verified3 = ownership._refresh_orphaned_worker_members(proc3)
        self.assertEqual({}, verified3)
        scan3.assert_called_once_with(555)

        # Witness left PGID 555 mid-scan (still alive) -> witness kept, discovered PIDs discarded.
        proc4 = SimpleNamespace(
            _alexandria_worker_group=(555, "100"),
            _alexandria_orphaned_members={666: "200"},
        )
        with patch.object(ownership, "_get_process_stat", side_effect=[
            FileNotFoundError(errno.ENOENT, "leader reaped"),
            (b"S", 1, 555, "200"),
            (b"S", 1, 888, "200"),
        ]), \
             patch.object(ownership, "_get_descendants_of", return_value={}), \
             patch.object(ownership, "_get_live_pgrp_members", return_value={777: "300"}) as scan4:
            _l, _p, verified4 = ownership._refresh_orphaned_worker_members(proc4)
        self.assertEqual({666: "200"}, verified4)
        scan4.assert_called_once_with(555)

        # Leader died/reused mid-scan -> leader_live becomes False and discovered PIDs discarded.
        proc5 = SimpleNamespace(_alexandria_worker_group=(555, "100"))
        with patch.object(ownership, "_get_process_stat", side_effect=[
            (b"S", 1, 555, "100"),
            FileNotFoundError(errno.ENOENT, "leader died mid-scan"),
        ]), \
             patch.object(ownership, "_get_descendants_of", return_value={}), \
             patch.object(ownership, "_get_live_pgrp_members", return_value={777: "300"}) as scan5:
            leader_live5, leader_pgrp5, verified5 = ownership._refresh_orphaned_worker_members(proc5)
        self.assertFalse(leader_live5)
        self.assertIsNone(leader_pgrp5)
        self.assertEqual({}, verified5)
        scan5.assert_called_once_with(555)

        # Witness turned zombie mid-scan (same identity and PGID) -> pruned and scan discarded.
        proc6 = SimpleNamespace(
            _alexandria_worker_group=(555, "100"),
            _alexandria_orphaned_members={666: "200"},
        )
        with patch.object(ownership, "_get_process_stat", side_effect=[
            FileNotFoundError(errno.ENOENT, "leader reaped"),
            (b"S", 1, 555, "200"),
            (b"Z", 1, 555, "200"),
        ]), \
             patch.object(ownership, "_get_descendants_of", return_value={}), \
             patch.object(ownership, "_get_live_pgrp_members", return_value={777: "300"}) as scan6:
            _l, _p, verified6 = ownership._refresh_orphaned_worker_members(proc6)
        self.assertEqual({}, verified6)
        scan6.assert_called_once_with(555)

        # Leader left PGID mid-scan -> leader_pgrp updates to the post-scan PGID.
        proc7 = SimpleNamespace(_alexandria_worker_group=(555, "100"))
        with patch.object(ownership, "_get_process_stat", side_effect=[
            (b"S", 1, 555, "100"),
            (b"S", 1, 888, "100"),
        ]), \
             patch.object(ownership, "_get_descendants_of", return_value={}), \
             patch.object(ownership, "_get_live_pgrp_members", return_value={777: "300"}):
            leader_live7, leader_pgrp7, verified7 = ownership._refresh_orphaned_worker_members(proc7)
        self.assertTrue(leader_live7)
        self.assertEqual(888, leader_pgrp7)
        self.assertEqual({555: "100"}, verified7)

    def test_refresh_tracks_reused_pids_by_identity_across_pgrp_descendants_and_worker_pid(self):
        # Stale (777, "150") must not hide a new live same-PGID member (777, "300").
        proc = SimpleNamespace(
            _alexandria_control=Mock(),
            _alexandria_worker_group=(555, "100"),
            _alexandria_orphaned_members={666: "200", 777: "150"},
            poll=Mock(return_value=-9),
        )
        live = {
            666: (b"S", 1, 555, "200"),
            777: (b"S", 1, 555, "300"),
        }

        def fake_stat(pid):
            if pid not in live:
                raise FileNotFoundError(errno.ENOENT, "gone")
            return live[pid]

        signaled = []

        def fake_signal(pid, identity, sig):
            signaled.append((pid, identity, sig))
            if pid in live and live[pid][3] == identity:
                del live[pid]
                return True
            return False

        sigkill = getattr(signal, "SIGKILL", 9)
        with patch.object(ownership.sys, "platform", "linux"), \
             patch.object(ownership, "_get_process_stat", side_effect=fake_stat), \
             patch.object(ownership, "_get_live_pgrp_members",
                          side_effect=lambda pg: {p: s[3] for p, s in live.items() if s[2] == pg}), \
             patch.object(ownership, "_get_descendants_of", return_value={}), \
             patch.object(ownership, "_send_verified_pid_signal", side_effect=fake_signal):
            self.assertTrue(ownership._signal_orphaned_worker_group(proc, sigkill))
            self.assertFalse(ownership._is_orphaned_worker_group_running(proc))
        self.assertIn((777, "300", sigkill), signaled)
        self.assertEqual({}, live)

        # Stale (777, "150") must not hide a direct descendant (777, "300") of detached 666.
        proc2 = SimpleNamespace(
            _alexandria_worker_group=(555, "100"),
            _alexandria_orphaned_members={666: "200", 777: "150"},
        )
        live2 = {666: (b"S", 1, 666, "200"), 777: (b"S", 666, 777, "300")}
        with patch.object(ownership, "_get_process_stat",
                          side_effect=lambda p: live2[p] if p in live2 else (_ for _ in ()).throw(FileNotFoundError())), \
             patch.object(ownership, "_get_descendants_of",
                          side_effect=lambda r, i: {777: "300"} if (r, i) == (666, "200") else {}):
            _l, _p, verified2 = ownership._refresh_orphaned_worker_members(proc2)
        self.assertEqual({666: "200", 777: "300"}, verified2)

        # Descendant of detached 666 reusing dead worker_pid (555, "999") is tracked without
        # falsely setting leader_live=True, and survives a second refresh after 666 exits.
        proc3 = SimpleNamespace(
            _alexandria_worker_group=(555, "100"),
            _alexandria_orphaned_members={666: "200"},
        )
        live3 = {666: (b"S", 1, 666, "200"), 555: (b"S", 666, 555, "999")}
        with patch.object(ownership, "_get_process_stat",
                          side_effect=lambda p: live3[p] if p in live3 else (_ for _ in ()).throw(FileNotFoundError())), \
             patch.object(ownership, "_get_descendants_of",
                          side_effect=lambda r, i: {555: "999"} if (r, i) == (666, "200") else {}), \
             patch.object(ownership, "_get_live_pgrp_members", return_value={555: "999"}):
            leader_live3, leader_pgrp3, verified3 = ownership._refresh_orphaned_worker_members(proc3)
            self.assertFalse(leader_live3)
            self.assertIsNone(leader_pgrp3)
            self.assertEqual({666: "200", 555: "999"}, verified3)
            del live3[666]
            leader_live4, leader_pgrp4, verified4 = ownership._refresh_orphaned_worker_members(proc3)
            self.assertFalse(leader_live4)
            self.assertIsNone(leader_pgrp4)
            self.assertEqual({555: "999"}, verified4)

    def test_dead_state_rechecks_and_force_after_grace_orphan_wait_floor(self):
        # _send_verified_pid_signal rejects a target that turned zombie after pidfd_open.
        sent = Mock()
        pidfds = SimpleNamespace(pidfd_open=Mock(return_value=88), pidfd_send_signal=sent)
        with patch.object(ownership, "ensure_pidfd_support", return_value=pidfds), \
             patch.object(ownership, "_get_process_stat", return_value=(b"Z", 1, 555, "expected")), \
             patch.object(ownership.os, "close") as closed:
            self.assertFalse(ownership._send_verified_pid_signal(555, "expected", signal.SIGTERM))
        sent.assert_not_called()
        closed.assert_called_once_with(88)

        # _signal_orphaned_worker_group skips os.killpg if TOCTOU recheck sees changed PGID or zombie.
        for stat_value in ((b"S", 1, 999, "100"), (b"Z", 1, 555, "100")):
            with self.subTest(stat_value=stat_value):
                proc = SimpleNamespace(
                    _alexandria_control=Mock(),
                    _alexandria_worker_group=(555, "100"),
                    poll=Mock(return_value=-9),
                )
                with patch.object(ownership.sys, "platform", "linux"), \
                     patch.object(ownership, "_refresh_orphaned_worker_members",
                                  return_value=(True, 555, {555: "100"})), \
                     patch.object(ownership, "_get_process_stat", return_value=stat_value), \
                     patch.object(ownership.os, "killpg", create=True) as killpg, \
                     patch.object(ownership, "_send_verified_pid_signal", return_value=False) as pidfd_sig:
                    self.assertFalse(ownership._signal_orphaned_worker_group(proc, signal.SIGTERM))
                killpg.assert_not_called()
                pidfd_sig.assert_called_once_with(555, "100", signal.SIGTERM)

        # stop_owned_subprocess applies SUBPROCESS_TERMINATE_GRACE_SECONDS floor when force_after_grace=True.
        for force, expected_timeout in ((True, ownership.SUBPROCESS_TERMINATE_GRACE_SECONDS), (False, 0.1)):
            with self.subTest(force_after_grace=force):
                proc = SimpleNamespace(
                    _alexandria_control=Mock(),
                    _alexandria_worker_group=(555, "100"),
                    poll=Mock(return_value=-9),
                    wait=Mock(return_value=-9),
                )
                sigkill = getattr(signal, "SIGKILL", 9)
                with patch.object(ownership.sys, "platform", "linux"), \
                     patch.object(ownership.signal, "SIGKILL", sigkill, create=True), \
                     patch.object(ownership, "is_subprocess_tree_running", return_value=False), \
                     patch.object(ownership, "send_subprocess_signal"), \
                     patch.object(ownership, "_is_orphaned_worker_group_running", return_value=True), \
                     patch.object(ownership, "_wait_for_orphaned_worker_group_exit") as wait_orphan:
                    ownership.stop_owned_subprocess(proc, timeout=0.1, force_after_grace=force)
                wait_orphan.assert_called_once_with(proc, timeout=expected_timeout)


if __name__ == "__main__":
    unittest.main()
