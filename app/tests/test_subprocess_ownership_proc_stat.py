"""Cross-platform unit tests for /proc stat parsing and orphan group guards (#4059, #4005)."""
import errno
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
            (thread_dir / "children").write_bytes(b"99 \xff 100\n")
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

    def test_zombie_and_mismatched_identity_are_never_treated_as_live_or_signaled(self):
        for state, identity in ((b"Z", "100"), (b"X", "100"), (b"x", "100"), (b"S", "999")):
            with self.subTest(state=state, identity=identity):
                proc = SimpleNamespace(
                    _alexandria_control=Mock(),
                    _alexandria_worker_group=(555, "100"),
                    poll=Mock(return_value=-9),
                )
                with patch.object(ownership.sys, "platform", "linux"), \
                     patch.object(ownership, "_get_process_stat",
                                  return_value=(state, 1, 555, identity)), \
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


if __name__ == "__main__":
    unittest.main()
