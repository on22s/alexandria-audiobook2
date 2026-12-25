"""#1116: an explicit termination_grace is honoured on Linux.

WHAT THIS VERIFIES, with real processes on Linux. start_owned_subprocess used
to drop termination_grace before launching the owner, so a graceful stop never
escalated however long the work ignored TERM. Now: with an explicit grace, a
TERM-ignoring child is escalated to KILL after the grace, both for TERM sent
through the control channel and for TERM on disconnect; with no grace the
cooperative behaviour is unchanged (TERM alone never escalates); invalid
graces are refused before anything starts.
"""
import signal
import socket
import subprocess
import sys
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
