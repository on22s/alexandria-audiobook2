"""The batch stops a worker that prints nothing for hours, and no other worker (#3944).

The worker of a test moves the clock of the batch, so no result depends on the speed of the computer.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hypothesis import example, given, strategies as st

import alexandria_batch_processor as batch
from tests import hypothesis_profile  # noqa: F401

MINUTE, HOUR = 60, 3600


class SimulatedTime:
    """The clock, the waits and the watchdog thread of the batch. Time passes only in sleep() and suspend()."""

    def __init__(self):
        self.now, self.wakes_at, self.watching = 0.0, None, False
        self.changed = changed = threading.Condition()
        clock = self

        class Event:
            def __init__(self):
                self.flag = False

            def is_set(self):
                return self.flag

            def set(self):
                with changed:
                    self.flag = True
                    changed.notify_all()

            def wait(self, timeout):
                with changed:
                    clock.wakes_at = wakes_at = clock.now + timeout
                    changed.notify_all()
                    changed.wait_for(lambda: self.flag or clock.now >= wakes_at)
                    clock.wakes_at = None
                    return self.flag

        class Watchdog(threading.Thread):
            def start(self):
                clock.watching = True
                super().start()

            def run(self):
                try:
                    super().run()
                finally:
                    with changed:
                        clock.watching = False
                        changed.notify_all()

        self.threading = SimpleNamespace(Event=Event, Thread=Watchdog, Lock=threading.Lock)
        self.time = SimpleNamespace(monotonic=lambda: self.now, sleep=lambda seconds: None)

    def _wait_for_watchdog(self):
        """Go on when the watchdog has seen the time, and waits again or has ended."""
        self.changed.wait_for(lambda: not self.watching or (self.wakes_at is not None and self.wakes_at > self.now))

    def sleep(self, seconds):
        """Let time pass until its end, or until the watchdog has stopped the worker."""
        end = self.now + seconds
        with self.changed:
            self._wait_for_watchdog()
            while self.watching and self.now < end:
                self.now = min(end, self.wakes_at)
                self.changed.notify_all()
                self._wait_for_watchdog()
            self.now = max(self.now, end) if self.watching else self.now

    def suspend(self, seconds):
        """The computer sleeps. On Windows its clock goes on, and every wait ends when it wakes up."""
        with self.changed:
            self._wait_for_watchdog()
            self.now += seconds
            self.changed.notify_all()
            self._wait_for_watchdog()


class ScriptedWorker(io.RawIOBase):
    """A worker that does (action, seconds, output) steps and then ends well. It is also the pipe that the batch reads."""

    def __init__(self, clock, steps):
        self.clock, self.steps = clock, iter(steps)
        self.returncode = self.stopped_at = None
        self.pid = 99999999
        # The same classes as the pipe of a real Popen(encoding=...), so that a line ends where it really does.
        self.stdout = io.TextIOWrapper(io.BufferedReader(self), encoding="utf-8", errors="replace")

    def readable(self):
        return True

    def readinto(self, buffer):
        for action, seconds, output in self.steps:
            action(seconds)
            if self.returncode is not None:
                return 0
            if output:
                buffer[:len(output)] = output
                return len(output)
        if self.returncode is None:
            self.returncode = 0
        return 0

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def stop(self, _process, **_options):
        if self.returncode is None:
            self.returncode, self.stopped_at = -9, self.clock.now


class BatchCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"GGUF")
        self.screen = io.StringIO()

    def make_book(self, name):
        path = self.root / name
        path.write_bytes(name.encode())
        return str(path)

    def save_work(self, folder, book):
        """Leave a finished clip of this book in a run folder, as a stopped Preparer does."""
        folder = self.root / folder
        folder.mkdir(exist_ok=True)
        record = {"identity": {"audio": {"path": book, "sha256": hashlib.sha256(book.encode()).hexdigest()}}, "artifacts": {}}
        (folder / ".run_manifest.json").write_text(json.dumps(record), encoding="utf-8")
        (folder / "sample_0000.wav").touch()

    def replace_in_batch(self, **names):
        for name, value in names.items():
            replaced = patch.object(batch, name, value)
            replaced.start()
            self.addCleanup(replaced.stop)

    def make_processor(self, **options):
        return batch.BatchProcessor(str(self.model), skip_disk_check=True, **options)


class SilentWorkerTests(BatchCase):
    def run_worker(self, *steps, screen=None, ended=False):
        """Return the hour at which the batch stopped this worker, or None, and what the user is told."""
        clock = SimulatedTime()
        script = [(getattr(clock, action), seconds, output) for action, seconds, output in steps]
        worker, processor = ScriptedWorker(clock, script), self.make_processor()
        if ended:
            worker.poll = lambda: 1
        with patch.object(batch, "threading", clock.threading), patch.object(batch, "time", clock.time), \
                patch.object(batch, "start_owned_subprocess", lambda *a, **k: worker), \
                patch.object(batch, "stop_owned_subprocess", worker.stop), \
                patch("sys.stdout", screen(clock) if screen else self.screen), \
                self.assertLogs(batch.logger, "INFO") as logs:
            processor.process_file(self.make_book("book.wav"), 1, 1)
        reasons = [item.get("reason", "") for item in processor.results["failed"]]
        self.assertEqual(1, len(reasons))  # No worker here makes a ZIP, so each book ends in this list.
        return worker.stopped_at and worker.stopped_at / HOUR, "\n".join([*logs.output, *reasons])

    def test_a_worker_that_prints_goes_on_for_as_long_as_it_needs(self):
        for name, output in (("lines", b"[INFO] a clip is done\n"), ("a progress bar", b"\r 10%|#         |"),
                             ("only carriage returns", b"\r"), ("dots", b".")):
            with self.subTest(output=name):
                stopped, log = self.run_worker(*[("sleep", 10 * MINUTE, output)] * 6 * 30)
                self.assertIsNone(stopped, log)

    def test_a_worker_that_hangs_is_stopped_after_hours_and_the_message_helps(self):
        for name, output in (("no output at all", b""), ("a line", b"[INFO] Loading\n"), ("half a line", b"Loading ..."),
                             ("a progress bar", b"\r 10%|#         |")):
            with self.subTest(before=name):
                self.save_work("dataset_temp", "book.wav")
                began = 5 if output else 0
                steps = [("sleep", HOUR, output)] * began
                stopped, log = self.run_worker(*steps, ("sleep", 20 * HOUR, b""))
                self.assertIsNotNone(stopped, "still running after 20 silent hours")
                self.assertTrue(began + 2 <= stopped <= began + 4, stopped)
                self.assertRegex(log, r"printed nothing for \d+ hours")
                for text in ("is kept in", "dataset_temp", "dataset_temp_kept_", "same command again", "without --force"):
                    self.assertIn(text, log)
        # With long waits, a hanging worker would stay for up to twice the limit.
        self.assertLessEqual(batch.WATCHDOG_INTERVAL_SECONDS * 10, batch.WORKER_SILENCE_LIMIT_SECONDS)

    def test_the_message_promises_no_work_if_there_is_none(self):
        """A worker that hangs while it transcribes leaves nothing to go on with."""
        stopped, log = self.run_worker(("sleep", 20 * HOUR, b""))
        self.assertIsNotNone(stopped)
        self.assertIn("had not finished a step that can be kept", log)
        self.assertNotIn("is kept in", log)

    def test_the_message_is_about_the_work_of_this_book(self):
        """A worker that hangs at once has not moved the work of other books aside, and not looked for its own."""
        self.save_work("dataset_temp", "other.wav")
        _, log = self.run_worker(("sleep", 20 * HOUR, b""))
        self.assertIn("had not finished a step that can be kept", log)
        self.assertNotIn("is kept in", log)
        self.save_work("dataset_temp_kept_abc", "book.wav")
        _, log = self.run_worker(("sleep", 20 * HOUR, b""))
        self.assertIn(f"is kept in {self.root / 'dataset_temp_kept_abc'}. To go on with it, run the same command", log)

    def test_a_hanging_child_of_a_worker_that_has_ended_is_stopped_too(self):
        """The child holds the pipe open, so the batch still waits for output."""
        stopped, log = self.run_worker(("sleep", HOUR, b"the worker crashed\n"), ("sleep", 20 * HOUR, b""), ended=True)
        self.assertIsNotNone(stopped, "still waiting after 20 silent hours")
        self.assertRegex(log, r"printed nothing for \d+ hours")

    def test_the_hours_that_the_computer_sleeps_do_not_count(self):
        stopped, log = self.run_worker(("sleep", HOUR, b"working\n"), ("suspend", 30 * HOUR, b""),
                                       ("sleep", HOUR, b"working\n"))
        self.assertIsNone(stopped, log)

    def test_a_terminal_that_holds_the_output_does_not_count(self):
        """Selected text in a Windows console, or Ctrl+S, stops print(). The worker then waits for the batch."""
        class HeldScreen(io.StringIO):
            def __init__(self, clock):
                super().__init__()
                self.clock = clock

            def write(self, text):
                if "hold" in text:
                    self.clock.sleep(30 * HOUR)
                return super().write(text)

        stopped, log = self.run_worker(("sleep", 1, b"hold\n"), ("sleep", HOUR, b"working\n"), screen=HeldScreen)
        self.assertIsNone(stopped, log)

    @given(pauses=st.lists(st.integers(1, 9 * 60), min_size=1, max_size=8),
           output=st.sampled_from((b"line\n", b"\r50%", b".", b"\xe2\x96\x88", b"\n")))
    @example(pauses=[60] * 26, output=b"line\n")
    @example(pauses=[119, 119, 239], output=b".")
    def test_only_the_longest_silence_decides(self, pauses, output):
        stopped, log = self.run_worker(*[("sleep", pause * MINUTE, output) for pause in pauses])
        if max(pauses) <= 2 * 60:
            self.assertIsNone(stopped, log)
        elif max(pauses) >= 4 * 60:
            self.assertIsNotNone(stopped, log)
        if stopped is not None:
            silent_since = max(at for index in range(len(pauses)) if (at := sum(pauses[:index]) / 60) < stopped)
            self.assertTrue(2 <= stopped - silent_since <= 4, (stopped, silent_since))


HANGING_THEN_GOOD = '''
import os, subprocess, sys, time, zipfile
audio, output = (sys.argv[sys.argv.index(name) + 1] for name in ("--audio", "--output"))
if "hangs" in audio:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    print("half a line", child.pid, "hangs now", end="", flush=True)
    open("the worker hangs", "w").close()
    while not os.path.exists("let the worker end"):
        time.sleep(.05)
    child.kill()
    child.wait()
else:
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("metadata.jsonl", '{"audio_filepath":"train/clip.wav"}\\n')
        archive.writestr("train/clip.wav", b"clip")
'''


class RealWorkerTests(BatchCase):
    def test_a_hanging_worker_ends_with_its_children_and_the_next_book_is_made(self):
        import psutil
        (self.root / "alexandria_preparer_rocm_compatible.py").write_text(HANGING_THEN_GOOD, encoding="utf-8")
        clock, start, children, helpers = SimulatedTime(), batch.start_owned_subprocess, [], []

        def let_hours_pass(process):
            """Real processes, simulated hours: time passes only when the worker hangs and the watchdog runs."""
            give_up = time.monotonic() + 60
            while not (clock.watching and Path("the worker hangs").exists()) and process.poll() is None \
                    and time.monotonic() < give_up:
                time.sleep(.01)
            children.extend(psutil.Process(process.pid).children(recursive=True)[1:])
            clock.sleep(20 * HOUR)
            Path("let the worker end").touch()

        def start_and_watch(command, **options):
            process = start(command, **options)
            if "hangs" in " ".join(command):
                helpers.append(threading.Thread(target=let_hours_pass, args=(process,)))
                helpers[0].start()
            return process

        processor = self.make_processor()
        self.replace_in_batch(threading=clock.threading, time=clock.time, start_owned_subprocess=start_and_watch,
                              get_audio_duration_seconds=lambda path: 60, log_gpu_stats=lambda *a: None,
                              __file__=str(self.root / "alexandria_batch_processor.py"))
        books = [self.make_book("hangs.wav"), self.make_book("next.wav")]
        with patch("sys.stdout", self.screen), self.assertLogs(batch.logger, "INFO"):
            finished = processor.run(books)
        helpers[0].join()
        self.assertFalse(finished)
        self.assertEqual([books[1]], [item["file"] for item in processor.results["succeeded"]])
        self.assertRegex(processor.results["failed"][0].get("reason", "ended by itself"), "printed nothing for")
        self.assertIn("half a line", self.screen.getvalue())
        self.assertTrue(children)
        self.assertEqual([], [child for child in children if child.is_running() and child.status() != "zombie"])


if __name__ == "__main__":
    unittest.main()
