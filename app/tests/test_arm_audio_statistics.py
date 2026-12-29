import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from unittest import mock

from tests.descriptor_counts import get_descriptor_counts


def _score_without_speechmos(clip_path):
    from experiments import arm_audio_statistics as stats

    with mock.patch.dict(sys.modules, {"speechmos": None}):
        try:
            stats.dnsmos_stats(Path(clip_path))
        except ImportError:
            return
    raise AssertionError("speechmos was imported")


def _leave_a_pipe_open(_path):
    os.pipe()


def _open_and_close_a_pipe(_path):
    for descriptor in os.pipe():
        os.close(descriptor)


class DescriptorCountTests(unittest.TestCase):
    def test_only_the_steps_change_the_count(self):
        if sys.platform != "linux":
            return  # no /proc/self/fd to count
        # #4574: a descriptor that opens in this process meanwhile is not the steps' leak.
        stop = threading.Event()

        def open_and_close_sockets():
            while not stop.is_set():
                with socket.socket():
                    stop.wait(.001)

        other = threading.Thread(target=open_and_close_sockets)
        other.start()
        try:
            before, closed, leaked = get_descriptor_counts([_open_and_close_a_pipe, _leave_a_pipe_open], "unused")
        finally:
            stop.set()
            other.join()
        self.assertEqual((before, before + 2), (closed, leaked))


class ArmAudioStatisticsScopeTests(unittest.TestCase):
    def test_empty_scope_is_rejected(self):
        """A normal-looking zero-book artifact is not a measurement."""
        from experiments import arm_audio_statistics as stats

        with tempfile.TemporaryDirectory() as work:
            with self.assertRaisesRegex(SystemExit, "nothing was measured"):
                stats.collect_books(work, ["control", "tight"], 40,
                                    mock.sentinel.rng)

    def test_one_complete_pair_is_accepted(self):
        """The guard distinguishes real paired input from an empty scope."""
        from experiments import arm_audio_statistics as stats

        with tempfile.TemporaryDirectory() as work:
            for arm in ("control", "tight"):
                os.makedirs(os.path.join(work, "book", arm))
            with mock.patch.object(
                    stats, "arm_mean",
                    side_effect=[({"snr_db": 1.0}, 2),
                                 ({"snr_db": 2.0}, 2)]):
                books = stats.collect_books(
                    work, ["control", "tight"], 40, mock.sentinel.rng)
        self.assertEqual(1, len(books))
        self.assertEqual({"control": 2, "tight": 2}, books[0]["clips"])
        self.assertEqual(2.0, books[0]["arms"]["tight"]["snr_db"])

    def test_cli_keeps_readable_audio_when_history_is_corrupt(self):
        script = Path(__file__).parents[1] / "experiments/arm_audio_statistics.py"
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work) / "selection_sample_s42"
            for arm in ("control", "tight"):
                train = directory / arm / "train"
                train.mkdir(parents=True)
                with wave.open(str(train / "clip.wav"), "wb") as clip:
                    clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    clip.writeframes(b"\x00\x10" * 4096)
            (directory / "arms.json").write_text('{"seed":')
            out = Path(work) / "stats.json"
            result = subprocess.run([sys.executable, str(script), "--work", work, "--out", str(out)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual([directory.name], [row["tag"] for row in json.loads(out.read_text())["per_book"]])

    def test_regular_file_sha256_rejects_nonregular_and_toctou_without_blocking(self):
        from experiments import arm_audio_statistics as stats

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            regular = root / "clip.wav"
            payload = b"abc" * 512
            regular.write_bytes(payload)
            subdir = root / "abandoned.tmp"
            subdir.mkdir()
            self.assertIsNotNone(stats._regular_file_sha256(regular))
            self.assertEqual(64, len(stats._regular_file_sha256(regular)))
            self.assertIsNone(stats._regular_file_sha256(subdir))

            if hasattr(os, "mkfifo"):
                pipe = root / "pipe.tmp"
                os.mkfifo(pipe)
                self.assertIsNone(stats._regular_file_sha256(pipe))

            fake_fifo = mock.Mock(st_mode=stat.S_IFIFO | 0o644)
            with mock.patch.object(os, "lstat", return_value=fake_fifo), \
                    mock.patch.object(os, "open", side_effect=AssertionError("must not open non-regular entry")):
                self.assertIsNone(stats._regular_file_sha256(regular))

            closed_fds = []
            real_close = os.close

            def track_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            opened_flags = []
            real_open = os.open

            def track_open(path, flags, *args, **kwargs):
                opened_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(os, "open", side_effect=track_open), \
                    mock.patch.object(os, "fstat", return_value=fake_fifo), \
                    mock.patch.object(os, "close", side_effect=track_close):
                self.assertIsNone(stats._regular_file_sha256(regular))
            self.assertEqual(1, len(opened_flags))
            expected_flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0)
                              | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
            self.assertEqual(expected_flags, opened_flags[0])
            self.assertEqual(1, len(closed_fds))

            # Full multi-block digest must read past the first 1 MiB chunk.
            import hashlib
            prefix = b"a" * (1024 * 1024)
            large_a = root / "large_a.bin"
            large_b = root / "large_b.bin"
            payload_a = prefix + b"tail-one"
            payload_b = prefix + b"tail-two"
            large_a.write_bytes(payload_a)
            large_b.write_bytes(payload_b)
            self.assertEqual(hashlib.sha256(payload_a).hexdigest(), stats._regular_file_sha256(large_a))
            self.assertNotEqual(stats._regular_file_sha256(large_a), stats._regular_file_sha256(large_b))

            # OSError from lstat/open/fstat returns None without leaking an fd.
            with mock.patch.object(os, "lstat", side_effect=OSError("gone")):
                self.assertIsNone(stats._open_regular_file(regular))
            with mock.patch.object(os, "open", side_effect=PermissionError("denied")):
                self.assertIsNone(stats._open_regular_file(regular))
            closed_fds.clear()
            with mock.patch.object(os, "open", side_effect=track_open), \
                    mock.patch.object(os, "fstat", side_effect=OSError("fstat failed")), \
                    mock.patch.object(os, "close", side_effect=track_close):
                self.assertIsNone(stats._open_regular_file(regular))
            self.assertEqual(1, len(closed_fds))

    def test_clip_selection_and_stats_reject_nonregular_wav_entries(self):
        import numpy as np
        from experiments import arm_audio_statistics as stats

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            arm_dir = root / "control"
            train = arm_dir / "train"
            train.mkdir(parents=True)
            for idx in range(6):
                with wave.open(str(train / f"clip_{idx}.wav"), "wb") as clip:
                    clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    clip.writeframes(b"\x00\x10" * 8192)
            regular = train / "clip_0.wav"
            subdir = train / "subdir.wav"
            subdir.mkdir()
            nonregular = [subdir]
            try:
                dangling = train / "dangling.wav"
                dangling.symlink_to(root / "missing.wav")
                sym_file = train / "sym_file.wav"
                sym_file.symlink_to(regular)
                nonregular.extend([dangling, sym_file])
            except OSError:
                pass
            if hasattr(os, "mkfifo"):
                pipe = train / "abandoned.wav"
                os.mkfifo(pipe)
                nonregular.append(pipe)
                try:
                    sym_pipe = train / "sym_fifo.wav"
                    sym_pipe.symlink_to(pipe)
                    nonregular.append(sym_pipe)
                except OSError:
                    pass

            fake_speechmos = mock.MagicMock()
            fake_speechmos.dnsmos.run.return_value = {"ovrl_mos": 3.5, "sig_mos": 3.6, "bak_mos": 3.7}
            with mock.patch.dict(sys.modules, {"speechmos": fake_speechmos, "speechmos.dnsmos": fake_speechmos.dnsmos}):
                for entry in nonregular:
                    self.assertIsNone(stats.clip_stats(entry), entry)
                    self.assertIsNone(stats.dnsmos_stats(entry), entry)

                self.assertIsNotNone(stats.clip_stats(regular))
                self.assertEqual({"ovrl_mos": 3.5, "sig_mos": 3.6, "bak_mos": 3.7}, stats.dnsmos_stats(regular))

                fake_fifo = mock.Mock(st_mode=stat.S_IFIFO | 0o644)
                closed_fds = []
                real_close = os.close
                with mock.patch.object(os, "fstat", return_value=fake_fifo), \
                        mock.patch.object(os, "close", side_effect=lambda fd: (closed_fds.append(fd), real_close(fd))):
                    self.assertIsNone(stats.clip_stats(regular))
                    self.assertIsNone(stats.dnsmos_stats(regular))
                self.assertEqual(2, len(closed_fds))

            # Both --sample 0 and positive --sample skip all non-regular entries.
            mean_all, count_all = stats.arm_mean(str(arm_dir), 0, np.random.default_rng(1))
            self.assertIsNotNone(mean_all)
            self.assertEqual(6, count_all)
            mean_sampled, count_sampled = stats.arm_mean(str(arm_dir), 5, np.random.default_rng(2))
            self.assertIsNotNone(mean_sampled)
            self.assertEqual(5, count_sampled)

    def test_dnsmos_stats_missing_speechmos_does_not_open_or_leak_fd(self):
        import gc
        import warnings
        from experiments import arm_audio_statistics as stats

        with tempfile.TemporaryDirectory() as work:
            clip_path = Path(work) / "clip.wav"
            with wave.open(str(clip_path), "wb") as clip:
                clip.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                clip.writeframes(b"\x00\x10" * 16000)

            opened = []
            real_open = os.open

            def track_open(*args, **kwargs):
                opened.append(args[0])
                return real_open(*args, **kwargs)

            with mock.patch.dict(sys.modules, {"speechmos": None}), \
                    mock.patch.object(os, "open", side_effect=track_open), \
                    warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with self.assertRaises(ImportError):
                    stats.dnsmos_stats(clip_path)
                gc.collect()
                resource_warnings = [
                    str(item.message) for item in caught if issubclass(item.category, ResourceWarning)
                ]
            self.assertEqual([], opened)
            self.assertEqual([], resource_warnings)
            if sys.platform == "linux":
                before, after = get_descriptor_counts([_score_without_speechmos], clip_path)
                self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
