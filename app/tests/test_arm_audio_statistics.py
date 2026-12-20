import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
import wave
from unittest import mock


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


if __name__ == "__main__":
    unittest.main()
