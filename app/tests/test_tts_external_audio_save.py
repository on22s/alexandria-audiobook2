"""Safety, durability, and type-validation tests for external TTS audio saving (#4157).

Covers ``TTSEngine._save_external_prediction`` and ``TTSEngine._save_external_audio``:
- non-sequence/non-string predictions and integer file descriptors never crash or close caller fds;
- symlinks, Windows reparse points, FIFOs, directories, and oversized files are refused without blocking;
- Windows O_NOFOLLOW-absent fallback verifies fstat regular-file mode and (st_dev, st_ino);
- valid 244-255 byte output filenames stage with a short temp prefix without ENAMETOOLONG;
- staged audio is flushed and fsynced before validation and publication, and cleaned up on any failure
  without masking the original error;
- symlink output targets are refused, while valid WAV responses keep byte-identical parity.
"""
import contextlib
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from hypothesis import example, given, strategies as st
import numpy as np
import soundfile as sf

from audio_validation import GeneratedAudioError
from external_tts_client import ExternalPrediction
from tests import hypothesis_profile
from tests.test_windows_file_identity import SimulatedWindows
import tts
from tts import TTSEngine

MAX_EXTERNAL_AUDIO_BYTES = 64 * 1024 * 1024


def _make_wav_bytes(frames=2400, rate=24000, channels=1, subtype="PCM_16"):
    buf = io.BytesIO()
    t = np.arange(frames, dtype=np.float32) / float(rate)
    mono = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    samples = mono if channels == 1 else np.tile(mono[:, None], (1, channels))
    sf.write(buf, samples, rate, format="WAV", subtype=subtype)
    return buf.getvalue()


def _write_pcm16_wav(path, frames=2400, rate=24000):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x01\x00" * frames)


def _new_engine():
    return TTSEngine.__new__(TTSEngine)


def _capture_failures(fn):
    failures = []
    token = tts._TTS_FAILURES.set(failures)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = fn()
    finally:
        tts._TTS_FAILURES.reset(token)
    return result, failures


class ExternalPredictionValidationTests(unittest.TestCase):
    def test_malformed_predictions_return_false_and_record_invalid_audio(self):
        engine = _new_engine()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = root / "valid.wav"
            valid.write_bytes(_make_wav_bytes())
            output = root / "output.wav"
            bad_results = [
                (),
                [],
                {"x": 1},
                {0: str(valid)},
                None,
                123,
                True,
                False,
                str(valid),
                b"audio.wav",
                (None,),
                ("",),
                (123,),
                (True,),
                ("bad\x00path.wav",),
                (["nested.wav"],),
                ({"path": str(valid)},),
            ]
            for bad in bad_results:
                with self.subTest(bad=bad):
                    with patch.object(tts.os, "lstat", side_effect=AssertionError("should not lstat")):
                        ok, failures = _capture_failures(
                            lambda b=bad: engine._save_external_prediction(b, str(output), None, "Hello.")
                        )
                    self.assertFalse(ok)
                    self.assertFalse(output.exists())
                    self.assertEqual(1, len(failures))
                    self.assertEqual("invalid_audio", failures[0].category)
                    self.assertIn("no audio file", failures[0].detail.lower())

    def test_integer_fd_prediction_is_rejected_and_caller_fd_stays_open_and_readable(self):
        engine = _new_engine()
        payload = _make_wav_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output.wav"
            backing = tempfile.TemporaryFile()
            backing.write(payload)
            backing.flush()
            backing.seek(0)
            dup_fd = os.dup(backing.fileno())
            backing.close()
            try:
                ok, failures = _capture_failures(
                    lambda: engine._save_external_prediction((dup_fd,), str(output), None, "Hello.")
                )
                self.assertFalse(ok)
                self.assertFalse(output.exists())
                self.assertEqual(1, len(failures))
                self.assertEqual("invalid_audio", failures[0].category)
                # Caller's open fd must remain open, unclosed, and readable from offset 0.
                info = os.fstat(dup_fd)
                self.assertEqual(len(payload), info.st_size)
                self.assertEqual(b"RIFF", os.read(dup_fd, 4))
            finally:
                os.close(dup_fd)

    def test_external_prediction_object_is_closed_on_invalid_and_valid_results(self):
        engine = _new_engine()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output.wav"

            bad_dir = root / "pred_bad"
            bad_dir.mkdir()
            bad_pred = ExternalPrediction(None, bad_dir)
            ok, failures = _capture_failures(
                lambda: engine._save_external_prediction(bad_pred, str(output), None, "Hi")
            )
            self.assertFalse(ok)
            self.assertEqual(1, len(failures))
            self.assertFalse(bad_dir.exists())

            good_dir = root / "pred_good"
            good_dir.mkdir()
            src = good_dir / "audio.wav"
            raw = _make_wav_bytes()
            src.write_bytes(raw)
            good_pred = ExternalPrediction(str(src), good_dir)
            ok, failures = _capture_failures(
                lambda: engine._save_external_prediction(good_pred, str(output), None, "Hi")
            )
            self.assertTrue(ok)
            self.assertEqual([], failures)
            self.assertEqual(raw, output.read_bytes())
            self.assertFalse(good_dir.exists())

            err_dir = root / "pred_err"
            err_dir.mkdir()
            fifo = err_dir / "audio.fifo"
            os.mkfifo(fifo)
            err_pred = ExternalPrediction(str(fifo), err_dir)
            with self.assertRaisesRegex(GeneratedAudioError, "regular file"):
                engine._save_external_prediction(err_pred, str(output), None, "Hi")
            self.assertFalse(err_dir.exists())

    def test_missing_and_empty_regular_files_preserve_failure_contract(self):
        engine = _new_engine()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output.wav"

            missing = root / "missing.wav"
            ok, failures = _capture_failures(
                lambda: engine._save_external_prediction((str(missing),), str(output), None, "Hello")
            )
            self.assertFalse(ok)
            self.assertEqual(1, len(failures))
            self.assertEqual("invalid_audio", failures[0].category)
            self.assertIn("no audio file", failures[0].detail.lower())

            empty = root / "empty.wav"
            empty.write_bytes(b"")
            ok, failures = _capture_failures(
                lambda: engine._save_external_prediction((str(empty),), str(output), None, "Hello")
            )
            self.assertFalse(ok)
            self.assertEqual(1, len(failures))
            self.assertEqual("invalid_audio", failures[0].category)
            self.assertIn("empty audio file", failures[0].detail.lower())

    def test_cancelled_prediction_returns_false_without_saving(self):
        engine = _new_engine()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.wav"
            src.write_bytes(_make_wav_bytes())
            output = root / "output.wav"
            cancelled = threading.Event()
            cancelled.set()
            ok, failures = _capture_failures(
                lambda: engine._save_external_prediction((str(src),), str(output), cancelled, "Hello")
            )
            self.assertFalse(ok)
            self.assertEqual([], failures)
            self.assertFalse(output.exists())

    def test_prediction_with_non_str_text_and_unencodable_path_returns_false(self):
        engine = _new_engine()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output.wav"
            regular = root / "file.wav"
            regular.write_bytes(b"RIFF")
            not_a_dir_child = str(regular / "child.wav")
            loop_dir = root / "pred_loop"
            os.symlink(loop_dir, loop_dir)
            long_src = str(root / ("a" * 300 + ".wav"))
            for result, text in (
                ((), None),
                (("\ud800",), "Hi"),
                ((not_a_dir_child,), "Hi"),
                ((str(loop_dir / "a.wav"),), "Hi"),
                ((long_src,), "Hi"),
            ):
                with self.subTest(result=result, text=text):
                    ok, failures = _capture_failures(
                        lambda r=result, t=text: engine._save_external_prediction(r, str(output), None, t)
                    )
                    self.assertFalse(ok)
                    self.assertEqual(1, len(failures))
                    self.assertEqual("invalid_audio", failures[0].category)
            denied_src = root / "denied.wav"
            denied_src.write_bytes(b"RIFF")
            real_lstat = os.lstat

            def deny_lstat(path):
                if path == str(denied_src):
                    raise PermissionError(13, "denied", path)
                return real_lstat(path)

            with patch.object(tts.os, "lstat", side_effect=deny_lstat):
                ok, failures = _capture_failures(
                    lambda: engine._save_external_prediction((str(denied_src),), str(output), None, "Hi")
                )
            self.assertFalse(ok)
            self.assertEqual(1, len(failures))
            self.assertEqual("invalid_audio", failures[0].category)

    def test_prediction_rejects_fifo_and_zero_size_reparse_point_as_non_regular(self):
        engine = _new_engine()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "pred.fifo"
            os.mkfifo(fifo)
            output = root / "output.wav"
            # FIFO has st_size==0 on POSIX; prediction must NOT misclassify it as empty regular audio.
            with self.assertRaisesRegex(GeneratedAudioError, "regular file"):
                engine._save_external_prediction((str(fifo),), str(output), None, "Hi")

            zero = root / "zero_reparse.wav"
            zero.write_bytes(b"")
            real_lstat = os.lstat

            def reparse_lstat(path):
                info = real_lstat(path)
                if path == str(zero):
                    return SimpleNamespace(
                        st_mode=stat.S_IFREG | 0o600,
                        st_dev=info.st_dev,
                        st_ino=info.st_ino,
                        st_size=0,
                        st_file_attributes=0x400,
                    )
                return info

            with patch.object(tts.os, "lstat", side_effect=reparse_lstat):
                with self.assertRaisesRegex(GeneratedAudioError, "regular file"):
                    engine._save_external_prediction((str(zero),), str(output), None, "Hi")

    def test_external_generate_custom_handles_bad_prediction_and_symlink_cleanly(self):
        engine = TTSEngine({"tts": {"mode": "external", "url": "http://127.0.0.1:7860"}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "out.wav"
            output.write_bytes(b"prior")
            target = root / "real.wav"
            target.write_bytes(_make_wav_bytes())
            link = root / "link.wav"
            os.symlink(target, link)

            backing = tempfile.TemporaryFile()
            backing.write(_make_wav_bytes())
            backing.flush()
            backing.seek(0)
            dup_fd = os.dup(backing.fileno())
            backing.close()
            try:
                for returned in ({"x": 1}, (dup_fd,), (str(link),)):
                    with self.subTest(returned=type(returned).__name__):
                        fake_client = SimpleNamespace(
                            predict_compatible=lambda _r=returned, **kw: _r
                        )
                        with patch.object(engine, "_external_endpoint", return_value=(fake_client, threading.Lock())):
                            ok, failures = _capture_failures(
                                lambda: engine._external_generate_custom(
                                    "Hello.", "", "A", {"A": {"voice": "Ryan"}}, str(output)
                                )
                            )
                        self.assertFalse(ok)
                        self.assertEqual(b"prior", output.read_bytes())
                        self.assertEqual(1, len(failures))
                        self.assertEqual("invalid_audio", failures[0].category)
                self.assertEqual(b"RIFF", os.read(dup_fd, 4))
            finally:
                os.close(dup_fd)
                engine.close_external()


class ExternalAudioSafetyTests(unittest.TestCase):
    def test_symlink_source_is_rejected_without_copying_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "outside_secret.wav"
            target.write_bytes(_make_wav_bytes())
            link = root / "provider_link.wav"
            os.symlink(target, link)
            dangling = root / "dangling_link.wav"
            os.symlink(root / "nonexistent.wav", dangling)
            output = root / "output.wav"
            output.write_bytes(b"prior audio")

            for candidate in (link, dangling):
                with self.subTest(candidate=candidate.name):
                    with self.assertRaisesRegex(GeneratedAudioError, "regular file"):
                        TTSEngine._save_external_audio(str(candidate), str(output))
                    self.assertEqual(b"prior audio", output.read_bytes())
                    self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            engine = _new_engine()
            with self.assertRaisesRegex(GeneratedAudioError, "regular file"):
                engine._save_external_prediction((str(link),), str(output), None, "Hi")
            self.assertEqual(b"prior audio", output.read_bytes())

    def test_fifo_source_is_rejected_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root / "provider.fifo"
            os.mkfifo(fifo)
            output = root / "output.wav"
            outcome = []
            done = threading.Event()

            def run():
                try:
                    TTSEngine._save_external_audio(str(fifo), str(output))
                    outcome.append(("returned", None))
                except (GeneratedAudioError, OSError, ValueError) as exc:
                    outcome.append(("raised", exc))
                finally:
                    done.set()

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            self.assertTrue(done.wait(2.0), "_save_external_audio blocked on a FIFO source")
            self.assertEqual(1, len(outcome))
            self.assertEqual("raised", outcome[0][0])
            self.assertIsInstance(outcome[0][1], GeneratedAudioError)
            self.assertFalse(output.exists())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

    def test_fifo_swapped_after_lstat_opens_nonblocking_and_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            regular = root / "regular.wav"
            regular.write_bytes(_make_wav_bytes())
            fifo = root / "swapped.fifo"
            os.mkfifo(fifo)
            output = root / "output.wav"
            real_open = os.open
            seen_flags = []

            def open_swapped(path, flags, *args, **kwargs):
                if path == str(regular):
                    seen_flags.append(flags)
                    return real_open(str(fifo), flags, *args, **kwargs)
                return real_open(path, flags, *args, **kwargs)

            done = threading.Event()
            outcome = []

            def run():
                try:
                    with patch.object(tts.os, "open", side_effect=open_swapped):
                        TTSEngine._save_external_audio(str(regular), str(output))
                    outcome.append(("returned", None))
                except (GeneratedAudioError, OSError, ValueError) as exc:
                    outcome.append(("raised", exc))
                finally:
                    done.set()

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            self.assertTrue(done.wait(2.0), "open() blocked on a swapped FIFO")
            self.assertEqual(1, len(outcome))
            self.assertEqual("raised", outcome[0][0])
            self.assertIsInstance(outcome[0][1], GeneratedAudioError)
            self.assertEqual(1, len(seen_flags))
            self.assertTrue(seen_flags[0] & os.O_NONBLOCK)
            self.assertTrue(seen_flags[0] & os.O_NOFOLLOW)
            self.assertFalse(output.exists())

            # Also verify fstat S_ISREG rejects non-regular mode even if (st_dev, st_ino) match.
            real_fstat = os.fstat

            def fifo_mode_same_ino_fstat(fd):
                info = real_fstat(fd)
                return SimpleNamespace(
                    st_mode=stat.S_IFIFO | 0o600,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=info.st_size,
                )

            with patch.object(tts.os, "fstat", side_effect=fifo_mode_same_ino_fstat):
                with self.assertRaisesRegex(GeneratedAudioError, "changed|regular file"):
                    TTSEngine._save_external_audio(str(regular), str(output))
            self.assertFalse(output.exists())

    def test_directory_and_bad_path_types_are_rejected_without_touching_fd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subdir = root / "subdir"
            subdir.mkdir()
            valid = root / "valid.wav"
            valid.write_bytes(_make_wav_bytes())
            output = root / "output.wav"

            with self.assertRaisesRegex(GeneratedAudioError, "regular file"):
                TTSEngine._save_external_audio(str(subdir), str(output))

            backing = tempfile.TemporaryFile()
            backing.write(b"keep-open")
            backing.flush()
            backing.seek(0)
            dup_fd = os.dup(backing.fileno())
            backing.close()
            try:
                for bad_source in (dup_fd, None, "", b"bytes.wav", "bad\x00.wav"):
                    with self.subTest(bad_source=bad_source):
                        with self.assertRaises(GeneratedAudioError):
                            TTSEngine._save_external_audio(bad_source, str(output))
                self.assertEqual(b"keep-open", os.read(dup_fd, 9))
            finally:
                os.close(dup_fd)

            for bad_output in (123, None, "", b"out.wav", "out\x00.wav"):
                with self.subTest(bad_output=bad_output):
                    with patch.object(tts.os, "lstat", side_effect=AssertionError("should not lstat")), \
                         self.assertRaisesRegex(ValueError, "output path"):
                        TTSEngine._save_external_audio(str(valid), bad_output)

            with self.assertRaisesRegex(ValueError, "symlink|non-regular"):
                TTSEngine._save_external_audio(str(valid), str(subdir))

    def test_oversized_source_is_rejected_at_lstat_fstat_and_streaming_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output.wav"

            # 1. Rejected immediately at lstat using a sparse file (0 disk blocks allocated, no open).
            oversized = root / "oversized.wav"
            with open(oversized, "wb") as handle:
                handle.truncate(MAX_EXTERNAL_AUDIO_BYTES + 1)
            with patch.object(tts.os, "open", side_effect=AssertionError("should not open oversized")), \
                 self.assertRaisesRegex(GeneratedAudioError, "maximum size"):
                TTSEngine._save_external_audio(str(oversized), str(output))
            self.assertFalse(output.exists())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 2. Rejected at fstat if file grew between lstat and open.
            small = root / "small.wav"
            small.write_bytes(_make_wav_bytes())
            real_lstat = os.lstat
            real_fstat = os.fstat

            def fake_fstat(fd):
                info = real_fstat(fd)
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=MAX_EXTERNAL_AUDIO_BYTES + 1,
                )

            with patch.object(tts.os, "fstat", side_effect=fake_fstat):
                with self.assertRaisesRegex(GeneratedAudioError, "maximum size"):
                    TTSEngine._save_external_audio(str(small), str(output))
            self.assertFalse(output.exists())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 3. Rejected during chunked streaming read if stream yields more bytes than cap.
            class _GrowingReader:
                def __init__(self):
                    self.calls = 0

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self, size):
                    self.calls += 1
                    return b"\x00" * size

            real_fdopen = os.fdopen

            def fake_fdopen(fd, mode, *args, **kwargs):
                if mode == "rb":
                    os.close(fd)
                    return _GrowingReader()
                return real_fdopen(fd, mode, *args, **kwargs)

            with patch.object(tts.os, "lstat", side_effect=real_lstat), \
                 patch.object(tts.os, "fdopen", side_effect=fake_fdopen):
                with self.assertRaisesRegex(GeneratedAudioError, "maximum size"):
                    TTSEngine._save_external_audio(str(small), str(output))
            self.assertFalse(output.exists())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 4. Exact-cap size (64 MiB) is NOT rejected by size guards (reaches validation).
            exact_cap = root / "exact_cap.wav"
            exact_cap.write_bytes(b"not wav")
            exact_validated = []

            def fake_exact_lstat(path):
                info = real_lstat(path)
                if path == str(exact_cap):
                    return SimpleNamespace(
                        st_mode=info.st_mode,
                        st_dev=info.st_dev,
                        st_ino=info.st_ino,
                        st_size=MAX_EXTERNAL_AUDIO_BYTES,
                    )
                return info

            def fake_exact_fstat(fd):
                info = real_fstat(fd)
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=MAX_EXTERNAL_AUDIO_BYTES,
                )

            class _ExactCapReader:
                def __init__(self):
                    self.remaining = MAX_EXTERNAL_AUDIO_BYTES

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self, size):
                    if self.remaining <= 0:
                        return b""
                    n = min(size, self.remaining)
                    self.remaining -= n
                    return b"\x00" * n

            class _CountingWriter:
                def __init__(self, inner):
                    self.inner = inner
                    self.written = 0

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return self.inner.__exit__(*args)

                def write(self, data):
                    self.written += len(data)
                    return len(data)

                def flush(self):
                    self.inner.flush()

                def fileno(self):
                    return self.inner.fileno()

            def exact_fdopen(fd, mode, *args, **kwargs):
                if mode == "rb":
                    os.close(fd)
                    return _ExactCapReader()
                return _CountingWriter(real_fdopen(fd, mode, *args, **kwargs))

            def spy_validate_exact(path, context):
                exact_validated.append((path, context))
                raise GeneratedAudioError("reached validation after exact cap")

            with patch.object(tts.os, "lstat", side_effect=fake_exact_lstat), \
                 patch.object(tts.os, "fstat", side_effect=fake_exact_fstat), \
                 patch.object(tts.os, "fdopen", side_effect=exact_fdopen), \
                 patch("audio_validation.validate_generated_audio", side_effect=spy_validate_exact):
                with self.assertRaisesRegex(GeneratedAudioError, "reached validation after exact cap"):
                    TTSEngine._save_external_audio(str(exact_cap), str(output))
            self.assertEqual(1, len(exact_validated))
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

    def test_empty_source_and_truncated_during_read_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output.wav"

            empty = root / "empty.wav"
            empty.write_bytes(b"")
            with patch.object(tts.os, "open", side_effect=AssertionError("should not open empty")), \
                 self.assertRaisesRegex(GeneratedAudioError, "empty"):
                TTSEngine._save_external_audio(str(empty), str(output))

            small = root / "small.wav"
            small.write_bytes(_make_wav_bytes())
            real_fstat = os.fstat

            def zero_fstat(fd):
                info = real_fstat(fd)
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=0,
                )

            with patch.object(tts.os, "fstat", side_effect=zero_fstat):
                with self.assertRaisesRegex(GeneratedAudioError, "empty"):
                    TTSEngine._save_external_audio(str(small), str(output))

            class _EmptyReader:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self, _size):
                    return b""

            real_fdopen = os.fdopen

            def fake_fdopen(fd, mode, *args, **kwargs):
                if mode == "rb":
                    os.close(fd)
                    return _EmptyReader()
                return real_fdopen(fd, mode, *args, **kwargs)

            with patch.object(tts.os, "fdopen", side_effect=fake_fdopen), \
                 patch.object(tts.os, "fsync", side_effect=AssertionError("should not fsync empty")), \
                 patch("audio_validation.validate_generated_audio", side_effect=AssertionError("should not validate")):
                with self.assertRaisesRegex(GeneratedAudioError, "empty"):
                    TTSEngine._save_external_audio(str(small), str(output))
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

    def test_windows_no_nofollow_fallback_and_reparse_point_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.wav"
            other = root / "other.wav"
            raw = _make_wav_bytes()
            src.write_bytes(raw)
            other.write_bytes(raw)
            output = root / "output.wav"

            # 1. Valid regular file succeeds under SimulatedWindows when O_NOFOLLOW is absent.
            real_open = os.open

            def open_without_nofollow(path, flags, *args, **kwargs):
                return real_open(path, flags, *args, **kwargs)

            os_without_nofollow = SimpleNamespace(
                **{
                    name: getattr(os, name)
                    for name in dir(os)
                    if name != "O_NOFOLLOW"
                }
            )
            with SimulatedWindows():
                os_without_nofollow.lstat = os.lstat
                os_without_nofollow.fstat = os.fstat
                os_without_nofollow.stat = os.stat
                os_without_nofollow.open = open_without_nofollow
                with patch.object(tts, "os", os_without_nofollow):
                    self.assertTrue(TTSEngine._save_external_audio(str(src), str(output)))
                self.assertEqual(raw, output.read_bytes())

            # 2. TOCTOU swap without O_NOFOLLOW is caught via (st_dev, st_ino) mismatch.
            output2 = root / "output2.wav"

            def open_swapped_file(path, flags, *args, **kwargs):
                if path == str(src):
                    return real_open(str(other), flags, *args, **kwargs)
                return real_open(path, flags, *args, **kwargs)

            with SimulatedWindows():
                os_without_nofollow.lstat = os.lstat
                os_without_nofollow.fstat = os.fstat
                os_without_nofollow.stat = os.stat
                os_without_nofollow.open = open_swapped_file
                with patch.object(tts, "os", os_without_nofollow):
                    with self.assertRaisesRegex(GeneratedAudioError, "changed|regular file"):
                        TTSEngine._save_external_audio(str(src), str(output2))
                self.assertFalse(output2.exists())

            # 3. Windows reparse point attribute (0x400) is rejected on source lstat, fstat, and output.
            real_lstat = os.lstat

            # Also verify st_dev-only mismatch is caught when st_ino matches.
            real_fstat = os.fstat

            def diff_dev_fstat(fd):
                info = real_fstat(fd)
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev + 1,
                    st_ino=info.st_ino,
                    st_size=info.st_size,
                )

            with patch.object(tts.os, "fstat", side_effect=diff_dev_fstat):
                with self.assertRaisesRegex(GeneratedAudioError, "changed|regular file"):
                    TTSEngine._save_external_audio(str(src), str(output2))

            # Verify O_BINARY flag is forwarded to os.open when present on os (Windows).
            binary_flags = []

            def record_binary_open(path, flags, *args, **kwargs):
                if path == str(src):
                    binary_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)

            with patch.object(tts.os, "O_BINARY", 0x8000, create=True), \
                 patch.object(tts.os, "open", side_effect=record_binary_open):
                self.assertTrue(TTSEngine._save_external_audio(str(src), str(output2)))
            self.assertEqual(1, len(binary_flags))
            self.assertTrue(binary_flags[0] & 0x8000)

            def reparse_src_lstat(path):
                info = real_lstat(path)
                if path == str(src):
                    return SimpleNamespace(
                        st_mode=stat.S_IFREG | 0o600,
                        st_dev=info.st_dev,
                        st_ino=info.st_ino,
                        st_size=info.st_size,
                        st_file_attributes=0x400,
                    )
                return info

            with patch.object(tts.os, "lstat", side_effect=reparse_src_lstat):
                with self.assertRaisesRegex(GeneratedAudioError, "regular file"):
                    TTSEngine._save_external_audio(str(src), str(output2))

            def reparse_src_fstat(fd):
                info = real_fstat(fd)
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=info.st_dev,
                    st_ino=info.st_ino,
                    st_size=info.st_size,
                    st_file_attributes=0x400,
                )

            with patch.object(tts.os, "fstat", side_effect=reparse_src_fstat):
                with self.assertRaisesRegex(GeneratedAudioError, "changed|regular file"):
                    TTSEngine._save_external_audio(str(src), str(output2))

            def reparse_dst_lstat(path):
                info = real_lstat(path)
                if path == str(output):
                    return SimpleNamespace(
                        st_mode=stat.S_IFREG | 0o600,
                        st_dev=info.st_dev,
                        st_ino=info.st_ino,
                        st_size=info.st_size,
                        st_file_attributes=0x400,
                    )
                return info

            with patch.object(tts.os, "lstat", side_effect=reparse_dst_lstat), \
                 patch.object(tts.os, "open", side_effect=AssertionError("should not open for reparse dst")), \
                 patch.object(tts.tempfile, "mkstemp", side_effect=AssertionError("should not stage for reparse dst")):
                with self.assertRaisesRegex(ValueError, "symlink|non-regular"):
                    TTSEngine._save_external_audio(str(src), str(output))

            # 4. Windows cloud/WebDAV st_ino == 0 compatibility: equal (dev, 0) passes,
            # while dev mismatch, ino mismatch, or size mismatch is rejected.
            ino0_out = root / "ino0_out.wav"

            def make_ino0_lstat(path):
                info = real_lstat(path)
                if path == str(src):
                    return SimpleNamespace(
                        st_mode=info.st_mode,
                        st_dev=5,
                        st_ino=0,
                        st_size=info.st_size,
                    )
                return info

            def ino0_fstat_same(fd):
                info = real_fstat(fd)
                return SimpleNamespace(
                    st_mode=info.st_mode,
                    st_dev=5,
                    st_ino=0,
                    st_size=info.st_size,
                )

            with patch.object(tts.os, "lstat", side_effect=make_ino0_lstat), \
                 patch.object(tts.os, "fstat", side_effect=ino0_fstat_same):
                self.assertTrue(TTSEngine._save_external_audio(str(src), str(ino0_out)))
            self.assertEqual(raw, ino0_out.read_bytes())

            for label, f_dev, f_ino, f_size in (
                ("dev", 6, 0, len(raw)),
                ("ino", 5, 99, len(raw)),
                ("size", 5, 0, len(raw) + 1),
            ):
                with self.subTest(ino0_mismatch=label):
                    def ino0_fstat_bad(fd, _d=f_dev, _i=f_ino, _s=f_size):
                        info = real_fstat(fd)
                        return SimpleNamespace(
                            st_mode=info.st_mode,
                            st_dev=_d,
                            st_ino=_i,
                            st_size=_s,
                        )

                    with patch.object(tts.os, "lstat", side_effect=make_ino0_lstat), \
                         patch.object(tts.os, "fstat", side_effect=ino0_fstat_bad):
                        with self.assertRaisesRegex(GeneratedAudioError, "changed|regular file"):
                            TTSEngine._save_external_audio(str(src), str(output2))

            # 5. Windows reparse point planted on output_path during validation is rejected before publish.
            reparse_raced = root / "reparse_raced.wav"
            from audio_validation import validate_generated_audio as real_validate

            def plant_reparse_target(staging_path, *args, **kwargs):
                res = real_validate(staging_path, *args, **kwargs)
                reparse_raced.write_bytes(b"prior")
                return res

            def lstat_reparse_raced(path):
                info = real_lstat(path)
                if path == str(reparse_raced):
                    return SimpleNamespace(
                        st_mode=stat.S_IFREG | 0o600,
                        st_dev=info.st_dev,
                        st_ino=info.st_ino,
                        st_size=info.st_size,
                        st_file_attributes=0x400,
                    )
                return info

            with patch.object(tts.os, "lstat", side_effect=lstat_reparse_raced), \
                 patch("audio_validation.validate_generated_audio", side_effect=plant_reparse_target), \
                 patch.object(tts, "publish_audio_output", side_effect=AssertionError("should not publish")):
                with self.assertRaisesRegex(ValueError, "symlink|non-regular"):
                    TTSEngine._save_external_audio(str(src), str(reparse_raced))

    def test_valid_244_to_255_byte_output_filenames_succeed_without_enametoolong(self):
        raw = _make_wav_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.wav"
            src.write_bytes(raw)
            for name_len in (244, 250, 255):
                with self.subTest(name_len=name_len):
                    filename = ("a" * (name_len - 4)) + ".wav"
                    self.assertEqual(name_len, len(filename.encode("utf-8")))
                    output = root / filename
                    self.assertTrue(TTSEngine._save_external_audio(str(src), str(output)))
                    self.assertTrue(output.is_file())
                    self.assertEqual(raw, output.read_bytes())
                    self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

    def test_fsync_runs_on_staged_descriptor_before_validation_and_publication(self):
        raw = _make_wav_bytes(frames=48000)  # > 64 KiB to exercise multi-chunk streaming
        self.assertGreater(len(raw), 64 * 1024)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.wav"
            src.write_bytes(raw)
            output = root / "output.wav"
            events = []
            read_sizes = []
            real_fsync = os.fsync
            real_fdopen = os.fdopen
            real_publish = tts.publish_audio_output
            from audio_validation import validate_generated_audio as real_validate

            class _ReadSpy:
                def __init__(self, inner):
                    self.inner = inner

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return self.inner.__exit__(*args)

                def read(self, size=-1):
                    read_sizes.append(size)
                    return self.inner.read(size)

            def spy_fdopen(fd, mode, *args, **kwargs):
                handle = real_fdopen(fd, mode, *args, **kwargs)
                return _ReadSpy(handle) if mode == "rb" else handle

            def spy_fsync(fd):
                info = os.fstat(fd)
                events.append(("fsync", info.st_size))
                return real_fsync(fd)

            def spy_validate(path, *args, **kwargs):
                events.append(("validate", os.path.basename(path)))
                return real_validate(path, *args, **kwargs)

            def spy_publish(staging_path, output_path, cancelled=None):
                events.append(("publish", os.path.basename(staging_path)))
                return real_publish(staging_path, output_path, cancelled)

            with patch.object(tts.os, "fdopen", side_effect=spy_fdopen), \
                 patch.object(tts.os, "fsync", side_effect=spy_fsync), \
                 patch("audio_validation.validate_generated_audio", side_effect=spy_validate), \
                 patch.object(tts, "publish_audio_output", side_effect=spy_publish):
                self.assertTrue(TTSEngine._save_external_audio(str(src), str(output)))

            self.assertEqual(["fsync", "validate", "publish"], [kind for kind, _ in events])
            self.assertGreaterEqual(len(read_sizes), 2)
            self.assertTrue(all(0 < size <= 64 * 1024 for size in read_sizes))
            self.assertEqual(len(raw), events[0][1])
            self.assertTrue(events[1][1].startswith(".ext-audio."))
            self.assertTrue(events[1][1].endswith(".tmp"))
            self.assertEqual(raw, output.read_bytes())

    def test_cleanup_on_failure_preserves_original_error_and_prior_output(self):
        raw = _make_wav_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.wav"
            src.write_bytes(raw)
            output = root / "output.wav"
            output.write_bytes(b"prior wav")

            # 1. fsync failure cleans staging temp file and preserves prior output.
            with patch.object(tts.os, "fsync", side_effect=OSError("disk flush failed")):
                with self.assertRaisesRegex(OSError, "disk flush failed"):
                    TTSEngine._save_external_audio(str(src), str(output))
            self.assertEqual(b"prior wav", output.read_bytes())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 2. Cleanup OSError during validation failure must NOT mask the original GeneratedAudioError.
            bad = root / "bad.wav"
            bad.write_bytes(b"not a wav at all")
            removed = []
            real_remove = os.remove

            def failing_remove(path):
                removed.append(path)
                raise PermissionError(13, "denied", path)

            try:
                with patch.object(tts.os, "remove", side_effect=failing_remove):
                    with self.assertLogs("tts", level="WARNING"):
                        with self.assertRaisesRegex(GeneratedAudioError, "undecodable"):
                            TTSEngine._save_external_audio(str(bad), str(output))
                self.assertEqual(1, len(removed))
                self.assertEqual(b"prior wav", output.read_bytes())
            finally:
                for leftover in removed:
                    if os.path.exists(leftover):
                        real_remove(leftover)

            # 3. Cancelled mid-stream returns False, preserves prior output, and cleans staging.
            cancelled = threading.Event()
            real_fdopen = os.fdopen

            class _CancellingReader:
                def __init__(self, inner):
                    self.inner = inner

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return self.inner.__exit__(*args)

                def read(self, size):
                    chunk = self.inner.read(size)
                    cancelled.set()
                    return chunk

            def wrap_fdopen(fd, mode, *args, **kwargs):
                handle = real_fdopen(fd, mode, *args, **kwargs)
                if mode == "rb":
                    return _CancellingReader(handle)
                return handle

            with patch.object(tts.os, "fdopen", side_effect=wrap_fdopen), \
                 patch.object(tts.os, "fsync", side_effect=AssertionError("should not fsync cancelled")), \
                 patch("audio_validation.validate_generated_audio", side_effect=AssertionError("should not validate")):
                self.assertFalse(TTSEngine._save_external_audio(str(src), str(output), cancelled))
            self.assertEqual(b"prior wav", output.read_bytes())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 4. Cancelled before mkstemp avoids creating any staging file.
            already_cancelled = threading.Event()
            already_cancelled.set()
            with patch.object(tts.tempfile, "mkstemp", side_effect=AssertionError("should not stage")):
                self.assertFalse(TTSEngine._save_external_audio(str(src), str(output), already_cancelled))
            self.assertEqual(b"prior wav", output.read_bytes())

            # 5. Cancelled during validation stops before publish_audio_output.
            late_cancelled = threading.Event()
            from audio_validation import validate_generated_audio as real_validate

            def cancel_in_validate(staging_path, *args, **kwargs):
                res = real_validate(staging_path, *args, **kwargs)
                late_cancelled.set()
                return res

            with patch("audio_validation.validate_generated_audio", side_effect=cancel_in_validate), \
                 patch.object(tts, "publish_audio_output", side_effect=AssertionError("should not publish")):
                self.assertFalse(TTSEngine._save_external_audio(str(src), str(output), late_cancelled))
            self.assertEqual(b"prior wav", output.read_bytes())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 6. fdopen failure closes raw descriptors cleanly without leaking fds or staging files.
            real_open = os.open
            real_mkstemp = tempfile.mkstemp
            for fail_mode in ("rb", "wb"):
                with self.subTest(fail_mode=fail_mode):
                    opened_fds = []

                    def track_open(path, flags, *args, _fds=opened_fds, **kwargs):
                        fd = real_open(path, flags, *args, **kwargs)
                        if path == str(src):
                            _fds.append(fd)
                        return fd

                    def track_mkstemp(*args, _fds=opened_fds, **kwargs):
                        fd, path = real_mkstemp(*args, **kwargs)
                        _fds.append(fd)
                        return fd, path

                    def failing_fdopen(fd, mode, *args, _target=fail_mode, **kwargs):
                        if mode == _target:
                            raise OSError(f"fdopen failed on {mode}")
                        return real_fdopen(fd, mode, *args, **kwargs)

                    with patch.object(tts.os, "open", side_effect=track_open), \
                         patch.object(tts.tempfile, "mkstemp", side_effect=track_mkstemp), \
                         patch.object(tts.os, "fdopen", side_effect=failing_fdopen):
                        with self.assertRaisesRegex(OSError, f"fdopen failed on {fail_mode}"):
                            TTSEngine._save_external_audio(str(src), str(output))
                    self.assertEqual(2, len(opened_fds))
                    for fd in opened_fds:
                        with self.assertRaises(OSError):
                            os.fstat(fd)
                    self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 7. os.close(src_fd) and os.close(dst_fd) failures in finally must not mask original fdopen error.
            real_close = os.close
            for close_target in ("src", "dst"):
                with self.subTest(close_target=close_target):
                    tracked_fds = []

                    def track_src_open(path, flags, *args, _t=close_target, _fds=tracked_fds, **kwargs):
                        fd = real_open(path, flags, *args, **kwargs)
                        if _t == "src" and path == str(src):
                            _fds.append(fd)
                        return fd

                    def track_dst_mkstemp(*args, _t=close_target, _fds=tracked_fds, **kwargs):
                        fd, path = real_mkstemp(*args, **kwargs)
                        if _t == "dst":
                            _fds.append(fd)
                        return fd, path

                    def fail_tracked_close(fd, _fds=tracked_fds):
                        if fd in _fds:
                            real_close(fd)
                            raise OSError(9, "bad fd on close")
                        return real_close(fd)

                    with patch.object(tts.os, "open", side_effect=track_src_open), \
                         patch.object(tts.tempfile, "mkstemp", side_effect=track_dst_mkstemp), \
                         patch.object(tts.os, "fdopen", side_effect=RuntimeError("original fdopen error")), \
                         patch.object(tts.os, "close", side_effect=fail_tracked_close):
                        with self.assertLogs("tts", level="WARNING"):
                            with self.assertRaisesRegex(RuntimeError, "original fdopen error"):
                                TTSEngine._save_external_audio(str(src), str(output))
                    self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 8. publish_audio_output returning False does not call record_tts_audio.
            with patch.object(tts, "publish_audio_output", return_value=False), \
                 patch.object(tts, "record_tts_audio", side_effect=AssertionError("should not record")):
                self.assertFalse(TTSEngine._save_external_audio(str(src), str(output)))
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 9. Successful copy closes src_fd and dst_fd exactly once via file handles (no double-close).
            raw_fds = []
            closed_fds = []

            def track_raw_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if path == str(src):
                    raw_fds.append(fd)
                return fd

            def track_raw_mkstemp(*args, **kwargs):
                fd, path = real_mkstemp(*args, **kwargs)
                raw_fds.append(fd)
                return fd, path

            def spy_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            with patch.object(tts.os, "open", side_effect=track_raw_open), \
                 patch.object(tts.tempfile, "mkstemp", side_effect=track_raw_mkstemp), \
                 patch.object(tts.os, "close", side_effect=spy_close):
                self.assertTrue(TTSEngine._save_external_audio(str(src), str(output)))
            self.assertEqual(2, len(raw_fds))
            self.assertTrue(set(raw_fds).isdisjoint(closed_fds))

            # 10. Non-FileNotFoundError from os.lstat(output_path) propagates instead of being swallowed.
            real_lstat = os.lstat

            def deny_dst_lstat(path):
                if path == str(output):
                    raise PermissionError(13, "denied", path)
                return real_lstat(path)

            with patch.object(tts.os, "lstat", side_effect=deny_dst_lstat), \
                 patch.object(tts.os, "open", side_effect=AssertionError("should not open")):
                with self.assertRaisesRegex(PermissionError, "denied"):
                    TTSEngine._save_external_audio(str(src), str(output))

    def test_symlink_output_path_is_rejected_before_copy_and_before_publish(self):
        raw = _make_wav_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.wav"
            src.write_bytes(raw)
            victim = root / "victim.wav"
            victim.write_bytes(b"do not touch")
            out_link = root / "out_link.wav"
            os.symlink(victim, out_link)

            # 1. Pre-existing symlink and dangling symlink at output_path are rejected immediately.
            dangling_out = root / "dangling_out.wav"
            os.symlink(root / "missing_victim.wav", dangling_out)
            for link_out in (out_link, dangling_out):
                with self.subTest(link_out=link_out.name):
                    with patch.object(tts.os, "open", side_effect=AssertionError("should not open for symlink dst")), \
                         patch.object(tts.tempfile, "mkstemp", side_effect=AssertionError("should not stage")), \
                         self.assertRaisesRegex(ValueError, "symlink|non-regular"):
                        TTSEngine._save_external_audio(str(src), str(link_out))
                    self.assertTrue(link_out.is_symlink())
            self.assertEqual(b"do not touch", victim.read_bytes())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            # 2. Output path turned into a symlink after staging is rejected before publish.
            raced_output = root / "raced.wav"
            from audio_validation import validate_generated_audio as real_validate

            def plant_symlink(staging_path, *args, **kwargs):
                result = real_validate(staging_path, *args, **kwargs)
                os.symlink(victim, raced_output)
                return result

            with patch("audio_validation.validate_generated_audio", side_effect=plant_symlink):
                with self.assertRaisesRegex(ValueError, "symlink|non-regular"):
                    TTSEngine._save_external_audio(str(src), str(raced_output))
            self.assertTrue(raced_output.is_symlink())
            self.assertEqual(b"do not touch", victim.read_bytes())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

    def test_valid_wav_parity_including_pathlib_and_relative_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "pcm16.wav"
            _write_pcm16_wav(src, frames=4800)
            expected = src.read_bytes()

            out_path = root / "published.wav"
            self.assertTrue(TTSEngine._save_external_audio(src, out_path))
            self.assertEqual(expected, out_path.read_bytes())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

            engine = _new_engine()
            list_out = root / "published_list.wav"
            self.assertTrue(engine._save_external_prediction([str(src)], str(list_out), None, "Hi"))
            self.assertEqual(expected, list_out.read_bytes())

            # Bare filename with empty os.path.dirname(output_path) stages in "." safely.
            cwd = os.getcwd()
            os.chdir(root)
            seen_dirs = []
            real_mkstemp = tempfile.mkstemp

            def record_dir_mkstemp(*args, **kwargs):
                seen_dirs.append(kwargs.get("dir"))
                return real_mkstemp(*args, **kwargs)

            try:
                with patch.object(tts.tempfile, "mkstemp", side_effect=record_dir_mkstemp):
                    self.assertTrue(TTSEngine._save_external_audio(str(src), "bare_output.wav"))
                self.assertEqual(["."], seen_dirs)
                self.assertEqual(expected, (root / "bare_output.wav").read_bytes())
                self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))
            finally:
                os.chdir(cwd)


_BAD_PREDICTION_STRATEGY = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10_000, 10_000),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=40),
    st.binary(max_size=40),
    st.dictionaries(st.one_of(st.integers(0, 5), st.text(max_size=10)), st.text(max_size=20), max_size=4),
    st.just(()),
    st.just([]),
    st.tuples(st.one_of(st.none(), st.booleans(), st.integers(-100, 100), st.just(""), st.text(max_size=10).map(lambda s: s + "\x00x"))),
    st.lists(st.one_of(st.none(), st.booleans(), st.integers(-100, 100), st.just("")), min_size=1, max_size=3),
)


class ExternalAudioPropertyTests(unittest.TestCase):
    def test_property_tests_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(3, len(configured))
        for name, item_settings in configured.items():
            with self.subTest(name=name):
                self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, item_settings)

    @given(bad_result=_BAD_PREDICTION_STRATEGY)
    @example(bad_result=())
    @example(bad_result={"x": 1})
    @example(bad_result=None)
    @example(bad_result=(0,))
    @example(bad_result=("bad\x00.wav",))
    def test_property_malformed_predictions_never_crash_or_close_fd(self, bad_result):
        engine = _new_engine()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out.wav"
            with patch.object(tts.os, "lstat", side_effect=AssertionError("should not lstat")):
                ok, failures = _capture_failures(
                    lambda: engine._save_external_prediction(bad_result, str(output), None, "Synthetic line.")
                )
            self.assertFalse(ok)
            self.assertFalse(output.exists())
            self.assertEqual(1, len(failures))
            self.assertEqual("invalid_audio", failures[0].category)

    @given(
        stem=st.one_of(
            st.text(
                alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-",
                min_size=1,
                max_size=251,
            ),
            st.integers(min_value=240, max_value=251).map(lambda n: "x" * n),
        )
    )
    @example(stem="a" * 240)
    @example(stem="a" * 251)
    def test_property_valid_long_output_filenames_up_to_255_bytes_succeed(self, stem):
        filename = f"{stem}.wav"
        self.assertLessEqual(len(filename.encode("utf-8")), 255)
        raw = _make_wav_bytes(frames=240)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src.wav"
            src.write_bytes(raw)
            output = root / filename
            self.assertTrue(TTSEngine._save_external_audio(str(src), str(output)))
            self.assertEqual(raw, output.read_bytes())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))

    @given(
        frames=st.integers(min_value=240, max_value=4800),
        channels=st.sampled_from((1, 2)),
        subtype=st.sampled_from(("PCM_16", "FLOAT")),
    )
    @example(frames=2400, channels=1, subtype="PCM_16")
    def test_property_valid_wav_round_trips_byte_identically_with_fsync(self, frames, channels, subtype):
        engine = _new_engine()
        raw = _make_wav_bytes(frames=frames, channels=channels, subtype=subtype)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "provider.wav"
            src.write_bytes(raw)
            output = root / "published.wav"
            fsynced = []
            real_fsync = os.fsync

            def record_fsync(fd):
                fsynced.append(os.fstat(fd).st_size)
                return real_fsync(fd)

            with patch.object(tts.os, "fsync", side_effect=record_fsync):
                ok = engine._save_external_prediction((str(src),), str(output), None, "Synthetic line.")
            self.assertTrue(ok)
            self.assertEqual([len(raw)], fsynced)
            self.assertEqual(raw, output.read_bytes())
            self.assertEqual([], list(root.glob(".ext-audio.*.tmp")))


if __name__ == "__main__":
    unittest.main()
