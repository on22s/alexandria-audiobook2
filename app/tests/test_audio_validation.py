"""Atomic publication of generated PCM, including interrupted writes."""
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
import numpy as np
import soundfile as sf

import audio_validation as audio
from tests import hypothesis_profile  # noqa: F401 - activate the shared profile
from tests.test_support import create_test_symlink_or_skip


class GeneratedWavTests(unittest.TestCase):
    @given(prior=st.booleans(), frames=st.integers(0, 99), channels=st.sampled_from((1, 2)))
    @example(prior=False, frames=4, channels=1)
    @example(prior=True, frames=50, channels=2)
    def test_interrupted_write_never_publishes_a_prefix(self, prior, frames, channels):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'render.wav'
            if prior:
                sf.write(output, np.full(32, .25), 24000)
            before = {p: p.read_bytes() for p in Path(tmp).iterdir()}
            write = sf.write

            def interrupted(file, data, rate, **kwargs):
                write(file, data[:frames], rate, **kwargs)
                self.assertEqual(before.get(output), output.read_bytes() if output.exists() else None)
                if os.name == 'posix':
                    # SoundFile's file-object callbacks can swallow kernel write errors.
                    self.assertIsInstance(file, int)
                    os.fstat(file)  # The writer must leave the descriptor open for fsync.
                raise OSError('disk full')

            with patch.object(sf, 'write', side_effect=interrupted), self.assertRaisesRegex(OSError, 'disk full'):
                audio.save_generated_wav(np.full((100, channels), -.5), 24000, output)
            self.assertEqual(before, {p: p.read_bytes() for p in Path(tmp).iterdir()})

    def test_invalid_samples_fail_before_output_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'prior.wav'
            sf.write(output, np.ones(32), 24000)
            before = output.read_bytes()
            invalid_samples = (
                np.nan, [np.nan, 0.], np.zeros((4, 3)), np.zeros((0, 2)), ['bad'],
                np.array([0, 1.25], dtype=np.float32), np.array([[-1.25, 0]], dtype=np.float64),
            )
            for invalid in invalid_samples:
                with self.subTest(invalid=invalid), patch.object(audio, 'ensure_audio_output') as admission:
                    with self.assertRaises(audio.GeneratedAudioError):
                        audio.save_generated_wav(invalid, 24000, output)
                    admission.assert_not_called()
                    self.assertEqual(before, output.read_bytes())
                    self.assertEqual([output], list(output.parent.iterdir()))

    def test_valid_but_short_wav_cannot_replace_the_prior_take(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'render.wav'
            sf.write(output, np.ones(128), 24000)
            before = output.read_bytes()
            write = sf.write

            def short(file, data, rate, **kwargs):
                write(file, data[:50], rate, **kwargs)

            with patch.object(sf, 'write', side_effect=short), self.assertRaisesRegex(
                    audio.GeneratedAudioError, '50.*100'):
                audio.save_generated_wav(np.zeros(100), 24000, output)
            self.assertEqual(before, output.read_bytes())
            self.assertEqual([output], list(output.parent.iterdir()))

    def test_changed_stage_is_never_published_or_cleaned_up_as_ours_if_replaced(self):
        for replaced in (True, False):
            with self.subTest(replaced=replaced):
                self._check_stage_change(replaced)

    def _check_stage_change(self, replaced):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'render.wav'
            sf.write(output, np.ones(128), 24000)
            before = output.read_bytes()
            validate = audio.validate_generated_audio

            def change(staged, *args, **kwargs):
                validate(staged, *args, **kwargs)
                if replaced:
                    other = Path(tmp) / 'other.wav'
                    other.write_bytes(b'foreign')
                    os.replace(other, staged)
                else:
                    Path(staged).write_bytes(b'bad')

            with patch.object(audio, 'validate_generated_audio', side_effect=change), self.assertRaisesRegex(
                    audio.GeneratedAudioError, 'changed'):
                audio.save_generated_wav(np.zeros(100), 24000, output)
            self.assertEqual(before, output.read_bytes())
            self.assertEqual([b'foreign'] if replaced else [],
                             [p.read_bytes() for p in output.parent.iterdir() if p != output])

    def test_success_syncs_complete_pcm_closes_and_replaces_once(self):
        for dtype in (np.float32, np.float64, np.int16, np.int32):
            for channels in (None, 1, 2):
                with self.subTest(dtype=dtype, channels=channels):
                    self._check_publication(dtype, channels)

    def _check_publication(self, dtype, channels):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, reference = root / 'window-0.wav', root / 'reference.wav'
            if np.issubdtype(dtype, np.integer):
                bounds = np.iinfo(dtype)
                samples = np.linspace(bounds.min, bounds.max, 200, dtype=dtype)
            else:
                samples = np.linspace(-1, 1, 200, dtype=dtype)
            if channels:
                samples = samples.reshape(-1, channels)
            sf.write(reference, samples, 44100)
            expected = reference.read_bytes()
            sf.write(output, samples[::-1], 44100)
            if os.name != 'nt':
                output.chmod(0o640)
            before, mode = output.read_bytes(), stat.S_IMODE(output.stat().st_mode)
            sync, replace = os.fsync, os.replace
            synced = []

            def observe_sync(fd):
                self.assertEqual(before, output.read_bytes())
                staged, = set(root.iterdir()) - {output, reference}
                self.assertRegex(staged.name, r'^window-0\.wav\.pending\.[0-9a-f]{32}$')
                self.assertTrue(os.path.samestat(staged.stat(), os.fstat(fd)))
                self.assertEqual(expected, staged.read_bytes())
                synced.append((staged, fd))
                sync(fd)

            def observe_replace(src, dst):
                (staged, fd), = synced
                self.assertEqual(staged, Path(src))
                self.assertEqual(output, Path(dst))
                self.assertEqual(before, output.read_bytes())
                with self.assertRaises(OSError):
                    os.fstat(fd)
                replace(src, dst)

            with patch.object(os, 'fsync', side_effect=observe_sync), \
                    patch.object(os, 'replace', side_effect=observe_replace) as swap:
                self.assertIs(output, audio.save_generated_wav(samples, 44100, output))
            swap.assert_called_once()
            self.assertEqual(mode, stat.S_IMODE(output.stat().st_mode))
            self.assertEqual(expected, output.read_bytes())
            self.assertEqual({reference, output}, set(root.iterdir()))
            output.unlink()
            self.assertEqual(str(output), audio.save_generated_wav(samples, 44100, str(output)))
            self.assertEqual(expected, output.read_bytes())
            self.assertEqual(stat.S_IMODE(reference.stat().st_mode), stat.S_IMODE(output.stat().st_mode))

    def test_sync_and_replace_errors_leave_no_partial_or_temporary_file(self):
        for operation in ('fsync', 'replace'):
            for prior in (False, True):
                with self.subTest(operation=operation, prior=prior), tempfile.TemporaryDirectory() as tmp:
                    output = Path(tmp) / 'render.wav'
                    if prior:
                        sf.write(output, np.zeros(32), 24000)
                    before = {p: p.read_bytes() for p in Path(tmp).iterdir()}
                    with patch.object(os, operation, side_effect=PermissionError('denied')) as fail:
                        with self.assertRaisesRegex(PermissionError, 'denied'):
                            audio.save_generated_wav(np.ones(32), 24000, output)
                    fail.assert_called_once()
                    self.assertEqual(before, {p: p.read_bytes() for p in Path(tmp).iterdir()})

    def test_windows_sharing_errors_retry_only_the_swap_and_stop(self):
        for code, persistent in ((32, False), (5, True)):
            with self.subTest(code=code):
                self._check_sharing_error(code, persistent)

    def _check_sharing_error(self, code, persistent):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'render.wav'
            sf.write(output, np.zeros(32), 24000)
            before = output.read_bytes()
            error = PermissionError('busy')
            error.winerror = code
            replace = os.replace
            attempts = []

            def locked(src, dst):
                self.assertEqual(before, output.read_bytes())
                attempts.append(src)
                if persistent or len(attempts) == 1:
                    raise error
                replace(src, dst)

            with patch.object(os, 'replace', side_effect=locked), patch('time.sleep') as sleep, \
                    patch.object(sf, 'write', wraps=sf.write) as write:
                if persistent:
                    with self.assertRaisesRegex(PermissionError, 'busy'):
                        audio.save_generated_wav(np.ones(32), 24000, output)
                    self.assertEqual(before, output.read_bytes())
                else:
                    audio.save_generated_wav(np.ones(32), 24000, output)
                    self.assertNotEqual(before, output.read_bytes())
            write.assert_called_once()
            self.assertEqual(5 if persistent else 2, len(attempts))
            self.assertEqual(1, len(set(attempts)))
            self.assertEqual(len(attempts) - 1, sleep.call_count)
            self.assertEqual([output], list(output.parent.iterdir()))

    def test_refuses_links_and_special_destinations_before_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'prior.wav'
            sf.write(target, np.zeros(32), 24000)
            before = target.read_bytes()
            folder = root / 'folder.wav'
            folder.mkdir()
            destinations = [folder]
            if hasattr(os, 'mkfifo'):
                fifo = root / 'fifo.wav'
                os.mkfifo(fifo)
                destinations.append(fifo)
            link = root / 'link.wav'
            broken = root / 'broken.wav'
            alias = root / 'alias'
            create_test_symlink_or_skip(link, target)
            create_test_symlink_or_skip(broken, root / 'missing.wav')
            create_test_symlink_or_skip(alias, root, target_is_directory=True)
            destinations.extend((link, broken, alias / target.name, str(target) + os.sep))
            names = set(root.iterdir())
            for output in destinations:
                with self.subTest(output=output), patch.object(sf, 'write') as write:
                    with self.assertRaises(audio.GeneratedAudioError):
                        audio.save_generated_wav(np.ones(32), 24000, output)
                    write.assert_not_called()
                    self.assertEqual(names, set(root.iterdir()))
                    self.assertEqual(before, target.read_bytes())
                    self.assertTrue(link.is_symlink() and broken.is_symlink())
