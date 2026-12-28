"""Atomic publication of generated PCM, including interrupted writes."""
import errno
import os
from pathlib import Path
import stat
import tempfile
import unicodedata
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
import numpy as np
import soundfile as sf

import audio_validation as audio
from tests import hypothesis_profile  # noqa: F401 - activate the shared profile
from tests.test_support import create_test_symlink_or_skip


class SpeechUnitTests(unittest.TestCase):
    @given(text=st.text(alphabet=st.characters(min_codepoint=0xff61, max_codepoint=0xffdc)))
    @example(text='ｶﾀｶﾅ')
    @example(text='ﾡￂ')
    @example(text='｡｢｣､･')
    @example(text='ｽｰﾊﾟｰ')
    @example(text='ﾊﾞﾅﾅ')
    @example(text='ﾞﾟ\uffa0')
    @example(text='ｰ')
    def test_halfwidth_kana_and_hangul_count_four_units_per_letter(self, text):
        # isalpha() also accepts voicing marks and the Hangul filler.
        letters = sum(' LETTER ' in unicodedata.name(char, '') for char in text)
        self.assertEqual(4 * (letters + text.count('ｰ')), audio._count_speech_units(text))

    def test_voicing_marks_and_hangul_fillers_add_no_speech_units_or_duration(self):
        for text, spoken, units in (
            ('ｶﾞ', 'ガ', 4),
            ('ﾊﾟ', 'パ', 4),
            ('ﾊﾞﾅﾅ', 'バナナ', 12),
            ('ﾊﾟﾊﾟ', 'パパ', 8),
            ('ｶﾞ' * 10, 'ガ' * 10, 40),
            ('ﾊﾟ' * 10, 'パ' * 10, 40),
            ('ｶﾞ' * 20, 'ガ' * 20, 80),
            ('안녕하세요' + '\uffa0' * 15, '안녕하세요', 20),
            ('안녕하세요' + '\u3164' * 15, '안녕하세요', 20),
        ):
            with self.subTest(text=text):
                self.assertEqual(units, audio._count_speech_units(spoken))
                self.assertEqual(units, audio._count_speech_units(text))
                self.assertEqual(audio.get_minimum_speech_duration(spoken),
                                 audio.get_minimum_speech_duration(text))
                self.assertEqual(audio.get_maximum_speech_duration(spoken),
                                 audio.get_maximum_speech_duration(text))

    def test_halfwidth_text_uses_the_same_duration_bounds_as_fullwidth_text(self):
        halfwidth = 'ｶﾅ･ﾡￂ' * 5
        fullwidth = 'カナ・ㄱㅏ' * 5
        self.assertEqual(1.0, audio.get_minimum_speech_duration(halfwidth))
        self.assertEqual(audio.get_maximum_speech_duration(fullwidth),
                         audio.get_maximum_speech_duration(halfwidth))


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
                os.fstat(file.fileno())  # The stream must stay open for fsync.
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

    def test_batch_keeps_the_os_error_after_a_short_write_and_saves_the_next_chunk(self):
        from tts import TTSEngine

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prior, following = root / 'temp_batch_10.wav', root / 'temp_batch_11.wav'
            sf.write(prior, np.ones(32), 24000)
            before = prior.read_bytes()
            failure = OSError(errno.EFBIG, os.strerror(errno.EFBIG))
            write = os.write

            def limited_write(fd, data):
                # A file-size limit first permits a partial write, then reports EFBIG.
                available = 512 - os.lseek(fd, 0, os.SEEK_CUR)
                if available <= 0:
                    raise failure
                return write(fd, data[:available])

            with patch.object(os, 'write', limited_write):
                engine = TTSEngine.__new__(TTSEngine)
                result, duration = engine.save_batch_waveforms(
                    [np.zeros(1000), np.zeros(24)], [10, 11], 24000, root)
            self.assertEqual({'failed': [(10, str(failure))], 'completed': [11]}, result)
            self.assertEqual(24 / 24000, duration)
            self.assertEqual(before, prior.read_bytes())
            self.assertEqual(24, sf.info(following).frames)
            self.assertEqual({prior, following}, set(root.iterdir()))

    def test_final_header_write_error_survives_a_normal_encoder_return(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'render.wav'
            write = os.write
            failure = OSError(errno.ENOSPC, 'header update failed')

            def fail_header_update(fd, data):
                # libsndfile rewrites the header after the PCM and can ignore a short write here.
                if os.lseek(fd, 0, os.SEEK_CUR) == 0 and os.fstat(fd).st_size > len(data):
                    raise failure
                return write(fd, data)

            with patch.object(os, 'write', fail_header_update), self.assertRaises(OSError) as raised:
                audio.save_generated_wav(np.ones(1000), 24000, output)
            self.assertIs(failure, raised.exception)
            self.assertEqual([], list(output.parent.iterdir()))

    def test_stage_cleanup_error_preserves_primary_sync_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'render.wav'
            sf.write(output, np.zeros(32), 24000)
            prior = output.read_bytes()
            sync_error = OSError(errno.ENOSPC, "sync failed")
            cleanup_error = PermissionError(errno.EACCES, "cleanup denied")
            with patch.object(os, 'fsync', side_effect=sync_error), \
                    patch.object(Path, 'unlink', side_effect=cleanup_error), \
                    self.assertLogs(audio.__name__, 'WARNING') as logged:
                with self.assertRaises(OSError) as raised:
                    audio.save_generated_wav(np.ones(32), 24000, output)
            self.assertIs(sync_error, raised.exception)
            self.assertIn("Could not remove staged WAV", logged.output[0])
            self.assertIn(f"errno {errno.EACCES}", logged.output[0])
            self.assertNotIn("cleanup denied", logged.output[0])
            self.assertEqual(prior, output.read_bytes())
            self.assertEqual(1, len(list(output.parent.glob("*.pending.*"))))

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

    def test_a_reserved_empty_slot_gets_the_mode_of_a_new_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            descriptor, slot = tempfile.mkstemp(suffix='.wav', dir=tmp)
            os.close(descriptor)
            fresh = Path(tmp) / 'fresh.wav'
            for output in (slot, fresh):
                audio.save_generated_wav(np.zeros(8), 24000, output)
            self.assertEqual(fresh.read_bytes(), Path(slot).read_bytes())
            self.assertEqual(stat.S_IMODE(fresh.stat().st_mode), stat.S_IMODE(os.stat(slot).st_mode))

    def test_long_file_name_leaves_room_for_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / ('x' * 251 + '.wav')
            audio.save_generated_wav(np.zeros(8), 24000, output)
            self.assertEqual(8, sf.info(output).frames)
            self.assertEqual([output], list(output.parent.iterdir()))

    def test_linked_ancestor_still_saves_in_the_real_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'real' / 'book').mkdir(parents=True)
            create_test_symlink_or_skip(root / 'alias', root / 'real', target_is_directory=True)
            audio.save_generated_wav(np.zeros(8), 24000, root / 'alias' / 'book' / 'render.wav')
            self.assertEqual(8, sf.info(root / 'real' / 'book' / 'render.wav').frames)

    def test_an_interrupt_keeps_the_prior_take_and_removes_the_stage(self):
        for operation in ('write', 'fsync'):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'render.wav'
                sf.write(output, np.zeros(8), 24000)
                before = output.read_bytes()
                with patch.object(os, operation, side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                    audio.save_generated_wav(np.ones(8), 24000, output)
                self.assertEqual(before, output.read_bytes())
                self.assertEqual([output], list(output.parent.iterdir()))
