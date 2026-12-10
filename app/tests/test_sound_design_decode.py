import hashlib
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from sound_design_decode import decode_sound_design_asset
import sound_design_decode as decoder
from audio_validation import GeneratedAudioError
from tts import ExportCancelled


class SoundDesignDecodeTests(unittest.TestCase):
    def decode(self, root, source, output='asset.pcm', **options):
        return decode_sound_design_asset(root, source, output, source_limit=1024**2,
                                         pcm_limit=options.pop('pcm_limit', 1024**2), **options)

    def test_integer_wav_and_flac_preserve_exact_samples_and_geometry(self):
        for format, subtype, shift in [('WAV', 'PCM_U8', 24), ('WAV', 'PCM_16', 16),
                ('WAV', 'PCM_24', 8), ('WAV', 'PCM_32', 0), ('FLAC', 'PCM_24', 8)]:
            for channels in (1, 2):
                with self.subTest(format=format, subtype=subtype, channels=channels), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory).resolve()
                    values = np.tile(np.array([-123, -1, 0, 1, 123], dtype=np.int64), 8001)[:24001]
                    expected = np.repeat((values * 2**shift).astype('<i4')[:, None], channels, axis=1)
                    sf.write(root/'source', expected, 24000, format=format, subtype=subtype)
                    result = self.decode(root, 'source')
                    raw = (root/'asset.pcm').read_bytes()
                    self.assertEqual(expected.tobytes(), raw)
                    self.assertEqual((24001, 24000, channels, 4),
                        tuple(result[k] for k in ('frames', 'frame_rate', 'channels', 'sample_width')))
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), result['sha256'])

    def test_24k_source_is_stored_unchanged_without_probing_a_resampler(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            values = (np.arange(-3000, 3001) * 65537).astype('<i4')
            sf.write(root/'source.wav', values, 24000, subtype='PCM_32')
            run = decoder._run_owned_check
            commands = []
            def record(command, *args, **kwargs):
                commands.append(command)
                return run(command, *args, **kwargs)
            with patch.object(decoder, '_run_owned_check', side_effect=record):
                result = self.decode(root, 'source.wav')
            self.assertEqual(values.tobytes(), (root/'asset.pcm').read_bytes())
            self.assertEqual('ffmpeg-f64le-24000hz-normalized-s32le-v2:none', result['conversion'])
            self.assertEqual(['ffprobe', 'ffmpeg'], [command[0] for command in commands])
            self.assertNotIn('-af', commands[-1])

    def test_resampler_choice_follows_the_ffmpeg_build(self):
        for text, expected in ((b'  configuration:\n    --enable-gpl\n    --enable-libsoxr\n', 'soxr'),
                               (b'  configuration:\n    --enable-gpl\n    --disable-libsoxr-extra\n', 'swr'),
                               (b'', 'swr')):
            with self.subTest(expected=expected), patch.object(decoder, '_run_owned_check', return_value=text) as run:
                self.assertEqual(expected, decoder.get_sound_design_resampler())
                self.assertEqual(['ffmpeg', '-hide_banner', '-buildconf'], run.call_args.args[0])

    def test_resampled_48k_source_records_its_resampler_and_target_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            sf.write(root/'source.wav', .25 * np.sin(np.arange(48000) * 2 * np.pi * 1000 / 48000), 48000)
            result = self.decode(root, 'source.wav')
            self.assertEqual(f'{decoder.CONVERSION}:{decoder.get_sound_design_resampler()}', result['conversion'])
            self.assertEqual((24000, 24000), (result['frames'], result['frame_rate']))

    def test_full_scale_resampled_source_clips_overshoot_and_is_not_refused(self):
        for rate in (48000, 22050):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                # Full-scale random signs: soxr and swr overshoot to about 2.3x at 22.05 kHz.
                signs = np.sign(np.random.default_rng(1).standard_normal(rate))
                values = np.where(signs > 0, 2**31 - 1, -2**31).astype('<i4')
                sf.write(root/'noise.wav', values, rate, subtype='PCM_32')
                result = self.decode(root, 'noise.wav')
                actual = np.frombuffer((root/'asset.pcm').read_bytes(), dtype='<i4')
                self.assertEqual((24000, 24000), (result['frame_rate'], result['frames']))
                self.assertEqual((2**31 - 1, -2**31), (actual.max(), actual.min()))

    def test_mp3_matches_independent_single_read_without_block_boundary_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            signal = .1 * np.sin(np.arange(24001) * 2 * np.pi * 440 / 24000)
            sf.write(root/'source.mp3', signal, 24000, format='MP3', subtype='MPEG_LAYER_III')
            expected, rate = sf.read(root/'source.mp3', dtype='float64')
            result = self.decode(root, 'source.mp3')
            actual = np.frombuffer((root/'asset.pcm').read_bytes(), dtype='<i4') / 2147483648
            self.assertEqual((len(expected), rate), (result['frames'], result['frame_rate']))
            # Independent codecs may round differently; the old block decoder
            # differs by about 0.105 on this synthetic 0.1-amplitude control.
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)

    def test_nonfinite_or_overrange_float_sources_are_refused(self):
        for rate in (24000, 48000):
            for value in (float('nan'), float('inf'), 1.01, -1.01):
                with self.subTest(rate=rate, value=value), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory).resolve()
                    # The 48 kHz case is validated at its own rate before resampling.
                    sf.write(root/'source.wav', np.array([0., value, 0.] * 1000), rate, subtype='FLOAT')
                    before = (root/'source.wav').read_bytes()
                    with self.assertRaisesRegex(ValueError, 'invalid or out-of-range'):
                        self.decode(root, 'source.wav')
                    self.assertEqual(before, (root/'source.wav').read_bytes())

    def test_excess_pcm_refuses_without_overwriting_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            sf.write(root/'source.wav', np.zeros(24001), 24000)
            with self.assertRaises(ValueError):
                self.decode(root, 'source.wav', pcm_limit=128)
            self.assertLessEqual((root/'asset.pcm').stat().st_size, 128)
            (root/'retained.pcm').write_bytes(b'Prior owned data')
            with self.assertRaises(ValueError):
                self.decode(root, 'source.wav', 'retained.pcm')
            self.assertEqual(b'Prior owned data', (root/'retained.pcm').read_bytes())

    def test_ogg_and_mp3_preserve_stereo_rate_and_full_length(self):
        for format, subtype in [('OGG', 'VORBIS'), ('MP3', 'MPEG_LAYER_III')]:
            for rate in (24000, 48000):
                with self.subTest(format=format, rate=rate), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory).resolve()
                    signal = .1 * np.sin(np.arange(70001) * 2 * np.pi * 440 / rate)
                    sf.write(root/'source', np.column_stack([signal, -signal]), rate,
                             format=format, subtype=subtype)
                    expected, _ = sf.read(root/'source', dtype='float64', always_2d=True)
                    result = self.decode(root, 'source')
                    actual = np.frombuffer((root/'asset.pcm').read_bytes(), dtype='<i4').reshape(-1, 2) / 2147483648
                    if rate != 24000:
                        # The 440 Hz content survives resampling to the 24 kHz clock.
                        expected = np.column_stack([np.interp(np.arange(len(actual)) * rate / 24000,
                                                              np.arange(len(expected)), expected[:, k])
                                                    for k in (0, 1)])
                    self.assertEqual((len(expected), 24000, 2),
                        tuple(result[k] for k in ('frames', 'frame_rate', 'channels')))
                    if rate == 24000:
                        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
                    else:
                        # Away from the resampler's edge transients.
                        np.testing.assert_allclose(actual[50:-50], expected[50:-50], rtol=0, atol=1e-3)

    def test_truncated_wav_is_refused_before_starting_a_decoder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            sf.write(root/'source.wav', np.zeros(24001), 24000)
            original = (root/'source.wav').read_bytes()[:-1]
            (root/'source.wav').write_bytes(original)
            with patch.object(decoder, '_run_owned_check') as run, self.assertRaises(GeneratedAudioError):
                self.decode(root, 'source.wav')
            run.assert_not_called()
            self.assertEqual(original, (root/'source.wav').read_bytes())
            self.assertFalse((root/'asset.pcm').exists())

    def test_source_change_after_decode_refuses_success_and_retains_recovery_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            sf.write(root/'source.wav', np.zeros(24001), 24000)
            run = decoder._run_owned_check
            def mutate(command, *args, **kwargs):
                result = run(command, *args, **kwargs)
                if command[0] == 'ffmpeg':
                    sf.write(root/'source.wav', np.full(24001, .1), 24000)
                return result
            with patch.object(decoder, '_run_owned_check', side_effect=mutate), self.assertRaisesRegex(ValueError, 'changed'):
                self.decode(root, 'source.wav')
            self.assertEqual(24001 * 4, (root/'asset.pcm').stat().st_size)

    def test_actual_ffmpeg_sink_cancellation_preserves_original_and_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            sf.write(root/'source.wav', np.zeros(70001), 24000)
            original = (root/'source.wav').read_bytes()
            caller = threading.get_ident()
            observed = threading.Event()
            def cancel_in_reader():
                if threading.get_ident() != caller:
                    observed.set()
                    return True
                return False
            with self.assertRaises(ExportCancelled):
                self.decode(root, 'source.wav', cancel_check=cancel_in_reader)
            self.assertTrue(observed.is_set(), 'Cancellation never reached the real decoder sink')
            self.assertEqual(original, (root/'source.wav').read_bytes())
            self.assertTrue((root/'asset.pcm').exists())
            self.assertEqual(0, (root/'asset.pcm').stat().st_size)
