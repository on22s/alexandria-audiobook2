import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from sound_design_decode import decode_sound_design_asset
import sound_design_decode as decoder
from audio_validation import GeneratedAudioError
from media_process import MediaProcessError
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
                               (b'  configuration:\n    --enable-gpl\n    --disable-libsoxr-extra\n', 'swr3'),
                               (b'', 'swr3')):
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

    def fake_decoder(self, *, resampled=None, clock=None, step=0):
        """Run ffprobe for real and stand in for every ffmpeg run.

        A decode pass returns silence at the rate its arguments imply, or
        `resampled` for the resampling pass. Each recorded run advances `clock`.
        """
        run, calls = decoder._run_owned_check, []
        def fake(command, cancel_check, timeout, *, output_limit=0, consume_output=None, **options):
            calls.append((command, timeout))
            if command[0] == 'ffprobe':
                return run(command, cancel_check, timeout, output_limit=output_limit, **options)
            if clock is not None:
                clock[0] += step
            if command[1:] == ['-hide_banner', '-buildconf']:
                return b''
            if '-af' in command and resampled is not None:
                consume_output(resampled)
            else:
                consume_output(bytes((24000 if '-af' in command else 48000) * 8))
            return b''
        return fake, calls

    def test_each_resampler_runs_its_pinned_filter(self):
        filters = {
            'soxr': 'aresample=24000:resampler=soxr:precision=28',
            'swr3': ('aformat=sample_fmts=dbl,apad=pad_len=4096,'
                     'aresample=24000:resampler=swr:filter_size=256:cutoff=0.96:kaiser_beta=14,'
                     'atrim=end_sample=24000'),
        }
        for resampler, expected in filters.items():
            with self.subTest(resampler=resampler), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                sf.write(root/'source.wav', np.zeros(48000), 48000)
                fake, calls = self.fake_decoder()
                with patch.object(decoder, 'get_sound_design_resampler', return_value=resampler), \
                        patch.object(decoder, '_run_owned_check', side_effect=fake):
                    result = self.decode(root, 'source.wav')
                validation, resampling = [command for command, _ in calls if command[0] == 'ffmpeg']
                self.assertNotIn('-af', validation)
                self.assertEqual(['-af', expected], resampling[resampling.index('-af'):][:2])
                self.assertEqual(f'{decoder.CONVERSION}:{resampler}', result['conversion'])

    def test_both_decode_passes_share_one_deadline(self):
        # Each stand-in ffmpeg run takes `step` seconds of the 300 s deadline.
        for step, expected in ((100, [60, 60, 200, 100]), (150, [60, 60, 150])):
            with self.subTest(step=step), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                sf.write(root/'source.wav', np.zeros(48000), 48000)
                clock = [1000.]
                fake, calls = self.fake_decoder(clock=clock, step=step)
                with patch.object(decoder, '_run_owned_check', side_effect=fake), \
                        patch.object(decoder, 'time', type('Clock', (), {'monotonic': staticmethod(lambda: clock[0])})):
                    if len(expected) == 4:
                        self.decode(root, 'source.wav')
                    else:
                        # The validation pass used the rest of the deadline,
                        # so the resampling pass never starts.
                        with self.assertRaises(subprocess.TimeoutExpired):
                            self.decode(root, 'source.wav')
                self.assertEqual(expected, [timeout for _, timeout in calls])

    def test_allowance_boundaries_follow_the_resampled_frame_count(self):
        resamplers = ['swr3'] + (['soxr'] if decoder.get_sound_design_resampler() == 'soxr' else [])
        # (source rate, source frames, PCM allowance in bytes, stored frames or None if refused)
        cases = [(48000, 48000, 96000, 24000), (48000, 48001, 96000, None),
                 (192000, 192003, 96000, 24000), (192000, 192004, 96000, None),
                 # The allowance bounds the stored 24 kHz PCM, which is 1.5 times
                 # the size of this 16 kHz source.
                 (16000, 16000, 96000, 24000), (16000, 16000, 95996, None)]
        for resampler in resamplers:
            for rate, frames, pcm_limit, stored in cases:
                with self.subTest(resampler=resampler, rate=rate, frames=frames, pcm_limit=pcm_limit), \
                        tempfile.TemporaryDirectory() as directory, \
                        patch.object(decoder, 'get_sound_design_resampler', return_value=resampler):
                    root = Path(directory).resolve()
                    sf.write(root/'source.wav', np.zeros(frames, dtype=np.int32), rate, subtype='PCM_32')
                    if stored is None:
                        with self.assertRaisesRegex(ValueError, 'allowance'):
                            self.decode(root, 'source.wav', pcm_limit=pcm_limit)
                    else:
                        result = self.decode(root, 'source.wav', pcm_limit=pcm_limit)
                        self.assertEqual((stored, 24000), (result['frames'], result['frame_rate']))
            # The 24-hour cap counts seconds, so it allows 24 kHz frames per second.
            for rate, frames, stored in ((16000, 16000, 24000), (16000, 16001, None),
                                         (48000, 30000, 15000), (48000, 48001, None)):
                with self.subTest(resampler=resampler, max_seconds=1, rate=rate, frames=frames), \
                        tempfile.TemporaryDirectory() as directory, \
                        patch.object(decoder, 'get_sound_design_resampler', return_value=resampler), \
                        patch.object(decoder, 'MAX_SECONDS', 1):
                    root = Path(directory).resolve()
                    sf.write(root/'source.wav', np.zeros(frames, dtype=np.int32), rate, subtype='PCM_32')
                    if stored is None:
                        with self.assertRaisesRegex(ValueError, 'allowance'):
                            self.decode(root, 'source.wav')
                    else:
                        self.assertEqual(stored, self.decode(root, 'source.wav')['frames'])

    def test_nonfinite_resampler_output_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            sf.write(root/'source.wav', np.zeros(48000), 48000)
            output = np.zeros(24000)
            output[100] = float('nan')
            fake, _ = self.fake_decoder(resampled=output.astype('<f8').tobytes())
            with patch.object(decoder, '_run_owned_check', side_effect=fake), \
                    self.assertRaisesRegex(ValueError, 'invalid or out-of-range'):
                self.decode(root, 'source.wav')

    def test_clipped_overshoot_is_counted_in_the_identity_and_logged(self):
        for channels in (1, 2):
            with self.subTest(channels=channels), tempfile.TemporaryDirectory() as directory:
                self.check_clipped_samples(Path(directory).resolve(), channels)

    def check_clipped_samples(self, root, channels):
        # Loud limited material: white noise driven 6 dB into a hard limiter.
        limited = np.clip(2 * np.random.default_rng(3).standard_normal((48000, channels)), -1, 1)
        sf.write(root/'loud.wav', limited, 48000, subtype='FLOAT')
        with self.assertLogs(decoder.logger, 'WARNING') as logs:
            result = self.decode(root, 'loud.wav')
        actual = np.frombuffer((root/'asset.pcm').read_bytes(), dtype='<i4')
        full_scale = (actual == 2**31 - 1) | (actual == -2**31)
        self.assertTrue(full_scale.reshape(-1, channels).any(axis=0).all())
        clipped = int(full_scale.sum())
        resampler = decoder.get_sound_design_resampler()
        self.assertEqual(f'{decoder.CONVERSION}:{resampler}:clipped={clipped}', result['conversion'])
        self.assertIn(f'clipped {clipped} of {24000 * channels} samples', logs.output[0])
        self.assertTrue(decoder.is_current_sound_design_conversion(result['conversion']))
        # A source that stays inside full scale records nothing.
        sf.write(root/'quiet.wav', .5 * limited, 48000, subtype='FLOAT')
        with self.assertNoLogs(decoder.logger, 'WARNING'):
            result = self.decode(root, 'quiet.wav', 'quiet.pcm')
        self.assertEqual(f'{decoder.CONVERSION}:{resampler}', result['conversion'])

    def test_only_samples_past_full_scale_count_as_clipped(self):
        # Exactly full scale is a valid sample. Only the two values past it count.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            sf.write(root/'source.wav', np.zeros(48000), 48000)
            output = np.zeros(24000)
            output[:4] = (1., -1., 1.25, -1.25)
            fake, _ = self.fake_decoder(resampled=output.astype('<f8').tobytes())
            with patch.object(decoder, '_run_owned_check', side_effect=fake), \
                    self.assertLogs(decoder.logger, 'WARNING'):
                result = self.decode(root, 'source.wav')
            self.assertEqual(f'{decoder.CONVERSION}:swr3:clipped=2', result['conversion'])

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

    def test_wav_passes_explicit_container_hint_to_ffprobe_and_ffmpeg(self):
        t = np.arange(48000) / 48000
        signal = sum(0.2 * np.sin(2 * np.pi * f * t) for f in (4000, 11000, 15000, 22000))
        for name in ('loud.wav', 'loud.source'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                sf.write(root/name, signal, 48000, format='WAV', subtype='PCM_32')
                run, commands = decoder._run_owned_check, []
                def record(command, *args, _commands=commands, _run=run, **kwargs):
                    _commands.append(command)
                    return _run(command, *args, **kwargs)
                with patch.object(decoder, '_run_owned_check', side_effect=record):
                    result = self.decode(root, name)
                self.assertEqual((24000, 24000, 'wav'),
                                 (result['frames'], result['frame_rate'], result['format']))
                probe_cmds = [c for c in commands if c[0] == 'ffprobe']
                ffmpeg_cmds = [c for c in commands if c[0] == 'ffmpeg' and '-i' in c]
                self.assertEqual(1, len(probe_cmds))
                self.assertEqual(['-f', 'wav'], probe_cmds[0][probe_cmds[0].index('-v') + 2:probe_cmds[0].index('-select_streams')])
                self.assertEqual(2, len(ffmpeg_cmds))
                for cmd in ffmpeg_cmds:
                    idx = cmd.index('-i')
                    self.assertEqual(['-f', 'wav'], cmd[idx - 2:idx])

    def test_non_wav_sources_do_not_force_wav_container_hint(self):
        for name, fmt, subtype in (
            ('clip.flac', 'FLAC', 'PCM_24'),
            ('clip.mp3', 'MP3', 'MPEG_LAYER_III'),
            ('clip.ogg', 'OGG', 'VORBIS'),
        ):
            with self.subTest(format=fmt), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                signal = 0.1 * np.sin(np.arange(24000) * 2 * np.pi * 440 / 24000)
                sf.write(root/name, signal, 24000, format=fmt, subtype=subtype)
                run, commands = decoder._run_owned_check, []
                def record(command, *args, _commands=commands, _run=run, **kwargs):
                    _commands.append(command)
                    return _run(command, *args, **kwargs)
                with patch.object(decoder, '_run_owned_check', side_effect=record):
                    result = self.decode(root, name)
                self.assertEqual(fmt.lower(), result['format'])
                probe_cmds = [c for c in commands if c[0] == 'ffprobe']
                ffmpeg_cmds = [c for c in commands if c[0] == 'ffmpeg' and '-i' in c]
                self.assertEqual(1, len(probe_cmds))
                self.assertNotIn('-f', probe_cmds[0])
                self.assertEqual(1, len(ffmpeg_cmds))
                self.assertNotIn('-f', ffmpeg_cmds[0][:ffmpeg_cmds[0].index('-i')])

    def test_partial_riff_or_wave_headers_do_not_force_wav_container_hint(self):
        for label, payload in (
            ('avi', b'RIFF' + struct.pack('<I', 12) + b'AVI ' + b'\x00' * 8),
            ('webp', b'RIFF' + struct.pack('<I', 12) + b'WEBP' + b'\x00' * 8),
            ('gt_riff_wave', b'XRIF' + struct.pack('<I', 12) + b'WAVE' + b'\x00' * 8),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                (root / 'source.bin').write_bytes(payload)
                run, commands = decoder._run_owned_check, []
                def record(command, *args, _commands=commands, _run=run, **kwargs):
                    _commands.append(command)
                    return _run(command, *args, **kwargs)
                with patch.object(decoder, '_run_owned_check', side_effect=record), \
                        self.assertRaises((MediaProcessError, ValueError)):
                    self.decode(root, 'source.bin')
                probe_cmds = [c for c in commands if c[0] == 'ffprobe']
                self.assertEqual(1, len(probe_cmds))
                self.assertNotIn('-f', probe_cmds[0])
                for cmd in commands:
                    if cmd[0] == 'ffmpeg' and '-i' in cmd:
                        self.assertNotIn('-f', cmd[:cmd.index('-i')])
        with self.subTest(case='id3_mp3_wave_at_8'), tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            signal = 0.1 * np.sin(np.arange(24000) * 2 * np.pi * 440 / 24000)
            sf.write(root / 'base.mp3', signal, 24000, format='MP3', subtype='MPEG_LAYER_III')
            # ID3v2.3 header whose syncsafe size bytes 8..9 ('WA') and frame start 10..11 ('VE') spell b'WAVE'.
            tag_size = (0x57 << 7) | 0x41
            id3_header = b'ID3\x03\x00\x00\x00\x00\x57\x41' + b'VE' + b'\x00' * (tag_size - 2)
            self.assertNotEqual(b'RIFF', id3_header[:4])
            self.assertEqual(b'WAVE', id3_header[8:12])
            (root / 'id3_wave.mp3').write_bytes(id3_header + (root / 'base.mp3').read_bytes())
            run, commands = decoder._run_owned_check, []
            def record(command, *args, _commands=commands, _run=run, **kwargs):
                _commands.append(command)
                return _run(command, *args, **kwargs)
            with patch.object(decoder, '_run_owned_check', side_effect=record):
                result = self.decode(root, 'id3_wave.mp3')
            self.assertEqual('mp3', result['format'])
            probe_cmds = [c for c in commands if c[0] == 'ffprobe']
            ffmpeg_cmds = [c for c in commands if c[0] == 'ffmpeg' and '-i' in c]
            self.assertEqual(1, len(probe_cmds))
            self.assertNotIn('-f', probe_cmds[0])
            self.assertEqual(1, len(ffmpeg_cmds))
            self.assertNotIn('-f', ffmpeg_cmds[0][:ffmpeg_cmds[0].index('-i')])

    def test_swr3_fallback_floors_single_high_rate_frame_to_one_output_frame(self):
        for rate in (96000, 192000):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                sf.write(root / 'one.wav', np.array([0], dtype='<i4'), rate, subtype='PCM_32')
                with patch.object(decoder, 'get_sound_design_resampler', return_value='swr3'):
                    result = self.decode(root, 'one.wav')
                raw = (root / 'asset.pcm').read_bytes()
                self.assertEqual((1, 24000), (result['frames'], result['frame_rate']))
                self.assertEqual(f'{decoder.CONVERSION}:swr3', result['conversion'])
                self.assertEqual(b'\x00\x00\x00\x00', raw)

    def test_swr3_fallback_pads_short_cues_and_preserves_projected_length(self):
        cases = [
            (44100, 3, 2),
            (44100, 50, 27),
            (44100, 200, 109),
            (44100, 400, 218),
            (48000, 2, 1),
            (48000, 3, 2),
            (48000, 7, 4),
        ]
        for rate, count, expected_frames in cases:
            with self.subTest(rate=rate, frames=count), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                values = (np.arange(count, dtype=np.int64) * 1000).astype('<i4')
                sf.write(root/'short.wav', values, rate, subtype='PCM_32')
                with patch.object(decoder, 'get_sound_design_resampler', return_value='swr3'):
                    result = self.decode(root, 'short.wav')
                self.assertEqual((expected_frames, 24000), (result['frames'], result['frame_rate']))
                self.assertEqual(f'{decoder.CONVERSION}:swr3', result['conversion'])
                self.assertEqual(expected_frames * 4, (root/'asset.pcm').stat().st_size)
                if decoder.get_sound_design_resampler() == 'soxr':
                    swr_pcm = np.frombuffer((root/'asset.pcm').read_bytes(), dtype='<i4') / 2147483648
                    soxr_result = self.decode(root, 'short.wav', 'soxr.pcm')
                    soxr_pcm = np.frombuffer((root/'soxr.pcm').read_bytes(), dtype='<i4') / 2147483648
                    self.assertEqual(soxr_result['frames'], result['frames'])
                    np.testing.assert_allclose(swr_pcm, soxr_pcm, rtol=0, atol=1e-5)

    def test_swr3_fallback_preserves_normal_length_cue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            signal = 0.2 * np.sin(np.arange(44100) * 2 * np.pi * 440 / 44100)
            sf.write(root/'normal.wav', signal, 44100, subtype='PCM_32')
            with patch.object(decoder, 'get_sound_design_resampler', return_value='swr3'):
                result = self.decode(root, 'normal.wav')
            self.assertEqual((24000, 24000), (result['frames'], result['frame_rate']))
            actual = np.frombuffer((root/'asset.pcm').read_bytes(), dtype='<i4') / 2147483648
            expected = 0.2 * np.sin(np.arange(24000) * 2 * np.pi * 440 / 24000)
            np.testing.assert_allclose(actual[100:-100], expected[100:-100], rtol=0, atol=1e-3)
