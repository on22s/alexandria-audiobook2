"""Measure and apply narrator gain on the actual export PCM clock."""
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from pydub import AudioSegment
from scipy.signal import resample_poly
import soundfile as sf

import audio_mastering as mastering
from audio_export_plan import get_combined_pcm_plan
import tests.hypothesis_profile  # noqa: F401 - deterministic shared profile
from hypothesis import example, given, strategies as st
from tts import ExportCancelled


def tone(db, rate=24000, seconds=1, hz=997):
    t = np.arange(round(rate * seconds)) / rate
    return 10 ** (db / 20) * np.sqrt(2) * np.sin(2 * np.pi * hz * t)


def measure(data, rate=24000):
    with BytesIO() as stream:
        sf.write(stream, data, rate, format='WAV', subtype='DOUBLE')
        stream.seek(0)
        with sf.SoundFile(stream) as source:
            return mastering._get_take_level(source, 0, len(data), None)


def scene(lines, rate=24000, width=2):
    channels = 1 if lines[0].ndim == 1 else lines[0].shape[1]
    layout = (channels, rate, width)
    plan = get_combined_pcm_plan([(layout, len(x)) for x in lines], [0] * (len(lines)-1))
    data = np.rint(np.concatenate(lines) * (2 ** (8 * width - 1))).astype(f'<i{width}')
    return AudioSegment(data.tobytes(), sample_width=width, channels=channels, frame_rate=rate), plan


def narrator(voice=None):
    row = {'speaker': 'Narrator'}
    if voice:
        row['narrator_version'] = voice
    return row


class NarratorMeterTests(unittest.TestCase):
    @given(db=st.integers(-48, -18), delta=st.integers(1, 24),
           rate=st.sampled_from([16000, 22050, 24000, 44100]), ms=st.integers(50, 800))
    @example(db=-22.2, delta=15.7, rate=24000, ms=280)
    def test_narrator_pair_gets_closer_and_dialogue_never_changes(self, db, delta, rate, ms):
        lines = [tone(level, rate, ms / 1000) for level in (db, -32, max(db-delta, -57))]
        segment, plan = scene(lines, rate)
        rows = [narrator(), {'speaker': 'Ari'}, narrator()]
        for i in (0, 2):
            rows[i]['take_publication'] = {'seed': i, 'dependencies': {'voice_sha256': str(i) * 64}}
        audio, gains = mastering.get_leveled_narrator_segment(segment, plan, rows)
        self.assertEqual([0, 2], [g['index'] for g in gains])
        self.assertEqual(len(segment.raw_data), len(audio.raw_data))
        first, last = plan['source_frame_ranges'][1]
        self.assertEqual(segment.raw_data[2*first:2*last], audio.raw_data[2*first:2*last])
        rms = [np.mean(np.frombuffer(audio.raw_data[2*a:2*b], '<i2').astype(float)**2)
               for a, b in plan['source_frame_ranges']]
        self.assertLess(abs(10 * np.log10(rms[0] / rms[2])), .06)

    def test_bs1770_reference_filters_and_opposite_phase_channels(self):
        # ITU-R BS.1770-4, Annex 1, Tables 1 and 2. Check both stages
        # independently of the reference tone, including the shelf and roll-off.
        np.testing.assert_allclose(mastering._get_k_weighting(48000), [
            [1.53512485958697, -2.69169618940638, 1.19839281085285,
             1., -1.69065929318241, .73248077421585],
            [1., -2., 1., 1., -1.99004745483398, .99007225036621],
        ], atol=1e-11, rtol=0)
        for rate in (8000, 16000, 24000, 44100, 48000, 96000, 192000):
            with self.subTest(rate=rate):
                mono = tone(-24, rate)
                level, peak = measure(mono, rate)
                self.assertAlmostEqual(level, -24, delta=.15)
                self.assertAlmostEqual(peak, .08923, delta=.004)
                stereo, _ = measure(np.column_stack((mono, -mono)), rate)
                self.assertAlmostEqual(stereo - level, 3.0103, places=4)
        self.assertLess(measure(tone(-24, hz=40))[0], -29)
        self.assertGreater(measure(tone(-24, hz=4000))[0], -21)

    def test_absolute_relative_gates_short_proxy_and_incomplete_tail(self):
        for data in (np.zeros(24000), tone(-80), tone(-30, seconds=.019), np.zeros(0)):
            self.assertIsNone(measure(data))
        for seconds in (.02, .28, .399, .4, 1.05, 2.21):
            with self.subTest(seconds=seconds):
                reading = measure(tone(-27, seconds=seconds))
                self.assertIsNotNone(reading)
                self.assertAlmostEqual(reading[0], -27, delta=.08)
        self.assertAlmostEqual(measure(np.r_[tone(-27, seconds=.2), np.zeros(2400)])[0], -27, delta=.1)
        self.assertAlmostEqual(measure(np.r_[tone(-24), tone(-62), np.zeros(48000)])[0],
                               -24.7, delta=.15)
        self.assertAlmostEqual(measure(np.r_[tone(-30, seconds=.4), tone(-8, seconds=.099)])[0],
                               -30, delta=.05)
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, 'Invalid narrator PCM'):
                measure(np.full(24000, value))

    def test_clamp_silence_singleton_and_separate_voice_medians(self):
        rows = [narrator(v) for v in 'aaabbabac'] + [{'speaker': 'Narrator Jr.'},
                                                   {**narrator('a'), 'spoken': True}]
        lines = [tone(db) for db in (-60, -32, -12, -18, -22, -32, -20, -32, -30, -50, -42)]
        lines[5] = np.zeros(24000)
        lines[7] = tone(-35, seconds=.01)
        segment, plan = scene(lines)
        out, gains = mastering.get_leveled_narrator_segment(segment, plan, rows)
        self.assertEqual([0, 1, 2, 3, 4, 6], [g['index'] for g in gains])
        np.testing.assert_allclose([g['gain_db'] for g in gains], [12, 0, -12, -2, 2, 0], atol=.01)
        for i in (5, 7, 8, 9, 10):
            start, end = plan['source_frame_ranges'][i]
            self.assertEqual(out.raw_data[start*2:end*2], segment.raw_data[start*2:end*2])
        self.assertAlmostEqual(out[:1000].dBFS, -48, delta=.1)
        self.assertAlmostEqual(out[2000:3000].dBFS, -24, delta=.05)

    def test_intersample_peak_at_stream_boundary_caps_both_channels(self):
        quiet = tone(-42, seconds=2)
        quiet[23996:24004] = np.tile([.46, .46, -.46, -.46], 2)
        lines = [np.column_stack((x / 2, -x)) for x in (quiet, tone(-21), tone(-21))]
        segment, plan = scene(lines)
        out, gains = mastering.get_leveled_narrator_segment(segment, plan, [narrator()] * 3)
        self.assertGreater(gains[0]['gain_db'], 0)
        samples = np.frombuffer(out.raw_data, '<i2').reshape(-1, 2) / 32768
        peak = np.max(np.abs(resample_poly(samples[23800:24200], 32, 1, axis=0)))
        self.assertGreater(peak, .74)
        self.assertLessEqual(peak, 10 ** (-2 / 20))
        np.testing.assert_allclose(samples[:, 0] * -2, samples[:, 1], atol=.00012)

    @given(peak=st.integers(80, 99))
    @example(peak=95)
    def test_hot_peak_caps_boost_without_attenuating_quiet_or_even_takes(self, peak):
        hot_quiet = tone(-25)
        hot_quiet[12000] = peak / 100
        clean = tone(-24)
        segment, plan = scene([hot_quiet, clean, clean])
        out, gains = mastering.get_leveled_narrator_segment(segment, plan, [narrator()] * 3)
        self.assertEqual([0.0, 0.0, 0.0], [round(g['gain_db'], 6) for g in gains])
        self.assertEqual(segment.raw_data, out.raw_data)

        hot_even = tone(-18)
        hot_even[12000] = peak / 100
        segment_even, plan_even = scene([hot_even, hot_even])
        out_even, gains_even = mastering.get_leveled_narrator_segment(segment_even, plan_even, [narrator()] * 2)
        self.assertEqual([0.0, 0.0], [round(g['gain_db'], 6) for g in gains_even])
        self.assertEqual(segment_even.raw_data, out_even.raw_data)

    @given(empty_count=st.integers(0, 4), dialogue_first=st.booleans())
    @example(empty_count=0, dialogue_first=False)
    @example(empty_count=0, dialogue_first=True)
    @example(empty_count=1, dialogue_first=True)
    def test_mixed_rate_empty_intermediate_chunk_preserves_dialogue_edge(self, empty_count, dialogue_first):
        low = ((1, 16000, 2), 16000)
        shapes = [low] + [((1, 16000, 2), 0)] * empty_count + [low, ((1, 48000, 2), 48000)]
        plan = get_combined_pcm_plan(shapes, [0] * (len(shapes) - 1))
        # Promotion to 48 kHz shares frames in either speaker order, with or without empty sources between.
        self.assertGreater(plan['source_frame_ranges'][0][1], plan['source_frame_ranges'][-2][0])
        pcm = np.rint(np.concatenate([
            tone(-20 if dialogue_first else -38, 48000, 1.0),
            tone(-38 if dialogue_first else -20, 48000, (plan['frames'] - 96000) / 48000),
            tone(-20, 48000, 1.0),
        ]) * 32768).astype('<i2')
        segment = AudioSegment(pcm.tobytes(), sample_width=2, channels=1, frame_rate=48000)
        dialogue, quiet = (0, empty_count + 1) if dialogue_first else (empty_count + 1, 0)
        rows = [{'speaker': 'Bob'} for _ in shapes]
        rows[dialogue] = {'speaker': 'Mira'}
        rows[quiet] = rows[-1] = narrator()
        out, gains = mastering.get_leveled_narrator_segment(segment, plan, rows)
        self.assertEqual([quiet, len(rows) - 1], [g['index'] for g in gains])
        self.assertGreater(gains[0]['gain_db'], 0)
        d_start, d_end = plan['source_frame_ranges'][dialogue]
        self.assertEqual(segment.raw_data[d_start * 2:d_end * 2], out.raw_data[d_start * 2:d_end * 2])
        # The meter must skip the shared frames too. A loud dialogue sample there would
        # use up the narrator's headroom. The sign keeps the separate join check satisfied.
        pcm[plan['source_frame_ranges'][-2][0]:plan['source_frame_ranges'][0][1]] = -31130
        _, loud_edge_gains = mastering.get_leveled_narrator_segment(segment._spawn(pcm.tobytes()), plan, rows)
        self.assertEqual(gains, loud_edge_gains)

    def test_gapless_join_cannot_add_a_peak_between_takes(self):
        for dialogue in (True, False):
            with self.subTest(dialogue=dialogue):
                lines = [tone(db) for db in (-44, -42, -18, -18, -18)]
                lines[0][-1] = .28
                lines[1][0] = .77 if dialogue else .28
                rows = [narrator() for _ in lines]
                if dialogue:
                    rows[1] = {'speaker': 'Mira'}
                segment, plan = scene(lines)
                out, _ = mastering.get_leveled_narrator_segment(segment, plan, rows)
                samples = np.frombuffer(out.raw_data, '<i2')[23900:24100] / 32768
                self.assertLessEqual(np.max(np.abs(resample_poly(samples, 32, 1))), 10 ** (-2 / 20))
                if dialogue:
                    self.assertEqual(segment[1000:2000].raw_data, out[1000:2000].raw_data)

    def test_stage_and_segment_are_identical_for_each_pcm_width(self):
        rows = [narrator(), {'speaker': 'Hero'}, narrator()]
        for width in (1, 2, 4):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as tmp:
                lines = [tone(db) for db in (-32, -18, -20)]
                segment, plan = scene(lines, width=width)
                # A zero-length pause promotes byte PCM to 16-bit in a real join.
                plan['sample_width'] = width
                expected, gains = mastering.get_leveled_narrator_segment(segment, plan, rows)
                source = Path(tmp) / 'book.pcm'
                source.write_bytes(segment.raw_data)
                output, applied = mastering.write_leveled_narrator_stage(source, plan, rows, None)
                self.assertEqual(gains, applied)
                self.assertEqual(source.read_bytes(), segment.raw_data)
                self.assertEqual(Path(output).read_bytes(), expected.raw_data)
                self.assertEqual(expected[1000:2000].raw_data, segment[1000:2000].raw_data)
                self.assertNotEqual(segment[:1000].raw_data, expected[:1000].raw_data)

    def test_shape_refusal_and_cancellation_before_completion(self):
        segment, plan = scene([tone(-30), tone(-20)])
        rows = [narrator(), narrator()]
        for fields in ({'frames': 23}, {'frame_rate': 7999}, {'frame_rate': 192001},
                       {'channels': True}, {'frame_rate': float('nan')}, {'sample_width': 3},
                       {'channels': 3}, {'source_frame_ranges': [[0, 24000]]}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                mastering.get_leveled_narrator_segment(segment, {**plan, **fields}, rows)
        checks = iter([False, False, False, False, True])
        with self.assertRaises(ExportCancelled):
            mastering.get_leveled_narrator_segment(segment, plan, rows, lambda: next(checks))
