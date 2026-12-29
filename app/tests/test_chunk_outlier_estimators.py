"""Exercise optional acoustic estimators without requiring them in the CPU suite."""
import json
import sys
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from chunk_outliers import get_outlier_scores, measure_take_acoustics


def tone(samples=16000):
    return .25 * np.sin(2 * np.pi * 197 * np.arange(samples) / 16000)


class EstimatorTests(unittest.TestCase):
    def measure(self, pcm, meter=None, librosa=None, rate=16000):
        with patch.dict(sys.modules, {'pyloudnorm': meter, 'librosa': librosa}):
            result = measure_take_acoustics(pcm, rate)
        json.dumps(result, allow_nan=False)
        return result

    def test_loudness_boundary_and_short_weighted_rms(self):
        package = Mock()
        meter = package.Meter.return_value
        meter.integrated_loudness.return_value = -23.
        package.IIRfilter.return_value.apply_filter.side_effect = lambda signal: signal / 2
        short = self.measure(tone(6399), package)
        meter.integrated_loudness.assert_not_called()
        self.assertEqual([call(4., 1 / np.sqrt(2), 1500., 16000, 'high_shelf'),
                          call(0., .5, 38., 16000, 'high_pass')], package.IIRfilter.call_args_list)
        self.assertEqual('k_weighted_rms', short['loudness_method'])
        self.assertAlmostEqual(short['active_rms_db'] - 12.0412 - .691, short['loudness_db'], places=4)
        for size in (6400, 16000):
            measured = self.measure(tone(size), package)
            self.assertEqual('integrated_lufs', measured['loudness_method'])
            self.assertEqual(-23, measured['loudness_db'])
        self.assertEqual(2, meter.integrated_loudness.call_count)
        for size in (6400, 8000):
            padded = np.r_[np.zeros(1600), tone(size), np.zeros(160)]
            self.measure(padded, package)
            np.testing.assert_array_equal(meter.integrated_loudness.call_args.args[0],
                                          (padded - padded.mean())[1600:-160])
        self.measure(tone(8820), package, rate=np.int16(22050))
        package.Meter.assert_called_with(22050)
        self.assertEqual(8820, len(meter.integrated_loudness.call_args.args[0]))
        self.measure(tone(11025), package, rate=22050)
        self.assertEqual(11025, len(meter.integrated_loudness.call_args.args[0]))
        calls_before = meter.integrated_loudness.call_count
        unpadded_short = self.measure(tone(3200), package)
        padded_short = self.measure(np.r_[np.zeros(4800), tone(3200), np.zeros(4800)], package)
        self.assertEqual(calls_before, meter.integrated_loudness.call_count)
        self.assertEqual('k_weighted_rms', padded_short['loudness_method'])
        self.assertAlmostEqual(unpadded_short['loudness_db'], padded_short['loudness_db'], places=3)
        meter.integrated_loudness.return_value = -np.inf
        below_gate = self.measure(tone(16000), package)
        self.assertEqual('k_weighted_rms', below_gate['loudness_method'])
        self.assertAlmostEqual(below_gate['active_rms_db'] - 12.0412 - .691, below_gate['loudness_db'], places=4)
        for value in (np.nan, np.inf):  # A failed meter, not a level below the gate.
            meter.integrated_loudness.return_value = value
            failed = self.measure(tone(16000), package)
            self.assertEqual('active_rms', failed['loudness_method'])
            self.assertEqual(failed['active_rms_db'], failed['loudness_db'])

    def test_yin_only_refines_periodic_frames(self):
        library = Mock()
        def yin(signal, *, sr, frame_length, hop_length, fmin, fmax, center):
            self.assertIs(False, center)
            self.assertEqual((4000, 256, 80), (sr, frame_length, hop_length))
            self.assertEqual(6000, len(signal))
            self.assertEqual((50, 500), (fmin, fmax))
            frames = 1 + (len(signal) - frame_length) // hop_length
            return np.where(np.arange(frames) * hop_length < sr / 2, 197., 310.)
        library.yin.side_effect = yin
        mixed = self.measure(np.r_[tone(8000), np.zeros(16000)], librosa=library)
        self.assertEqual(197., mixed['median_pitch_hz'])
        self.assertEqual('yin', mixed['pitch_method'])
        noise = self.measure(np.random.default_rng(12).normal(0, .1, 16000), librosa=library)
        self.assertIsNone(noise['median_pitch_hz'])
        self.assertIsNone(noise['pitch_method'])
        self.assertEqual(0., noise['voiced_ratio'])
        library.yin.assert_called_once()
        library.yin.side_effect = None
        # Frame 47 ends at sample 3936 after downsampling by four.
        for size, frames in ((15740, 46), (15744, 47)):
            library.yin.return_value = 180. + np.arange(frames)
            result = self.measure(tone(size), librosa=library)
            self.assertEqual(180. + (frames - 1) / 2, result['median_pitch_hz'])
        asymmetric = np.full(47, 197.)
        asymmetric[0] = 490.
        library.yin.return_value = asymmetric
        self.assertEqual(197., self.measure(tone(), librosa=library)['median_pitch_hz'])
        for pitch, frames, method in ((50., 47, 'yin'), (500., 47, 'yin'),
                                       (49.9, 47, 'autocorrelation'), (500.1, 47, 'autocorrelation'),
                                       (197., 46, 'autocorrelation'), (197., 48, 'autocorrelation')):
            library.yin.return_value = np.full(frames, pitch)
            result = self.measure(tone(), librosa=library)
            self.assertEqual(method, result['pitch_method'])
            self.assertEqual(pitch if method == 'yin' else 200., result['median_pitch_hz'])

    def test_optional_failure_and_nonfinite_results_fall_back_to_finite_proxies(self):
        reference = self.measure(tone())
        self.assertEqual('active_rms', reference['loudness_method'])
        self.assertAlmostEqual(20 * np.log10(.25 / np.sqrt(2)), reference['loudness_db'])
        self.assertEqual(1., reference['voiced_ratio'])
        # Five separated bursts over two seconds, including the gaps.
        burst = tone(3200) * np.hanning(3200)
        self.assertEqual(2.5, self.measure(np.tile(np.r_[burst, np.zeros(3200)], 5))['syllable_rate'])
        self.assertEqual('autocorrelation', reference['pitch_method'])
        self.assertAlmostEqual(200, reference['median_pitch_hz'])
        for value in (np.nan, np.inf, -np.inf, RuntimeError('missing backend')):
            package, library = Mock(), Mock()
            package.Meter.return_value.integrated_loudness.side_effect = [value]
            library.yin.side_effect = [value if isinstance(value, Exception) else np.full(47, value)]
            self.assertEqual(reference, self.measure(tone(), package, library))
        package.Meter.return_value.integrated_loudness.side_effect = KeyError('unknown filter')
        library.yin.side_effect = KeyError('missing configuration')
        with self.assertLogs('chunk_outliers', level='ERROR') as logs:
            self.assertEqual(reference, self.measure(tone(), package, library))
        self.assertEqual(2, len(logs.records))
        for value in (np.nan, np.inf, -np.inf):
            self.assertIsNone(self.measure(np.full(1600, value))['loudness_db'])
        self.assertIsNone(self.measure(np.array([]))['median_pitch_hz'])

    def test_mixed_group_never_compares_unweighted_rms_to_lufs(self):
        package = Mock()
        package.Meter.return_value.integrated_loudness.return_value = -36.
        weighted = self.measure(tone(), package)
        plain = self.measure(tone())
        scores = get_outlier_scores([weighted] * 8 + [plain])
        for score in scores:
            metric = score['metrics']['loudness_db']
            self.assertEqual('active_rms', metric['method'])
            self.assertEqual(3., metric['spread'])
            self.assertEqual(plain['loudness_db'], metric['value'])
            self.assertEqual(0, metric['z'])
            self.assertEqual('autocorrelation', score['metrics']['median_pitch_hz']['method'])
            self.assertNotIn('method', score['metrics']['syllable_rate'])
            self.assertNotIn('method', score['metrics']['voiced_ratio'])
        legacy = dict(plain)
        del legacy['loudness_method'], legacy['active_rms_db']
        self.assertEqual(scores, get_outlier_scores([weighted] * 8 + [legacy]))
        self.assertEqual(scores, get_outlier_scores([legacy] * 9))
        package.IIRfilter.return_value.apply_filter.side_effect = lambda signal: signal
        short = self.measure(tone(3200), package)
        mixed = get_outlier_scores([weighted] * 8 + [short])
        self.assertEqual('k_weighted_rms', mixed[-1]['metrics']['loudness_db']['method'])
        self.assertEqual('integrated_lufs',
                         get_outlier_scores([weighted]*8)[0]['metrics']['loudness_db']['method'])
        with_missing = get_outlier_scores([weighted] * 8 + [{}])
        self.assertEqual('integrated_lufs', with_missing[0]['metrics']['loudness_db']['method'])
        self.assertIsNone(with_missing[-1]['metrics']['loudness_db']['method'])
        meter = package.Meter.return_value
        meter.integrated_loudness.return_value = -np.inf
        below_gate = self.measure(tone(), package)
        self.assertEqual('k_weighted_rms', below_gate['loudness_method'])
        with_below_gate = get_outlier_scores([weighted] * 8 + [below_gate])
        self.assertEqual('integrated_lufs', with_below_gate[0]['metrics']['loudness_db']['method'])
        self.assertEqual('k_weighted_rms', with_below_gate[-1]['metrics']['loudness_db']['method'])
