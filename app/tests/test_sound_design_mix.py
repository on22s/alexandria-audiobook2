"""Real immutable assets and hand-computed sample/frame mixing oracles."""
from contextlib import contextmanager
import copy
import hashlib
import os
import subprocess
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from audio_generation_owner import AudioGenerationCancelled, ExportCancelled
from audio_pcm_producer import PCMSourceStore, iter_converted_pcm
from sound_design_assets import SoundDesignAssetStore
from sound_design_cues import get_sound_design_cue_version
import sound_design_mix as mixer


BOOK = dict(book_id='synthetic-book', source_sha256='a' * 64, script_sha256='b' * 64)
SELECTION = dict(chunk_uid='synthetic-chunk', generation_sha256='c' * 64,
                 audio_sha256='d' * 64, audio_revision='e' * 32)


class SoundDesignMixTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.book_root, self.staging = self.root / 'book', self.root / 'private'
        self.book_root.mkdir(); self.staging.mkdir()
        self.assets = SoundDesignAssetStore(self.book_root)

    def asset(self, values, *, rate=24000):
        path = self.book_root / 'synthetic.wav'
        sf.write(path, np.asarray(values, dtype=np.int32), rate, subtype='PCM_32')
        original = path.read_bytes()
        facts = self.assets.import_asset(path.name)
        self.assertEqual(original, path.read_bytes())
        return facts

    def cue(self, asset, *, start=0, frames=None, crossfade=None, gain=0, duck=0,
            fade_in=0, fade_out=0, identity='synthetic-cue', rate=24000):
        recipe = dict(book=copy.deepcopy(BOOK), selection=copy.deepcopy(SELECTION),
            boundary='start', offset_frames=start, frame_rate=rate,
            kind='ambience' if crossfade is not None else 'effect', asset=asset,
            duration=dict(mode='native' if frames is None else 'fixed', frames=frames,
                          loop_crossfade_frames=crossfade),
            mix=dict(gain_db=gain, duck_db=duck, fade_in_frames=fade_in, fade_out_frames=fade_out))
        return get_sound_design_cue_version(identity, recipe)

    @contextmanager
    def inputs(self, values, *, width=4, rate=24000):
        values = np.asarray(values)
        channels = 1 if values.ndim == 1 else values.shape[1]
        raw = values.astype('i1' if width == 1 else '<i' + str(width)).tobytes()
        with PCMSourceStore(self.staging, lambda: None) as store, tempfile.NamedTemporaryFile(dir=self.staging) as output:
            source = store.save_pcm((raw[i:i+65536] for i in range(0, len(raw), 65536)),
                                    (channels, rate, width), len(values))
            plan = dict(frames=len(values), frame_rate=rate, channels=channels, sample_width=width,
                        source_frame_ranges=[[0, len(values)]], intentional_pause_frames=[])
            yield source, output, plan, raw

    def write(self, source, output, plan, versions, **options):
        return mixer.write_sound_design_pcm(source, output, versions, BOOK, [SELECTION], plan,
            self.assets, self.staging, check_active=options.pop('check_active', lambda: None), **options)

    def render(self, values, versions, *, width=4, rate=24000, **options):
        with self.inputs(values, width=width, rate=rate) as (source, output, plan, raw):
            report = self.write(source, output, plan, versions, **options)
            self.assertFalse(output.closed)
            output.seek(0); data = output.read()
            self.assertEqual(hashlib.sha256(data).hexdigest(), report['sha256'])
            self.assertEqual(len(data), report['bytes'])
            source.store.stream.seek(source.offset)
            self.assertEqual(raw, source.store.stream.read(len(raw)))
            return data, report

    def test_dry_identity_full_scope_and_submillisecond_scoped_tail_all_widths(self):
        for width in (1, 2, 4):
            limit = 1 << (8 * width - 1)
            values = np.resize(np.array([-limit, -1, 0, 1, limit - 1]), 24001)
            raw = values.astype('i1' if width == 1 else '<i'+str(width)).tobytes()
            for scope in (None, [23999, 24001]):
                with self.subTest(width=width, scope=scope):
                    data, facts = self.render(values, [], width=width, scope=scope, block_frames=7)
                    expected = raw if scope is None else raw[23999*width:]
                    self.assertEqual(expected, data)
                    self.assertEqual(hashlib.sha256(expected).hexdigest(), facts['dry_scope_sha256'])

    def test_impulse_cue_uses_exact_frame_offset_and_preserves_dry_elsewhere(self):
        facts = self.asset([2**28, 0, 0])
        dry = np.arange(24001, dtype=np.int32)
        data, _ = self.render(dry, [self.cue(facts, start=23998)], block_frames=1)
        actual = np.frombuffer(data, dtype='<i4'); expected = dry.copy(); expected[23998] += 2**28
        np.testing.assert_array_equal(actual, expected)

    def convert_whole(self, values, rate):
        """Independent, single-read FFmpeg reference for 24 kHz integer cues."""
        from sound_design_decode import get_sound_design_resampler
        resampler = get_sound_design_resampler()
        options = ('resampler=soxr:precision=28' if resampler == 'soxr' else
                   'resampler=swr:filter_size=256:cutoff=0.96:kaiser_beta=14')
        values = np.asarray(values).reshape(len(values), -1)
        samples = np.pad(values / 2**31, ((0, 4096), (0, 0))).astype('<f8')
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f64le', '-ar', '24000',
            '-ac', str(values.shape[1]), '-i', 'pipe:0', '-af', f'aresample={rate}:{options}',
            '-f', 'f64le', 'pipe:1'], input=samples.tobytes(), capture_output=True,
            check=True, timeout=10).stdout
        return np.rint(np.frombuffer(raw, dtype='<f8') * 2**31).astype('<i4')

    def test_mono_asset_promotes_to_reviewed_stereo_clock_with_exact_frames(self):
        # Import stores cues at 24 kHz, so a 36 kHz book exercises the mixer's
        # own conversion with the same 2:3 ratio.
        values = [2**28, 2**27, 0]
        facts = self.asset(values)
        import sound_design_decode as decoder
        for resampler in sorted({'swr3', decoder.get_sound_design_resampler()}):
            with self.subTest(resampler=resampler), \
                    patch.object(decoder, 'get_sound_design_resampler', return_value=resampler):
                data, report = self.render(np.zeros((12, 2), dtype=np.int32),
                    [self.cue(facts, start=3, rate=36000)], block_frames=2, rate=36000)
                actual = np.frombuffer(data, dtype='<i4').reshape(-1, 2)
                # Reviewed projection: N=3 at 24k -> 4 frames at 36k.
                expected = np.zeros((12, 2), dtype=np.int32)
                expected[3:7] = self.convert_whole(values, 36000)[:4, None]
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual((12, 2, 36000), (report['frames'], report['channels'], report['frame_rate']))

    def test_overlap_ducks_only_dry_with_strongest_explicit_attenuation(self):
        silent = self.asset([0] * 6)
        cues = [self.cue(silent, start=2, duck=-6, identity='one'),
                self.cue(silent, start=4, duck=-12, identity='two')]
        dry = np.full(13, 2**28, dtype=np.int32)
        data, _ = self.render(dry, cues, block_frames=3)
        expected = dry.copy(); expected[2:4] = np.rint(2**28 * 10**(-6/20)); expected[4:10] = np.rint(2**28 * 10**(-12/20))
        np.testing.assert_array_equal(np.frombuffer(data, dtype='<i4'), expected)

    def test_fade_endpoints_zero_one_and_touching_ranges(self):
        facts = self.asset([2**28] * 6)
        cases = [(0, 0, [1]*6), (1, 0, [0,1,1,1,1,1]),
                 (0, 1, [1,1,1,1,1,0]), (3, 3, [0,.5,1,1,.5,0])]
        for fade_in, fade_out, weights in cases:
            with self.subTest(fade_in=fade_in, fade_out=fade_out):
                cue = self.cue(facts, start=2, fade_in=fade_in, fade_out=fade_out)
                data, _ = self.render(np.zeros(10, dtype=np.int32), [cue], block_frames=2)
                expected = np.zeros(10, dtype=np.int32); expected[2:8] = np.array(weights) * 2**28
                np.testing.assert_array_equal(np.frombuffer(data, dtype='<i4'), expected)

    def test_loops_match_hand_oracles_at_nonperiod_aligned_cue_start(self):
        scale = 2**26
        facts = self.asset(np.array([0,1,2,3]) * scale)
        cases = [(1, [0,1,2,1.5,1,2,1.5,1]), (2, [0,1,4/3,5/3,4/3,5/3]),
                 (3, [0,.75,11/9,1.5,1.5,1.5])]
        for crossfade, oracle in cases:
            outputs = []
            for block in (1, 2, 3, 4, 5, 8192):
                with self.subTest(crossfade=crossfade, block=block):
                    cue = self.cue(facts, start=5, frames=len(oracle), crossfade=crossfade)
                    data, _ = self.render(np.zeros(17, dtype=np.int32), [cue], block_frames=block)
                    expected = np.zeros(17, dtype=np.int32); expected[5:5+len(oracle)] = np.rint(np.array(oracle)*scale)
                    np.testing.assert_array_equal(np.frombuffer(data, dtype='<i4'), expected)
                    outputs.append(data)
            self.assertEqual(1, len(set(outputs)))

    def test_constant_ambience_multi_cycle_overlap_is_block_invariant(self):
        facts = self.asset([2**27] * 7)
        cue = self.cue(facts, start=3, frames=100, crossfade=6)
        outputs = [self.render(np.zeros(107, dtype=np.int32), [cue], block_frames=b)[0]
                   for b in (1, 5, 7, 13, 8192)]
        expected = np.zeros(107, dtype=np.int32); expected[3:103] = 2**27
        for data in outputs:np.testing.assert_array_equal(np.frombuffer(data, dtype='<i4'), expected)

    def test_true_voice_cap_rejected_before_conversion_but_loose_bound_is_not(self):
        loop = self.asset([2**24] * 10)
        effect = self.asset([0] * 6)
        cues = [self.cue(loop, frames=11, crossfade=4, identity='loop'), self.cue(effect, identity='effect')]
        # Conservative span count is3; actual count never exceeds2.
        self.render(np.zeros(12, dtype=np.int32), cues, max_source_voices=2, block_frames=2)
        cues[1] = self.cue(loop, frames=11, crossfade=4, identity='other-loop')
        with self.inputs(np.zeros(12, dtype=np.int32)) as (source, output, plan, _):
            with patch.object(mixer, 'iter_converted_pcm') as convert:
                with self.assertRaisesRegex(ValueError, 'voice limit'):
                    self.write(source, output, plan, cues, max_source_voices=2)
                convert.assert_not_called(); self.assertEqual(0, output.tell())

    def test_positive_and_negative_saturation_rejected_before_integer_cast(self):
        for value in (2**30, -2**30):
            with self.subTest(value=value):
                facts = self.asset([value] * 4)
                with self.assertRaisesRegex(ValueError, 'clips'):
                    self.render(np.full(8, value, dtype=np.int32), [self.cue(facts, gain=6)])

    def test_exact_integer_endpoints_remain_valid(self):
        for value in (-2**31, 2**31-1):
            with self.subTest(value=value):
                facts = self.asset([value] * 2)
                data, _ = self.render(np.zeros(4, dtype=np.int32), [self.cue(facts)])
                np.testing.assert_array_equal(np.frombuffer(data, dtype='<i4'), [value,value,0,0])

    def test_fixed_crop_and_duplicate_asset_charge_only_required_prefix_once(self):
        facts = self.asset(np.arange(100, dtype=np.int32))
        cues = [self.cue(facts, start=0, frames=2, identity='one'),
                self.cue(facts, start=5, frames=3, identity='two')]
        data, report = self.render(np.zeros(10, dtype=np.int32), cues, max_staged_bytes=40+40+12)
        self.assertEqual(92, report['logical_staged_bytes'])
        np.testing.assert_array_equal(np.frombuffer(data, dtype='<i4'), [0,1,0,0,0,0,1,2,0,0])
        with self.assertRaisesRegex(ValueError, 'staging allowance'):
            self.render(np.zeros(10, dtype=np.int32), cues, max_staged_bytes=91)

    def test_stale_scope_and_invalid_limits_fail_before_conversion_or_output(self):
        facts = self.asset([0] * 4); cue = self.cue(facts, start=2)
        stale = copy.deepcopy(cue['recipe']); stale['book']['source_sha256'] = 'f' * 64
        cases = [([get_sound_design_cue_version('stale', stale)], {}),
                 ([cue], {'scope':[3,8]}), ([cue], {'block_frames':True}),
                 ([cue], {'max_staged_bytes':True}), ([cue], {'timeout':float('nan')}),
                 ([cue], {'timeout':10**1000})]
        for versions, options in cases:
            with self.subTest(options=options), self.inputs(np.zeros(10, dtype=np.int32)) as (source, output, plan, _):
                with patch.object(mixer, 'iter_converted_pcm') as convert:
                    with self.assertRaises(ValueError):self.write(source, output, plan, versions, **options)
                    convert.assert_not_called(); self.assertEqual(0, output.tell())

    def test_conflicting_canonical_descriptors_and_actual_mismatch_fail_closed(self):
        facts = self.asset([0] * 4); changed = {**facts, 'sha256':'f'*64}
        cases = [[self.cue(facts, identity='one'), self.cue(changed, identity='two')], [self.cue(changed)]]
        for cues in cases:
            with self.subTest(cues=len(cues)), self.inputs(np.zeros(10, dtype=np.int32)) as (source, output, plan, _):
                with patch.object(mixer, 'iter_converted_pcm') as convert:
                    with self.assertRaises(ValueError):self.write(source, output, plan, cues)
                    convert.assert_not_called(); self.assertEqual(0, output.tell())

    def test_private_stage_cannot_pollute_asset_inventory_and_existing_output_is_preserved(self):
        facts = self.asset([0] * 4)
        with self.inputs(np.zeros(10, dtype=np.int32)) as (source, output, plan, _):
            with self.assertRaisesRegex(ValueError, 'separate canonical'):
                mixer.write_sound_design_pcm(source, output, [self.cue(facts)], BOOK, [SELECTION], plan,
                    self.assets, self.assets.directory, check_active=lambda: None)
            output.write(b'preserve prior bytes'); output.seek(0)
            with self.assertRaises(ValueError):self.write(source, output, plan, [])
            output.seek(0); self.assertEqual(b'preserve prior bytes', output.read())

    def test_fd_backed_output_and_forged_output_name_are_refused_without_writes(self):
        self.asset([0,1,0])
        with self.inputs(np.arange(10, dtype=np.int32)) as (source, output, plan, _):
            for directory in (self.staging, self.assets.directory):
                path = directory / 'unregistered.pcm'
                with self.subTest(directory=directory), os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600), 'w+b') as unsafe:
                    try:
                        with self.assertRaisesRegex(ValueError, 'named private'):
                            self.write(source, unsafe, plan, [])
                        self.assertEqual(0, unsafe.tell()); self.assertEqual(0, path.stat().st_size)
                    finally:
                        # Close before unlinking for Windows compatibility.
                        unsafe.close(); path.unlink()
            class ForgedName:
                name = output.name
                def __init__(self, stream):self.stream = stream
                def __getattr__(self, key):return getattr(self.stream, key)
            with tempfile.NamedTemporaryFile(dir=self.staging) as different:
                with self.assertRaises(ValueError):self.write(source, ForgedName(different), plan, [])
                self.assertEqual(0, different.tell())

    def test_fictional_geometry_refused_before_exact_voice_preflight(self):
        facts = self.asset([0,1,0])
        fictional = {**facts, 'frames':1024}
        cues = [self.cue(fictional, frames=10240, crossfade=1016, identity=identity)
                for identity in ('one','two')]
        with self.inputs(np.zeros(10240, dtype=np.int32)) as (source, output, plan, _):
            with patch.object(mixer, '_ensure_voice_limit') as preflight, \
                    patch.object(mixer, 'iter_converted_pcm') as convert:
                with self.assertRaisesRegex(ValueError, 'facts changed'):
                    self.write(source, output, plan, cues)
                preflight.assert_not_called(); convert.assert_not_called()
            self.assertEqual(0, output.tell())

    def test_closed_dry_store_and_expired_deadline_produce_no_output(self):
        with self.inputs(np.arange(10, dtype=np.int32)) as (source, output, plan, _):
            with patch.object(mixer.time, 'monotonic', side_effect=[0.,2.]):
                with self.assertRaises(TimeoutError):self.write(source, output, plan, [], timeout=1)
            self.assertEqual(0, output.tell())
            source.store.close()
            with self.assertRaisesRegex(ValueError, 'store is unavailable'):
                self.write(source, output, plan, [])
            self.assertEqual(0, output.tell())

    def test_deep_overlap_stereo_impulse_uses_normalized_cycle_weights(self):
        # At local frame4: raw cycle weights1/4,9/16,1/4; sum17/16.
        # Only the first cycle contains the impulse: normalized contribution4/17.
        amplitude = 17 * 2**20
        facts = self.asset([[0,0]]*4 + [[amplitude,-amplitude]])
        cue = self.cue(facts, start=3, frames=19, crossfade=3)
        expected = None
        for block in (1,2,5,8192):
            with self.subTest(block=block):
                data, _ = self.render(np.zeros((25,2),dtype=np.int32), [cue], block_frames=block)
                samples = np.frombuffer(data,dtype='<i4').reshape(-1,2)
                np.testing.assert_array_equal(samples[7], [4*2**20,-4*2**20])
                if expected is None:expected = data
                self.assertEqual(expected,data)

    def test_multichunk_resampled_stereo_loop_matches_whole_conversion(self):
        values = np.column_stack((np.arange(50001), -np.arange(50001))).astype('<i4')
        facts = self.asset(values)
        whole = self.convert_whole(values, 44100).tobytes()
        native = 50000 * 44100 // 24000 + 1
        cue = self.cue(facts, frames=native+9, crossfade=3, rate=44100)
        data, _ = self.render(np.zeros((native+9,2),dtype=np.int32), [cue], block_frames=8192, rate=44100)
        # Before the first crossfade, a loop is exactly the single converted asset.
        self.assertEqual(whole[:(native-3)*8], data[:(native-3)*8])
        one, _ = self.render(np.zeros((native+9,2),dtype=np.int32), [cue], block_frames=257, rate=44100)
        self.assertEqual(data,one)

    def tone_levels(self, data, frequencies, amplitude, rate=24000):
        """Return (dBc of each requested tone, strongest other component in dBc).

        The reference is the analytic level of a tone of this amplitude. A
        Kaiser window with beta 30 keeps leakage far below the -100 dBc checks.
        """
        samples = np.frombuffer(data, dtype='<i4') / 2**31
        middle = samples[len(samples) // 5:len(samples) * 4 // 5]
        window = np.kaiser(len(middle), 30)
        spectrum = np.abs(np.fft.rfft(middle * window)) / (amplitude * window.sum() / 2)
        bins = np.fft.rfftfreq(len(middle), 1 / rate)
        levels, others = [], spectrum.copy()
        for frequency in frequencies:
            near = np.abs(bins - frequency) < 60
            levels.append(20 * np.log10(spectrum[near].max()))
            others[near] = 0
        others[bins < 30] = 0
        return levels, 20 * np.log10(max(others.max(), 1e-20))

    def mix_tones(self, rate, frequencies=(4000, 15000), book_rate=24000):
        """Tones at -12 dBFS each, imported at `rate` and mixed for one second."""
        times = np.arange(rate) / rate
        signal = sum(.25 * np.sin(2 * np.pi * frequency * times) for frequency in frequencies)
        facts = self.asset(np.rint(signal * 2**31).astype(np.int32), rate=rate)
        data, _ = self.render(np.zeros(book_rate, dtype=np.int32),
                              [self.cue(facts, rate=book_rate)], rate=book_rate)
        return facts, data

    def mix_two_tones(self, rate):
        """A 4 kHz tone and a 15 kHz tone imported at `rate` and mixed at 24 kHz."""
        return self.mix_tones(rate)

    def test_12k5_tone_does_not_alias_with_either_resampler(self):
        # ffmpeg's default swr filter folded 12.5 kHz to 11.5 kHz at -20 dBc.
        # The 4 and 11 kHz tones check that the passband stays flat.
        import sound_design_decode as decoder
        resamplers = ['swr3'] + (['soxr'] if decoder.get_sound_design_resampler() == 'soxr' else [])
        for resampler in resamplers:
            for rate in (44100, 48000):
                with self.subTest(resampler=resampler, rate=rate), \
                        patch.object(decoder, 'get_sound_design_resampler', return_value=resampler):
                    self.setUp()
                    _, data = self.mix_tones(rate, (4000, 11000, 12500))
                    row = self.assets.list_assets()['assets'][-1]
                    self.assertEqual(f'{decoder.CONVERSION}:{resampler}', row['canonical']['conversion'])
                    levels, worst = self.tone_levels(data, [4000, 11000], .25)
                    for level in levels:
                        self.assertAlmostEqual(0, level, delta=.1)
                    self.assertLess(worst, -100)

    def test_non_24k_books_keep_source_band_and_reject_images_and_aliases(self):
        import sound_design_decode as decoder
        # Both clocks preserve 15 kHz. The lower one must also remove 22 kHz.
        for source, book, tones in ((48000, 48000, (8000, 11000, 15000)),
                                    (44100, 48000, (8000, 11000, 15000)),
                                    (48000, 36000, (8000, 15000, 22000))):
            for resampler in sorted({'swr3', decoder.get_sound_design_resampler()}):
                with self.subTest(source=source, book=book, resampler=resampler), \
                        patch.object(decoder, 'get_sound_design_resampler', return_value=resampler):
                    facts, data = self.mix_tones(source, tones, book)
                    self.assertEqual(24000, facts['frame_rate'])
                    levels, worst = self.tone_levels(data, [f for f in tones if f < book / 2], .25, book)
                    for level in levels:
                        self.assertAlmostEqual(0, level, delta=.1)
                    self.assertLess(worst, -100)

    def test_native_clock_uses_retained_copy_and_exact_planned_prefix(self):
        values = np.arange(48000, dtype=np.int32) * 12345
        facts = self.asset(values, rate=48000)
        (self.book_root / 'synthetic.wav').unlink()
        cue = self.cue(facts, rate=48000)
        data, _ = self.render(np.zeros(48000), [cue], rate=48000)
        # The last sample instant of the stored 24 kHz asset is frame 47998.
        self.assertEqual(values[:-1].tobytes() + bytes(4), data)

    def test_non_24k_crop_charges_one_snapshot_and_one_shared_prefix(self):
        values = np.arange(48000, dtype=np.int32) + 1234
        facts = self.asset(values, rate=48000)
        cues = [self.cue(facts, frames=n, start=start, rate=48000, identity=str(n))
                for n, start in ((2, 0), (3, 5))]
        budget = 40 + 40 + 12 + (self.book_root / 'synthetic.wav').stat().st_size
        with patch.object(mixer, 'run_owned_media_check', wraps=mixer.run_owned_media_check) as run:
            with self.assertRaisesRegex(ValueError, 'staging allowance'):
                self.render(np.zeros(10), cues, rate=48000, max_staged_bytes=budget-1)
            run.assert_not_called()
            data, report = self.render(np.zeros(10), cues, rate=48000, max_staged_bytes=budget)
            run.assert_called_once()
            self.assertEqual(3 * 8, run.call_args.kwargs['output_limit'])
        self.assertEqual(budget, report['logical_staged_bytes'])
        np.testing.assert_array_equal(np.frombuffer(data, dtype='<i4'),
            [1234, 1235, 0, 0, 0, 1234, 1235, 1236, 0, 0])

    def test_sequential_conversions_charge_only_the_largest_original(self):
        large = self.asset(np.arange(4800, dtype=np.int32), rate=48000)
        small = self.asset(np.arange(2400, dtype=np.int32), rate=48000)
        sizes = [(self.assets.directory / (asset['asset_id'] + '.source')).stat().st_size
                 for asset in (large, small)]
        self.assertGreater(sizes[0], sizes[1])
        cues = [self.cue(large, frames=2, rate=48000, identity='large'),
                self.cue(small, frames=3, start=5, rate=48000, identity='small')]
        budget = 40 + 40 + (2 + 3) * 4 + max(sizes)
        for order in (cues, cues[::-1]):
            with self.subTest(first=order[0]['recipe']['asset']['asset_id']):
                _, report = self.render(np.zeros(10), order, rate=48000, max_staged_bytes=budget)
                self.assertEqual(budget, report['logical_staged_bytes'])
                with self.assertRaisesRegex(ValueError, 'staging allowance'):
                    self.render(np.zeros(10), order, rate=48000, max_staged_bytes=budget-1)

    def test_non_24k_sink_reassembles_split_stereo_frames(self):
        facts = self.asset([[0, 0]] * 3)
        samples = np.arange(10, dtype='<i4') * 1000
        raw = (samples / 2**31).astype('<f8').tobytes()
        def decode(*args, consume_output, **options):
            for block in (raw[:3], raw[3:24], raw[24:41], raw[41:]):
                consume_output(block)
        with patch.object(mixer, 'run_owned_media_check', side_effect=decode):
            data, _ = self.render(np.zeros((5, 2)), [self.cue(facts, rate=48000)], rate=48000)
        self.assertEqual(samples.tobytes(), data)

    def test_mono_promotion_counts_clips_before_duplication(self):
        facts = self.asset([0, 0, 0])
        def decode(*args, consume_output, **options):
            consume_output(np.array([1.1, 1., 0., -1., -1.1], dtype='<f8').tobytes())
        with patch.object(mixer, 'run_owned_media_check', side_effect=decode), \
                self.assertLogs(mixer.__name__, level='WARNING') as logs:
            data, _ = self.render(np.zeros((5, 2)), [self.cue(facts, rate=48000)], rate=48000)
        self.assertIn('clipped 2 of 5 samples', logs.output[0])
        expected = np.array([2**31-1, 2**31-1, 0, -2**31, -2**31], dtype='<i4')
        self.assertEqual(expected.repeat(2).tobytes(), data)

    def test_non_24k_short_or_nonfinite_decode_refuses_before_mixing(self):
        facts = self.asset([1, 2, 3])
        cue = self.cue(facts, rate=48000)
        for block, reason in ((bytes(32), 'frame count'), (bytes(39), 'Incomplete'),
                              (np.full(5, np.nan, dtype='<f8').tobytes(), 'Nonfinite')):
            def decode(*args, block=block, **options):
                options['consume_output'](block)
            with self.subTest(reason=reason), patch.object(mixer, 'run_owned_media_check', side_effect=decode), \
                    self.inputs(np.zeros(5), rate=48000) as (source, output, plan, _):
                with self.assertRaisesRegex(ValueError, reason):
                    self.write(source, output, plan, [cue])
                self.assertEqual(0, output.tell())

    def test_non_24k_crop_hashes_the_unused_original_tail(self):
        facts = self.asset(np.arange(48000, dtype=np.int32), rate=48000)
        path = self.assets.directory / (facts['asset_id'] + '.source')
        original = path.read_bytes()
        save = mixer._save_original_prefix
        def substitute(*args):
            path.write_bytes(original[:-1] + b'x')
            try:
                return save(*args)
            finally:
                path.write_bytes(original)
        with patch.object(mixer, '_save_original_prefix', side_effect=substitute), \
                self.assertRaisesRegex(ValueError, 'source changed while converting'):
            self.render(np.zeros(3), [self.cue(facts, frames=3, rate=48000)], rate=48000)
        self.assertEqual(original, path.read_bytes())

    def test_mix_rechecks_original_bytes_after_conversion_even_if_version_matches(self):
        facts = self.asset([1, 2, 3])
        path = self.assets.directory / (facts['asset_id'] + '.source')
        save = mixer._save_original_prefix
        def change_after_copy(*args):
            result = save(*args)
            path.write_bytes(path.read_bytes()[:-1] + b'x')
            return result
        with patch('sound_design_assets._version', return_value=('same observed version',)), \
                patch.object(mixer, '_save_original_prefix', side_effect=change_after_copy), \
                self.assertRaisesRegex(ValueError, 'source changed during mixing'):
            self.render(np.zeros(5), [self.cue(facts, rate=48000)], rate=48000)

    def test_canonical_stream_is_rehashed_after_the_mix_reads_it(self):
        facts = self.asset(np.arange(100, dtype=np.int32))
        path = self.assets.directory / (facts['asset_id'] + '.pcm'); original = path.read_bytes()
        read = mixer._read_frames
        def change_during_mix(*args):
            changed = bytearray(original); changed[-1] ^= 1; path.write_bytes(changed)
            return read(*args)
        with patch('sound_design_assets._version', return_value=('same observed version',)), \
                patch.object(mixer, '_read_frames', side_effect=change_during_mix), \
                self.assertRaisesRegex(ValueError, 'Sound asset changed during mixing'):
            self.render(np.zeros(5), [self.cue(facts, frames=3)])

    def test_original_snapshot_is_charged_to_the_staging_directory(self):
        import sys
        facts = self.asset([1, 2, 3]); opened = []
        open_file = tempfile.TemporaryFile
        def record(*args, **kwargs):
            opened.append((sys._getframe(1).f_code.co_name, kwargs.get('dir')))
            return open_file(*args, **kwargs)
        with patch.object(mixer.tempfile, 'TemporaryFile', new=record):
            self.render(np.zeros(5), [self.cue(facts, rate=48000)], rate=48000)
        snapshots = [directory for caller, directory in opened if caller == '_save_original_prefix']
        self.assertEqual(1, len(snapshots), opened)
        self.assertIsNotNone(snapshots[0])
        self.assertTrue(Path(snapshots[0]).name.startswith('.sound-mix-'))

    def test_original_copy_checks_cancellation_before_reading_the_next_block(self):
        facts = self.asset(np.arange(48000, dtype=np.int32), rate=48000)
        save = mixer._save_original_prefix
        def cancel_copy(row, store, staging, layout, resampler, check):
            def cancel_after_read():
                self.assertEqual(65536, row['original'].tell())
                raise AudioGenerationCancelled('cancel during copy')
            return save(row, store, staging, layout, resampler, cancel_after_read)
        with patch.object(mixer, '_save_original_prefix', side_effect=cancel_copy), \
                patch.object(mixer, 'run_owned_media_check') as run:
            with self.assertRaisesRegex(AudioGenerationCancelled, 'cancel during copy'):
                self.render(np.zeros(3), [self.cue(facts, frames=3, rate=48000)], rate=48000)
            run.assert_not_called()

    def test_growing_original_is_refused_before_copy_exceeds_its_budget(self):
        facts = self.asset([1, 2, 3])
        path = self.assets.directory / (facts['asset_id'] + '.source')
        save = mixer._save_original_prefix
        def grow(*args):
            with path.open('ab') as stream:
                stream.write(b'x')
            return save(*args)
        with patch.object(mixer, '_save_original_prefix', side_effect=grow), \
                self.assertRaisesRegex(ValueError, 'Invalid sound asset source copy'):
            self.render(np.zeros(5), [self.cue(facts, rate=48000)], rate=48000)

    def test_sink_cancellation_precedes_quantization_and_keeps_the_original_error(self):
        import sound_design_decode as decoder
        facts = self.asset([1, 2, 3])
        caller = threading.current_thread()
        for kind in (AudioGenerationCancelled, ExportCancelled):
            cancelled = kind('cancelled in sink')
            def check_active(cancelled=cancelled):
                if threading.current_thread() is not caller:
                    raise cancelled
            with self.subTest(kind=kind), self.inputs(np.zeros(5), rate=48000) as (source, output, plan, _), \
                    patch.object(decoder, 'get_sound_design_pcm', wraps=decoder.get_sound_design_pcm) as quantize:
                with self.assertRaises(kind) as raised:
                    self.write(source, output, plan, [self.cue(facts, rate=48000)], check_active=check_active)
                self.assertIs(cancelled, raised.exception)
                quantize.assert_not_called()
                self.assertEqual(0, output.tell())

    def test_legacy_cue_still_uses_its_pinned_canonical_audio(self):
        values = np.arange(48000, dtype='<i4') * 12345
        facts = self.asset(values, rate=48000)
        with self.assets._locked() as document:
            row = document['assets'][0]
            raw = values.tobytes()
            (self.assets.directory / (facts['asset_id'] + '.pcm')).write_bytes(raw)
            facts.update(frames=len(values), frame_rate=48000, sha256=hashlib.sha256(raw).hexdigest())
            row['canonical'].update(bytes=len(raw), frames=len(values), frame_rate=48000,
                sha256=facts['sha256'], conversion='ffmpeg-f64le-normalized-s32le-v1')
            self.assets._save(document)
        for rate in (24000, 48000, 44100):
            with self.subTest(rate=rate), patch.object(mixer, 'run_owned_media_check') as run, \
                    patch('sound_design_decode.get_sound_design_resampler', side_effect=AssertionError):
                data, _ = self.render(np.zeros(rate), [self.cue(facts, rate=rate)], rate=rate)
                run.assert_not_called()
                expected = b''.join(iter_converted_pcm([raw], (1, 48000, 4), (1, rate, 4), lambda: None))
                self.assertEqual(expected, data)
                if rate == 24000:
                    self.assertEqual(values[::2].tobytes(), data)

    def test_48k_and_44k1_cues_mix_into_24k_book_without_aliases(self):
        for rate in (48000, 44100):
            with self.subTest(rate=rate):
                facts, data = self.mix_two_tones(rate)
                (passband,), worst = self.tone_levels(data, [4000], .25)
                # Main folds the 15 kHz tone to 9 kHz at 0 dBc (48k) or -3 dBc (44.1k).
                self.assertLess(worst, -60)
                self.assertAlmostEqual(0, passband, delta=.1)
                self.assertEqual(24000, facts['frame_rate'])

    def test_cue_without_soxr_falls_back_to_ffmpeg_resampler_and_records_it(self):
        import sound_design_decode as decoder
        run = decoder._run_owned_check
        def without_soxr(command, *args, **kwargs):
            if command[1:] == ['-hide_banner', '-buildconf']:
                return b'  configuration:\n    --enable-gpl\n    --enable-libmp3lame\n'
            return run(command, *args, **kwargs)
        with patch.object(decoder, '_run_owned_check', side_effect=without_soxr):
            facts, data = self.mix_two_tones(48000)
        row, = self.assets.list_assets()['assets']
        self.assertEqual(decoder.CONVERSION + ':swr3', row['canonical']['conversion'])
        (passband,), worst = self.tone_levels(data, [4000], .25)
        self.assertLess(worst, -60)
        self.assertAlmostEqual(0, passband, delta=.1)

    def test_cancellation_during_conversion_and_render_preserves_originals(self):
        facts = self.asset([2**24] * 100)
        canonical = self.assets.directory / (facts['asset_id']+'.pcm')
        before = canonical.read_bytes(); cue = self.cue(facts)
        for stage in ('convert','render'):
            with self.subTest(stage=stage), self.inputs(np.zeros(120, dtype=np.int32)) as (source, output, plan, raw):
                def cancelled(*args, **kwargs):raise AudioGenerationCancelled('synthetic cancellation')
                target = 'iter_converted_pcm' if stage=='convert' else '_read_frames'
                with patch.object(mixer, target, side_effect=cancelled):
                    with self.assertRaises(AudioGenerationCancelled):self.write(source, output, plan, [cue])
                self.assertFalse(output.closed); self.assertFalse(source.store.stream.closed)
                source.store.stream.seek(0); self.assertEqual(raw, source.store.stream.read())
                self.assertEqual(before, canonical.read_bytes())

    def test_short_writes_and_silent_output_rewrites_cannot_return_success(self):
        class FaultyOutput:
            def __init__(self, stream, silent):self.stream, self.silent = stream, silent
            def __getattr__(self, key):return getattr(self.stream, key)
            def write(self, value):
                if self.silent:return self.stream.write(bytes(len(value)))
                self.stream.write(value[:-1]); return len(value)-1
        for silent in (False, True):
            with self.subTest(silent=silent), self.inputs(np.arange(10, dtype=np.int32)) as (source, output, plan, _):
                with self.assertRaises((ValueError, OSError)):
                    self.write(source, FaultyOutput(output, silent), plan, [], block_frames=3)

    def test_truncated_dry_snapshot_refused_before_output(self):
        with self.inputs(np.arange(10, dtype=np.int32)) as (source, output, plan, _):
            source.store.stream.truncate(4)
            with self.assertRaises(ValueError):self.write(source, output, plan, [])
            self.assertEqual(0, output.tell())

    def test_same_observed_dry_version_does_not_hide_changed_content(self):
        with self.inputs(np.arange(10, dtype=np.int32)) as (source, output, plan, _):
            original = mixer._read_frames
            changed = False
            def read_and_change(selected, *args):
                nonlocal changed
                data = original(selected, *args)
                if selected is source and not changed:
                    changed = True
                    selected.store.stream.seek(0); selected.store.stream.write(b'xxxx'); selected.store.stream.flush()
                return data
            # Simulate a filesystem whose entire observed version remains the same.
            with patch.object(mixer, '_version', return_value=('same observed version',)), \
                    patch.object(mixer, '_read_frames', side_effect=read_and_change):
                with self.assertRaisesRegex(ValueError, 'bytes changed'):
                    self.write(source, output, plan, [], block_frames=2)
            self.assertTrue(changed)

    def test_consumed_asset_bytes_are_hashed_even_after_path_payload_is_restored(self):
        facts = self.asset(np.arange(100, dtype=np.int32)); cue = self.cue(facts, frames=3)
        path = self.assets.directory / (facts['asset_id'] + '.pcm'); original = path.read_bytes()
        convert = mixer.iter_converted_pcm
        def consume_changed_then_restore(*args):
            changed = bytearray(original); changed[0] ^= 1; path.write_bytes(changed)
            try:
                yield from convert(*args)
            finally:
                path.write_bytes(original)
        with self.inputs(np.zeros(10, dtype=np.int32)) as (source, output, plan, _):
            with patch.object(mixer, '_version', return_value=('same observed version',)), \
                    patch('sound_design_assets._version', return_value=('same observed version',)), \
                    patch.object(mixer, 'iter_converted_pcm', side_effect=consume_changed_then_restore):
                with self.assertRaisesRegex(ValueError, 'changed while converting'):
                    self.write(source, output, plan, [cue])
            self.assertEqual(0, output.tell())
            self.assertEqual(original, path.read_bytes())

    def test_late_cancellation_after_render_returns_no_success_and_keeps_borrowed_files(self):
        with self.inputs(np.arange(10, dtype=np.int32)) as (source, output, plan, raw):
            read_hash = mixer.read_bounded_audio_hash
            def cancel_at_readback(stream, *args):
                if stream is output:
                    raise AudioGenerationCancelled('cancel during final verification')
                return read_hash(stream, *args)
            with patch.object(mixer, 'read_bounded_audio_hash', side_effect=cancel_at_readback):
                with self.assertRaises(AudioGenerationCancelled):self.write(source, output, plan, [])
            self.assertFalse(output.closed); self.assertFalse(source.store.stream.closed)
            source.store.stream.seek(0); self.assertEqual(raw, source.store.stream.read())

    def test_unselected_dry_store_bytes_still_count_toward_task_budget(self):
        with self.inputs(np.arange(10, dtype=np.int32)) as (source, output, plan, raw):
            source.store.save_pcm([raw], (1,24000,4),10)
            with self.assertRaisesRegex(ValueError, 'staging allowance'):
                self.write(source, output, plan, [], max_staged_bytes=119)
            self.assertEqual(0, output.tell())

    def test_sub_lsb_negative_overload_is_refused_before_rounding_can_hide_it(self):
        facts = self.asset([-1])
        with self.assertRaisesRegex(ValueError, 'clips'):
            self.render(np.array([-2**31,0],dtype=np.int32), [self.cue(facts, gain=-96)])
