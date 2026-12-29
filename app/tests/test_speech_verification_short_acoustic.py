"""Short-take defect checks with synthetic PCM and deterministic VAD frames."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

import speech_verification_acoustic as acoustic
from speech_verification import SpeechVerificationCancelled, verify_finished_speech


class ShortDefectTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'take.wav'
        self.tone = .2 * np.sin(2 * np.pi * 200 * np.arange(16000) / 16000)

    def write(self, samples):
        with wave.open(str(self.path), 'wb') as output:
            output.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            output.writeframes((samples * 32767).astype('<i2').tobytes())

    def test_energy_fallback_detects_stalls_and_tails_at_the_sample_boundary(self):
        with patch.object(acoustic, '_load_vad_session', return_value=None):
            for gap, middle, expected in ((23999, False, []), (24000, False, ['long_tail']),
                                          (23840, True, []), (24000, True, ['long_gap'])):
                with self.subTest(gap=gap, middle=middle):
                    self.write(np.r_[self.tone, np.zeros(gap), self.tone if middle else []])
                    result = acoustic.get_short_acoustic_evidence(self.path)
                    self.assertEqual('energy', result['activity_source'])
                    self.assertEqual(expected, result['defect_candidates'])
                    self.assertEqual('review' if expected else 'no_acoustic_candidate', result['status'])
                    self.assertEqual([], result['repetition_candidates'])
            self.write(np.zeros(1000))
            self.assertEqual(['no_signal'], acoustic.get_short_acoustic_evidence(self.path)['defect_candidates'])

    def test_onnx_context_state_last_block_and_reset_between_takes(self):
        self.write(self.tone[:1537])
        calls = []
        def infer(outputs, inputs):
            self.assertIsNone(outputs)
            calls.append(inputs)
            return np.array([[.5]], np.float32), inputs['state'] + 1
        with patch.object(acoustic, '_load_vad_session', return_value=Mock(run=infer)):
            for _ in range(2):
                result = acoustic.get_short_acoustic_evidence(self.path)
                self.assertEqual('silero', result['activity_source'])
                self.assertEqual('no_acoustic_candidate', result['status'])
        self.assertEqual(8, len(calls))
        for i, frame in enumerate(calls):
            self.assertEqual((1, 576), frame['input'].shape)
            self.assertEqual(np.float32, frame['input'].dtype)
            self.assertEqual((2, 1, 128), frame['state'].shape)
            self.assertEqual(np.float32, frame['state'].dtype)
            np.testing.assert_array_equal(frame['state'], i % 4)
            self.assertEqual(16000, frame['sr'].item())
            self.assertEqual(np.int64, frame['sr'].dtype)
            self.assertEqual((), frame['sr'].shape)
            context = calls[i-1]['input'][0, -64:] if i % 4 else 0
            np.testing.assert_array_equal(frame['input'][0, :64], context)
        pcm = (self.tone[:1537] * 32767).astype('<i2') / 32768
        np.testing.assert_array_equal(np.concatenate([f['input'][0, 64:] for f in calls[:4]]),
                                      np.pad(pcm, (0, 511)))

    def test_noise_can_hide_a_stall_or_trailing_dead_air_from_energy_alone(self):
        self.write(np.tile(self.tone, 3))
        for gap, expected in ((range(94), ['no_speech']), (range(20, 70), ['long_gap']),
                              (range(40, 94), ['long_tail']), (range(20, 45), [])):
            with self.subTest(gap=gap):
                probabilities = iter(0. if i in gap else 1. for i in range(94))
                def infer(outputs, inputs, probabilities=probabilities):
                    return np.array([[next(probabilities)]]), inputs['state']
                with patch.object(acoustic, '_load_vad_session', return_value=Mock(run=infer)):
                    result = acoustic.get_short_acoustic_evidence(self.path)
                self.assertEqual(expected, result['defect_candidates'])
                self.assertEqual('review' if expected else 'no_acoustic_candidate', result['status'])
                self.assertEqual(3, result['voiced_seconds'])
                self.assertEqual([], result['repetition_candidates'])

    def test_a_take_without_detected_voice_gets_its_gap_and_tail_from_energy(self):
        from hypothesis import example, given, strategies as st
        from tests import hypothesis_profile

        def infer(outputs, inputs):
            return np.array([[0.]], np.float32), inputs['state']

        @given(st.integers(min_value=0, max_value=300), st.integers(min_value=0, max_value=48000))
        @example(0, 23999)
        @example(0, 24000)
        @example(149, 0)
        @example(150, 0)
        @example(150, 24000)
        def check(gap_frames, tail):
            self.write(np.r_[self.tone, np.zeros(gap_frames * 160), self.tone, np.zeros(tail)])
            with patch.object(acoustic, '_load_vad_session', return_value=Mock(run=infer)):
                result = acoustic.get_short_acoustic_evidence(self.path)
            self.assertEqual('silero', result['activity_source'])
            self.assertEqual(['no_speech'] + ['long_tail'] * (tail >= 24000) + ['long_gap'] * (gap_frames >= 150),
                             result['defect_candidates'])
        check()

    def test_missing_model_and_runtime_use_energy_without_importing_torch(self):
        self.write(self.tone)
        loader = acoustic._load_vad_session
        self.addCleanup(loader.cache_clear)
        runtime = Mock()
        with patch.dict(sys.modules, {'onnxruntime': runtime, 'silero_vad': None, 'torch': None}), \
                patch('importlib.metadata.distribution') as distribution:
            model = self.path.with_name('silero_vad.onnx')
            distribution.return_value.locate_file.return_value = model
            loader.cache_clear()
            self.assertIsNone(loader())
            distribution.assert_called_once_with('silero-vad')
            distribution.return_value.locate_file.assert_called_once_with('silero_vad/data/silero_vad.onnx')
            with self.assertNoLogs(acoustic.logger, level='ERROR'):
                self.assertEqual('energy', acoustic.get_short_acoustic_evidence(self.path)['activity_source'])
            runtime.InferenceSession.assert_not_called()
            model.write_bytes(b'fixture')
            loader.cache_clear()
            self.assertIs(loader(), runtime.InferenceSession.return_value)
            self.assertIs(loader(), runtime.InferenceSession.return_value)
            runtime.InferenceSession.assert_called_once()
            args, kwargs = runtime.InferenceSession.call_args
            self.assertEqual(str(model), args[0])
            self.assertEqual(['CPUExecutionProvider'], kwargs['providers'])
            self.assertEqual(1, kwargs['sess_options'].intra_op_num_threads)
            self.assertEqual(1, kwargs['sess_options'].inter_op_num_threads)
            loader.cache_clear()
            runtime.InferenceSession.side_effect = RuntimeError('invalid model')
            with self.assertLogs(acoustic.logger, level='ERROR'):
                self.assertIsNone(loader())
            loader.cache_clear()
            sys.modules['onnxruntime'] = None
            self.assertIsNone(loader())

    def test_invalid_or_partial_inference_discards_all_model_frames(self):
        self.write(np.r_[self.tone, np.zeros(28800)])
        state = np.zeros((2, 1, 128), np.float32)
        for bad in (RuntimeError('failed'), (np.array([[np.nan]]), state),
                    (np.array([.1]), state), (np.array([[[.1]]]), state),
                    (np.array([[-.1]]), state), (np.array([[.1]]), np.zeros((3, 1, 128))),
                    (np.array([[np.inf]]), state), (np.array([[1.1]]), state),
                    (np.array([[.1]]), state + np.inf), (np.array([[.1]]), state[0])):
            session = Mock()
            session.run.side_effect = [(np.array([[.8]]), state), bad]
            with patch.object(acoustic, '_load_vad_session', return_value=session), \
                    patch.object(acoustic.logger, 'exception'):
                result = acoustic.get_short_acoustic_evidence(self.path)
            self.assertEqual(2, session.run.call_count)
            self.assertEqual('energy', result['activity_source'])
            self.assertEqual(['long_tail'], result['defect_candidates'])

    def test_provider_cancellation_is_never_an_optional_failure(self):
        self.write(self.tone)
        session = Mock()
        session.run.return_value = np.array([[.9]]), np.zeros((2, 1, 128), np.float32)
        def cancel():
            if session.run.called:
                raise SpeechVerificationCancelled('cancelled')
            return False
        with patch.object(acoustic, '_load_vad_session', return_value=session):
            with self.assertRaises(SpeechVerificationCancelled):
                acoustic.get_short_acoustic_evidence(self.path, cancel)
        self.assertEqual(1, session.run.call_count)

    def test_matching_transcript_still_requests_confirmation_only_for_a_defect(self):
        def identity(runtime, role, cancel):
            return {'role': role, 'model': {'sha256': role}, 'decoder': {'resolved_path': 'fixture'}}
        short = 'We can leave right now.'
        for text, heard, gap, status, calls in (
                ('Go now.', 'Go now.', 28800, 'review', 2),
                ('Go now.', 'Go now.', 1600, 'no_content_candidate', 1),
                (short, short, 28800, 'review', 2),
                ('We can leave here right now.', 'We can leave here right away.', 28800, 'review', 1),
                ('We can all leave here right now.', 'We can all leave here right away.', 28800, 'review', 1)):
            self.write(np.r_[self.tone, np.zeros(gap)])
            with patch('speech_verification.CPUASRScratch') as scratch, \
                    patch('speech_verification.get_verifier_identity', side_effect=identity), \
                    patch('speech_verification.decode_asr_audio', return_value=(self.path, 1 + gap/16000)), \
                    patch('speech_verification.transcribe_asr_audio',
                          return_value={'transcription': [{'text': heard}]}) as transcribe, \
                    patch.object(acoustic, '_load_vad_session', return_value=None):
                from speech_verification_runtime import get_verifier_file_identity
                audio = get_verifier_file_identity(self.path, 100000, lambda: False)
                scratch.return_value.__enter__.return_value.capture.return_value = self.path, audio
                report = verify_finished_speech(self.path, text, 'English', {}, {})
            self.assertEqual(status, report['status'])
            self.assertEqual(calls, transcribe.call_count)
            self.assertEqual([], report.get('corroborated_regions', []))

    def test_missed_voice_needs_review_only_when_the_transcript_differs_or_the_take_is_silent(self):
        """Silero finds no voice in many whispers and in sounds such as "Shh!" that the transcriber hears."""
        self.check_missed_voice((
                (self.tone[:8960], 'Shh!', 'no_content_candidate', 1),
                (self.tone[:8960], 'Go!', 'review', 2),
                (np.zeros(8960), 'Shh!', 'review', 2)))

    def test_missed_voice_still_needs_review_for_a_long_gap_or_dead_tail(self):
        voice = self.tone[:8960]
        self.check_missed_voice((
                (np.r_[voice, np.zeros(24000)], 'Shh!', 'review', 2, 'long_tail'),
                (np.r_[voice, np.zeros(24000), voice], 'Shh!', 'review', 2, 'long_gap'),
                (np.r_[voice, np.zeros(16000), voice, np.zeros(16000)], 'Shh!', 'no_content_candidate', 1)))

    def check_missed_voice(self, rows):
        def identity(runtime, role, cancel):
            return {'role': role, 'model': {'sha256': role}, 'decoder': {'resolved_path': 'fixture'}}
        def infer(outputs, inputs):
            return np.array([[0.]], np.float32), inputs['state']
        for samples, heard, status, calls, *silences in rows:
            with self.subTest(heard=heard, silent=not samples.any()):
                self.write(samples)
                with patch('speech_verification.CPUASRScratch') as scratch, \
                        patch('speech_verification.get_verifier_identity', side_effect=identity), \
                        patch('speech_verification.decode_asr_audio', return_value=(self.path, len(samples)/16000)), \
                        patch('speech_verification.transcribe_asr_audio', side_effect=[
                            {'transcription': [{'text': heard}]}, {'transcription': [{'text': 'Shh!'}]}]) as transcribe, \
                        patch.object(acoustic, '_load_vad_session', return_value=Mock(run=infer)):
                    from speech_verification_runtime import get_verifier_file_identity
                    audio = get_verifier_file_identity(self.path, 100000, lambda: False)
                    scratch.return_value.__enter__.return_value.capture.return_value = self.path, audio
                    report = verify_finished_speech(self.path, 'Shh!', 'English', {}, {})
                self.assertEqual(['no_speech', *silences], report['short_acoustic']['defect_candidates'])
                self.assertEqual(status, report['status'])
                self.assertEqual(calls, transcribe.call_count)
