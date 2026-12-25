"""Hypothesis property tests for atomic mastering writes and FFmpeg path normalization (#4185)."""
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import tests.hypothesis_profile as profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

import audio_mastering as mastering
import export_quality as quality
import m4b_cover
import m4b_encode
from tts import ExportCancelled

_SAFE_SEGMENT_CHARS = st.characters(
    min_codepoint=33,
    max_codepoint=126,
    blacklist_characters='/\\\x00:',
)
_DASH_FILENAME = st.builds(
    lambda dashes, tail: dashes + tail,
    st.text(alphabet='-', min_size=1, max_size=3),
    st.text(alphabet=_SAFE_SEGMENT_CHARS, min_size=0, max_size=24),
)
_ANY_FILENAME = st.one_of(
    _DASH_FILENAME,
    st.text(alphabet=_SAFE_SEGMENT_CHARS, min_size=1, max_size=24).filter(lambda s: s not in ('.', '..')),
)
_FLAG_TOKEN = st.sampled_from(['-y', '-vn', '-sn', '-dn', '-c:a', 'aac', '-b:a', '128k', '-f', 'mp4'])
_INODE_VALUE = st.one_of(
    st.just(0),
    st.integers(min_value=1, max_value=2**64 - 1),
    st.integers(min_value=2**64, max_value=2**128 - 1),
)


class AudioMasteringSafetyPropertyTests(unittest.TestCase):
    def test_uses_shared_hypothesis_profile(self):
        import sys
        configured = profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 5)
        for name, configured_settings in configured.items():
            with self.subTest(test=name):
                self.assertIs(profile.ACTIVE_SETTINGS, configured_settings)

    @given(name=_ANY_FILENAME, use_dot_slash=st.booleans(), as_bytes=st.booleans())
    @example(name='-version', use_dot_slash=True, as_bytes=False)
    @example(name='-show_format', use_dot_slash=False, as_bytes=False)
    @example(name='-', use_dot_slash=True, as_bytes=False)
    @example(name='--help', use_dot_slash=False, as_bytes=True)
    def test_media_path_normalization_never_starts_with_dash(self, name, use_dot_slash, as_bytes):
        candidate = ('./' + name) if use_dot_slash else name
        if as_bytes:
            raw_arg = candidate.encode('utf-8')
        else:
            raw_arg = Path(candidate)
        for helper in (
            m4b_cover._get_media_path,
            quality._get_media_path,
            mastering._get_media_path,
            m4b_encode._get_media_path,
        ):
            normalized = helper(raw_arg)
            self.assertIsInstance(normalized, str)
            self.assertTrue(os.path.isabs(normalized))
            self.assertFalse(normalized.startswith('-'))
            self.assertNotIn('\x00', normalized)
            self.assertEqual(name, os.path.basename(normalized))

    @given(
        stem=st.text(alphabet=_SAFE_SEGMENT_CHARS, min_size=1, max_size=16).filter(lambda s: s not in ('.', '..')),
        bad_kind=st.sampled_from(['empty', 'nul', 'slash', 'dot', 'dotdot', 'root_dot', 'root_dotdot']),
    )
    def test_output_media_paths_reject_directory_like_and_nul_spellings(self, stem, bad_kind):
        if bad_kind == 'empty':
            candidate = ''
        elif bad_kind == 'nul':
            candidate = stem + '\x00.wav'
        elif bad_kind == 'slash':
            candidate = '/tmp/' + stem + '/'
        elif bad_kind == 'dot':
            candidate = '/tmp/' + stem + '/.'
        elif bad_kind == 'dotdot':
            candidate = '/tmp/' + stem + '/..'
        elif bad_kind == 'root_dot':
            candidate = '.'
        else:
            candidate = '..'
        with self.assertRaises(ValueError):
            mastering._get_output_media_paths(candidate)

    @given(
        inputs=st.lists(_ANY_FILENAME, min_size=0, max_size=4),
        flags=st.lists(_FLAG_TOKEN, min_size=0, max_size=4),
        output=_ANY_FILENAME,
        use_tuple=st.booleans(),
    )
    @example(inputs=['-i', '-in.wav'], flags=['-y'], output='-bad.m4b', use_tuple=False)
    def test_m4b_encode_command_normalization_preserves_caller_and_normalizes_paths(
        self, inputs, flags, output, use_tuple
    ):
        command = ['ffmpeg', *flags]
        for item in inputs:
            command.extend(['-i', Path('./' + item)])
        command.append(Path('./' + output))
        if use_tuple:
            command = tuple(command)
        snapshot = list(command)

        prefix, normalized_output = m4b_encode._normalize_encode_command(command)

        self.assertEqual(snapshot, list(command))
        self.assertTrue(os.path.isabs(normalized_output))
        self.assertFalse(normalized_output.startswith('-'))
        self.assertEqual(output, os.path.basename(normalized_output))
        self.assertEqual('ffmpeg', prefix[0])
        found_inputs = []
        index = 1
        while index < len(prefix):
            if prefix[index] == '-i':
                self.assertLess(index + 1, len(prefix))
                value = prefix[index + 1]
                self.assertTrue(os.path.isabs(value))
                self.assertFalse(value.startswith('-'))
                found_inputs.append(os.path.basename(value))
                index += 2
            else:
                index += 1
        self.assertEqual(inputs, found_inputs)

    @given(
        inputs=st.lists(_ANY_FILENAME, min_size=1, max_size=3),
        prefix_flags=st.lists(st.sampled_from(['-f', 's16le', '-ar', '24000', '-ac', '1']), min_size=0, max_size=4),
    )
    @example(inputs=['-i'], prefix_flags=['-f', 's16le'])
    def test_loudness_input_args_normalization_never_mutates_and_normalizes_all_inputs(
        self, inputs, prefix_flags
    ):
        raw_args = [*prefix_flags]
        for item in inputs:
            raw_args.extend(['-i', Path('./' + item)])
        snapshot = list(raw_args)

        normalized = mastering._normalize_ffmpeg_input_args(raw_args)

        self.assertEqual(snapshot, raw_args)
        self.assertEqual(len(raw_args), len(normalized))
        self.assertEqual(prefix_flags, normalized[:len(prefix_flags)])
        found = []
        index = len(prefix_flags)
        while index < len(normalized):
            self.assertEqual('-i', normalized[index])
            value = normalized[index + 1]
            self.assertTrue(os.path.isabs(value))
            self.assertFalse(value.startswith('-'))
            found.append(os.path.basename(value))
            index += 2
        self.assertEqual(inputs, found)

    @given(
        dev1=st.integers(min_value=0, max_value=2**32 - 1),
        ino1=_INODE_VALUE,
        dev2=st.integers(min_value=0, max_value=2**32 - 1),
        ino2=_INODE_VALUE,
    )
    @example(dev1=42, ino1=0, dev2=42, ino2=0)
    @example(dev1=42, ino1=0, dev2=99, ino2=0)
    @example(dev1=42, ino1=0, dev2=42, ino2=7)
    def test_same_file_identity_supports_zero_inode_drives_and_rejects_mismatches(
        self, dev1, ino1, dev2, ino2
    ):
        first = SimpleNamespace(st_dev=dev1, st_ino=ino1)
        second = SimpleNamespace(st_dev=dev2, st_ino=ino2)
        expected = (dev1 == dev2) and (ino1 == ino2)
        self.assertEqual(expected, mastering._is_same_file_identity(first, second))

    @given(
        prior_bytes=st.binary(min_size=0, max_size=2048),
        failure_stage=st.sampled_from(['ffmpeg', 'report', 'fsync', 'replace', 'cancel', 'kbd']),
        fmt=st.sampled_from(['wav', 'mp3']),
    )
    def test_atomic_mastering_preserves_prior_bytes_and_cleans_stage_on_every_failure(
        self, prior_bytes, failure_stage, fmt
    ):
        before_record = {
            'input_i': '-20', 'input_tp': '-3', 'input_lra': '2',
            'input_thresh': '-30', 'target_offset': '0',
        }
        settings = {
            'sample_width': 2, 'frame_rate': 24000, 'channels': 1,
            'format': fmt, 'options': {'bitrate': '192k'} if fmt == 'mp3' else {},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'in.pcm'
            raw.write_bytes(b'\x00\x00' * 16)
            output = root / ('existing.' + fmt)
            output.write_bytes(prior_bytes)

            def fake_ffmpeg(arguments, *_args, **_kwargs):
                if failure_stage == 'ffmpeg':
                    raise RuntimeError('ffmpeg failed')
                with open(arguments[-1], 'wb') as handle:
                    handle.write(b'NEW_STAGED_DATA')
                return '{"input_i":"-18","input_tp":"-2","input_lra":"1","input_thresh":"-28","target_offset":"0","normalization_type":"linear"}'

            cancelled = False

            def fake_report(*_args, **_kwargs):
                nonlocal cancelled
                if failure_stage == 'report':
                    raise ValueError('bad report')
                if failure_stage == 'kbd':
                    raise KeyboardInterrupt('interrupted')
                if failure_stage == 'cancel':
                    cancelled = True
                return {'mode': 'linear', 'sha256': hashlib.sha256(b'NEW_STAGED_DATA').hexdigest()}

            real_fsync = os.fsync
            real_replace = os.replace

            def maybe_fail_fsync(fd):
                if failure_stage == 'fsync':
                    raise OSError(5, 'fsync failed')
                return real_fsync(fd)

            def maybe_fail_replace(src, dst, **kwargs):
                if failure_stage == 'replace':
                    raise PermissionError('replace failed')
                return real_replace(src, dst, **kwargs)

            expected_exc = {
                'ffmpeg': RuntimeError,
                'report': ValueError,
                'fsync': OSError,
                'replace': PermissionError,
                'cancel': ExportCancelled,
                'kbd': KeyboardInterrupt,
            }[failure_stage]

            with patch.object(mastering, 'get_loudness_measurements', return_value=before_record), \
                    patch.object(mastering, 'run_mastering_ffmpeg', side_effect=fake_ffmpeg), \
                    patch.object(mastering, 'get_mastering_report', side_effect=fake_report), \
                    patch.object(mastering.os, 'fsync', side_effect=maybe_fail_fsync), \
                    patch.object(mastering.os, 'replace', side_effect=maybe_fail_replace):
                with self.assertRaises(expected_exc):
                    mastering.export_mastered_pcm(
                        raw, output, settings, {'loudness': -18, 'true_peak': -2},
                        cancel_check=lambda: cancelled,
                    )

            self.assertEqual(prior_bytes, output.read_bytes())
            self.assertEqual([], list(root.glob('.mastering-*')))


if __name__ == '__main__':
    unittest.main()
