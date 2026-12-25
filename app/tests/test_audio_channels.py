"""Actual channel PCM, prefix bounds, staging lifecycle and run identity."""
import io
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np
import soundfile as sf

import audio_channel_staging
from audio_channel_preview import render_audio_channel_preview, _PREVIEW_SLOTS
from audio_channel_staging import AudioChannelStaging, MAX_STAGES, STAGE_SECONDS
from audio_channels import get_validated_audio_channel_filter
import voice_reference_import as reference
from tests.test_preparer_run_state import preparer
from tests.test_support import create_test_symlink_or_skip
from alexandria_run_manifest import get_run_identity


class AudioChannelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rate = 24000
        t = np.arange(self.rate * 5) / self.rate
        self.left = .25 * np.sin(2 * np.pi * 317 * t)
        self.right = .25 * np.sin(2 * np.pi * 997 * t)
        self.path = self.root / 'stereo.wav'
        sf.write(self.path, np.column_stack((self.left, self.right)), self.rate, subtype='PCM_16')

    def test_actual_preview_import_and_asr_stream_select_same_channel(self):
        original = self.path.read_bytes()
        for channel, expected in [('left', self.left), ('right', self.right)]:
            with self.subTest(channel=channel):
                wav, count = render_audio_channel_preview(self.path, channel)
                preview, rate = sf.read(io.BytesIO(wav))
                self.assertEqual((2, self.rate), (count, rate))
                np.testing.assert_allclose(expected, preview, atol=1/32768)
                target = self.root / (channel + '.wav')
                measures, problems = reference.import_reference_audio(self.path, target, channel=channel)
                self.assertEqual([], problems)
                imported, rate = sf.read(target)
                np.testing.assert_array_equal(preview, imported)
                asr = preparer.decode_audio_to_asr_streams(str(self.path), str(self.root / 'scratch.wav'),
                    str(self.root / 'asr.f32'), channel=channel)
                asr._mmap.close()
                scratch, rate = sf.read(self.root / 'scratch.wav')
                np.testing.assert_array_equal(imported, scratch)
        self.assertEqual(original, self.path.read_bytes())

    def test_opposite_phase_mixing_does_not_silently_replace_selected_channel(self):
        sf.write(self.path, np.column_stack((self.left, -self.left)), self.rate)
        mixed, _ = render_audio_channel_preview(self.path, 'mix')
        selected, _ = render_audio_channel_preview(self.path, 'left')
        mix, _ = sf.read(io.BytesIO(mixed))
        left, _ = sf.read(io.BytesIO(selected))
        self.assertLess(np.max(np.abs(mix)), .0001)
        self.assertGreater(np.max(np.abs(left)), .24)
        _, problems = reference.import_reference_audio(self.path, self.root / 'mixed.wav')
        self.assertTrue(any('near-empty' in p for p in problems))

    def test_mono_default_parity_missing_right_and_unknown_selection(self):
        sf.write(self.path, self.left, self.rate)
        before = self.root / 'before.wav'
        explicit = self.root / 'explicit.wav'
        reference.normalize_reference_audio(self.path, before)
        reference.normalize_reference_audio(self.path, explicit, 'mix')
        self.assertEqual(before.read_bytes(), explicit.read_bytes())
        for channel in ('right', 'all', '1;not-a-command'):
            with self.subTest(channel=channel), self.assertRaises(ValueError):
                get_validated_audio_channel_filter(self.path, channel)

    def test_preview_prefix_is_bounded_and_slots_are_released_after_failure(self):
        sf.write(self.path, np.tile(self.left, 4), self.rate)
        wav, _ = render_audio_channel_preview(self.path, 'mix')
        with wave.open(io.BytesIO(wav)) as audio:
            self.assertEqual(self.rate * 10, audio.getnframes())
        with self.assertRaises(ValueError):
            render_audio_channel_preview(self.path, 'invalid')
        self.assertTrue(_PREVIEW_SLOTS.acquire(blocking=False))
        self.assertTrue(_PREVIEW_SLOTS.acquire(blocking=False))
        try:
            with self.assertRaisesRegex(ValueError, 'already running'):
                render_audio_channel_preview(self.path, 'mix')
        finally:
            _PREVIEW_SLOTS.release(); _PREVIEW_SLOTS.release()

    @staticmethod
    def ffprobe_capture(stdout):
        def capture(*args, **kwargs):
            return SimpleNamespace(stdout=stdout, check_returncode=lambda: None)
        return capture

    def test_malformed_ffprobe_output_raises_the_documented_value_error(self):
        from audio_channels import get_audio_channel_count
        for stdout in (None, b'[]', b'{}', b'{"streams": [{}]}',
                       b'{"streams": "not-a-list"}', b'{"streams": 3}'):
            with self.subTest(stdout=stdout), self.assertRaisesRegex(
                    ValueError, 'Could not determine the source audio channels'):
                get_audio_channel_count(self.path, self.ffprobe_capture(stdout))

    def test_malformed_ffprobe_output_preserves_the_parse_cause(self):
        from audio_channels import get_audio_channel_count
        with self.assertRaises(ValueError) as raised:
            get_audio_channel_count(self.path, self.ffprobe_capture(None))
        self.assertIsInstance(raised.exception.__cause__, TypeError)

    def test_valid_ffprobe_streams_are_counted_and_empty_streams_are_refused(self):
        from audio_channels import get_audio_channel_count
        self.assertEqual(2, get_audio_channel_count(
            self.path, self.ffprobe_capture(b'{"streams": [{"channels": 2}]}')))
        with self.assertRaisesRegex(ValueError, 'Could not determine'):
            get_audio_channel_count(
                self.path, self.ffprobe_capture(b'{"streams": []}'))

    def test_staging_reuses_original_expires_and_refuses_foreign_handles(self):
        store = AudioChannelStaging(self.root)
        token, path = store.create_stage('original.wav', 'clone')
        path.write_bytes(self.path.read_bytes())
        dest = self.root / 'import.wav'
        store.copy_stage(token, dest, 'clone')
        self.assertEqual(path.read_bytes(), dest.read_bytes())
        with self.assertRaisesRegex(ValueError, 'different operation'):
            store.copy_stage(token, self.root / 'bad.wav', 'preparer')
        for bad in ('../outside', 'a'*31, 'a'*33):
            with self.subTest(token=bad), self.assertRaises(ValueError):
                store.remove_stage(bad)
        with patch('audio_channel_staging.time.time', return_value=time.time() + STAGE_SECONDS + 1):
            with self.assertRaisesRegex(ValueError, 'expired'):
                with store.open_stage(token):
                    self.fail('expired input must not be read')
        self.assertFalse(path.exists())

    def test_move_is_single_use_and_failed_copy_does_not_delete_source(self):
        store = AudioChannelStaging(self.root)
        token, path = store.create_stage('original.wav', 'preparer')
        path.write_bytes(self.path.read_bytes())
        with patch('audio_channel_staging.shutil.copyfile', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                store.copy_stage(token, self.root / 'copy.wav', 'preparer')
        self.assertTrue(path.exists())
        target = self.root / 'published.wav'
        store.move_stage(token, target, 'preparer')
        self.assertEqual(self.path.read_bytes(), target.read_bytes())
        with self.assertRaises(ValueError):
            store.move_stage(token, self.root / 'again.wav', 'preparer')

    def test_selection_changes_identity_but_default_mix_keeps_old_identity(self):
        args = SimpleNamespace(audio=str(self.path), source=None, phase='asr', resume=True)
        old = get_run_identity(args)
        args.audio_channel = 'mix'
        self.assertEqual(old, get_run_identity(args))
        args.audio_channel = 'left'
        left = get_run_identity(args)
        args.audio_channel = 'right'
        self.assertNotEqual(left, get_run_identity(args))
        self.assertNotEqual(old, left)

    def test_cancelled_preview_stops_owned_child_before_returning(self):
        import subprocess
        from audio_channel_preview import run_preview_decode
        from unittest.mock import MagicMock
        process = MagicMock()
        process.poll.return_value = None
        with patch('audio_channel_preview.start_owned_subprocess', return_value=process), \
                patch('subprocess_ownership.stop_owned_subprocess') as stop:
            with self.assertRaisesRegex(ValueError, 'cancelled'):
                run_preview_decode(['fixture'], lambda: True)
        stop.assert_called_once_with(process, timeout=1)
        process._alexandria_control.close.assert_called_once()

    def test_batch_http_consumes_previews_once_and_dispatches_selected_channel(self):
        from contextlib import ExitStack
        from tests.test_preparer_batch_uploads import PreparerBatchUploadTests
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            support = PreparerBatchUploadTests()
            client, uploads, captures, state, _, _ = support.setup_api(Path(tmp), stack)
            store = AudioChannelStaging(uploads)
            token, source = store.create_stage('one.wav', 'preparer')
            source.write_bytes(self.path.read_bytes())
            config = support.config(['one.wav', 'two.wav'])
            config['tasks'][0].update(preview_token=token, audio_channel='right')
            config['tasks'][1]['audio_channel'] = 'left'
            response = client.post('/api/preparer/batch/upload_start',
                data={'config_json': json.dumps(config)},
                files=[('audio_files', ('two.wav', b'second selected upload', 'audio/wav'))])
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(self.path.read_bytes(), captures[0][1])
            self.assertEqual(b'second selected upload', captures[1][1])
            self.assertEqual(['right', 'left'], [cmd[cmd.index('--audio-channel') + 1] for _, _, cmd in captures])
            self.assertFalse(source.exists())
            self.assertEqual(['done', 'done'], [t['status'] for t in state['batch_preparer']['tasks']])
            config['tasks'][0]['preview_token'] = ''
            retried = client.post('/api/preparer/batch/upload_start',
                data={'config_json': json.dumps(config)}, files=[
                    ('audio_files', ('one.wav', self.path.read_bytes(), 'audio/wav')),
                    ('audio_files', ('two.wav', b'second selected upload', 'audio/wav'))])
            self.assertEqual(200, retried.status_code, retried.text)
            self.assertEqual([row[1] for row in captures[:2]], [row[1] for row in captures[2:]])
            self.assertEqual(['done', 'done'], [t['status'] for t in state['batch_preparer']['tasks']])

    def test_single_http_retries_same_audio_after_preview_source_has_moved(self):
        from contextlib import ExitStack
        from tests.test_preparer_batch_uploads import PreparerBatchUploadTests
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            client, uploads, captures, state, _, _ = PreparerBatchUploadTests().setup_api(Path(tmp), stack)
            state['preparer'] = {'running': False, 'cancel': False, 'logs': []}
            store = AudioChannelStaging(uploads)
            token, staged = store.create_stage('one.wav', 'preparer')
            staged.write_bytes(self.path.read_bytes())
            config = {'model': 'model.gguf', 'audio_filename': 'one.wav', 'output_filename': 'one.zip', 'audio_channel': 'right'}
            first = client.post('/api/preparer/start', data={
                'config_json': json.dumps(config), 'preview_token': token})
            self.assertEqual(200, first.status_code, first.text)
            self.assertFalse(staged.exists())
            config['resume'] = True
            second = client.post('/api/preparer/start', data={'config_json': json.dumps(config)},
                files={'audio_file': ('one.wav', self.path.read_bytes(), 'audio/wav')})
            self.assertEqual(200, second.status_code, second.text)
            self.assertEqual([self.path.read_bytes()] * 2, [row[1] for row in captures])
            self.assertIn('--resume', captures[1][2])
            self.assertEqual('done', state['preparer']['status'])

    def test_single_http_starts_over_only_when_asked(self):
        from contextlib import ExitStack
        from tests.test_preparer_batch_uploads import PreparerBatchUploadTests
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            support = PreparerBatchUploadTests()
            client, _, captures, state, _, _ = support.setup_api(Path(tmp), stack)
            state['preparer'] = {'running': False, 'cancel': False, 'logs': []}
            for config in ({}, {'force': True}, {'resume': True}):
                response = client.post('/api/preparer/start', data={'config_json': json.dumps({'model': 'model.gguf', 'audio_filename': 'one.wav', **config})},
                                       files={'audio_file': ('one.wav', self.path.read_bytes(), 'audio/wav')})
                self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([(False, False), (True, False), (False, True)],
                             [('--force' in cmd, '--resume' in cmd) for _, _, cmd in captures])

    def test_real_cancelled_child_is_reaped(self):
        import os
        import sys
        from audio_channel_preview import run_preview_decode
        pid_file = self.root / 'pid'
        script = 'import os,pathlib,time;pathlib.Path(' + repr(str(pid_file)) + ').write_text(str(os.getpid()));time.sleep(30)'
        started = time.monotonic()
        with self.assertRaisesRegex(ValueError, 'cancelled'):
            run_preview_decode([sys.executable, '-c', script], lambda: pid_file.exists())
        self.assertLess(time.monotonic() - started, 10)
        from tests.test_support import assert_fixture_process_stopped
        assert_fixture_process_stopped(self, int(pid_file.read_text()))

    def test_stage_preview_and_clone_import_use_same_bytes_and_keep_provenance(self):
        from contextlib import ExitStack
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import voice_design
        with ExitStack() as stack:
            uploads = self.root / 'uploads'; uploads.mkdir()
            voices = self.root / 'voices'; voices.mkdir()
            for name, value in [('UPLOADS_DIR', str(uploads)), ('CLONE_VOICES_DIR', str(voices)),
                                ('CLONE_VOICES_MANIFEST', str(voices / 'manifest.json'))]:
                stack.enter_context(patch.object(voice_design, name, value))
            stack.enter_context(patch.object(voice_design, 'check_disk_space', return_value=(True, 20)))
            api = FastAPI(); api.include_router(voice_design.router)
            client = stack.enter_context(TestClient(api))
            staged = client.post('/api/audio_channels/stage', data={'purpose': 'clone'},
                files={'file': ('stereo.wav', self.path.read_bytes(), 'audio/wav')})
            self.assertEqual(200, staged.status_code, staged.text)
            token = staged.json()['token']
            preview = client.get('/api/audio_channels/preview', params={'token': token, 'channel': 'right'})
            self.assertEqual(200, preview.status_code, preview.text[:80])
            self.assertEqual('2', preview.headers['X-Audio-Channels'])
            result = client.post('/api/clone_voices/upload', data={'preview_token': token,
                'audio_channel': 'right', 'ref_text': 'Synthetic reference transcript.', 'rights_confirmed': 'true'})
            self.assertEqual(200, result.status_code, result.text)
            manifest = json.loads((voices / 'manifest.json').read_text())
            self.assertEqual(('right', 2), (manifest[0]['audio_channel'], manifest[0]['source_channels']))
            imported, _ = sf.read(voices / result.json()['filename'])
            heard, _ = sf.read(io.BytesIO(preview.content))
            np.testing.assert_array_equal(imported, heard)
            self.assertEqual(200, client.delete('/api/audio_channels/stage/' + token).status_code)
            self.assertEqual(400, client.get('/api/audio_channels/preview', params={'token': token}).status_code)
            self.assertEqual([], [p for p in voices.iterdir() if p.name.startswith('.upload_')])

    def test_metadata_wait_does_not_block_async_request_loop(self):
        import asyncio
        import threading
        from routers import voice_design
        from fastapi import HTTPException
        store = AudioChannelStaging(self.root)
        token, path = store.create_stage('stereo.wav', 'clone')
        path.write_bytes(self.path.read_bytes())
        entered = threading.Event(); release = threading.Event()
        real_metadata = store.ensure_stage_metadata
        def delayed(*args):
            entered.set()
            if not release.wait(2):
                raise AssertionError('event loop did not reach release')
            return real_metadata(*args)
        async def run():
            task = asyncio.create_task(voice_design.clone_voices_upload(None, preview_token=token,
                ref_text='', rights_confirmed=False))
            for _ in range(100):
                if entered.is_set():
                    break
                await asyncio.sleep(.01)
            self.assertTrue(entered.is_set())
            release.set()
            with self.assertRaises(HTTPException) as error:
                await task
            self.assertEqual(400, error.exception.status_code)
        with patch.object(voice_design, 'get_audio_channel_staging', return_value=store), \
                patch.object(store, 'ensure_stage_metadata', side_effect=delayed):
            asyncio.run(run())


class AudioChannelStagingSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _make_wav_bytes(self):
        rate = 24000
        t = np.arange(rate // 4) / rate
        left = .25 * np.sin(2 * np.pi * 317 * t)
        right = .25 * np.sin(2 * np.pi * 997 * t)
        buf = io.BytesIO()
        sf.write(buf, np.column_stack((left, right)), rate, format='WAV', subtype='PCM_16')
        return buf.getvalue()

    def test_valid_stage_roundtrip_preserves_metadata_and_bytes(self):
        store = AudioChannelStaging(self.root)
        token, path = store.create_stage('sample.WAV', 'clone')
        payload = b'RIFF-synthetic-audio'
        path.write_bytes(payload)

        with store.open_stage(token, 'clone') as (opened_path, metadata):
            self.assertEqual(path, opened_path)
            self.assertEqual('sample.WAV', metadata['filename'])
            self.assertEqual('clone', metadata['purpose'])
            self.assertIsInstance(metadata['created'], float)

        ensured = store.ensure_stage_metadata(token, 'clone')
        self.assertEqual('sample.WAV', ensured['filename'])

        copied = self.root / 'copied.wav'
        copy_meta = store.copy_stage(token, copied, 'clone')
        self.assertEqual('sample.WAV', copy_meta['filename'])
        self.assertEqual(payload, copied.read_bytes())

        moved = self.root / 'moved.wav'
        move_meta = store.move_stage(token, moved, 'clone')
        self.assertEqual('sample.WAV', move_meta['filename'])
        self.assertEqual(payload, moved.read_bytes())
        self.assertFalse(path.exists())

        store.remove_stage(token)
        self.assertFalse(store.get_directory(token).exists())

    def test_open_stage_rejects_corrupt_metadata_without_leaking_paths(self):
        store = AudioChannelStaging(self.root)
        token, path = store.create_stage('clip.wav', 'clone')
        path.write_bytes(b'RIFF-synthetic')
        meta_path = store.get_directory(token) / 'metadata.json'
        now = time.time()

        bad_payloads = [
            ('empty_object', b'{}'),
            ('array_json', b'[]'),
            ('null_json', b'null'),
            ('string_json', b'"clone"'),
            ('truncated_json', b'{"filename":'),
            ('invalid_utf8', b'\xff\xfe\xfd'),
            ('depth_1500_array', ('[' * 1500 + '0' + ']' * 1500).encode('utf-8')),
            ('depth_1500_object', ('{"a":' * 1500 + '0' + '}' * 1500).encode('utf-8')),
            ('bad_created_str', json.dumps({'filename': 'clip.wav', 'purpose': 'clone', 'created': 'nope'}).encode('utf-8')),
            ('bad_created_none', json.dumps({'filename': 'clip.wav', 'purpose': 'clone', 'created': None}).encode('utf-8')),
            ('bad_created_bool_true', json.dumps({'filename': 'clip.wav', 'purpose': 'clone', 'created': True}).encode('utf-8')),
            ('bad_created_bool_false', json.dumps({'filename': 'clip.wav', 'purpose': 'clone', 'created': False}).encode('utf-8')),
            ('bad_created_nan', b'{"filename": "clip.wav", "purpose": "clone", "created": NaN}'),
            ('bad_created_inf', b'{"filename": "clip.wav", "purpose": "clone", "created": Infinity}'),
            ('bad_created_huge_int', ('{"filename": "clip.wav", "purpose": "clone", "created": 1' + '0' * 400 + '}').encode('utf-8')),
            ('empty_filename', json.dumps({'filename': '', 'purpose': 'clone', 'created': now}).encode('utf-8')),
            ('whitespace_filename', json.dumps({'filename': '   ', 'purpose': 'clone', 'created': now}).encode('utf-8')),
            ('non_str_filename', json.dumps({'filename': 123, 'purpose': 'clone', 'created': now}).encode('utf-8')),
            ('slash_filename', json.dumps({'filename': '../escape.wav', 'purpose': 'clone', 'created': now}).encode('utf-8')),
            ('backslash_filename', json.dumps({'filename': 'dir\\escape.wav', 'purpose': 'clone', 'created': now}).encode('utf-8')),
            ('nul_filename', json.dumps({'filename': 'bad\x00.wav', 'purpose': 'clone', 'created': now}).encode('utf-8')),
            ('dotdot_filename', json.dumps({'filename': '..', 'purpose': 'clone', 'created': now}).encode('utf-8')),
            ('bad_purpose_type', json.dumps({'filename': 'clip.wav', 'purpose': 42, 'created': now}).encode('utf-8')),
            ('bad_purpose_value', json.dumps({'filename': 'clip.wav', 'purpose': 'other', 'created': now}).encode('utf-8')),
            ('oversized_metadata', b' ' * (getattr(audio_channel_staging, 'MAX_METADATA_BYTES', 64 * 1024) + 1) + b'{}'),
        ]

        for label, raw in bad_payloads:
            with self.subTest(case=label):
                meta_path.write_bytes(raw)
                with self.assertRaises(ValueError) as raised:
                    with store.open_stage(token, 'clone'):
                        self.fail('corrupt metadata must not open')
                self.assertNotIsInstance(raised.exception, UnicodeDecodeError)
                message = str(raised.exception)
                self.assertNotIn(str(self.root), message)
                self.assertNotIn('metadata.json', message)

        with self.subTest(case='ensure_copy_move_on_corrupt'):
            meta_path.write_bytes(b'{}')
            for call in (
                lambda: store.ensure_stage_metadata(token, 'clone'),
                lambda: store.copy_stage(token, self.root / 'out.wav', 'clone'),
                lambda: store.move_stage(token, self.root / 'out.wav', 'clone'),
            ):
                with self.assertRaises(ValueError) as raised:
                    call()
                self.assertNotIn(str(self.root), str(raised.exception))

        with self.subTest(case='missing_metadata'):
            meta_path.unlink()
            with self.assertRaises(ValueError) as raised:
                with store.open_stage(token, 'clone'):
                    self.fail('missing metadata must not open')
            self.assertNotIn(str(self.root), str(raised.exception))

        with self.subTest(case='directory_metadata'):
            meta_path.mkdir()
            with self.assertRaises(ValueError) as raised:
                with store.open_stage(token, 'clone'):
                    self.fail('directory metadata.json must not open')
            self.assertNotIn(str(self.root), str(raised.exception))

    def test_open_stage_and_remove_stage_reject_symlinks_and_non_regular_files(self):
        store = AudioChannelStaging(self.root)
        outside = self.root / 'outside'
        outside.mkdir()
        outside_meta = outside / 'metadata.json'
        outside_meta.write_text(
            json.dumps({'filename': 'clip.wav', 'purpose': 'clone', 'created': time.time()}),
            encoding='utf-8',
        )
        outside_audio = outside / 'source.wav'
        outside_audio.write_bytes(b'OUTSIDE-SECRET')

        dir_fd_modes = [False]
        if getattr(audio_channel_staging, '_USE_DIR_FD', False):
            dir_fd_modes.insert(0, True)

        for use_dir_fd in dir_fd_modes:
            with self.subTest(use_dir_fd=use_dir_fd), patch.object(
                audio_channel_staging, '_USE_DIR_FD', use_dir_fd, create=True
            ):
                token, path = store.create_stage('clip.wav', 'clone')
                path.write_bytes(b'RIFF-local')
                stage_dir = store.get_directory(token)
                meta_path = stage_dir / 'metadata.json'

                # Symlinked metadata.json must be refused.
                original_meta = meta_path.read_bytes()
                meta_path.unlink()
                create_test_symlink_or_skip(meta_path, outside_meta)
                with self.assertRaises(ValueError) as raised:
                    with store.open_stage(token, 'clone'):
                        self.fail('symlinked metadata.json must not open')
                self.assertNotIn(str(self.root), str(raised.exception))

                # Symlinked source.wav must be refused.
                meta_path.unlink()
                meta_path.write_bytes(original_meta)
                path.unlink()
                create_test_symlink_or_skip(path, outside_audio)
                with self.assertRaises(ValueError) as raised:
                    with store.open_stage(token, 'clone'):
                        self.fail('symlinked source file must not open')
                self.assertNotIn(str(self.root), str(raised.exception))

                # Directory in place of source.wav must be refused.
                path.unlink()
                path.mkdir()
                with self.assertRaises(ValueError):
                    with store.open_stage(token, 'clone'):
                        self.fail('directory source file must not open')
                store.remove_stage(token)

                # Symlinked stage directory must be refused by open_stage and remove_stage.
                symlink_token = 'a' * 32
                symlink_dir = store.get_directory(symlink_token)
                if symlink_dir.is_symlink():
                    symlink_dir.unlink()
                create_test_symlink_or_skip(symlink_dir, outside, target_is_directory=True)
                with self.assertRaises(ValueError) as raised:
                    with store.open_stage(symlink_token, 'clone'):
                        self.fail('symlinked stage dir must not open')
                self.assertNotIn(str(self.root), str(raised.exception))
                with self.assertRaises(ValueError):
                    store.remove_stage(symlink_token)
                self.assertTrue(outside_audio.exists())
                symlink_dir.unlink()

        # Symlinked staging root itself must be refused without touching target.
        linked_parent = self.root / 'linked_parent'
        linked_parent.mkdir()
        linked_store = AudioChannelStaging(linked_parent)
        create_test_symlink_or_skip(linked_store.root, outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            linked_store.create_stage('clip.wav', 'clone')
        with self.assertRaises(ValueError):
            with linked_store.open_stage('b' * 32, 'clone'):
                self.fail('symlinked root must not open')
        linked_store.remove_stage('b' * 32)
        self.assertTrue(outside_audio.exists())

    def test_create_stage_writes_metadata_atomically_and_cleans_up_failed_writes(self):
        store = AudioChannelStaging(self.root)

        def stage_dirs():
            return [p for p in store.root.iterdir() if p.is_dir()]

        # Atomic publication uses a sibling temp file, fsync, and os.replace.
        replaces = []
        fsync_calls = []
        real_replace = os.replace
        real_fsync = os.fsync

        def spy_replace(src, dst):
            replaces.append((Path(src), Path(dst)))
            return real_replace(src, dst)

        def spy_fsync(fd):
            fsync_calls.append(fd)
            return real_fsync(fd)

        with patch('utils.os.replace', side_effect=spy_replace), patch('utils.os.fsync', side_effect=spy_fsync):
            token, _ = store.create_stage('clip.wav', 'clone')
        stage_dir = store.get_directory(token)
        self.assertEqual(1, len(replaces))
        src_path, dst_path = replaces[0]
        self.assertEqual(stage_dir / 'metadata.json', dst_path)
        self.assertEqual(stage_dir, src_path.parent)
        self.assertNotEqual(src_path, dst_path)
        self.assertFalse(src_path.exists())
        self.assertGreaterEqual(len(fsync_calls), 1)
        store.remove_stage(token)
        self.assertEqual([], stage_dirs())

        # Failing json.dumps cleans up the new directory and does not exhaust MAX_STAGES.
        with patch('json.dumps', side_effect=OSError('disk full')):
            for _ in range(MAX_STAGES + 2):
                with self.assertRaises(OSError):
                    store.create_stage('clip.wav', 'clone')
        self.assertEqual([], stage_dirs())

        # Failing os.fsync cleans up the directory and temp file.
        with patch('utils.os.fsync', side_effect=OSError('fsync failed')):
            with self.assertRaises(OSError):
                store.create_stage('clip.wav', 'clone')
        self.assertEqual([], stage_dirs())

        # Failing os.replace cleans up the directory and temp file.
        with patch('utils.os.replace', side_effect=OSError('replace failed')):
            with self.assertRaises(OSError):
                store.create_stage('clip.wav', 'clone')
        self.assertEqual([], stage_dirs())

        # Invalid filenames fail before creating any directory.
        for bad_name in ('', '   ', '.', '..', 'a\x00.wav', None):
            with self.subTest(filename=bad_name), self.assertRaises(ValueError):
                store.create_stage(bad_name, 'clone')
        self.assertEqual([], stage_dirs())

        # All MAX_STAGES slots remain usable after failed writes.
        created = []
        for idx in range(MAX_STAGES):
            tok, _ = store.create_stage(f'ok_{idx}.wav', 'clone')
            created.append(tok)
        self.assertEqual(MAX_STAGES, len(stage_dirs()))
        with self.assertRaisesRegex(ValueError, 'Too many pending audio uploads'):
            store.create_stage('overflow.wav', 'clone')
        for tok in created:
            store.remove_stage(tok)

    def test_remove_expired_tolerates_corrupt_siblings_and_prunes_stale_entries(self):
        store = AudioChannelStaging(self.root)
        outside = self.root / 'outside_old'
        outside.mkdir()
        keep_file = outside / 'keep.txt'
        keep_file.write_text('keep', encoding='utf-8')
        old_time = time.time() - STAGE_SECONDS - 60
        os.utime(outside, (old_time, old_time))

        corrupt_tokens = []
        for payload in (
            b'{}',
            b'[]',
            b'{"filename": "a.wav", "purpose": "clone", "created": "nope"}',
            b'\xff\xfe',
            ('[' * 1500 + '0' + ']' * 1500).encode('utf-8'),
            None,
        ):
            tok, _ = store.create_stage('a.wav', 'clone')
            meta_path = store.get_directory(tok) / 'metadata.json'
            if payload is None:
                meta_path.unlink()
            else:
                meta_path.write_bytes(payload)
            corrupt_tokens.append(tok)

        # Also plant a symlinked token dir pointing to an old outside directory.
        symlink_dir = store.get_directory('f' * 32)
        create_test_symlink_or_skip(symlink_dir, outside, target_is_directory=True)

        # Pruning and creating a fresh stage succeed without crashing on corrupt or symlinked siblings.
        store.remove_expired()
        fresh_token, fresh_path = store.create_stage('fresh.wav', 'clone')
        fresh_path.write_bytes(b'RIFF-fresh')
        self.assertTrue(keep_file.exists())

        # Backdate corrupt sibling directories past STAGE_SECONDS and confirm pruning frees them.
        for tok in corrupt_tokens:
            stage_dir = store.get_directory(tok)
            os.utime(stage_dir, (old_time, old_time))
        store.remove_expired()
        for tok in corrupt_tokens:
            self.assertFalse(store.get_directory(tok).exists(), f'stale corrupt stage {tok} was not pruned')
        self.assertTrue(store.get_directory(fresh_token).exists())
        self.assertTrue(keep_file.exists())
        symlink_dir.unlink()

        # Valid stage with expired metadata['created'] is pruned even with fresh directory mtime.
        stale_meta_dir = store.get_directory(fresh_token)
        (stale_meta_dir / 'metadata.json').write_text(
            json.dumps({'filename': 'fresh.wav', 'purpose': 'clone', 'created': old_time}),
            encoding='utf-8',
        )
        store.remove_expired()
        self.assertFalse(stale_meta_dir.exists())

    def test_http_endpoints_return_400_on_corrupt_stage_metadata(self):
        from contextlib import ExitStack
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import voice_design

        wav_bytes = self._make_wav_bytes()
        with ExitStack() as stack:
            uploads = self.root / 'uploads'
            uploads.mkdir()
            voices = self.root / 'voices'
            voices.mkdir()
            for name, value in [
                ('UPLOADS_DIR', str(uploads)),
                ('CLONE_VOICES_DIR', str(voices)),
                ('CLONE_VOICES_MANIFEST', str(voices / 'manifest.json')),
            ]:
                stack.enter_context(patch.object(voice_design, name, value))
            stack.enter_context(patch.object(voice_design, 'check_disk_space', return_value=(True, 20)))
            api = FastAPI()
            api.include_router(voice_design.router)
            client = stack.enter_context(TestClient(api, raise_server_exceptions=False))

            staged = client.post(
                '/api/audio_channels/stage',
                data={'purpose': 'clone'},
                files={'file': ('stereo.wav', wav_bytes, 'audio/wav')},
            )
            self.assertEqual(200, staged.status_code, staged.text)
            token = staged.json()['token']
            meta_path = AudioChannelStaging(uploads).get_directory(token) / 'metadata.json'

            for label, payload in (
                ('empty_object', b'{}'),
                ('array_json', b'[]'),
                ('bad_created', b'{"filename": "stereo.wav", "purpose": "clone", "created": "nope"}'),
                ('invalid_utf8', b'\xff\xfe'),
                ('depth_1500', ('[' * 1500 + '0' + ']' * 1500).encode('utf-8')),
            ):
                with self.subTest(case=label):
                    meta_path.write_bytes(payload)
                    preview = client.get('/api/audio_channels/preview', params={'token': token, 'channel': 'left'})
                    self.assertEqual(400, preview.status_code, preview.text)
                    self.assertNotIn(str(self.root), preview.text)

                    upload = client.post(
                        '/api/clone_voices/upload',
                        data={
                            'preview_token': token,
                            'audio_channel': 'left',
                            'ref_text': 'Synthetic reference transcript.',
                            'rights_confirmed': 'true',
                        },
                    )
                    self.assertEqual(400, upload.status_code, upload.text)
                    self.assertNotIn(str(self.root), upload.text)

            self.assertEqual(200, client.delete('/api/audio_channels/stage/' + token).status_code)
