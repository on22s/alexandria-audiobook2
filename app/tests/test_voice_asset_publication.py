import errno
import json
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import AppError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from file_access import DENIED, IN_USE, FileProblem
from pydub import AudioSegment
from routers import voice_design as vd
from tests.test_windows_read_only_file import refuse_read_only_deletes
import voice_file_removal
from voice_file_removal import get_files_aside, set_files_aside


class VoiceAssetPublicationTests(unittest.TestCase):
    def write_audio(self, path, value, frames):
        segment = AudioSegment(data=value.to_bytes(2, 'little') * frames,
                               sample_width=2, frame_rate=24000, channels=1)
        with path.open('wb') as handle:
            segment.export(handle, format='wav')
        return path.read_bytes()

    def test_clone_manifest_failure_preserves_audio_then_retry_deletes_both(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps([{'id': 'v1', 'filename': 'v1.wav'}]))
            before = manifest.read_bytes()
            wav = root / 'v1.wav'
            audio = self.write_audio(wav, 123, 2400)
            app = FastAPI(); app.include_router(vd.router)
            with patch.object(vd, 'CLONE_VOICES_DIR', str(root)), \
                    patch.object(vd, 'CLONE_VOICES_MANIFEST', str(manifest)), \
                    TestClient(app, raise_server_exceptions=False) as client:
                with patch.object(vd, '_save_manifest', side_effect=OSError('manifest refused')):
                    self.assertEqual(500, client.delete('/api/clone_voices/v1').status_code)
                self.assertTrue(wav.exists())
                self.assertEqual(audio, wav.read_bytes())
                self.assertEqual(before, manifest.read_bytes())
                self.assertEqual(200, client.delete('/api/clone_voices/v1').status_code)
                self.assertFalse(wav.exists())
                self.assertEqual([], json.loads(manifest.read_text()))

    def test_a_refused_deletion_names_the_file_of_the_voice_and_not_its_helper_file(self):
        """#4661: a stopped deletion can leave `.del-voice.wav`, and the system names that file if it is there."""
        with tempfile.TemporaryDirectory() as tmp:
            voice, helper = Path(tmp, 'voice.wav'), Path(tmp, '.del-voice.wav')
            files = {voice: b'RIFF voice', helper: b'RIFF of the stopped deletion'}
            for path, content in files.items():
                path.write_bytes(content)
            denied = PermissionError(errno.EACCES, 'Permission denied', str(voice), None, str(helper))
            inside = str(Path(tmp, 'voice.wav', 'source.wav'))  # a voice can be a folder of files too
            for problem, key, name in (
                    (None, 'error.voice.file_denied', 'voice.wav'),
                    (FileProblem(DENIED, str(helper)), 'error.voice.file_denied', 'voice.wav'),
                    (FileProblem(IN_USE, str(helper)), 'error.voice.file_in_use', 'voice.wav'),
                    (FileProblem(IN_USE, str(voice)), 'error.voice.file_in_use', 'voice.wav'),
                    (FileProblem(IN_USE, inside), 'error.voice.file_in_use', 'source.wav')):
                found = patch.object(voice_file_removal, 'get_file_problem',
                                     **({'return_value': problem} if problem else {'wraps': voice_file_removal.get_file_problem}))
                with self.subTest(problem=problem), found, \
                        patch.object(voice_file_removal.os, 'replace', side_effect=denied), \
                        self.assertRaises(AppError) as refused, set_files_aside() as aside:
                    aside.hide(voice)
                self.assertEqual((409, key, {'name': name}),
                                 (refused.exception.status_code, refused.exception.message_key, refused.exception.message_values))
                self.assertIn(f' file {name}', refused.exception.detail)
                self.assertNotIn('.del-', refused.exception.detail)
                self.assertEqual(files, {path: path.read_bytes() for path in files})

    def test_designed_rollback_failure_keeps_original_audio_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); previews = root / 'previews'; previews.mkdir()
            manifest = root / 'manifest.json'; wav = root / 'v1.wav'
            manifest.write_text(json.dumps([{'id': 'v1', 'filename': wav.name, 'name': 'Old'}]))
            before = manifest.read_bytes()
            old_audio = self.write_audio(wav, 123, 2400)
            new_audio = self.write_audio(previews / 'preview.wav', 321, 4800)
            packet = {'voice_id': 'v1', 'name': 'New', 'description': 'New',
                      'sample_text': 'New sample.', 'preview_file': 'preview.wav'}
            replace = vd.os.replace
            def refuse_restore(src, dst):
                if str(src).endswith('.backup'):
                    raise OSError('synthetic restoration refusal')
                return replace(src, dst)
            app = FastAPI(); app.include_router(vd.router)
            with patch.object(vd, 'DESIGNED_VOICES_DIR', str(root)), \
                    patch.object(vd, 'DESIGNED_VOICES_MANIFEST', str(manifest)), \
                    patch.object(vd, '_save_manifest', side_effect=OSError('manifest refused')), \
                    patch.object(vd.os, 'replace', side_effect=refuse_restore), \
                    TestClient(app) as client:
                with self.assertRaisesRegex(RuntimeError, 'recovery audio kept at') as error:
                    client.post('/api/voice_design/save', json=packet)
            backups = list(root.glob('*.backup'))
            self.assertEqual(1, len(backups))
            self.assertIn(str(backups[0]), str(error.exception))
            self.assertEqual(old_audio, backups[0].read_bytes())
            self.assertEqual(before, manifest.read_bytes())
            self.assertEqual(new_audio, wav.read_bytes())

    def test_the_backup_of_a_read_only_voice_does_not_stay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); previews = root / 'previews'; previews.mkdir()
            manifest = root / 'manifest.json'; wav = root / 'v1.wav'
            manifest.write_text(json.dumps([{'id': 'v1', 'filename': wav.name, 'name': 'Old'}]))
            old_audio = self.write_audio(wav, 123, 2400)
            new_audio = self.write_audio(previews / 'preview.wav', 321, 4800)
            wav.chmod(stat.S_IREAD)
            app = FastAPI(); app.include_router(vd.router)
            with patch.object(vd, 'DESIGNED_VOICES_DIR', str(root)), \
                    patch.object(vd, 'DESIGNED_VOICES_MANIFEST', str(manifest)), \
                    TestClient(app, raise_server_exceptions=False) as client, refuse_read_only_deletes():
                saved = client.post('/api/voice_design/save', json={
                    'voice_id': 'v1', 'name': 'New', 'description': 'New', 'sample_text': 'New sample.',
                    'preview_file': 'preview.wav'}).status_code == 200
            self.assertEqual([], [path.name for path in root.glob('*.tmp*')])
            # Windows refuses to replace the read-only file itself. Linux and macOS replace it.
            self.assertEqual(os.name != 'nt', saved)
            self.assertEqual(new_audio if saved else old_audio, wav.read_bytes())

    def test_read_only_files_of_a_deleted_voice_do_not_stay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); sources = root / 'v1'; sources.mkdir()
            paths = [root / 'v1.wav', sources / 'original.wav', sources / 'source.wav']
            for path in paths:
                path.write_bytes(b'RIFF')
                path.chmod(stat.S_IREAD)
            # Without folder handles rmtree deletes by path, as it does on Windows.
            with refuse_read_only_deletes(), patch.object(shutil, '_use_fd_functions', False), \
                    self.assertNoLogs('AlexandriaUI', 'WARNING'), set_files_aside() as files:
                files.hide(paths[0])
                files.hide(sources, folder=True)
            self.assertEqual([], list(root.iterdir()))

    def test_designed_update_audio_or_manifest_failure_preserves_pair_then_retry(self):
        for boundary in ('audio', 'manifest'):
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); previews = root / 'previews'; previews.mkdir()
                manifest = root / 'manifest.json'; wav = root / 'v1.wav'
                original = {'id': 'v1', 'filename': wav.name, 'name': 'Old',
                            'description': 'Old description', 'sample_text': 'Old sample.'}
                manifest.write_text(json.dumps([original])); before = manifest.read_bytes()
                old_audio = self.write_audio(wav, 123, 2400)
                preview = previews / 'preview.wav'
                new_audio = self.write_audio(preview, 321, 4800)
                packet = {'voice_id': 'v1', 'name': 'New', 'description': 'New description',
                          'sample_text': 'New sample.', 'preview_file': preview.name}
                replace, save = vd.os.replace, vd._save_manifest
                def refuse_audio(src, dst):
                    if boundary == 'audio' and Path(dst) == wav:
                        raise PermissionError('synthetic audio refusal')
                    return replace(src, dst)
                def refuse_manifest(*args):
                    if boundary == 'manifest':
                        raise OSError('synthetic manifest refusal')
                    return save(*args)
                app = FastAPI(); app.include_router(vd.router)
                with patch.object(vd, 'DESIGNED_VOICES_DIR', str(root)), \
                        patch.object(vd, 'DESIGNED_VOICES_MANIFEST', str(manifest)), \
                        TestClient(app, raise_server_exceptions=False) as client:
                    with patch.object(vd.os, 'replace', side_effect=refuse_audio), \
                            patch.object(vd, '_save_manifest', side_effect=refuse_manifest):
                        self.assertEqual(500, client.post('/api/voice_design/save', json=packet).status_code)
                    self.assertEqual(before, manifest.read_bytes())
                    self.assertEqual(old_audio, wav.read_bytes())
                    self.assertEqual(new_audio, preview.read_bytes())
                    self.assertEqual([], list(root.glob('*.tmp')))
                    self.assertEqual(200, client.post('/api/voice_design/save', json=packet).status_code)
                    self.assertEqual(new_audio, wav.read_bytes())
                    self.assertEqual('New description', json.loads(manifest.read_text())[0]['description'])


class InterruptedDeletionTests(unittest.TestCase):
    """What the next start does with the files that a stopped deletion renamed (#3837)."""

    def start(self, root, rows, files):
        """Settle the clone voices in `root` that has these files. -> the text of each file after it."""
        manifest = root / 'clones' / 'manifest.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(rows if isinstance(rows, str) else json.dumps(rows), encoding='utf-8')
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding='utf-8')
        with patch.object(vd, 'CLONE_VOICES_DIR', str(manifest.parent)), \
                patch.object(vd, 'CLONE_VOICES_MANIFEST', str(manifest)), \
                patch.object(vd, 'UPLOADS_DIR', str(root / 'uploads')), \
                patch.object(vd, 'DESIGNED_VOICES_DIR', str(root / 'designs')), \
                patch.object(vd, 'DESIGNED_VOICES_MANIFEST', str(root / 'designs' / 'manifest.json')):
            try:
                vd.finish_interrupted_voice_deletions()
            finally:
                self.left = {path.relative_to(root).as_posix(): path.read_text(encoding='utf-8')
                             for path in root.rglob('*') if path.is_file() and path.suffix == '.wav'}

    def test_the_cleanup_sources_of_a_listed_voice_get_their_folder_back(self):
        sources = 'uploads/.reference-cleanup-lineage/'
        with tempfile.TemporaryDirectory() as tmp:
            self.start(Path(tmp), [{'id': 'kept', 'filename': 'sound.wav'}],
                       {sources + '.del-kept/original.wav': 'kept', sources + '.del-gone/original.wav': 'gone'})
        self.assertEqual({sources + 'kept/original.wav': 'kept'}, self.left)

    def test_a_listed_file_that_is_in_its_place_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.start(Path(tmp), [{'id': 'v1', 'filename': 'v1.wav'}],
                       {'clones/v1.wav': 'new', 'clones/.del-v1.wav': 'old'})
        self.assertEqual({'clones/v1.wav': 'new'}, self.left)

    def test_a_list_that_cannot_be_trusted_deletes_nothing(self):
        for rows in ('{bad', '{}', '[1]', ''):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as tmp:
                try:
                    self.start(Path(tmp), rows, {'clones/.del-v1.wav': 'only copy'})
                except (OSError, ValueError):
                    pass                         # The start reports it and goes on.
                self.assertEqual({'clones/.del-v1.wav': 'only copy'}, self.left)

    def test_a_file_that_still_cannot_be_deleted_does_not_stop_the_others(self):
        def refuse_the_first(path, **_options):
            if path.endswith('.del-a.wav'):
                raise PermissionError(13, 'Permission denied', path)
            os.unlink(path)

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(voice_file_removal, 'unlink_read_only_file', refuse_the_first), \
                patch.object(voice_file_removal, 'get_files_aside', lambda folder: sorted(get_files_aside(folder))):
            try:
                with self.assertLogs('AlexandriaUI', 'WARNING') as logs:
                    self.start(Path(tmp), [], {'clones/.del-a.wav': 'a', 'clones/.del-b.wav': 'b'})
            except OSError as stopped:
                self.fail(f'The cleanup stopped: {stopped!r}')
            self.assertNotIn(tmp, ''.join(logs.output))
        self.assertEqual({'clones/.del-a.wav': 'a'}, self.left)
