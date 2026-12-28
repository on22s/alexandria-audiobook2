"""Native file/HTTP checks for chapter export membership and containment."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
from routers import editor
from tests.test_support import create_test_symlink_or_skip
from tests.refactor_patch_helpers import get_editor_family, patch_family


class ChapterDownloadBoundaryTests(unittest.TestCase):
    def test_invalid_manifest_paths_never_become_zip_members_or_available_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / editor.CHAPTER_EXPORT_DIR
            out.mkdir()
            outside = root / 'secret.wav'
            outside.write_bytes(b'outside secret')
            (out / 'good.wav').write_bytes(b'valid chapter')
            (out / 'good.wav:stream.wav').write_bytes(b'not a chapter')
            for name in ('../secret.wav', '..\\secret.wav', str(outside),
                         'C:\\secret.wav', 'C:secret.wav', 'good.wav:stream.wav',
                         'CON.wav', 'NUL.mp3', 'COM1.wav', 'LPT1.mp3',
                         'manifest.json', 'missing.wav', 'escape.wav'):
                with self.subTest(name=name):
                    if name == 'escape.wav':
                        create_test_symlink_or_skip(out / name, outside)
                    (out / 'manifest.json').write_text(json.dumps({'chapters': [
                        {'index': 0, 'file': name}, {'index': 1, 'file': 'good.wav'}]}))
                    app = FastAPI(); app.include_router(editor.router)
                    with patch_family(get_editor_family(), 'DATA_DIR', str(root)), TestClient(app) as client:
                        listing = client.get('/api/chapter_exports').json()
                        self.assertFalse(listing['chapters'][0]['exists'])
                        self.assertEqual(0, listing['chapters'][0]['bytes'])
                        if '/' not in name and '\\' not in name:
                            self.assertEqual(404, client.get('/api/chapter_exports/file/' + name).status_code)
                        response = client.get('/api/chapter_exports/zip')
                        self.assertEqual(200, response.status_code)
                        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                            self.assertEqual(['good.wav'], archive.namelist())
                            self.assertEqual(b'valid chapter', archive.read('good.wav'))
                    self.assertEqual(b'outside secret', outside.read_bytes())
                    self.assertFalse(list(root.glob('.alexandria-export-*.zip')))

    def test_download_requires_listed_audio_and_correct_mime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); out = root / editor.CHAPTER_EXPORT_DIR; out.mkdir()
            (root / 'outside.wav').write_bytes(b'secret')
            for name in ('chapter.WAV', 'chapter.MP3', 'stray.wav', 'notes.txt'):
                (out / name).write_bytes(name.encode())
            (out / 'manifest.json').write_text(json.dumps({'chapters': [
                {'index': i, 'file': n} for i, n in enumerate(
                    ('chapter.WAV', 'chapter.MP3', 'escape.wav', 'notes.txt'))]}))
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), 'DATA_DIR', str(root)), TestClient(app) as client:
                for name in ('manifest.json', 'stray.wav', 'notes.txt'):
                    with self.subTest(name=name):
                        self.assertEqual(404, client.get('/api/chapter_exports/file/' + name).status_code)
                for name, mime in (('chapter.WAV', 'audio/wav'), ('chapter.MP3', 'audio/mpeg')):
                    response = client.get('/api/chapter_exports/file/' + name)
                    self.assertEqual(200, response.status_code)
                    self.assertEqual(mime, response.headers['content-type'])
                    self.assertEqual(name.encode(), response.content)
                with self.subTest(name='escape.wav'):
                    create_test_symlink_or_skip(out / 'escape.wav', root / 'outside.wav')
                    self.assertEqual(404, client.get('/api/chapter_exports/file/escape.wav').status_code)

    def test_invalid_windows_names_are_rejected_before_file_lookup(self):
        for name in ('a:b.wav', 'C:chapter.wav', 'C:\\chapter.wav', '..\\chapter.wav',
                     'CON.wav', 'con.mp3', 'NUL.wav', 'AUX.mp3', 'PRN.wav',
                     'COM1.wav', 'LPT9.mp3', 'CONIN$.wav', 'CONOUT$.mp3',
                     'COM\u00b9.wav', 'COM\u00b2.mp3', 'LPT\u00b3.wav', 'con .wav'):
            with self.subTest(name=name), patch.object(editor.os.path, 'isfile') as isfile:
                with self.assertRaises(editor.HTTPException) as raised:
                    editor._exported_chapter_path(name)
                self.assertEqual(404, raised.exception.status_code)
                isfile.assert_not_called()
