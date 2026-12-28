"""Native routes refuse stale/repeated Undo and batch uploads preserve active state."""
import asyncio
import contextlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
import httpx
from project import ProjectManager
from routers import editor, script
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.frontend_source import build_frontend_js_dir
from tests.refactor_patch_helpers import get_editor_family, patch_family


class EditorReviewRegressions(unittest.IsolatedAsyncioTestCase):
    async def test_delete_receipt_binds_book_and_is_consumed_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pm = ProjectManager(folder)
            pm.save_chunks([{'id': i, 'speaker': 'A', 'text': 'words ' + str(i), 'status': 'pending'} for i in range(3)])
            state = root / 'state.json'
            state.write_text(json.dumps({'active_book_id': 'book-a', 'book_generation': 'generation-a'}))
            app = FastAPI()
            app.include_router(editor.router)
            with patch_family(get_editor_family(), 'project_manager', pm), \
                 patch_family(get_editor_family(), 'SCRIPT_PATH', str(root / 'annotated_script.json')), \
                 patch_family(get_editor_family(), 'check_global_gpu_lock'), \
                 patch.object(editor, '_deleted_chunk_receipts', {}):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://fixture') as client:
                    deleted = (await client.delete('/api/chunks/1')).json()
                    request = {'chunk': deleted['deleted'], 'at_index': 1, 'undo_token': deleted['undo_token']}
                    before = (root / 'chunks.json').read_bytes()
                    state.write_text(json.dumps({'active_book_id': 'book-b', 'book_generation': 'generation-b'}))
                    self.assertEqual(409, (await client.post('/api/chunks/restore', json=request)).status_code)
                    self.assertEqual(before, (root / 'chunks.json').read_bytes())
                    state.write_text(json.dumps({'active_book_id': 'book-a', 'book_generation': 'generation-a'}))
                    changed = {**request, 'chunk': {**request['chunk'], 'text': 'Injected words'}}
                    self.assertEqual(409, (await client.post('/api/chunks/restore', json=changed)).status_code)
                    results = await asyncio.gather(*(client.post('/api/chunks/restore', json=request) for _ in range(2)))
                    self.assertEqual([200, 409], sorted(response.status_code for response in results))
                    rows = pm.load_chunks()
                    self.assertEqual(3, len(rows))
                    self.assertEqual(3, len({row['uid'] for row in rows}))
                    self.assertEqual('words 1', rows[1]['text'])
                    self.assertIsNone(pm.restore_chunk(1, rows[1]))

    async def test_only_the_undos_of_this_book_that_missed_a_change_expire(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pm = ProjectManager(folder)
            pm.save_chunks([{'id': i, 'uid': f'u{i}', 'speaker': 'A', 'text': f'words {i}', 'status': 'pending'} for i in range(3)])
            (root / 'state.json').write_text(json.dumps({'active_book_id': 'book-a', 'book_generation': 'generation-a'}))
            current = editor.get_snapshot_digest(pm.load_chunks())
            book = editor.get_editor_book_identity(folder)
            other = ['another book', *book[1:]]
            line = {'uid': 'gone', 'audio_path': 'voicelines/gone.wav'}

            def get_revisions(damage=None, books=(book, book, other)):
                receipts = {str(i): {'created': editor.time.monotonic(), 'book': name, 'revision': revision, 'chunk': line, 'index': 0}
                            for i, (name, revision) in enumerate(zip(books, (current, 'old', 'old'), strict=True))}
                with patch.object(editor, '_deleted_chunk_receipts', receipts):
                    if damage is None:
                        editor.expire_stale_undos()
                    else:
                        with patch.object(pm, 'read_saved_chunk_rows', side_effect=damage):
                            editor.expire_stale_undos()
                    # An expired undo still protects the recording of its line.
                    self.assertEqual([line] * books.count(book), editor._get_undo_take_rows())
                return [receipt['revision'] for receipt in receipts.values()]

            with patch_family(get_editor_family(), 'project_manager', pm), \
                 patch_family(get_editor_family(), 'SCRIPT_PATH', str(root / 'annotated_script.json')):
                self.assertEqual([current, None, 'old'], get_revisions())
                for damage in (FileNotFoundError('gone'), ValueError('damaged')):
                    self.assertEqual([None, None, 'old'], get_revisions(damage))
                with self.assertRaises(TimeoutError):  # busy lines are no change, so the edit has to be retried
                    get_revisions(TimeoutError('busy'))
                # Without an undo for this book, an edit does not read the lines once more.
                self.assertEqual([current, 'old', 'old'], get_revisions(AssertionError('read'), (other, other, other)))
                with patch.object(editor, '_deleted_chunk_receipts', {'0': {'created': 0, 'book': book, 'revision': None}}), \
                     patch.object(pm, 'read_saved_chunk_rows', side_effect=AssertionError('read')):
                    editor.expire_stale_undos()

    async def test_undo_restores_deleted_failed_line_with_path_in_error(self):
        cases = (
            ("posix", "NARRATOR", "Reference clip /srv/made-up/voice.wav is gone.",
             "Reference clip voice.wav is gone."),
            ("windows", "NARRATOR", r"Reference clip C:\Users\alice\voices\clip.wav is gone.",
             "Reference clip clip.wav is gone."),
            ("slash_speaker", "Guard/Soldier", "Guard/Soldier clip /srv/made-up/voice.wav is gone.",
             "Guard/Soldier clip voice.wav is gone."),
        )
        for label, speaker, raw_error, expected_browser_error in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                pm = ProjectManager(folder)
                pm.save_chunks([
                    {'id': 0, 'uid': 'u0', 'speaker': speaker, 'text': 'The lamp went out.',
                     'instruct': '', 'status': 'error', 'audio_path': None, 'error': raw_error},
                    {'id': 1, 'uid': 'u1', 'speaker': 'NARRATOR', 'text': 'The rain began.',
                     'instruct': '', 'status': 'pending', 'audio_path': None},
                ])
                (root / 'state.json').write_text(json.dumps({'active_book_id': 'book-a', 'book_generation': 'gen-a'}))
                app = FastAPI()
                app.include_router(editor.router)
                with patch_family(get_editor_family(), 'project_manager', pm), \
                     patch_family(get_editor_family(), 'SCRIPT_PATH', str(root / 'annotated_script.json')), \
                     patch_family(get_editor_family(), 'check_global_gpu_lock'), \
                     patch.object(editor, '_deleted_chunk_receipts', {}):
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://fixture') as client:
                        deleted = (await client.delete('/api/chunks/0')).json()
                        self.assertEqual(expected_browser_error, deleted['deleted']['error'])
                        tampered = {'chunk': {**deleted['deleted'], 'error': 'Altered error.'},
                                    'at_index': 0, 'undo_token': deleted['undo_token']}
                        self.assertEqual(409, (await client.post('/api/chunks/restore', json=tampered)).status_code)
                        request = {'chunk': deleted['deleted'], 'at_index': 0, 'undo_token': deleted['undo_token']}
                        restored = await client.post('/api/chunks/restore', json=request)
                        self.assertEqual(200, restored.status_code, restored.text)
                        rows = pm.load_chunks()
                        self.assertEqual(2, len(rows))
                        self.assertEqual(raw_error, rows[0]['error'])
                        self.assertEqual('u0', rows[0]['uid'])

    async def test_batch_staging_and_failed_preflight_do_not_select_an_active_book(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            uploads = root / 'uploads'
            uploads.mkdir()
            state = root / 'state.json'
            state.write_text(json.dumps({'active_book_id': 'selected', 'book_generation': 'stable', 'input_file_path': 'original.txt'}))
            original = state.read_bytes()
            app = FastAPI()
            app.include_router(script.router)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', folder), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://fixture') as client:
                    results = await asyncio.gather(*(client.post('/api/upload?select_active=false',
                        files={'file': (name, b'Uploaded source prose.')}) for name in ('a.txt', 'b.txt')))
                    self.assertEqual([200, 200], [result.status_code for result in results])
                    self.assertEqual(original, state.read_bytes())
                    normal = await client.post('/api/upload', files={'file': ('selected.txt', b'New selected prose.')})
                    self.assertEqual(200, normal.status_code, normal.text)
                    self.assertNotEqual(original, state.read_bytes())
                    self.assertEqual(normal.json()['path'], json.loads(state.read_text())['input_file_path'])


class ConfigDefaultsRace(unittest.TestCase):
    def test_actual_configuration_loader_preserves_edits_during_both_fetches(self):
        script = Path(__file__).with_name('config_defaults_race_fixture.js')
        result = subprocess.run(['node', str(script), str((build_frontend_js_dir() / 'app-core.js'))], capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
