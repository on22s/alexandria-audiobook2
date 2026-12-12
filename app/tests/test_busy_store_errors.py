"""Route-level contention, safe refusals and successful retries with private stores."""
from contextlib import contextmanager
import errno
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import book_state_transaction as books
import core
from routers import pronunciation_panel as panel, voice_design, voice_library, voices
from tests import test_voice_library_transactions as transactions
from tests.test_delivery_clip_design import DESCRIPTION, SAMPLE, design_book
from utils import file_lock


def short_lock(path, **kwargs):
    # Exercise the kernel lock, shortening only the test waiter's deadline.
    return file_lock(path, timeout=0.02)


@contextmanager
def library_client():
    with transactions.VoiceLibraryTransactionTests().fixture() as (root, api):
        api.include_router(panel.router)
        api.add_exception_handler(core.AppError, core.handle_app_error)
        with patch.object(panel, 'SCRIPT_PATH', str(root / 'annotated_script.json')), \
                patch.object(books, 'file_lock', short_lock), patch.object(panel, 'file_lock', short_lock), \
                patch.object(voice_library, 'file_lock', short_lock), \
                TestClient(api, raise_server_exceptions=False) as client:
            yield root, client


BOOK_BUSY = {'detail': books.BOOK_STATE_BUSY_DETAIL, 'message_key': books.BOOK_STATE_BUSY_KEY}
LIBRARY_BUSY = {'detail': 'The voice library is busy. Try again in a moment.',
                'message_key': 'error.voice.library_busy'}
MAPPING = {'cast': 'series', 'mapping': {'Hero': 'hero'}}


class BusyStoreTests(unittest.TestCase):
    def test_journal_damage_is_neither_contention_nor_script_unavailability(self):
        with library_client() as (root, client):
            url = '/api/pronunciation/date_order'
            token = client.get(url).json()['book_token']
            journal = root / books.JOURNAL
            journal.write_text('{broken')
            for response in (client.get(url), client.post(url, json={'choice': 'dmy', 'expected_book_token': token})):
                with self.subTest(method=response.request.method):
                    self.assertEqual(500, response.status_code, response.text)
                    self.assertIn('application/json', response.headers['content-type'])
                    self.assertEqual(books.BookTransactionError.DETAIL, response.json()['detail'])
            self.assertEqual('{broken', journal.read_text())
        for stage in ('check', 'save'):
            with self.subTest(stage=stage), design_book() as book:
                journal = book.root / books.JOURNAL
                before = book.config.read_bytes()
                body = {'speaker': 'ALICE', 'persona_json': json.dumps({'description': DESCRIPTION, 'ref_text': SAMPLE})}

                @contextmanager
                def admit(directory):
                    with books.ensure_book_state(directory):
                        yield
                    if stage == 'save':
                        journal.write_text('{broken')

                if stage == 'check':
                    journal.write_text('{broken')
                with patch.object(voices, 'ensure_book_state', admit):
                    response = book.client.post('/api/persona/recover', json=body)
                self.assertEqual(500, response.status_code, response.text)
                self.assertIn('application/json', response.headers['content-type'])
                self.assertEqual(books.BookTransactionError.DETAIL, response.json()['detail'])
                self.assertEqual(before, book.config.read_bytes())
                journal.unlink()
                self.assertEqual(200, book.client.post('/api/persona/recover', json=body).status_code)

    def test_date_order_book_and_state_locks(self):
        url = '/api/pronunciation/date_order'
        with library_client() as (root, client):
            state = root / 'state.json'
            before = state.read_bytes()
            view = client.get(url).json()
            body = {'choice': 'dmy', 'expected_book_token': view['book_token']}
            for method, target in [('GET', root / books.JOURNAL), ('POST', root / books.JOURNAL), ('POST', state)]:
                with self.subTest(method=method, target=target.name), file_lock(target):
                    response = client.get(url) if method == 'GET' else client.post(url, json=body)
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual(BOOK_BUSY, response.json())
                    self.assertEqual(before, state.read_bytes())
            self.assertEqual(200, client.post(url, json=body).status_code)
            self.assertEqual('dmy', client.get(url).json()['choice'])

    def test_library_lock_is_distinct_from_book_and_companion_locks(self):
        for action in ('save', 'apply'):
            with self.subTest(action=action), library_client() as (root, client):
                url = '/api/voice_library/' + action
                token = client.post('/api/voice_library/match', json={'name': 'series'}).json()['book_token']
                body = ({'cast': 'series', 'characters': ['Hero']} if action == 'save'
                        else {**MAPPING, 'book_token': token})
                library, config = root / 'library.json', root / 'voices.json'
                before = library.read_bytes(), config.read_bytes()
                targets = [(root / books.JOURNAL, BOOK_BUSY), (library, LIBRARY_BUSY)]
                if action == 'save':
                    targets.append((config, BOOK_BUSY))
                for target, expected in targets:
                    with self.subTest(target=target.name), file_lock(target):
                        response = client.post(url, json=body)
                        self.assertEqual(409, response.status_code, response.text)
                        self.assertEqual(expected, response.json())
                        self.assertEqual(before, (library.read_bytes(), config.read_bytes()))
                self.assertEqual(200, client.post(url, json=body).status_code)
                if action == 'save':
                    members = json.loads(library.read_bytes())['casts']['series']['members']
                    self.assertEqual('active', members['hero']['config']['voice'])
                else:
                    self.assertEqual('old', json.loads(config.read_bytes())['Hero']['voice'])

    def test_bulk_library_lock_after_preflight(self):
        url = '/api/voice_library/apply_bulk'
        with library_client() as (root, client):
            library = root / 'library.json'
            second = root / 'scripts/two.voice_config.json'
            before = second.read_bytes()
            apply = voice_library._apply_cast_to_saved_book

            def contend(name, *args):
                if name == 'two':
                    with file_lock(library):
                        return apply(name, *args)
                return apply(name, *args)

            body = {**MAPPING, 'script_names': ['two']}
            with patch.object(voice_library, '_apply_cast_to_saved_book', contend):
                uniform = client.post(url, json=body)
                mixed = client.post(url, json={**MAPPING, 'script_names': ['one', 'two']})
            self.assertEqual(409, uniform.status_code, uniform.text)
            self.assertEqual(LIBRARY_BUSY, uniform.json())
            self.assertEqual(200, mixed.status_code, mixed.text)
            first, failed = mixed.json()['results']
            self.assertEqual(['Hero'], first['applied'])
            self.assertEqual((409, LIBRARY_BUSY['message_key'], LIBRARY_BUSY['detail']),
                             (failed['status_code'], failed['message_key'], failed['error']))
            self.assertEqual(before, second.read_bytes())
            with file_lock(root / 'scripts' / books.JOURNAL):
                self.assertEqual(BOOK_BUSY, client.post(url, json=body).json())
            self.assertEqual(['Hero'], client.post(url, json=body).json()['results'][0]['applied'])

    def test_bulk_reserved_version_is_a_row_refusal(self):
        with library_client() as (root, client):
            library = root / 'library.json'
            original = library.read_bytes()
            cast = json.loads(original)
            cast['casts']['series']['members']['hero']['config']['versions'] = {'delivery:whisper': {}}
            library.write_text(json.dumps(cast))
            config = root / 'scripts/one.voice_config.json'
            before = config.read_bytes()
            url = '/api/voice_library/apply_bulk'
            body = {**MAPPING, 'script_names': ['one']}
            response = client.post(url, json=body)
            self.assertEqual(200, response.status_code, response.text)
            row, = response.json()['results']
            self.assertIn('reserved for delivery clips', row['error'])
            self.assertNotIn('status_code', row)
            self.assertNotIn('message_key', row)
            self.assertEqual(before, config.read_bytes())
            library.write_bytes(original)
            self.assertEqual(['Hero'], client.post(url, json=body).json()['results'][0]['applied'])

    def test_persona_book_check_logs_the_cause_and_returns_fixed_text(self):
        with design_book({'ALICE': {'type': 'custom', 'voice': 'Ryan'}}) as book:
            url = '/api/persona/recover'
            body = {'speaker': 'ALICE', 'persona_json': json.dumps({'description': DESCRIPTION, 'ref_text': SAMPLE})}
            before = book.config.read_bytes()
            for error in (OSError(errno.EACCES, 'private', str(book.root / 'secret.json')),
                          json.JSONDecodeError('private', '', 0), ValueError('private')):
                with self.subTest(error=type(error)), patch.object(voices, 'get_book_snapshot', side_effect=error):
                    with self.assertLogs(voices.logger, 'ERROR') as logs:
                        response = book.client.post(url, json=body)
                        self.assertEqual(503, response.status_code, response.text)
                        self.assertEqual({'detail': 'The active script is unavailable. Check the server log and try again.',
                                          'message_key': 'error.voice.persona_script_unavailable'}, response.json())
                    self.assertIs(error, logs.records[-1].exc_info[1])
                    self.assertEqual(before, book.config.read_bytes())
            self.assertEqual(200, book.client.post(url, json=body).status_code)
            self.assertEqual(DESCRIPTION, book.voices()['ALICE']['description'])

    def test_preview_engine_timeout_is_not_receipt_contention(self):
        with design_book() as book:
            def preview():
                return book.client.post('/api/voice_design/preview', json={'description': DESCRIPTION, 'sample_text': SAMPLE})

            for action in (preview, book.preview):
                with self.subTest(action=action), patch.object(book.engine, 'generate_voice_design',
                                                              side_effect=TimeoutError('private')):
                    response = action()
                    self.assertEqual(500, response.status_code, response.text)
                    self.assertEqual({'detail': 'Voice design preview failed — see server logs for details.'}, response.json())
                with patch.object(book.engine, 'generate_voice_design', side_effect=OSError(errno.ENOSPC, 'private')):
                    response = action()
                    self.assertEqual(507, response.status_code, response.text)
                    self.assertEqual('error.voice.disk_full', response.json()['message_key'])
                    self.assertNotIn('private', response.text)
            receipt = Path(voice_design._preview_receipt_path('locked.wav'))
            receipt.parent.mkdir(exist_ok=True)
            wav = book.engine.directory / 'locked.wav'
            wav.write_bytes(b'synthetic preview')
            with file_lock(receipt), patch.object(voice_design, 'file_lock', short_lock), \
                    patch.object(book.engine, 'generate_voice_design', return_value=(str(wav), 24000)):
                response = preview()
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual('error.voice.design.busy', response.json()['message_key'])
            self.assertFalse(wav.exists())
            self.assertFalse(receipt.exists())
            self.assertNotIn('voice_design', core._task_claims)
            result = preview()
            self.assertEqual(200, result.status_code, result.text)
            self.assertTrue(voice_design._load_preview_receipt(Path(result.json()['audio_url']).name))
