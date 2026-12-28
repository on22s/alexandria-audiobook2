"""Route-level contention, safe refusals and successful retries with private stores."""
import asyncio
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
from json_depth import JSONDepthError
import utils
import voice_storage
from routers import editor, scripts_library, speaker_review
from routers import lora, pronunciation_panel as panel, script, voice_design, voice_library, voices
import pursena_lora_catalog
import pursena_lora_review
import pursena_lora_serving
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from tests import test_voice_library_transactions as transactions
from tests.test_delivery_clip_design import DESCRIPTION, SAMPLE, design_book
from utils import file_lock
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.refactor_patch_helpers import get_editor_family, patch_family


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
                patch.object(utils, 'file_lock', short_lock), patch.object(voice_library, 'file_lock', short_lock), \
                TestClient(api, raise_server_exceptions=False) as client:
            yield root, client


@contextmanager
def deny_library_publication(library):
    replace = os.replace

    def deny_write(source, target, *args, **kwargs):
        if Path(target) == library:
            raise PermissionError(errno.EACCES, 'denied', str(library))
        return replace(source, target, *args, **kwargs)

    with patch.object(os, 'replace', deny_write):
        yield


@contextmanager
def lora_client():
    with library_client() as (root, client):
        client.app.include_router(lora.router)
        models = root / 'models'
        models.mkdir()
        manifest = models / 'manifest.json'
        manifest.write_text('[{"id":"demo"}]')
        lora_family = (lora, pursena_lora_catalog, pursena_lora_review, pursena_lora_serving)
        with patch.multiple(pursena_lora_catalog, VOICE_CONFIG_PATH=core.VOICE_CONFIG_PATH,
                            VOICE_LIBRARY_PATH=core.VOICE_LIBRARY_PATH, SCRIPTS_DIR=core.SCRIPTS_DIR,
                            file_lock=short_lock), \
                patch_family(lora_family, 'LORA_MODELS_DIR', str(models)), \
                patch_family(lora_family, 'LORA_MODELS_MANIFEST', str(manifest)), patch_family((lora, pursena_lora_catalog, pursena_lora_serving), '_load_builtin_lora_manifest', return_value=[]):
            yield root, client, manifest


BOOK_BUSY = {'detail': books.BOOK_STATE_BUSY_DETAIL, 'message_key': books.BOOK_STATE_BUSY_KEY}
LIBRARY_BUSY = {'detail': 'The voice library is busy. Try again in a moment.',
                'message_key': 'error.voice.library_busy'}
LIBRARY_UNAVAILABLE = {'detail': 'The voice library is unavailable. Check the server log and try again.',
                       'message_key': 'error.voice.library_unavailable'}
MAPPING = {'cast': 'series', 'mapping': {'Hero': 'hero'}}


class BusyStoreTests(unittest.TestCase):
    def test_cast_admissions_report_damaged_journals_without_mutation(self):
        with library_client() as (root, client):
            url = '/api/voice_library/'
            token = client.post(url + 'match', json={'name': 'series'}).json()['book_token']
            stores = [root / 'library.json', root / 'voices.json', root / 'scripts/one.voice_config.json']
            before = [path.read_bytes() for path in stores]
            for route, payload in (
                    ('apply', {**MAPPING, 'book_token': token}),
                    ('save', {'cast': 'series', 'characters': ['Hero']}),
                    ('match', {'name': 'series'}),
                    ('match_bulk', {'name': 'series', 'script_names': ['one']}),
                    ('apply_bulk', {**MAPPING, 'script_names': ['one', 'two']})):
                with self.subTest(route=route):
                    journal = (root / 'scripts' if route.endswith('_bulk') else root) / books.JOURNAL
                    journal.write_text('{broken')
                    response = client.post(url + route, json=payload)
                    self.assertEqual('{broken', journal.read_text())
                    journal.unlink()
                    self.assertEqual(before, [path.read_bytes() for path in stores])
                    fault = books.SavedBookTransactionError if route.endswith('_bulk') else books.BookTransactionError
                    self.assert_book_fault(response, 500, fault.DETAIL)

    def test_bulk_storage_refusal_keeps_first_assignment_and_learns_its_label(self):
        for failure, status, detail in (('lock', 409, books.BOOK_STORAGE_FAILURE_DETAIL),
                                        ('journal', 500, books.SavedBookTransactionError.DETAIL)):
            with self.subTest(failure=failure), library_client() as (root, client):
                scripts = root / 'scripts'
                second = scripts / 'two.voice_config.json'
                before = second.read_bytes()
                apply = voice_library._apply_cast_to_saved_book

                def deny_lock(path, *args, scripts=scripts, **kwargs):
                    if path == str(scripts / 'two.json.lock'):
                        raise PermissionError(errno.EACCES, 'denied', path)
                    return open(path, *args, **kwargs)

                def apply_book(name, *args, failure=failure, scripts=scripts, apply=apply):
                    if name == 'two' and failure == 'journal':
                        (scripts / books.JOURNAL).write_text('{broken')
                    return apply(name, *args)

                with patch.object(utils, 'open', deny_lock, create=True), \
                        patch.object(voice_library, '_apply_cast_to_saved_book', apply_book):
                    response = client.post('/api/voice_library/apply_bulk',
                                           json={**MAPPING, 'script_names': ['one', 'two']})
                first_config = json.loads((scripts / 'one.voice_config.json').read_bytes())
                self.assertEqual('old', first_config['Hero']['voice'])
                self.assertEqual(before, second.read_bytes())
                self.assertEqual(200, response.status_code, response.text)
                first, failed = response.json()['results']
                self.assertEqual(['Hero'], first['applied'])
                self.assertEqual({'name': 'two', 'count': 0, 'applied': [], 'error': detail,
                                  'status_code': status, 'message_key': 'safety.generation.book_recovery_detail',
                                  'message_values': {'detail': detail}}, failed)
                self.assertNotIn(str(root), response.text)
                cast = json.loads((root / 'library.json').read_bytes())['casts']['series']
                self.assertEqual(['Hero'], cast['members']['hero']['known_as'])

    def test_bulk_busy_row_omits_values_alongside_a_denied_lock(self):
        with library_client() as (_, client):
            faults = [PermissionError(errno.EACCES, 'denied'), TimeoutError('private')]
            with patch.object(voice_library, '_apply_cast_to_saved_book', side_effect=faults):
                response = client.post('/api/voice_library/apply_bulk',
                                       json={**MAPPING, 'script_names': ['one', 'two']})
            self.assertEqual(200, response.status_code, response.text)
            denied, busy = response.json()['results']
            self.assertEqual(books.BOOK_STORAGE_FAILURE_DETAIL, denied['error'])
            self.assertEqual({'name': 'two', 'count': 0, 'applied': [], 'error': books.BOOK_STATE_BUSY_DETAIL,
                              'status_code': 409, 'message_key': books.BOOK_STATE_BUSY_KEY}, busy)

    def test_bulk_different_recovery_faults_do_not_collapse_into_one(self):
        for fault, detail in ((books.BookTransactionError('private'), books.BookTransactionError.DETAIL),
                              (books.BookJournalMigrationRequired('private'), books.BOOK_JOURNAL_MIGRATION_DETAIL)):
            with self.subTest(fault=type(fault)), library_client() as (_, client):
                faults = [PermissionError(errno.EACCES, 'denied'), fault]
                with patch.object(voice_library, '_apply_cast_to_saved_book', side_effect=faults):
                    response = client.post('/api/voice_library/apply_bulk',
                                           json={**MAPPING, 'script_names': ['one', 'two']})
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual([books.BOOK_STORAGE_FAILURE_DETAIL, detail],
                                 [row['error'] for row in response.json()['results']])

    def test_save_denied_library_publication_keeps_the_cast(self):
        with library_client() as (root, client):
            library = root / 'library.json'
            before = library.read_bytes()
            body = {'cast': 'series', 'characters': ['Hero']}
            with deny_library_publication(library):
                response = client.post('/api/voice_library/save', json=body)
            self.assertEqual(before, library.read_bytes())
            self.assertEqual(503, response.status_code, response.text)
            self.assertEqual(LIBRARY_UNAVAILABLE, response.json())

    def test_save_preserves_library_read_error_codes(self):
        with library_client() as (root, client):
            library = root / 'library.json'
            before = library.read_bytes()
            body = {'cast': 'series', 'characters': ['Hero']}
            for code, status, key in ((errno.EACCES, 503, 'error.voice.library_unavailable'),
                                      (errno.ENOSPC, 507, 'error.voice.disk_full')):
                with self.subTest(code=code), patch.object(
                        core, 'open', side_effect=OSError(code, 'private', str(library)), create=True):
                    response = client.post('/api/voice_library/save', json=body)
                    self.assertEqual(before, library.read_bytes())
                    self.assertEqual(status, response.status_code, response.text)
                    self.assertEqual(key, response.json()['message_key'])
                    self.assertNotIn(str(root), response.text)

    def test_save_refuses_unreadable_or_corrupt_book_voice_config(self):
        import stat
        from voice_config_store import VoiceConfigReadError

        with library_client() as (root, client):
            library = root / 'library.json'
            voices_path = root / 'voices.json'
            before = library.read_bytes()
            body = {'cast': 'series', 'characters': ['Hero']}

            with self.subTest(case='mock_permission_error'), patch.object(
                    voice_library, 'read_voice_config',
                    side_effect=VoiceConfigReadError(errno.EACCES, 'denied', str(voices_path))):
                response = client.post('/api/voice_library/save', json=body)
                self.assert_book_fault(response, 409, books.BOOK_STORAGE_FAILURE_DETAIL)
                self.assertEqual(before, library.read_bytes())
                self.assertNotIn(str(root), response.text)

            if os.name != 'nt' and getattr(os, 'geteuid', lambda: 1)() != 0:
                with self.subTest(case='real_chmod_000'):
                    os.chmod(voices_path, 0)
                    try:
                        response = client.post('/api/voice_library/save', json=body)
                    finally:
                        os.chmod(voices_path, stat.S_IRUSR | stat.S_IWUSR)
                    self.assert_book_fault(response, 409, books.BOOK_STORAGE_FAILURE_DETAIL)
                    self.assertEqual(before, library.read_bytes())
                    self.assertNotIn(str(root), response.text)

            for label, payload in (('corrupt_json', '{corrupt'),
                                   ('non_dict_list', '[1, 2, 3]'),
                                   ('non_dict_null', 'null')):
                with self.subTest(case=label):
                    voices_path.write_text(payload, encoding='utf-8')
                    response = client.post('/api/voice_library/save', json=body)
                    self.assert_book_fault(response, 409, books.BOOK_STORAGE_FAILURE_DETAIL)
                    self.assertEqual(before, library.read_bytes())
                    self.assertNotIn(str(root), response.text)

            with self.subTest(case='is_a_directory'):
                voices_path.unlink()
                voices_path.mkdir()
                try:
                    response = client.post('/api/voice_library/save', json=body)
                finally:
                    voices_path.rmdir()
                self.assert_book_fault(response, 409, books.BOOK_STORAGE_FAILURE_DETAIL)
                self.assertEqual(before, library.read_bytes())
                self.assertNotIn(str(root), response.text)

            with self.subTest(case='missing_file_control'):
                response = client.post('/api/voice_library/save', json=body)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual({'status': 'saved', 'cast': 'series',
                                  'saved': {'cast': [], 'shared': []}}, response.json())

    def test_label_read_denial_and_validation_refusal_warn(self):
        with library_client() as (root, client):
            library = root / 'library.json'
            before = library.read_bytes()
            remember = voice_library._remember_applied_labels

            def deny_label_read(*args):
                denial = PermissionError(errno.EACCES, 'denied', str(library))
                with patch.object(core, 'open', side_effect=denial, create=True):
                    return remember(*args)

            # The voices are saved by now, so a refusal here must not hide which books changed (#3719).
            with patch.object(voice_library, '_remember_applied_labels', side_effect=HTTPException(409, 'invalid')), \
                    self.assertLogs(voice_library.logger, 'WARNING') as logs:
                warning, = voice_library._remember_labels_with_warning('series', MAPPING['mapping'], ['Hero'])
            self.assertTrue(warning.endswith('could not be saved. invalid'), warning)
            self.assertIn('invalid', logs.output[0])
            with patch.object(voice_library, '_remember_applied_labels', deny_label_read):
                response = client.post('/api/voice_library/apply_bulk',
                                       json={**MAPPING, 'script_names': ['one']})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(before, library.read_bytes())
            self.assertEqual(['Hero'], response.json()['results'][0]['applied'])
            self.assertIn(LIBRARY_UNAVAILABLE['detail'], response.json()['warnings'][0])
            self.assertNotIn(str(root), response.text)

    def test_every_label_failure_warns_after_commit(self):
        with library_client() as (root, client):
            library = root / 'library.json'
            before = library.read_bytes()
            with patch.object(voice_library, '_remember_applied_labels', side_effect=ValueError('bad label')), \
                    self.assertLogs(voice_library.logger, 'ERROR') as logs:
                warning, = voice_library._remember_labels_with_warning('series', MAPPING['mapping'], ['Hero'])
            self.assertTrue(warning.endswith('could not be saved. Check the server log.'), warning)
            self.assertIn('ValueError: bad label', logs.output[0])
            token = client.post('/api/voice_library/match', json={'name': 'series'}).json()['book_token']
            with deny_library_publication(library):
                response = client.post('/api/voice_library/apply', json={**MAPPING, 'book_token': token})
            self.assertEqual('old', json.loads((root / 'voices.json').read_bytes())['Hero']['voice'])
            self.assertEqual(before, library.read_bytes())
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(['Hero'], response.json()['applied'])
            self.assertIn(LIBRARY_UNAVAILABLE['detail'], response.json()['warnings'][0])
            self.assertNotIn(str(root), response.text)

    def assert_book_fault(self, response, status, detail):
        self.assertEqual(status, response.status_code, response.text)
        self.assertIn('application/json', response.headers['content-type'])
        self.assertEqual({'detail': detail, 'message_key': 'safety.generation.book_recovery_detail',
                          'message_values': {'detail': detail}}, response.json())

    def test_book_admission_faults_on_date_order_and_both_persona_stages(self):
        url = '/api/pronunciation/date_order'
        persona = {'speaker': 'ALICE', 'persona_json': json.dumps({'description': DESCRIPTION, 'ref_text': SAMPLE})}
        faults = [(books.BookJournalMigrationRequired, books.BOOK_JOURNAL_MIGRATION_DETAIL),
                  (books.BookJournalPublicationUncertain, books.BOOK_JOURNAL_UNCERTAIN_DETAIL),
                  (books.BookExchangeDiverged, books.BOOK_EXCHANGE_DIVERGED_DETAIL),
                  (RecursionError, books.BOOK_STORAGE_FAILURE_DETAIL),
                  (PermissionError, books.BOOK_STORAGE_FAILURE_DETAIL)]
        with library_client() as (root, client), design_book() as book:
            state = root / 'state.json'
            before = state.read_bytes(), book.config.read_bytes()
            body = {'choice': 'dmy', 'expected_book_token': client.get(url).json()['book_token']}
            for kind, detail in faults:
                def fault(kind=kind):
                    if kind is PermissionError:
                        return kind(errno.EACCES, 'denied', str(root / books.JOURNAL))
                    return kind('private journal path')

                for method in ('GET', 'POST'):
                    with self.subTest(kind=kind, method=method), patch.object(panel, 'ensure_book_state', side_effect=fault()):
                        with self.assertLogs(voice_storage.logger, 'WARNING') as logs:
                            response = client.get(url) if method == 'GET' else client.post(url, json=body)
                            self.assert_book_fault(response, 409, detail)
                        self.assertEqual([kind], [record.exc_info[0] for record in logs.records])
                for stage in ('check', 'save'):
                    admissions = [fault()] if stage == 'check' else [books.ensure_book_state(book.root), fault()]
                    with self.subTest(kind=kind, stage=stage), patch_family(VOICE_ROUTE_MODULES, 'ensure_book_state', side_effect=admissions):
                        with self.assertLogs(voice_storage.logger, 'WARNING') as logs:
                            response = book.client.post('/api/persona/recover', json=persona)
                            self.assert_book_fault(response, 409, detail)
                        self.assertEqual([admissions[-1]], [record.exc_info[1] for record in logs.records])
                self.assertEqual(before, (state.read_bytes(), book.config.read_bytes()))

    def test_script_recovery_uses_the_same_book_faults_and_preserves_validation(self):
        with library_client() as (_, client):
            client.app.include_router(script.router)
            for error, expected in [(TimeoutError('private'), BOOK_BUSY),
                                    (RecursionError('private'), None)]:
                with self.subTest(error=error), patch_family(SCRIPT_ROUTER_FAMILY, 'ensure_script_recovery_response', side_effect=error):
                    response = client.get('/api/generate_script/recovery')
                    if expected:
                        self.assertEqual(409, response.status_code, response.text)
                        self.assertEqual(expected, response.json())
                    else:
                        self.assert_book_fault(response, 409, books.BOOK_STORAGE_FAILURE_DETAIL)
        refusal = ValueError('invalid choice')
        with self.assertRaises(ValueError) as caught, voice_storage.translate_book_storage_errors():
            raise refusal
        self.assertIs(refusal, caught.exception)

    def test_journal_damage_is_neither_contention_nor_script_unavailability(self):
        with lora_client() as (root, client, manifest):
            url = '/api/pronunciation/date_order'
            token = client.get(url).json()['book_token']
            journal = root / books.JOURNAL
            journal.write_text('{broken')
            for response in (client.get(url), client.post(url, json={'choice': 'dmy', 'expected_book_token': token})):
                with self.subTest(method=response.request.method):
                    self.assert_book_fault(response, 500, books.BookTransactionError.DETAIL)
            with self.assertLogs(voice_storage.logger, 'WARNING') as logs:
                response = client.delete('/api/lora/models/demo')
                self.assert_book_fault(response, 500, books.BookTransactionError.DETAIL)
            self.assertEqual([books.BookTransactionError], [record.exc_info[0] for record in logs.records])
            self.assertEqual([{'id': 'demo'}], json.loads(manifest.read_bytes()))
            self.assertNotIn('lora_training', core._task_claims)
            self.assertEqual('{broken', journal.read_text())
        for stage in ('check', 'save'):
            with self.subTest(stage=stage), design_book() as book:
                journal = book.root / books.JOURNAL
                before = book.config.read_bytes()
                body = {'speaker': 'ALICE', 'persona_json': json.dumps({'description': DESCRIPTION, 'ref_text': SAMPLE})}

                @contextmanager
                def admit(directory, stage=stage, journal=journal):
                    with books.ensure_book_state(directory):
                        yield
                    if stage == 'save':
                        journal.write_text('{broken')

                if stage == 'check':
                    journal.write_text('{broken')
                with patch_family(VOICE_ROUTE_MODULES, 'ensure_book_state', admit), self.assertLogs(voice_storage.logger, 'WARNING') as logs:
                    response = book.client.post('/api/persona/recover', json=body)
                self.assert_book_fault(response, 500, books.BookTransactionError.DETAIL)
                self.assertEqual([books.BookTransactionError], [record.exc_info[0] for record in logs.records])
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
                with self.subTest(method=method, target=target.name), file_lock(target), \
                        self.assertNoLogs(voice_storage.logger, 'WARNING'):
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

    def test_library_lock_open_failures_are_keyed_before_any_update(self):
        with library_client() as (root, client):
            token = client.post('/api/voice_library/match', json={'name': 'series'}).json()['book_token']
            paths = [root / 'library.json', root / 'voices.json', root / 'scripts/one.voice_config.json']
            before = [path.read_bytes() for path in paths]
            requests = [('POST', 'casts', {'name': 'new'}),
                        ('POST', 'catalog_member', {'cast': 'series', 'name': 'New', 'voice_id': 'v'}),
                        ('POST', 'favorites/demo', None),
                        ('DELETE', 'casts/series', None),
                        ('DELETE', 'casts/series/members/hero', None),
                        ('POST', 'save', {'cast': 'series', 'characters': ['Hero']}),
                        ('POST', 'apply', {**MAPPING, 'book_token': token}),
                        ('POST', 'apply_bulk', {**MAPPING, 'script_names': ['one']})]

            def denied(path, *args, **kwargs):
                if path == str(root / 'library.json.lock'):
                    raise PermissionError(errno.EACCES, 'denied', path)
                return open(path, *args, **kwargs)

            with patch.object(utils, 'open', denied, create=True), \
                    patch.object(voice_library, 'get_catalog_voice', return_value={'book_id': 'active-book'}):
                for method, route, body in requests:
                    with self.subTest(route=route):
                        with self.assertLogs(voice_storage.logger, 'ERROR') as logs:
                            response = client.request(method, '/api/voice_library/' + route, json=body)
                        self.assertEqual([PermissionError], [record.exc_info[0] for record in logs.records])
                        self.assertIn('voice library lock', logs.output[0])
                        self.assertEqual(503, response.status_code, response.text)
                        self.assertEqual(LIBRARY_UNAVAILABLE, response.json())
                        self.assertEqual(before, [path.read_bytes() for path in paths])
            with patch.object(voice_library, 'atomic_json_write', side_effect=OSError(errno.ENOSPC, 'private')):
                response = client.post('/api/voice_library/casts', json={'name': 'new'})
                self.assertEqual(507, response.status_code, response.text)
                self.assertEqual('error.voice.disk_full', response.json()['message_key'])
            self.assertEqual(200, client.post('/api/voice_library/casts', json={'name': 'new'}).status_code)

    def test_denied_label_lock_warns_after_the_assignment_commits(self):
        with library_client() as (root, client):
            token = client.post('/api/voice_library/match', json={'name': 'series'}).json()['book_token']
            remember = voice_library._remember_applied_labels
            library = root / 'library.json'
            before = library.read_bytes()

            def lose_access(*args):
                error = PermissionError(errno.EACCES, 'denied', str(library) + '.lock')
                with patch.object(utils, 'open', side_effect=error, create=True):
                    return remember(*args)

            with patch.object(voice_library, '_remember_applied_labels', lose_access), \
                    self.assertLogs(voice_library.logger, 'WARNING') as logs:
                response = client.post('/api/voice_library/apply', json={**MAPPING, 'book_token': token})
            self.assertEqual(1, len(logs.records), logs.output)
            self.assertEqual(200, response.status_code, response.text)
            self.assertIn(LIBRARY_UNAVAILABLE['detail'], response.json()['warnings'][0])
            self.assertNotIn(str(root), response.text)
            self.assertEqual(before, library.read_bytes())
            self.assertEqual('old', json.loads((root / 'voices.json').read_bytes())['Hero']['voice'])

    def test_library_contention_is_logged_on_save_and_bulk_preflight(self):
        with library_client() as (root, client), file_lock(root / 'library.json'):
            for action, body in [('save', {'cast': 'series', 'characters': ['Hero']}),
                                 ('apply_bulk', {**MAPPING, 'script_names': ['one']})]:
                with self.subTest(action=action), self.assertLogs(voice_library.logger, 'WARNING') as logs:
                    response = client.post('/api/voice_library/' + action, json=body)
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual(LIBRARY_BUSY, response.json())
                    self.assertIn('voice library', ' '.join(logs.output))

    def test_suggestion_routes_distinguish_book_and_library_waits(self):
        candidate = {'adapter_id': 'v1', 'name': 'V1', 'type': 'lora', 'gender': 'unknown', 'description': ''}
        suggestion = {'adapter_id': 'v1', 'book_id': 'active-book'}
        for action, body in [('apply', {'character': 'Hero', 'suggestion': suggestion}),
                             ('apply_bulk', {'suggestions': {'Hero': suggestion}})]:
            with self.subTest(action=action), library_client() as (root, client):
                client.app.include_router(voices.router)
                library, config = root / 'library.json', root / 'voices.json'
                before = library.read_bytes(), config.read_bytes()
                url = '/api/suggest_voices/' + action
                with patch_family(VOICE_ROUTE_MODULES, 'VOICE_LIBRARY_PATH', str(library)), \
                        patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(config)), \
                        patch_family(VOICE_ROUTE_MODULES, 'SCRIPT_PATH', core.SCRIPT_PATH), \
                        patch_family(VOICE_ROUTE_MODULES, 'file_lock', short_lock), \
                        patch_family(VOICE_ROUTE_MODULES, '_script_line_counts', return_value={'Hero': 1}), \
                        patch_family(VOICE_ROUTE_MODULES, '_build_lora_candidates', return_value=[candidate]), \
                        patch_family(VOICE_ROUTE_MODULES, 'get_active_book_id', return_value='active-book'):
                    for target, expected in [(root / books.JOURNAL, BOOK_BUSY), (library, LIBRARY_BUSY)]:
                        with self.subTest(target=target.name), file_lock(target):
                            response = client.post(url, json={**body, 'cast': 'series'})
                            self.assertEqual(409, response.status_code, response.text)
                            self.assertEqual(expected, response.json())
                            self.assertEqual(before, (library.read_bytes(), config.read_bytes()))
                    response = client.post(url, json={**body, 'cast': 'series'})
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual('v1', json.loads(config.read_bytes())['Hero']['adapter_id'])

    def test_lora_delete_waits_on_each_reference_store_before_deleting(self):
        url = '/api/lora/models/demo'
        with lora_client() as (root, client, manifest):
            for target in (root / books.JOURNAL, root / 'library.json', root / 'scripts' / books.JOURNAL,
                           root / 'voices.json', root / 'scripts/one.voice_config.json'):
                with self.subTest(target=target), file_lock(target):
                    response = client.delete(url)
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual(LIBRARY_BUSY if target.name == 'library.json' else BOOK_BUSY, response.json())
                    self.assertEqual([{'id': 'demo'}], json.loads(manifest.read_bytes()))
                    self.assertNotIn('lora_training', core._task_claims)
            response = client.delete(url)
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([], json.loads(manifest.read_bytes()))

    def test_lora_reference_read_failure_keeps_adapter_until_retry(self):
        url = '/api/lora/models/demo'
        with lora_client() as (root, client, manifest):
            adapter = manifest.parent / 'demo'
            adapter.mkdir()
            weights = adapter / 'weights'
            weights.write_bytes(b'synthetic')
            config = root / 'voices.json'
            original = config.read_bytes()
            before = manifest.read_bytes(), weights.read_bytes()

            def check_refusal(kind):
                with self.assertLogs(lora.logger, 'ERROR') as logs:
                    response = client.delete(url)
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertEqual({'detail': 'Could not check LoRA adapter references. Check the server log and try again.',
                                      'message_key': 'error.voice.lora_references_unavailable'}, response.json())
                self.assertEqual([kind], [record.exc_info[0] for record in logs.records])
                self.assertEqual(before, (manifest.read_bytes(), weights.read_bytes()))
                self.assertNotIn('lora_training', core._task_claims)

            error = PermissionError(errno.EACCES, 'private', str(root / 'library.json'))
            with self.subTest(cause='denied'), patch.object(pursena_lora_catalog, 'open', side_effect=error, create=True):
                check_refusal(PermissionError)
            for content, kind in [('{broken', json.JSONDecodeError), ('[]', ValueError)]:
                with self.subTest(content=content):
                    config.write_text(content)
                    check_refusal(kind)
                    self.assertEqual(content, config.read_text())
            with self.subTest(content='deeply nested'):
                config.write_text('[' * 1000000 + ']' * 1000000)
                check_refusal(JSONDepthError)
            config.write_bytes(original)
            scripts = str(root / 'scripts')
            listdir = os.listdir

            def deny_scripts(path='.'):
                if os.fspath(path) == scripts:
                    raise PermissionError(errno.EACCES, 'private', scripts)
                return listdir(path)

            with self.subTest(cause='unlistable scripts'), patch.object(lora.os, 'listdir', deny_scripts):
                check_refusal(PermissionError)
            with self.subTest(cause='symlink'):
                target = root / 'voices.target.json'
                target.write_bytes(original)
                config.unlink()
                config.symlink_to(target)
                check_refusal(ValueError)
                config.unlink()
                config.write_bytes(original)
            response = client.delete(url)
            self.assertEqual(200, response.status_code, response.text)
            self.assertFalse(adapter.exists())
            self.assertEqual([], json.loads(manifest.read_bytes()))

    def test_library_lock_open_errors_match_on_lora_delete_and_save(self):
        with lora_client() as (root, client, manifest):
            library = root / 'library.json'
            before = library.read_bytes(), manifest.read_bytes()
            for code in (errno.EACCES, errno.EROFS, errno.EIO, errno.ETIMEDOUT, errno.ENOSPC):
                def fail_open(path, *args, code=code, **kwargs):
                    if path == str(library) + '.lock':
                        raise OSError(code, 'private', path)
                    return open(path, *args, **kwargs)

                with patch.object(utils, 'open', fail_open, create=True):
                    for response in (client.delete('/api/lora/models/demo'),
                                     client.post('/api/voice_library/save', json={'cast': 'series', 'characters': ['Hero']})):
                        with self.subTest(code=code, route=response.request.url.path):
                            if code == errno.ENOSPC:
                                self.assertEqual(507, response.status_code, response.text)
                                self.assertEqual('error.voice.disk_full', response.json()['message_key'])
                            else:
                                self.assertEqual(503, response.status_code, response.text)
                                self.assertEqual(LIBRARY_UNAVAILABLE, response.json())
                            self.assertEqual(before, (library.read_bytes(), manifest.read_bytes()))
                            self.assertNotIn('lora_training', core._task_claims)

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
            for target, error in [('open', PermissionError(errno.EACCES, 'private', voices.SCRIPT_PATH)),
                                  ('get_book_snapshot', OSError(errno.EACCES, 'private', str(book.root / 'secret.json'))),
                                  ('get_book_snapshot', json.JSONDecodeError('private', '', 0)),
                                  ('get_book_snapshot', ValueError('private'))]:
                import rudeus_voice_common
                patcher = (patch.object(rudeus_voice_common, target, side_effect=error, create=True) if target == 'open'
                           else patch_family(VOICE_ROUTE_MODULES, target, side_effect=error))
                with self.subTest(target=target, error=type(error)), patcher:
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


class BookFaultRouteTests(unittest.TestCase):
    def assert_fault(self, operation, status, detail):
        with self.assertRaises(HTTPException) as raised:
            operation()
        error = raised.exception
        self.assertEqual((status, detail), (error.status_code, error.detail))
        self.assertIsInstance(error, core.AppError)
        if detail == books.BOOK_STATE_BUSY_DETAIL:
            self.assertEqual(books.BOOK_STATE_BUSY_KEY, error.message_key)
        else:
            self.assertEqual('safety.generation.book_recovery_detail', error.message_key)
            self.assertEqual({'detail': detail}, error.message_values)

    def test_editor_selection(self):
        with patch('script_selection_binding.require_published_selection',
                   side_effect=PermissionError('private')):
            self.assert_fault(editor._ensure_editor_selection, 409, books.BOOK_STORAGE_FAILURE_DETAIL)

    def test_chunk_edit(self):
        for fault, status, detail in ((books.BookTransactionError, 500, books.BookTransactionError.DETAIL),
                                      (RecursionError, 409, books.BOOK_STORAGE_FAILURE_DETAIL)):
            with self.subTest(fault=fault), patch_family(get_editor_family(), 'ensure_book_state', side_effect=fault('private')):
                self.assert_fault(lambda: editor._apply_chunk_edit(self.fail), status, detail)

    def test_markup_preview(self):
        request = editor.NarrationMarkupSelection(expected_book_token='0' * 64, expected_uid='chunk')
        for fault, status, detail in ((TimeoutError, 409, books.BOOK_STATE_BUSY_DETAIL),
                                      (RecursionError, 409, books.BOOK_STORAGE_FAILURE_DETAIL)):
            with self.subTest(fault=fault), patch(
                    'narration_markup_edit.get_saved_narration_markup_preview', side_effect=fault('private')):
                self.assert_fault(lambda: asyncio.run(editor.preview_narration_markup(0, request)),
                                  status, detail)

    def test_idle_audio_cancel(self):
        for fault, status, detail in ((TimeoutError, 409, books.BOOK_STATE_BUSY_DETAIL),
                                      (RecursionError, 409, books.BOOK_STORAGE_FAILURE_DETAIL)):
            with self.subTest(fault=fault), patch_family(get_editor_family(), 'process_state', {}), \
                    patch_family(get_editor_family(), 'ensure_startup_recovery', side_effect=fault('private')):
                self.assert_fault(editor._apply_audio_cancel, status, detail)

    def test_saved_mutation_admission(self):
        def admit():
            with scripts_library._saved_mutation_admission():
                self.fail('admitted a damaged journal')

        for fault, status, detail in ((books.BookTransactionError, 500, books.BookTransactionError.DETAIL),
                                      (RecursionError, 409, books.BOOK_STORAGE_FAILURE_DETAIL)):
            with self.subTest(fault=fault), patch.object(
                    scripts_library, 'ensure_book_state', side_effect=fault('private')):
                self.assert_fault(admit, status, detail)

    def test_saved_publication_preserves_wrapped_exchange_fault(self):
        refusal = ValueError('rollback')
        refusal.__cause__ = books.BookExchangeDiverged('private')
        self.assert_fault(lambda: scripts_library._raise_publication_book_fault(refusal),
                          409, books.BOOK_EXCHANGE_DIVERGED_DETAIL)

    def test_speaker_review_dispatch(self):
        with patch.object(speaker_review, '_options', side_effect=books.BookJournalMigrationRequired('private')):
            self.assert_fault(lambda: asyncio.run(speaker_review.options()),
                              409, books.BOOK_JOURNAL_MIGRATION_DETAIL)
