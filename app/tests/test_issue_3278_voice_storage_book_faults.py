"""Book faults must reach voice callers before their input validation handlers."""
import errno
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
from routers import project_scope, script, scripts_library, voices
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from voice_storage import translate_book_storage_errors, translate_voice_storage_errors


RECOVERY_KEY = 'safety.generation.book_recovery_detail'


class VoiceStorageBookFaultTests(unittest.TestCase):
    def test_save_reports_journal_damage_and_preserves_both_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / 'voice_config.json'
            journal = root / books.JOURNAL
            active = root / 'annotated_script.json'
            active.write_bytes(b'[{"speaker":"ALICE","text":"Synthetic line."}]')
            config.write_bytes(b'{"ALICE":{"voice":"Ryan","seed":"1"}}\n')
            api = FastAPI()
            api.include_router(voices.router)
            api.add_exception_handler(core.AppError, core.handle_app_error)
            from tests.refactor_patch_helpers import patch_family
            from tests.voice_route_family import VOICE_ROUTE_MODULES
            with patch_family(VOICE_ROUTE_MODULES, 'SCRIPT_PATH', str(active)), \
                    patch_family(VOICE_ROUTE_MODULES, 'VOICE_CONFIG_PATH', str(config)), \
                    TestClient(api) as client:
                snapshot = client.get('/api/voice_config/snapshot')
                self.assertEqual(200, snapshot.status_code, snapshot.text)
                params = {key: snapshot.json()[key] for key in ('revision', 'book_token')}
                before = config.read_bytes()
                journal.write_bytes(b'{broken\n')
                response = client.post('/api/save_voice_config', params=params, json={})
                self.assertEqual(before, config.read_bytes())
                self.assertEqual(b'{broken\n', journal.read_bytes())
                self.assertEqual(500, response.status_code, response.text)
                detail = books.BookTransactionError.DETAIL
                self.assertEqual({'detail': detail, 'message_key': RECOVERY_KEY,
                                  'message_values': {'detail': detail}}, response.json())
                journal.unlink()
                clean = client.post('/api/save_voice_config', params=params, json={})
                self.assertEqual(200, clean.status_code, clean.text)
                self.assertEqual({'status': 'saved'}, clean.json())

    def test_script_and_scope_routes_keep_migration_actionable(self):
        api = FastAPI()
        api.add_exception_handler(core.AppError, core.handle_app_error)
        for module in (scripts_library, script, project_scope):
            api.include_router(module.router)
        with TestClient(api, raise_server_exceptions=False) as client:
            for module, target, url, body in (
                    (scripts_library, '_save_script_sync', '/api/scripts/save', {'name': 'sample'}),
                    (script, '_snapshot_script_sync', '/api/generate_script/snapshot', {'name': 'sample'}),
                    (project_scope, 'ensure_scope_admission', '/api/project/scope/preview', {'start_entry': 1})):
                fault = books.BookJournalMigrationRequired('private')
                patcher = (patch_family(SCRIPT_ROUTER_FAMILY, target, side_effect=fault)
                           if module is script else patch.object(module, target, side_effect=fault))
                with self.subTest(url=url), patcher:
                    response = client.post(url, json=body)
                    self.assertEqual(409, response.status_code, response.text)
                    detail = books.BOOK_JOURNAL_MIGRATION_DETAIL
                    self.assertEqual({'detail': detail, 'message_key': RECOVERY_KEY,
                                      'message_values': {'detail': detail}}, response.json())

    def test_book_outcomes_match_the_shared_mapper(self):
        uncertain = books.BookJournalPublicationUncertain('private')
        uncertain.__cause__ = OSError(errno.ENOSPC, 'disk full')
        wrapped = OSError(errno.EIO, 'wrapped')
        wrapped.__cause__ = OSError(errno.ENOSPC, 'disk full')
        windows = OSError('private')
        windows.winerror = 112
        for error in (books.BookTransactionError('private'), books.BookJournalMigrationRequired('private'),
                      uncertain, books.BookExchangeParked('private'), books.BookExchangeDiverged('private'),
                      TimeoutError('busy'), OSError(errno.ENOSPC, 'full'), wrapped, windows):
            with self.subTest(error=error):
                expected = books.get_book_fault_response(error)
                with self.assertRaises((core.AppError, ValueError, OSError)) as caught:
                    with translate_voice_storage_errors(book=True):
                        raise error
                actual = caught.exception
                self.assertIsInstance(actual, core.AppError)
                self.assertIs(error, actual.__cause__)
                self.assertEqual(expected.status_code, actual.status_code)
                self.assertEqual(expected.detail, actual.detail)
                self.assertEqual(expected.key or RECOVERY_KEY, actual.message_key)
                self.assertEqual({} if expected.key else {'detail': expected.detail}, actual.message_values)

    def test_mixed_scopes_keep_caller_errors_and_non_book_modes(self):
        for options in ({'book': True}, {'library': True}, {}):
            errors = [ValueError('bad input'), PermissionError(errno.EACCES, 'private'), RecursionError(),
                      HTTPException(422, 'invalid'), core.AppError(503, 'unavailable', key='error.voice.library_unavailable')]
            if not options.get('book'):
                errors.append(books.BookTransactionError('private'))
            for error in errors:
                with self.subTest(options=options, error=error):
                    with self.assertRaises((ValueError, OSError, RecursionError, HTTPException)) as caught:
                        with translate_voice_storage_errors(**options):
                            raise error
                    self.assertIs(error, caught.exception)
            busy = ('error.book.busy' if options.get('book') else
                    'error.voice.library_busy' if options.get('library') else 'error.voice.design.busy')
            for error, status, key in ((TimeoutError(), 409, busy),
                                       (OSError(errno.ENOSPC, 'full'), 507, 'error.voice.disk_full')):
                with self.subTest(options=options, error=error):
                    with self.assertRaises(core.AppError) as caught:
                        with translate_voice_storage_errors(**options):
                            raise error
                    self.assertEqual((status, key), (caught.exception.status_code, caught.exception.message_key))

    def test_book_only_admission_maps_generic_storage_errors(self):
        for error in (OSError(errno.EIO, 'private'), RecursionError()):
            with self.subTest(error=error):
                with self.assertRaises(core.AppError) as caught:
                    with translate_book_storage_errors():
                        raise error
                self.assertEqual(409, caught.exception.status_code)
                self.assertEqual(RECOVERY_KEY, caught.exception.message_key)
                self.assertEqual(books.BOOK_STORAGE_FAILURE_DETAIL, caught.exception.detail)
