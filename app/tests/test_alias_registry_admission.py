"""Alias saves fail closed on pending recovery and take task admission first."""
import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import alias_registry_apply
import book_state_transaction as books
import core
from routers import script
from tests.test_support import get_deep_json_array
from utils import atomic_json_write, file_lock
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


class AliasRegistryAdmissionTests(unittest.TestCase):
    @contextlib.contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aliases = root / 'character_aliases.json'
            atomic_json_write({'EXISTING': 'ROOT'}, aliases)
            atomic_json_write({'input_file_path': 'book.txt'}, root / 'state.json')
            app = FastAPI()
            app.include_router(script.router)
            patches = [
                patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp),
                patch_family(SCRIPT_ROUTER_FAMILY, 'CHARACTER_ALIASES_PATH', str(aliases)),
                patch.object(core, 'DATA_DIR', tmp),
                patch.object(core, 'process_state', {}),
                patch.object(core, '_task_claims', {}),
                patch.object(core, '_gpu_leases', {}),
            ]
            for item in patches:
                item.__enter__()
            try:
                with TestClient(app) as client:
                    yield root, aliases, client
            finally:
                for item in reversed(patches):
                    item.__exit__(None, None, None)

    def _leave_journal(self, root):
        class Crash(BaseException):
            pass

        def crash(*args, **kwargs):
            raise Crash()

        with patch.object(books, '_validate_staged_replacement', side_effect=crash), \
             patch.object(books, '_retire_unpublished_journal', side_effect=crash), \
             self.assertRaises(Crash):
            with books.ensure_book_state(root):
                books.apply_book_state_locked(
                    str(root), {'state.json': b'{"input_file_path": "book.txt"}'}, [])
        journal = root / books.JOURNAL
        self.assertTrue(journal.exists())
        return journal

    def test_editor_returns_flat_aliases_while_busy_or_awaiting_recovery(self):
        with self.fixture() as (root, aliases, client):
            editor = '/api/character_aliases?include_reasons=true'
            expected = {'aliases': {'EXISTING': 'ROOT'}, 'discovered_aliases': []}
            with books.ensure_book_state(root), patch_family(
                    SCRIPT_ROUTER_FAMILY, 'ensure_book_state', wraps=books.ensure_book_state) as admission:
                response = client.get(editor)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(expected, response.json())
                self.assertEqual(0, admission.call_args.kwargs['timeout'])
            with file_lock(str(aliases)), patch_family(SCRIPT_ROUTER_FAMILY, 'file_lock', wraps=file_lock) as registry:
                response = client.get(editor)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(expected, response.json())
                registry.assert_called_once_with(str(aliases), timeout=0)
            journal = self._leave_journal(root)
            before = journal.read_bytes()
            self.assertEqual(expected, client.get(editor).json())
            self.assertEqual(before, journal.read_bytes())

    def test_nickname_worker_saves_pairs_without_recovering_a_pending_journal(self):
        from tests.test_task_log_redaction import NicknameLineTests
        with self.fixture() as (root, aliases, _):
            book = root / 'annotated_script.json'
            atomic_json_write([{'speaker': 'QUILL', 'text': 'Hello.'}], book)
            journal = self._leave_journal(root)
            before = journal.read_bytes()
            NicknameLineTests().run_main(root, book, aliases, found=(
                {'QV': 'QUILL', 'EXISTING': 'QUILL'}, {'QV': 'A nickname.'}))
            self.assertTrue(journal.exists())
            self.assertEqual(before, journal.read_bytes())
            self.assertEqual({'EXISTING': 'ROOT', 'QV': 'QUILL'}, json.loads(aliases.read_text()))
            self.assertFalse(aliases.with_suffix('.reasons.json').exists())

    def test_alias_edit_survives_a_failed_prune_without_reviving_old_evidence(self):
        with self.fixture() as (root, aliases, client):
            original = json.loads(aliases.read_text())
            companion = aliases.with_suffix('.reasons.json')
            atomic_json_write({'EXISTING': {'book': 'book', 'canonical': 'ROOT',
                                            'evidence': 'Old clue'}}, companion)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'save_alias_reasons', side_effect=OSError('read only')):
                response = client.post('/api/character_aliases', json={'EXISTING': 'OTHER'})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual({'EXISTING': 'OTHER'}, json.loads(aliases.read_text()))
            self.assertEqual(200, client.post('/api/character_aliases', json=original).status_code)
            self.assertEqual({}, json.loads(companion.read_text()))

    def test_interrupted_alias_edit_prunes_before_the_registry_changes(self):
        with self.fixture() as (root, aliases, client):
            companion = aliases.with_suffix('.reasons.json')
            atomic_json_write({'EXISTING': {'book': 'book', 'canonical': 'ROOT',
                                            'evidence': 'Old clue'}}, companion)

            def interrupt_after_write(*args, **kwargs):
                atomic_json_write(*args, **kwargs)
                raise RuntimeError('interrupted')

            with patch_family(SCRIPT_ROUTER_FAMILY, 'atomic_json_write', side_effect=interrupt_after_write), \
                 self.assertRaisesRegex(RuntimeError, 'interrupted'):
                client.post('/api/character_aliases', json={})
            self.assertEqual({}, json.loads(aliases.read_text()))
            self.assertEqual({}, json.loads(companion.read_text()))

    def test_pending_recovery_refuses_alias_save_without_touching_artifacts(self):
        with self.fixture() as (root, aliases, client):
            journal = self._leave_journal(root)
            journal_before = journal.read_bytes()
            aliases_before = aliases.read_bytes()
            response = client.post('/api/character_aliases', json={'BOB': 'ROBERT'})
            self.assertEqual(409, response.status_code, response.text)
            self.assertIn('recovery is required', response.json()['detail'])
            self.assertEqual(aliases_before, aliases.read_bytes())
            self.assertEqual(journal_before, journal.read_bytes())

    def test_save_does_not_prune_reasons_when_either_file_is_too_deep(self):
        nested = get_deep_json_array()
        for damaged in ('aliases', 'reasons'):
            with self.subTest(damaged=damaged), self.fixture() as (_, aliases, client):
                reasons = alias_registry_apply.get_alias_reasons_path(aliases)
                reasons.write_bytes(b'{"Al":{"book":"old","canonical":"Alex","evidence":"original"}}')
                path = aliases if damaged == 'aliases' else reasons
                path.write_bytes(path.read_bytes()[:-1] + b',"extra":' + nested + b'}')
                before = reasons.read_bytes()
                response = client.post('/api/character_aliases', json={'Al': 'Alex'})
                self.assertEqual(200, response.status_code)
                self.assertEqual(before, reasons.read_bytes())

    def test_editor_does_not_show_a_registry_that_is_too_deep_as_empty(self):
        # The page saves the whole map that it was given, so an empty answer would erase the registry.
        with self.fixture() as (_, aliases, client):
            for query in ('', '?include_reasons=true'):
                with self.subTest(query=query):
                    self.assertIn('EXISTING', client.get('/api/character_aliases' + query).text)
            before = b'{"EXISTING":"ROOT","extra":' + get_deep_json_array() + b'}'
            aliases.write_bytes(before)
            for query in ('', '?include_reasons=true'):
                with self.subTest(query=query):
                    response = client.get('/api/character_aliases' + query)
                    self.assertEqual(409, response.status_code)
                    self.assertEqual(before, aliases.read_bytes())

    def test_a_damaged_registry_is_not_shown_as_empty_and_a_save_keeps_a_copy(self):
        # An empty answer here made the next save erase every alias (#4237).
        full = b'{"AL":"ALICE","BOBBY":"BOB","CAZ":"CAROL"}'
        damaged = {'cut off': full[:25], 'empty': b'', 'spaces': b'  \n', 'a list': b'[]', 'null': b'null',
                   'not UTF-8': b'{"AL":"\xff"}', 'two objects': full * 2}
        for label, content in damaged.items():
            with self.subTest(label), self.fixture() as (_, aliases, client):
                reasons = alias_registry_apply.get_alias_reasons_path(aliases)
                reasons.write_bytes(b'{"AL":{"book":"old","canonical":"ALICE","evidence":"original"}}')
                aliases.write_bytes(content)
                before = reasons.read_bytes()
                for query in ('', '?include_reasons=true'):
                    response = client.get('/api/character_aliases' + query)
                    self.assertEqual(409, response.status_code, response.text)
                    self.assertIn('nothing was changed', response.json()['detail'])
                    self.assertNotIn(str(aliases.parent), response.text)
                self.assertEqual(400, client.post('/api/character_aliases', json={'CROWD': 'JOHN'}).status_code)
                self.assertEqual(content, aliases.read_bytes())
                self.assertEqual([], self.get_copies(aliases))
                # A page that read the list before the damage still has it, and its save repairs the file.
                for count, edit in enumerate(({'AL': 'ALICE', 'DAN': 'DANIEL'}, {}), start=1):
                    aliases.write_bytes(content)
                    self.assertEqual(200, client.post('/api/character_aliases', json=edit).status_code)
                    self.assertEqual(edit, json.loads(aliases.read_text()))
                    self.assertEqual([content] * count, self.get_copies(aliases))
                    self.assertEqual(before, reasons.read_bytes())
                self.assertEqual(200, client.post('/api/character_aliases', json={'AL': 'ALICE'}).status_code)
                self.assertEqual([content] * 2, self.get_copies(aliases))  # a file that can be read needs no copy

    def get_copies(self, aliases):
        return [path.read_bytes() for path in aliases.parent.glob(aliases.name + '.damaged-*')]

    def test_a_save_over_a_damaged_registry_is_refused_when_no_copy_can_be_kept(self):
        with self.fixture() as (_, aliases, client):
            aliases.write_bytes(b'{"AL":"ALI')
            with patch('config_settings.shutil.copy2', side_effect=OSError('disk full')):
                response = client.post('/api/character_aliases', json={'DAN': 'DANIEL'})
            self.assertEqual(409, response.status_code)
            self.assertIn('nothing was changed', response.json()['detail'])
            self.assertEqual(b'{"AL":"ALI', aliases.read_bytes())
            self.assertEqual([], self.get_copies(aliases))

    def test_a_save_over_a_registry_with_too_many_levels_keeps_a_copy(self):
        with self.fixture() as (_, aliases, client):
            content = b'{"AL":"ALICE","extra":' + b'[' * 70 + b']' * 70 + b'}'
            aliases.write_bytes(content)
            response = client.get('/api/character_aliases')
            self.assertEqual(409, response.status_code)
            self.assertIn('nothing was changed', response.json()['detail'])
            self.assertEqual(200, client.post('/api/character_aliases', json={'DAN': 'DANIEL'}).status_code)
            self.assertEqual([content], self.get_copies(aliases))

    def test_a_registry_that_cannot_be_opened_is_refused(self):
        with self.fixture() as (_, aliases, client):
            aliases.unlink()
            aliases.mkdir()
            self.assertEqual(409, client.get('/api/character_aliases').status_code)
            self.assertEqual(409, client.post('/api/character_aliases', json={'DAN': 'DANIEL'}).status_code)
            self.assertTrue(aliases.is_dir())

    def test_a_missing_registry_is_empty_and_a_byte_order_mark_is_no_damage(self):
        with self.fixture() as (_, aliases, client):
            aliases.write_bytes(b'\xef\xbb\xbf{"AL":"ALICE"}')  # Notepad can save the file like this
            self.assertEqual({'AL': 'ALICE'}, client.get('/api/character_aliases').json())
            aliases.unlink()
            self.assertEqual({}, client.get('/api/character_aliases').json())
            self.assertEqual({'aliases': {}, 'discovered_aliases': []},
                             client.get('/api/character_aliases?include_reasons=true').json())
            self.assertEqual(200, client.post('/api/character_aliases', json={'DAN': 'DANIEL'}).status_code)
            self.assertEqual({'DAN': 'DANIEL'}, json.loads(aliases.read_text()))

    def test_save_succeeds_after_normal_recovery(self):
        with self.fixture() as (root, aliases, client):
            journal = self._leave_journal(root)
            with books.ensure_book_state(str(root)):
                pass
            self.assertFalse(journal.exists())
            response = client.post('/api/character_aliases', json={'BOB': 'ROBERT'})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual({'BOB': 'ROBERT'}, json.loads(aliases.read_text()))

    def test_foreign_task_claim_refuses_before_book_lock(self):
        with self.fixture() as (root, aliases, client):
            before = aliases.read_bytes()
            with patch.object(core, 'acquire_task_lease',
                              side_effect=RuntimeError('foreign worker owns task')), \
                 patch.object(alias_registry_apply, 'ensure_book_state') as book_guard:
                response = client.post('/api/character_aliases', json={'BOB': 'ROBERT'})
            self.assertEqual(409, response.status_code, response.text)
            self.assertIn('Another app worker owns a model task', response.json()['detail'])
            book_guard.assert_not_called()
            self.assertEqual(before, aliases.read_bytes())

    def test_busy_book_file_lock_is_translated_without_writing(self):
        with self.fixture() as (root, aliases, client):
            before = aliases.read_bytes()
            with file_lock(str(root / 'annotated_script.json'), timeout=5):
                response = client.post('/api/character_aliases', json={'BOB': 'ROBERT'})
            self.assertEqual(409, response.status_code, response.text)
            self.assertIn('busy', response.json()['detail'])
            self.assertEqual(before, aliases.read_bytes())
