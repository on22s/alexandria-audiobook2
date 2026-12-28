"""The routes behind the separate advanced persona parts (#4307)."""

from contextlib import ExitStack, contextmanager
import copy
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

import app as app_module
from book_state_transaction import get_book_snapshot, get_book_snapshot_token
import core
import elinalise_persona_parts
from elinalise_persona_parts import PERSONA_STAGES, PersonaSteps
from perugius_http_errors import AppError, handle_app_error
from routers import voices
import rudeus_voice_common
from speaker_traits import get_persona_state_targets
from tests.persona_parts_fixture import PersonaBook
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES


class PersonaPartRouteTests(unittest.TestCase):
    @contextmanager
    def get_client(self, *stages, voice_cards=None, script=None):
        """The voice routes over a book in which these parts have already run."""
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            book = PersonaBook(folder, voices=voice_cards, script=script)
            for stage in stages:
                code, log = book.run(stage)
                self.assertEqual(0, code, log)
            state = copy.deepcopy(core.process_state)
            for entry in state.values():
                entry['running'] = False
            manager = SimpleNamespace(engine=None, chunks_path='', ensure_idle_local_models_released=lambda: True)
            for name, value in (('SCRIPT_PATH', str(book.root / 'annotated_script.json')),
                                ('VOICE_CONFIG_PATH', str(book.voices_path)), ('project_manager', manager)):
                stack.enter_context(patch_family(VOICE_ROUTE_MODULES, name, value))
            for module in (core, voices):
                stack.enter_context(patch.object(module, 'process_state', state))
            for name, value in (('DATA_DIR', str(book.root)), ('project_manager', manager), ('_task_claims', {}), ('_gpu_leases', {})):
                stack.enter_context(patch.object(core, name, value))
            stack.enter_context(patch.object(core, 'acquire_gpu_lock', return_value=None))
            stack.enter_context(patch.object(core, 'llm_is_on_this_gpu', return_value=True))
            application = FastAPI()
            application.add_exception_handler(
                RequestValidationError, app_module.app.exception_handlers[RequestValidationError])
            application.add_exception_handler(AppError, handle_app_error)
            application.include_router(voices.router)
            try:
                with TestClient(application) as client:
                    yield client, book, state['persona']
            finally:
                for task_name, owner in list(core._task_claims.items()):
                    core.release_gpu_task_claim(task_name, owner['id'])

    def start(self, client, **body):
        with patch.object(voices, 'run_process') as run:
            response = client.post('/api/generate_personas', json=body)
        return response, run.call_args.args[0] if run.called else None

    def test_every_stage_reaches_the_command_and_the_status(self):
        with self.get_client('personas', 'descriptions') as (client, _book, state):
            for stage in ('personas', 'descriptions', 'voices'):
                with self.subTest(stage):
                    response, command = self.start(client, advanced=True, stage=stage, new_only=True)
                    self.assertEqual((200, {'status': 'started', 'advanced': True}), (response.status_code, response.json()))
                    self.assertEqual([stage], command[command.index('--stage') + 1:][:1])
                    self.assertIn('--advanced', command)
                    self.assertIn('--new-only', command)
                    self.assertEqual(stage, state['stage'])
                    # Part 3 uses no LLM, so no open question of an earlier LLM call belongs to it.
                    self.assertIs(stage != 'voices', state['accepts_manual_requests'])

    def test_the_full_run_keeps_its_old_command(self):
        expected = [sys.executable, '-u', 'generate_personas.py', '--context-lines', '8', '--advanced', '--batch-size', '40']
        with self.get_client() as (client, _book, state):
            for body in ({'advanced': True}, {'advanced': True, 'stage': 'all'}):
                response, command = self.start(client, **body)
                self.assertEqual((200, expected), (response.status_code, command), response.text)
                self.assertEqual(('all', True), (state['stage'], state['accepts_manual_requests']))
            response, command = self.start(client)
            self.assertEqual((200, expected[:5]), (response.status_code, command), response.text)

    def test_a_state_can_run_one_part(self):
        with self.get_client() as (client, book, _state):
            token = get_book_snapshot_token(get_book_snapshot(str(book.root)))
            version = get_persona_state_targets(book.script)['ARTHUR'][0]['version_id']
            response, command = self.start(client, speaker='ARTHUR', state_version=version, book_token=token, stage='personas')
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(['--stage', 'personas'], command[-2:])
            self.assertIn(version, command)

    def test_a_wrong_stage_or_an_option_that_does_not_fit_starts_nothing(self):
        with self.get_client('personas', 'descriptions') as (client, _book, state):
            for body in ({'stage': 'everything'}, {'stage': ''}, {'stage': None}, {'stage': 'personas', 'advanced': False},
                         {'stage': 'voices', 'age_group': 'teen'},
                         {'stage': 'voices', 'speaker': 'BETH', 'ref_text': 'Beth answers in the teen part, line 0.'}):
                with self.subTest(body):
                    response, command = self.start(client, **{'advanced': True, **body})
                    self.assertEqual((422, None), (response.status_code, command), response.text)
                    if body['stage'] in PERSONA_STAGES:
                        self.assertIn('A separate persona part needs the advanced option', response.json()['detail'])
                        self.assertEqual('error.voice.persona_part_needs_advanced', response.json()['message_key'])
            self.assertNotIn('stage', state)
            self.assertFalse(state['running'])

    def test_a_part_without_its_input_is_refused_before_it_takes_the_gpu(self):
        needs = {'descriptions': ('error.voice.persona_part_needs_personas', '"1. Personas"'),
                 'voices': ('error.voice.persona_part_needs_descriptions', '"2. Voice descriptions"')}
        for stages, refused in (((), ('descriptions', 'voices')), (('personas',), ('voices',))):
            with self.get_client(*stages) as (client, _book, state):
                for stage in refused:
                    with self.subTest(stages=stages, stage=stage):
                        response, command = self.start(client, advanced=True, stage=stage)
                        self.assertEqual((409, None), (response.status_code, command), response.text)
                        self.assertIn(needs[stage][1], response.json()['detail'])
                        self.assertEqual(needs[stage][0], response.json()['message_key'])
                        self.assertEqual({}, core._task_claims)
                        self.assertFalse(state['running'])
                response, command = self.start(client, advanced=True, stage='personas')
                self.assertEqual(200, response.status_code, response.text)

    def test_the_run_and_not_the_route_judges_a_part_with_some_input(self):
        with self.get_client() as (client, book, _state):
            self.assertEqual(0, book.run('personas', '--speaker', 'BETH')[0])
            self.assertEqual(200, self.start(client, advanced=True, stage='descriptions')[0].status_code)
            self.assertEqual(409, self.start(client, advanced=True, stage='descriptions', speaker='CARL')[0].status_code)

    def test_a_scope_without_characters_is_left_to_the_run(self):
        card = {'type': 'clone', 'ref_audio': 'clone_voices/one.wav', 'ref_text': 'My own recording.', 'seed': '7'}
        with self.get_client(voice_cards={'DOT': card}, script=[{'speaker': 'DOT', 'text': 'Dot says one line.'}]) as (client, book, _state):
            self.assertEqual(200, self.start(client, advanced=True, stage='voices', new_only=True)[0].status_code)
            code, log = book.run('voices', '--new-only')
            self.assertEqual(0, code)
            self.assertIn('No speakers to process.', log)

    def test_the_list_shows_what_each_part_saved(self):
        with self.get_client() as (client, book, _state):
            self.assertEqual([], client.get('/api/persona/steps').json()['characters'])
            self.assertEqual(0, book.run('personas')[0])
            saved = client.get('/api/persona/steps').json()
            self.assertEqual(get_book_snapshot_token(get_book_snapshot(str(book.root))), saved['book_token'])
            self.assertEqual(['ARTHUR', 'ARTHUR', 'NARRATOR', 'BETH', 'CARL'], [row['speaker'] for row in saved['characters']])
            first, *_rest, last = saved['characters']
            self.assertEqual({'gender': 'male', 'age_group': 'teen', 'state_number': 1}, first['state'])
            self.assertEqual(get_persona_state_targets(book.script)['ARTHUR'][0]['version_id'], first['version_id'])
            self.assertEqual({'speaker': 'CARL', 'version_id': None, 'state': None, 'description': '', 'ref_text': '', 'outdated': False,
                              'traits': {'personality': ['carl is patient'], 'voice_clues': ['carl speaks softly'], 'features': []}}, last)
            self.assertEqual(0, book.run('descriptions')[0])
            last = client.get('/api/persona/steps').json()['characters'][-1]
            self.assertEqual('A soft voice for "Carl speaks only once in this book."', last['description'])
            self.assertEqual('Carl speaks only once in this book.', last['ref_text'])
            book.write_script([*book.script, {'speaker': 'DOT', 'text': 'Dot is new here.'}])
            rows = client.get('/api/persona/steps').json()['characters']
            self.assertEqual([('NARRATOR', True), ('BETH', True), ('CARL', True)],
                             [(row['speaker'], row['outdated']) for row in rows if row['version_id'] is None])

    def test_the_list_of_a_book_without_a_usable_script_is_empty(self):
        with self.get_client('personas') as (client, book, _state):
            script = book.root / 'annotated_script.json'
            for content in ('{broken', '{}', '5'):
                script.write_text(content, encoding='utf-8')
                response = client.get('/api/persona/steps')
                self.assertEqual((200, []), (response.status_code, response.json()['characters']))
            script.unlink()
            self.assertEqual([], client.get('/api/persona/steps').json()['characters'])

    def test_an_edited_description_is_saved_for_one_character_or_state(self):
        with self.get_client('personas', 'descriptions') as (client, book, _state):
            voices_before = book.voices_path.read_bytes()
            token = client.get('/api/persona/steps').json()['book_token']
            version = get_persona_state_targets(book.script)['ARTHUR'][1]['version_id']
            for speaker, version_id in (('BETH', None), ('ARTHUR', version)):
                response = client.post('/api/persona/steps', json={
                    'speaker': speaker, 'version_id': version_id, 'book_token': token, 'description': f'  My text for {speaker}. '})
                self.assertEqual((200, {'status': 'saved', 'speaker': speaker, 'version_id': version_id}),
                                 (response.status_code, response.json()))
            texts = {(row['speaker'], row['version_id']): row['description'] for row in client.get('/api/persona/steps').json()['characters']}
            self.assertEqual(('My text for BETH.', 'My text for ARTHUR.'), (texts['BETH', None], texts['ARTHUR', version]))
            self.assertEqual(2, len([text for text in texts.values() if text.startswith('My text')]))
            self.assertEqual(voices_before, book.voices_path.read_bytes())

    def test_a_description_that_cannot_be_used_is_refused(self):
        with self.get_client('personas') as (client, book, state):
            before = book.get_steps_path().read_bytes()
            token = client.get('/api/persona/steps').json()['book_token']
            good = {'speaker': 'BETH', 'book_token': token, 'description': 'A clear voice.'}
            for change in ({'description': ''}, {'description': ' \n '}, {'description': 'x' * 4001}, {'description': 'a\u202eb'},
                           {'description': None}, {'speaker': ''}, {'book_token': None}, {'book_token': 'short'}):
                with self.subTest(change):
                    self.assertEqual(422, client.post('/api/persona/steps', json={**good, **change}).status_code)
            response = client.post('/api/persona/steps', content=json.dumps({**good, 'description': 'lone \ud800'}),
                                   headers={'Content-Type': 'application/json'})
            self.assertEqual(422, response.status_code)
            for change, detail in (({'speaker': 'NOBODY'}, 'saved persona'), ({'speaker': 'ARTHUR'}, 'saved persona'),
                                   ({'version_id': 'state_' + '0' * 24}, 'Character state changed'),
                                   ({'book_token': '0' * 64}, 'Active book changed')):
                with self.subTest(change):
                    response = client.post('/api/persona/steps', json={**good, **change})
                    self.assertEqual(409, response.status_code)
                    self.assertIn(detail, response.json()['detail'])
            state['running'] = True
            response = client.post('/api/persona/steps', json=good)
            self.assertEqual(409, response.status_code)
            self.assertIn('A persona task is running', response.json()['detail'])
            self.assertEqual(before, book.get_steps_path().read_bytes())
            state['running'] = False
            self.assertEqual(200, client.post('/api/persona/steps', json={**good, 'description': 'x' * 4000}).status_code)

    def test_manual_recovery_reports_a_full_run(self):
        with self.get_client() as (client, _book, state), patch.object(voices, 'run_process') as run:
            state['stage'] = 'descriptions'
            response = client.post('/api/persona/recover', json={
                'speaker': 'BETH', 'resume': True, 'persona_json': json.dumps({'description': 'Calm.', 'ref_text': 'Hello there.'})})
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(run.called)
            self.assertEqual('all', state['stage'])

    def test_deep_json_and_unsafe_refs_in_steps_file_never_return_500(self):
        with self.get_client('personas', 'descriptions') as (client, book, _state):
            token = client.get('/api/persona/steps').json()['book_token']
            deep = '{"characters": ' + '[' * 5000 + ']' * 5000 + '}'
            book.get_steps_path().write_text(deep, encoding='utf-8')
            self.assertEqual(409, client.get('/api/persona/steps').status_code)
            self.assertEqual(409, client.post('/api/persona/steps', json={
                'speaker': 'BETH', 'book_token': token, 'description': 'Calm.'}).status_code)
            for stage in ('descriptions', 'voices'):
                response, command = self.start(client, advanced=True, stage=stage)
                self.assertEqual((409, None), (response.status_code, command))
            self.assertEqual(deep, book.get_steps_path().read_text(encoding='utf-8'))

            rel_self = book.get_steps_path().relative_to(book.root).as_posix()
            for bad_ref in ('a\x00b', 'a\ud800b', rel_self):
                book.get_steps_path().write_text(json.dumps({
                    'version': 1,
                    'characters': {'BETH': {'': {'persona_ref': bad_ref, 'persona_state': None, 'script_sha256': 'x'}}},
                }), encoding='utf-8')
                listed = client.get('/api/persona/steps')
                self.assertEqual((200, []), (listed.status_code, listed.json()['characters']))
                self.assertEqual(409, client.post('/api/persona/steps', json={
                    'speaker': 'BETH', 'book_token': token, 'description': 'Calm.'}).status_code)
                response, command = self.start(client, advanced=True, stage='descriptions')
                self.assertEqual((409, None), (response.status_code, command))

    def test_save_description_revalidates_inside_the_file_lock(self):
        with self.get_client('personas') as (client, book, _state):
            token = client.get('/api/persona/steps').json()['book_token']
            book.get_steps_path().write_text(json.dumps({'version': 1, 'characters': {'BETH': {'': 5}}}), encoding='utf-8')
            response = client.post('/api/persona/steps', json={
                'speaker': 'BETH', 'book_token': token, 'description': 'Calm.'})
            self.assertEqual(409, response.status_code)
            self.assertIn('saved persona', response.json()['detail'])

    def test_a_record_that_changes_just_before_the_lock_is_not_written(self):
        with self.get_client('personas') as (client, book, _state):
            token = client.get('/api/persona/steps').json()['book_token']
            saved, characters = book.get_steps_path().read_text(encoding='utf-8'), book.get_saved_steps()
            lock = elinalise_persona_parts.file_lock
            @contextmanager
            def change_then_lock(path):
                book.get_steps_path().write_text(changed, encoding='utf-8')
                with lock(path):
                    yield
            for name, records in (('gone', {}), ('damaged', {'': 5}),
                                  ('of a state', {'': {**characters['BETH'][''], 'persona_state': {'version_id': 'other'}}})):
                changed = json.dumps({'version': 1, 'characters': {**characters, 'BETH': records}})
                book.get_steps_path().write_text(saved, encoding='utf-8')
                with self.subTest(name), patch.object(elinalise_persona_parts, 'file_lock', change_then_lock):
                    response = client.post('/api/persona/steps', json={
                        'speaker': 'BETH', 'book_token': token, 'description': 'Calm.'})
                    self.assertEqual((409, 'error.voice.persona_part_needs_personas'),
                                     (response.status_code, response.json()['message_key']))
                    self.assertEqual(changed, book.get_steps_path().read_text(encoding='utf-8'))

    def test_the_list_is_read_while_the_book_is_locked(self):
        with self.get_client('personas') as (client, _book, _state):
            lock, get_traits, held, seen = rudeus_voice_common.ensure_book_state, PersonaSteps.get_traits, [], []
            @contextmanager
            def note_lock(*args, **options):
                with lock(*args, **options) as value:
                    held.append(True)
                    yield value
                held.clear()
            def note_read(steps, record):
                seen.append(bool(held))
                return get_traits(steps, record)
            with patch.object(rudeus_voice_common, 'ensure_book_state', note_lock), \
                    patch.object(PersonaSteps, 'get_traits', note_read):
                self.assertEqual(200, client.get('/api/persona/steps').status_code)
            self.assertEqual([True] * 5, seen)

    def test_stage_rolls_back_when_engine_unload_raises(self):
        for before in ({}, {'stage': 'all'}):
            with self.subTest(before), self.get_client('personas') as (client, _book, state):
                state.update(before)
                voices.project_manager.engine = object()
                with patch.object(voices.gc, 'collect', side_effect=RuntimeError('unload failed')):
                    with self.assertRaises(RuntimeError):
                        client.post('/api/generate_personas', json={'advanced': True, 'stage': 'descriptions'})
                self.assertEqual(before, {key: state[key] for key in ('stage',) if key in state})
                self.assertEqual({}, core._task_claims)


if __name__ == '__main__':
    unittest.main()
