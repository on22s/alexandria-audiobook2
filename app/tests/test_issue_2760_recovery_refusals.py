"""Script recovery after a cancel: Setup changes and reselected uploads (#2760, #2784).

Synthetic text and a stub model only. The end-to-end cases run the real
routes and the real worker: select an upload, generate in Auto with Step 1 at
50000 characters, stop the worker during Step 2, cancel, then change Setup or
select an upload again.

- A Setup change still refuses to resume, under its own message key. The
  message names each changed setting by its Setup label, with the saved value
  first, and the checkpoint is kept.
- Selecting the same upload again, with the same bytes and the same book,
  keeps the book generation, so the run resumes.
- Changed bytes at the same path, another upload and another book still
  refuse, as before.
- Each refusal writes a recovery_refused record that names the field.
"""
import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import book_state_transaction as books
import core
import run_spec_receipt
import three_pass_generate as worker
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from routers import script
from utils import atomic_json_write
import ruijerd_script_recovery_admission
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY

SOURCE = '"Where is he?" said Holmes. "Gone," said Watson. Then the door closed.'
CHANGED_SOURCE = '"Where is he?" said Holmes. "Left," said Watson. Then the door closed.'
OTHER_SOURCE = 'The quiet river moved past the old stone bridge.'
SEGMENTS = [{'type': 'SPOKEN', 'text': 'Where is he?'}, {'type': 'NARRATOR', 'text': 'said Holmes.'},
            {'type': 'SPOKEN', 'text': 'Gone,'},
            {'type': 'NARRATOR', 'text': 'said Watson. Then the door closed.'}]
CLAIM = 'a' * 32
SETUP_KEY = 'safety.generation.recovery_setup_changed'
IDENTITY_KEY = 'safety.generation.recovery_identity_refusal'
SELECTION_DETAIL = ('The source or book selection changed since this generation started; '
                    'the checkpoint was preserved.')


class StoppedWorker(BaseException):
    """The worker process ends here, as a cancel ends it."""


def _reply(payload):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=json.dumps(payload)), finish_reason='stop')], usage=None)


def _client(on_step_2):
    """A stub model: Step 1 gets the true rows, Step 2 gets `on_step_2()`."""
    def create(**kwargs):
        if 'speaker' in json.dumps(kwargs.get('messages', [])).lower():
            return _reply(on_step_2())
        return _reply(SEGMENTS)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _stop_in_step_2():
    raise StoppedWorker()


def _provider_failure():
    raise RuntimeError('deterministic provider failure')


class RecoveryCase(unittest.TestCase):
    """A data root with one upload, run through the real routes."""

    worker_client = staticmethod(lambda: _client(_stop_in_step_2))

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.callback(lambda: __import__('shutil').rmtree(self.root, ignore_errors=True))
        (self.root / 'uploads').mkdir()
        self.upload = self.root / 'uploads' / 'book.txt'
        self.upload.write_text(SOURCE, encoding='utf-8')
        self.config = self.root / 'config.json'
        atomic_json_write({'llm_mode': 'local', 'generation': {'three_pass_chunk_size': 50000},
                           'llm': {'model_name': 'fixture-model', 'context_length': 262144,
                                   'base_url': 'http://localhost:1234/v1',
                                   'retry_initial_delay_seconds': 0}}, self.config)
        self.output = self.root / 'annotated_script.json'
        self.states = {'script': {'running': False, 'logs': [], 'cancel': False}}
        self.scheduled = []

        def reserve(_name, **_kwargs):
            core._task_claims['script'] = {'id': CLAIM, 'phase': 'pending'}
            return CLAIM

        for target, name, value in (
                (script, 'DATA_DIR', str(self.root)), (core, 'DATA_DIR', str(self.root)),
                (script, 'SCRIPT_PATH', str(self.output)), (script, 'CONFIG_PATH', str(self.config)),
                (script, 'UPLOADS_DIR', str(self.root / 'uploads')),
                (script, 'SCRIPTS_DIR', str(self.root / 'scripts')),
                (core, 'API_LOG_DIR', str(self.root)),
                (core, 'process_state', self.states), (script, 'process_state', self.states),
                (core, '_task_claims', {}), (core, '_gpu_leases', {})):
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, value) if target is script else patch.object(target, name, value))
        for target, name, options in (
                (script, 'check_global_gpu_lock', {}),
                (script, 'get_active_reasoning_effort', {'return_value': None}),
                (script, 'reserve_background_task', {'side_effect': reserve}),
                (script, 'register_claimed_background_task',
                 {'side_effect': lambda *args, **kwargs: self.scheduled.append(args)}),
                (core, 'acquire_gpu_lock', {'return_value': None})):
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, name, **options) if target is script else patch.object(target, name, **options))
        stack.enter_context(patch_family(THREE_PASS_FAMILY, 'get_runtime_data_dir', return_value=str(self.root)))
        stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(self.root)}))
        app = FastAPI()
        app.add_exception_handler(core.AppError, core.handle_app_error)
        app.include_router(script.router)
        self.client = stack.enter_context(TestClient(app))
        stack.enter_context(contextlib.redirect_stdout(stack.enter_context(open(os.devnull, 'w'))))
        self.token = self.select('book.txt')
        self.run_worker()

    def select(self, filename):
        response = self.client.post('/api/uploads/select', json={'filename': filename})
        self.assertEqual(200, response.status_code, response.text)
        return response.json()['book_identity_token']

    def run_worker(self):
        response = self.client.post('/api/generate_script', json={})
        self.assertEqual(200, response.status_code, response.text)
        command = self.scheduled.pop()[4]
        with patch.object(sys, 'argv', [command[0]] + list(command[3:])):
            try:
                worker.main(client_factory=lambda *_args: self.worker_client())
            except (StoppedWorker, SystemExit):
                pass
        core._task_claims.pop('script', None)

    def cancel(self):
        """The real cancel route, with the already-stopped worker standing in for the process."""
        self.states['script']['running'] = True
        core._task_claims['script'] = {'id': CLAIM, 'phase': 'started'}
        with patch_family(SCRIPT_ROUTER_FAMILY, '_cancel_task', return_value={'status': 'cancelled'}):
            response = self.client.post('/api/generate_script/cancel', json={})
        self.assertEqual(200, response.status_code, response.text)
        self.states['script']['running'] = False
        core._task_claims.pop('script', None)

    def set_generation(self, **values):
        config = json.loads(self.config.read_text(encoding='utf-8'))
        config['generation'].update(values)
        atomic_json_write(config, self.config)

    def recovery(self):
        return self.client.get('/api/generate_script/recovery')

    def retry(self):
        try:
            return self.client.post('/api/generate_script/retry', json={})
        finally:
            core._task_claims.pop('script', None)

    def generate(self):
        try:
            return self.client.post('/api/generate_script', json={})
        finally:
            core._task_claims.pop('script', None)

    def run_files(self):
        """Every file the run owns, by path: checkpoint, manifest, receipt, state."""
        return {path: path.read_bytes() for path in self.root.rglob('*')
                if path.is_file() and 'logs' not in path.parts and path.suffix != '.log'}

    def refusals(self):
        path = self.root / 'logs' / 'api' / 'diagnostics-latest.log'
        if not path.exists():
            return []
        return [json.loads(line)['run'] for line in path.read_text(encoding='utf-8').splitlines()
                if json.loads(line)['stage'] == 'recovery_refused']

    def clear_refusals(self):
        (self.root / 'logs' / 'api' / 'diagnostics-latest.log').unlink(missing_ok=True)


class CancelledRunTests(RecoveryCase):
    def setUp(self):
        super().setUp()
        self.cancel()
        response = self.recovery()
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual((True, 'incomplete'), (response.json()['recoverable'], response.json()['status']))

    def assert_setup_refusal(self, response, settings):
        self.assertEqual(409, response.status_code, response.text)
        body = response.json()
        self.assertEqual(SETUP_KEY, body['message_key'])
        self.assertEqual({'settings': settings}, body['message_values'])
        self.assertEqual(f'Setup changed after this run started: {settings}. Restore those settings '
                         'to resume, or click Start over. The checkpoint was preserved.', body['detail'])

    def test_a_step_1_change_names_the_setting_and_keeps_the_checkpoint(self):
        before = self.run_files()
        self.set_generation(three_pass_chunk_size=3000)
        changed_config = self.run_files()
        for name, call in (('recovery', self.recovery), ('retry', self.retry),
                           ('generate', self.generate)):
            with self.subTest(route=name):
                self.clear_refusals()
                self.assert_setup_refusal(call(), 'Step 1: text per request (was 50000, now 3000)')
                self.assertEqual([{'refusal': 'setup', 'field': 'receipt.spec.chunk_size',
                                   'expected': 50000, 'found': 3000}], self.refusals())
                self.assertEqual(changed_config, self.run_files())
                self.assertEqual([], self.scheduled)
        self.set_generation(three_pass_chunk_size=50000)
        self.assertEqual(before, self.run_files())
        self.assertEqual(200, self.recovery().status_code)
        self.assertEqual('resuming', self.retry().json()['status'])

    def test_a_step_2_change_names_the_setting(self):
        self.set_generation(three_pass_attribute_target_chars=6000)
        self.assert_setup_refusal(self.recovery(), 'Step 2: text per request (was 0, now 6000)')
        self.assertEqual([{'refusal': 'setup', 'field': 'receipt.spec.attribution.attribute_target_chars',
                           'expected': 0, 'found': 6000}], self.refusals())
        self.assert_setup_refusal(self.retry(), 'Step 2: text per request (was 0, now 6000)')

    def test_two_changes_are_both_named(self):
        self.set_generation(three_pass_chunk_size=3000, three_pass_attribute_target_chars=6000)
        self.assert_setup_refusal(self.recovery(), 'Step 1: text per request (was 50000, now 3000); '
                                                   'Step 2: text per request (was 0, now 6000)')

    def test_reselecting_the_same_upload_resumes(self):
        before = self.run_files()
        token = self.select('book.txt')
        response = self.recovery()
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual((True, 'incomplete'), (response.json()['recoverable'], response.json()['status']))
        self.assertEqual(self.token, token)
        self.assertEqual(before, self.run_files())
        response = self.retry()
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual('resuming', response.json()['status'])
        self.assertEqual([], self.refusals())

    def test_changed_bytes_at_the_same_path_still_refuse(self):
        self.upload.write_text(CHANGED_SOURCE, encoding='utf-8')
        self.assertNotEqual(self.token, self.select('book.txt'))
        response = self.recovery()
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual(IDENTITY_KEY, response.json()['message_key'])
        self.assertEqual([{'refusal': 'identity', 'field': 'prepared_source.read'}],
                         [{key: record[key] for key in ('refusal', 'field')} for record in self.refusals()])
        self.clear_refusals()
        response = self.retry()
        self.assertEqual((409, SELECTION_DETAIL), (response.status_code, response.json()['detail']))
        self.assertEqual(['selection.book_token'], [record['field'] for record in self.refusals()])
        self.assertEqual([], self.scheduled)

    def test_identical_bytes_at_another_upload_path_cannot_resume(self):
        (self.root / 'uploads' / 'copy.txt').write_bytes(self.upload.read_bytes())
        self.assertNotEqual(self.token, self.select('copy.txt'))
        before = self.run_files()
        response = self.retry()
        self.assertEqual((409, SELECTION_DETAIL), (response.status_code, response.json()['detail']))
        self.assertEqual([], self.scheduled)
        self.assertEqual(before, self.run_files())

    def upload_and_get_confirmation(self):
        response = self.client.post('/api/upload', files={'file': ('other.txt', OTHER_SOURCE, 'text/plain')})
        self.assertEqual(200, response.status_code, response.text)
        token = response.json()['book_identity_token']
        self.assertNotEqual(self.token, token)
        before = self.run_files()
        response = self.generate()
        self.assertEqual(409, response.status_code, response.text)
        body = response.json()
        self.assertEqual('safety.generation.recovery_evidence_refusal', body['message_key'])
        catalog = Path(__file__).parents[1] / 'static/i18n/ui.en.json'
        self.assertEqual(json.loads(catalog.read_bytes())[body['message_key']], body['detail'])
        self.assertIn('checkpoint was preserved', body['detail'])
        self.assertIn('Start over discards the saved progress', body['detail'])
        self.assertIn('discard_confirmation', body.get('data', {}))
        proof = body['data']['discard_confirmation']
        self.assertEqual(token, proof['book_token'])
        self.assertRegex(proof['checkpoint_token'], r'^[0-9a-f]{64}$')
        # A dialog opened before a server update must still identify the same
        # upload, cancelled attempt and checkpoint after the update.
        state = json.loads((self.root / 'state.json').read_bytes())
        with books.ensure_book_state(str(self.root)):
            selection = script.capture_generation_selection(str(self.root), state['input_file_path'])
            checkpoint = script.get_current_generation_checkpoint()
        expected = script.get_script_recovery_token({
            'selection': selection, 'attempt': CLAIM, 'checkpoint': checkpoint,
        })
        self.assertEqual(expected, proof['checkpoint_token'])
        self.assertEqual(before, self.run_files())
        self.assertEqual([], self.scheduled)
        return {'start_over': True, 'legacy_book_token': token,
                'legacy_checkpoint_token': proof['checkpoint_token']}

    def assert_confirmed_start_over(self):
        from tests.test_support import capture_script_worker_starts
        checkpoint = Path(script.three_pass_checkpoint_path(str(self.output)))
        previous = checkpoint.read_bytes()
        options = self.upload_and_get_confirmation()
        self.assertEqual(previous, checkpoint.read_bytes())
        with capture_script_worker_starts(lambda *_: 0) as worker:
            response = self.client.post('/api/generate_script', json=options)
        self.assertEqual(200, response.status_code, response.text)
        worker.assert_called_once()
        state = json.loads((self.root / 'state.json').read_bytes())
        self.assertEqual(options['legacy_book_token'], state['script_generation_selection']['book_token'])
        self.assertEqual('other.txt', Path(state['script_generation_input_file']).name)
        self.assertNotEqual(previous, checkpoint.read_bytes())
        self.assertEqual('segment', json.loads(checkpoint.read_bytes())['stage'])

    def test_generate_after_cancel_preserves_progress_until_confirmed(self):
        self.assert_confirmed_start_over()

    def test_generate_after_cancel_without_selection_uses_the_same_confirmation(self):
        path = self.root / 'state.json'
        state = json.loads(path.read_bytes())
        del state['script_generation_selection']
        atomic_json_write(state, path)
        self.assert_confirmed_start_over()

    def assert_discard_refused(self, options):
        before = self.run_files()
        with patch.object(core, 'start_claimed_task_thread') as start:
            response = self.client.post('/api/generate_script', json=options)
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual('safety.generation.restart_selection_changed', response.json()['message_key'])
        self.assertEqual(before, self.run_files())
        start.assert_not_called()

    def test_confirmation_expires_on_changed_run_or_destination_bytes(self):
        options = self.upload_and_get_confirmation()
        state_path = self.root / 'state.json'
        state = json.loads(state_path.read_bytes())
        for path, replacement in (
                (state_path, json.dumps({**state, 'script_generation_cancel_requested_run_id': 'c' * 32})),
                (Path(state['input_file_path']), CHANGED_SOURCE)):
            with self.subTest(file=path.name):
                old = path.read_bytes()
                path.write_text(replacement, encoding='utf-8')
                self.assert_discard_refused(options)
                path.write_bytes(old)

    def test_stale_or_partial_discard_confirmation_preserves_progress(self):
        options = self.upload_and_get_confirmation()
        for key in ('legacy_book_token', 'legacy_checkpoint_token'):
            for value in (None, '0' * 64):
                with self.subTest(key=key, value=value):
                    self.assert_discard_refused({**options, key: value})
        checkpoint = Path(script.three_pass_checkpoint_path(str(self.output)))
        checkpoint.write_text('{"stage": "segment", "chunks_done": 2}', encoding='utf-8')
        self.assert_discard_refused(options)
        self.assertEqual([], self.scheduled)

    def test_another_upload_still_refuses(self):
        (self.root / 'uploads' / 'other.txt').write_text(OTHER_SOURCE, encoding='utf-8')
        self.assertNotEqual(self.token, self.select('other.txt'))
        response = self.retry()
        self.assertEqual((409, SELECTION_DETAIL), (response.status_code, response.json()['detail']))
        self.assertEqual([('selection', 'selection.book_token')],
                         [(record['refusal'], record['field']) for record in self.refusals()])
        self.assertEqual([], self.scheduled)
        # Another upload is not this run's source, so nothing is offered to resume.
        response = self.recovery()
        self.assertEqual((200, {'recoverable': False}), (response.status_code, response.json()))

    def test_another_book_still_refuses(self):
        books.apply_book_input_selection(str(self.root), str(self.upload), 'another-book')
        response = self.recovery()
        self.assertEqual(409, response.status_code, response.text)
        self.assertEqual(IDENTITY_KEY, response.json()['message_key'])
        self.clear_refusals()
        response = self.retry()
        self.assertEqual((409, SELECTION_DETAIL), (response.status_code, response.json()['detail']))
        record = self.refusals()
        self.assertEqual(1, len(record))
        self.assertEqual(('selection', 'selection.book_token'), (record[0]['refusal'], record[0]['field']))
        self.assertNotEqual(record[0]['expected'], record[0]['found'])
        log = (self.root / 'script-latest.log').read_text(encoding='utf-8')
        self.assertIn('# recovery_refused refusal=selection field=selection.book_token', log)
        self.assertNotIn(str(self.root), log)


class FailedRunTests(RecoveryCase):
    worker_client = staticmethod(lambda: _client(_provider_failure))

    def test_reselecting_after_a_failed_run_still_recovers(self):
        checkpoint = script.get_current_generation_checkpoint()
        self.assertEqual('attribute_failed', checkpoint['stage'])
        token = self.select('book.txt')
        response = self.client.get('/api/generate_script/recovery', params={'include_detail': True})
        self.assertEqual(200, response.status_code, response.text)
        self.assertTrue(response.json()['recoverable'])
        self.assertEqual('attribute', response.json()['failed_pass'])
        self.assertEqual(200, self.client.get('/api/generate_script/recovery/detail').status_code)
        self.assertEqual(self.token, token)


RECORDED = {'book_token': 't' * 64, 'source_path': '/data/uploads/book.txt', 'source_sha256': 'a' * 64}


class UnchangedSelectionTests(unittest.TestCase):
    def state(self, **changes):
        state = {'input_file_path': RECORDED['source_path'], 'active_book_id': 'book',
                 'script_generation_selection': dict(RECORDED)}
        state.update(changes)
        return state

    def check(self, state, path=RECORDED['source_path'], book_id='book', digest='a' * 64):
        return books.is_unchanged_input_selection(state, path, book_id, 't' * 64, digest)

    def test_only_the_recorded_path_bytes_book_and_generation_match(self):
        self.assertTrue(self.check(self.state()))
        for name, state, arguments in (
                ('other bytes', self.state(), {'digest': 'b' * 64}),
                ('unreadable bytes', self.state(), {'digest': None}),
                ('other path', self.state(), {'path': '/data/uploads/other.txt'}),
                ('other book', self.state(), {'book_id': 'other'}),
                ('other generation', self.state(script_generation_selection=dict(
                    RECORDED, book_token='u' * 64)), {}),
                ('recorded other bytes', self.state(script_generation_selection=dict(
                    RECORDED, source_sha256='b' * 64)), {}),
                ('recorded other path', self.state(script_generation_selection=dict(
                    RECORDED, source_path='/data/uploads/other.txt')), {}),
                ('no recorded run', self.state(script_generation_selection=None), {}),
                ('selected path moved', self.state(input_file_path='/data/uploads/other.txt'), {}),
                ('selected book moved', self.state(active_book_id='other'), {}),
                ('source scope', self.state(_source_scope={'start': 0}), {})):
            with self.subTest(name):
                self.assertFalse(self.check(state, **arguments))


class SelectionTransactionTests(unittest.TestCase):
    """apply_book_input_selection on a real data root."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__('shutil').rmtree, self.root, True)
        self.source = self.root / 'uploads' / 'book.txt'
        self.source.parent.mkdir()
        self.source.write_text(SOURCE, encoding='utf-8')
        self.token = books.apply_book_input_selection(str(self.root), str(self.source), 'book')
        from script_selection_binding import capture_generation_selection
        state_path = self.root / 'state.json'
        state = json.loads(state_path.read_text(encoding='utf-8'))
        state['script_generation_selection'] = capture_generation_selection(str(self.root), str(self.source))
        state_path.write_text(json.dumps(state), encoding='utf-8')
        (self.root / 'chunks.json').write_text('[{"uid": "u1", "text": "Where is he?"}]', encoding='utf-8')

    def files(self):
        return {path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}

    def test_the_same_selection_writes_nothing_and_keeps_the_token(self):
        before = self.files()
        published = []
        token = books.apply_book_input_selection(str(self.root), str(self.source), 'book',
                                                 before_publication=lambda: published.append(1))
        self.assertEqual(self.token, token)
        self.assertEqual(self.token, books.get_book_operation_token(str(self.root)))
        self.assertEqual(before, self.files())
        self.assertEqual([1], published)

    def test_changed_bytes_at_the_same_path_start_a_new_generation(self):
        self.source.write_text(CHANGED_SOURCE, encoding='utf-8')
        token = books.apply_book_input_selection(str(self.root), str(self.source), 'book')
        self.assertNotEqual(self.token, token)
        state = json.loads((self.root / 'state.json').read_text(encoding='utf-8'))
        self.assertTrue(state['script_selection_pending'])
        self.assertFalse((self.root / 'chunks.json').exists())

    def test_another_book_id_starts_a_new_generation(self):
        self.assertNotEqual(self.token, books.apply_book_input_selection(
            str(self.root), str(self.source), 'another-book'))


class SettingNameTests(unittest.TestCase):
    def spec(self, **settings):
        base = {'chunk_size': 3000, 'attribute_target_chars': 0, 'segmentation': 'auto',
                'quoted_must_be_spoken': True, 'max_tokens': 10000,
                'model_profile': {'chunk_size': None}}
        return {'model_name': 'model-one', 'settings': dict(base, **settings)}

    def test_each_changed_setting_is_named_by_its_setup_label_saved_value_first(self):
        self.assertEqual([], ruijerd_script_recovery_admission.get_changed_setup_settings(self.spec(), self.spec()))
        for changes, wanted in (
                ({'chunk_size': 50000}, 'Step 1: text per request (was 3000, now 50000)'),
                ({'segmentation': 'quotes'}, 'Step 1: dialogue detection (was auto, now quotes)'),
                ({'quoted_must_be_spoken': False}, 'Quoted must be Speaker (was on, now off)'),
                ({'max_tokens': 2000}, 'max_tokens (was 10000, now 2000)'),
                ({'model_profile': {'chunk_size': 6000}}, 'model_profile')):
            with self.subTest(wanted):
                self.assertEqual([wanted], ruijerd_script_recovery_admission.get_changed_setup_settings(
                    self.spec(), self.spec(**changes)))

    def test_a_model_change_is_named_without_its_value(self):
        current = dict(self.spec(), model_name='/models/private/model-two.gguf')
        self.assertEqual(['Model Name'], ruijerd_script_recovery_admission.get_changed_setup_settings(self.spec(), current))

    def test_a_setting_only_one_side_has_is_named(self):
        saved = self.spec()
        current = self.spec(new_setting=1)
        self.assertEqual(['new_setting (was blank, now 1)'],
                         ruijerd_script_recovery_admission.get_changed_setup_settings(saved, current))


class ReceiptMismatchTests(unittest.TestCase):
    def receipt(self, **changes):
        receipt = {'schema': 1, 'book_token': 't', 'source_path_sha256': 'p', 'source_sha256': 's',
                   'prepared_text_sha256': 'r', 'options': {}, 'spec': {'chunk_size': 3000},
                   'fingerprint': {'settings_sha256': 'f'}, 'chunk_count': 1, 'settings': {},
                   'run_id': 'e', 'sha256': 'x', 'manifest_at_start': 'marker'}
        receipt.update(changes)
        return receipt

    def test_the_source_identity_is_named_before_the_spec(self):
        self.assertIsNone(run_spec_receipt.get_attempt_inputs_mismatch(
            self.receipt(), self.receipt(sha256='y', manifest_at_start=None)))
        setup = dict(spec={'chunk_size': 2000}, fingerprint={'settings_sha256': 'g'}, chunk_count=2,
                     settings={'digest': 'd'})
        for changes, field in ((setup, 'spec'), (dict(setup, source_sha256='z'), 'source_sha256'),
                               ({'chunk_count': 2, 'settings': {'digest': 'd'}}, 'chunk_count'),
                               ({'run_id': 'f'}, 'run_id'), ({'new_input': 1}, 'new_input')):
            with self.subTest(field):
                mismatch = run_spec_receipt.get_attempt_inputs_mismatch(
                    self.receipt(), self.receipt(**changes))
                self.assertEqual(field, mismatch['field'])
                self.assertEqual((self.receipt().get(field), self.receipt(**changes)[field]),
                                 (mismatch['expected'], mismatch['found']))

    def test_only_a_spec_mismatch_is_a_setup_refusal(self):
        for field, key in (('spec', SETUP_KEY), ('fingerprint', IDENTITY_KEY),
                           ('book_token', IDENTITY_KEY)):
            with self.subTest(field):
                with patch_family(SCRIPT_ROUTER_FAMILY, 'record_recovery_refusal') as recorded, \
                        self.assertRaises(HTTPException) as raised:
                    script._refuse_recovery_receipt_mismatch(
                        {'field': field, 'expected': {'chunk_size': 1}, 'found': {'chunk_size': 2}})
                self.assertEqual(key, raised.exception.message_key)
                self.assertEqual('receipt.' + field, recorded.call_args.args[1])


class SelectionUnchangedLogTests(unittest.TestCase):
    def test_the_recovery_write_check_names_the_member(self):
        saved = dict(RECORDED)
        admitted = dict(RECORDED, source_sha256='b' * 64)
        with patch_family(SCRIPT_ROUTER_FAMILY, 'get_recovery_state', return_value={
                'script_generation_selection': saved}), \
                patch_family(SCRIPT_ROUTER_FAMILY, 'record_recovery_refusal') as recorded, \
                self.assertRaises(HTTPException) as raised:
            ruijerd_script_recovery_admission.ensure_recovery_selection_unchanged(admitted)
        self.assertEqual('safety.generation.recovery_selection_changed', raised.exception.message_key)
        recorded.assert_called_once_with('selection', 'selection', saved, admitted)
        with patch_family(SCRIPT_ROUTER_FAMILY, 'get_recovery_state', return_value={
                'script_generation_selection': saved}), \
                patch_family(SCRIPT_ROUTER_FAMILY, 'record_recovery_refusal') as recorded:
            ruijerd_script_recovery_admission.ensure_recovery_selection_unchanged(dict(saved))
        recorded.assert_not_called()


if __name__ == '__main__':
    unittest.main()
