"""Stored JSON depth failures follow the voice route's input policy."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
from json_depth import JSONDepthError
from routers import voices
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES


def nested_documents(depth=1_000_000):
    # Python 3.10 and 3.11 refuse about 1,000 levels, 3.12 and 3.13 about 10,000.
    # 3.14 refuses by stack size: about 65,000 levels at 8 MB, 130,000 at 16 MB and 520,000 at 64 MB.
    return (b'[' * depth + b'0' + b']' * depth, b'{"x":' * depth + b'0' + b'}' * depth)


class StoredVoiceJsonTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.script = self.root / 'annotated_script.json'
        self.config = self.root / 'voice_config.json'
        self.script.write_bytes(b'[{"speaker":"Mira","text":"Hello."},{"speaker":"NARRATOR","text":"She waved."}]')
        self.config.write_bytes(b'{"Mira":{"type":"custom","voice":"Ryan","seed":"42"}}\n')
        self.persona = {'speaker': 'Mira', 'persona_json': json.dumps({
            'description': 'Warm and measured', 'ref_text': 'Hello there.'})}
        for name, value in (
            ('SCRIPT_PATH', str(self.script)),
            ('VOICE_CONFIG_PATH', str(self.config)),
            ('VOICE_LIBRARY_PATH', str(self.root / 'voice_library.json')),
            ('_script_line_counts', lambda: core._script_line_counts(str(self.script))),
            ('_build_lora_candidates', lambda: []),
        ):
            stack.enter_context(patch_family(VOICE_ROUTE_MODULES, name, value))
        stack.enter_context(patch.object(core, 'acquire_gpu_lock', return_value=None))
        api = FastAPI()
        api.include_router(voices.router)
        api.add_exception_handler(core.AppError, core.handle_app_error)
        self.client = stack.enter_context(TestClient(api, raise_server_exceptions=False))

    def check_read(self, path, payload, status):
        before = self.script.read_bytes(), self.config.read_bytes()
        response = self.client.post('/api/' + path, json=payload)
        self.assertEqual(before, (self.script.read_bytes(), self.config.read_bytes()))
        self.assertEqual(status, response.status_code, response.text)
        return response.json()

    def check_unavailable(self, status=503):
        self.assertEqual({
            'detail': 'The active script is unavailable. Check the server log and try again.',
            'message_key': 'error.voice.persona_script_unavailable',
        }, self.check_read('persona/recover', self.persona, status))

    def test_recovery_refuses_deep_malformed_and_unreadable_scripts_then_saves(self):
        original = self.script.read_bytes()
        for status, documents in ((409, nested_documents()), (503, (b'[[', b'{}'))):
            for data in documents:
                with self.subTest(prefix=data[:8]):
                    self.script.write_bytes(data)
                    self.check_unavailable(status)
        self.script.write_bytes(original)
        import rudeus_voice_common
        with patch.object(rudeus_voice_common, 'open', create=True, side_effect=PermissionError('private')):
            self.check_unavailable()
        response = self.client.post('/api/persona/recover', json=self.persona)
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual('Warm and measured', json.loads(self.config.read_bytes())['Mira']['description'])
        self.assertEqual(original, self.script.read_bytes())

    def test_depth_diagnostics_distinguish_refusal_from_fallback(self):
        self.script.write_bytes(nested_documents()[0])
        with self.assertLogs('AlexandriaUI', level='ERROR') as errors:
            self.check_unavailable(409)
        error = errors.records[-1].exc_info[1]
        self.assertIsInstance(error, ValueError)
        self.assertEqual('Stored JSON is too deeply nested', str(error))
        self.assertIsInstance(error.__cause__, JSONDepthError)

        with self.assertLogs('AlexandriaUI', level='WARNING') as warnings:
            self.check_read('narrator/preview', {'strategy': 'global'}, 404)
        self.assertIn('Corrupted JSON at annotated_script.json, using default: JSONDepthError',
                      [record.getMessage() for record in warnings.records])

    def test_recovery_reads_utf8_even_with_an_ascii_locale(self):
        def open_with_ascii_default(path, mode, encoding=None):
            return open(path, mode, encoding=encoding or 'ascii')

        self.script.write_text('[{"speaker":"宮","text":"Hello."}]', encoding='utf-8')
        import rudeus_voice_common
        with patch.object(rudeus_voice_common, 'open', create=True, side_effect=open_with_ascii_default):
            response = self.client.post('/api/persona/recover', json=dict(self.persona, speaker='宮'))
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual('Warm and measured', json.loads(self.config.read_bytes())['宮']['description'])

    def test_recovery_keeps_input_validation_and_journal_faults_separate(self):
        detail = 'Persona output must be a JSON object'
        for data in nested_documents(1100):
            payload = dict(self.persona, persona_json=data.decode())
            self.assertEqual({'detail': detail}, self.check_read('persona/recover', payload, 422))
        journal = self.root / books.JOURNAL
        journal.write_bytes(b'{')
        detail = books.BookTransactionError.DETAIL
        self.assertEqual({'detail': detail, 'message_key': 'safety.generation.book_recovery_detail',
                          'message_values': {'detail': detail}}, self.check_read('persona/recover', self.persona, 500))
        self.assertEqual(b'{', journal.read_bytes())

    def test_recursion_outside_the_decoder_propagates(self):
        snapshot = self.client.get('/api/voice_config/snapshot').json()
        preview = {key: snapshot[key] for key in ('book_token', 'revision')}
        preview['source_speaker'] = 'Mira'
        with TestClient(self.client.app) as client:
            for name, path, body in (
                    ('open', 'persona/recover', self.persona),
                    ('get_script_speaker', 'persona/recover', self.persona),
                    ('build_single_voice_proposal', 'voice_config/single-voice-preview', preview)):
                import rudeus_voice_common
                patcher = (patch.object(rudeus_voice_common, name, create=True, side_effect=RecursionError(name))
                           if name == 'open'
                           else patch.object(voices, name, create=True, side_effect=RecursionError(name))
                           if name == 'get_script_speaker'
                           else patch_family(VOICE_ROUTE_MODULES, name, side_effect=RecursionError(name)))
                with self.subTest(name=name), patcher:
                    with self.assertRaisesRegex(RecursionError, name):
                        client.post('/api/' + path, json=body)

    def test_suggestions_refuse_deep_scripts_before_applying_any_voice(self):
        for data in nested_documents():
            self.script.write_bytes(data)
            for path, body in (
                    ('suggest_voices', {}),
                    ('suggest_voices/apply', {'character': 'Mira', 'suggestion': {}}),
                    ('suggest_voices/apply_bulk', {'suggestions': {'Mira': {}}})):
                with self.subTest(path=path, prefix=data[:8]):
                    self.assertEqual({'detail': 'Script is not valid JSON.'}, self.check_read(path, body, 400))

    def test_optional_script_lookups_keep_their_missing_speaker_responses(self):
        for data in (*nested_documents(), b'[['):
            self.script.write_bytes(data)
            self.assertEqual({'detail': 'Speaker is not present in the active script'},
                             self.check_read('generate_personas', {'speaker': 'Mira', 'design_count': 1}, 404))
            self.assertEqual({'detail': 'Narrator is not present in the active script'},
                             self.check_read('narrator/preview', {'strategy': 'global'}, 404))
            with self.assertRaises(HTTPException) as error:
                voices.get_current_persona_state('Mira', 'young')
            self.assertEqual(409, error.exception.status_code)
            old = {'versions': {'young': {'persona_state': {}}}}
            with self.assertRaises(HTTPException) as error:
                voices.get_validated_voice_changes('Mira', old, {})
            self.assertEqual(409, error.exception.status_code)

    def test_optional_voice_reads_match_malformed_config_without_overwriting_it(self):
        for data in (b'{', *nested_documents()):
            self.config.write_bytes(data)
            self.assertEqual('global', self.check_read('narrator/preview', {'strategy': 'global'}, 200)['strategy'])
            self.assertEqual({'detail': 'Generate a persona for this character first; a chosen line reuses its description'},
                             self.check_read('generate_personas', {'speaker': 'Mira', 'ref_text': 'Hello.'}, 409))
            self.assertIn('No downloaded LoRA voices', self.check_read('suggest_voices', {}, 400)['detail'])

    def test_second_script_reads_handle_replacement_after_initial_validation(self):
        original = self.script.read_bytes()
        require = voices._require_script_speaker

        def replace_after_check(speaker):
            require(speaker)
            self.script.write_bytes(nested_documents()[0])

        with patch_family(VOICE_ROUTE_MODULES, '_require_script_speaker', side_effect=replace_after_check):
            response = self.client.get('/api/voices/Mira/design_lines')
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual([], response.json()['lines'])
        self.script.write_bytes(original)
        with patch_family(VOICE_ROUTE_MODULES, '_script_line_counts', side_effect=RecursionError):
            self.assertEqual({'detail': 'Script is not valid JSON.'}, self.check_read('suggest_voices', {}, 400))
