"""Reread run artifacts after real LLM parsing/recovery fills attempt outcomes."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx2

import three_pass_generate as tp
from generate_script import LLMGenParams, get_effective_max_tokens
from llm_provider import OpenAI
from tests.llm_provider_family import LLM_PROVIDER_FAMILY
from tests import test_bracket_roles as brackets
from tests.test_three_pass_generate import _load_orchestration_fixture_cast
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY
import sylphiette_annotate_steps
import badigadi_artifacts
import badigadi_json_repair
import badigadi_llm
import generate_script


def setUpModule():
    """Log every pipeline run into a temporary folder, as test_bracket_roles does (#4664)."""
    brackets.setUpModule()


class ResponseLogTests(brackets.ResponseLogTests):
    """Verify this module writes no response logs into the checkout (#4664)."""

if os.environ.get('THREE_PASS_ATTEMPT_SOURCE'):
    spec = importlib.util.spec_from_file_location('tp_attempt_saved', os.environ['THREE_PASS_ATTEMPT_SOURCE'])
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
_TP_FAMILY = (tp,) if os.environ.get('THREE_PASS_ATTEMPT_SOURCE') else THREE_PASS_FAMILY


def client_for(contents):
    calls = []
    def create(**kwargs):
        content = contents[min(len(calls), len(contents) - 1)]
        calls.append(kwargs)
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason='stop')],
                               usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7))
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


class ThreePassAttemptOutcomeTests(unittest.TestCase):
    def test_failed_attribution_diagnostics_keep_final_parse_failure(self):
        client, calls = client_for(['not JSON'])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = str(Path(tmp) / 'book.json')
            tp.run_three_pass(client, 'fixture', '"Hello."',
                              LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off'),
                              3000, output_path=output, collect_all_failures=True,
                              cast=_load_orchestration_fixture_cast(('ALICE',)))
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
        self.assertTrue(calls)
        self.assertEqual('incomplete', manifest['status'])
        self.assertEqual(len(calls), manifest['progress']['llm_calls'])
        self.assertEqual(len(calls), manifest['progress']['failure_codes'].get('missing_json_array', 0))
        failures = [f for f in manifest['diagnostic_failures'] if f['pass'] == 'attribute']
        self.assertTrue(failures)
        self.assertTrue(all(f['reason'] == 'missing_json_array' for f in failures))
        self.assertEqual(manifest['diagnostic_failures'], checkpoint['diagnostic_failures'])

    def test_failed_attribution_quality_code_reaches_diagnostics(self):
        client, calls = client_for([json.dumps([{'n':0, 'head':'Hello.', 'speaker':'NARRATOR'}])])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = str(Path(tmp) / 'book.json')
            tp.run_three_pass(client, 'fixture', '"Hello."',
                              LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off'),
                              3000, output_path=output, collect_all_failures=True,
                              cast=_load_orchestration_fixture_cast(('ALICE',)))
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
        self.assertTrue(calls)
        self.assertEqual(len(calls), manifest['progress']['failure_codes'].get('spoken_not_named',0))
        failures = [f for f in manifest['diagnostic_failures'] if f['pass'] == 'attribute']
        self.assertTrue(failures)
        self.assertTrue(all(f['reason'] == 'spoken_not_named' for f in failures))

    def run_rescue(self, contents, should_fail):
        client, calls = client_for(contents)
        def initial_failure(*args, **kwargs):
            kwargs['failure_sink'].append({'context_required'})
            return []
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
             patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=initial_failure):
            output = str(Path(tmp) / 'book.json')
            run = lambda: tp.run_three_pass(client, 'fixture', 'Target.',
                         LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off'),
                         3000, output_path=output, context_windows=[2,5], context_rescue_retries=0)
            if should_fail:
                with self.assertRaisesRegex(RuntimeError, 'pass 1'):
                    run()
                result = None
            else:
                result = run()
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
        return result, calls, manifest, checkpoint

    def test_rescue_calls_and_final_outcomes_reach_completed_manifest(self):
        result, calls, manifest, checkpoint = self.run_rescue(
            ['not JSON', json.dumps([{'type':'NARRATOR', 'text':'Target.'}]),
             json.dumps([{'n':0, 'head':'Target.', 'instruct':'Neutral.'}])], False)
        self.assertEqual(3, len(calls))
        self.assertEqual('Target.', result[0]['text'])
        self.assertEqual(result, checkpoint['annotated'])
        self.assertEqual('complete', manifest['status'])
        self.assertEqual('context_rescue:5', manifest['chunks'][0]['resolution'])
        self.assertEqual(3, manifest['progress']['llm_calls'])
        self.assertEqual(21, manifest['progress']['completion_tokens'])
        self.assertEqual(3, manifest['progress']['response_fingerprints'])
        self.assertEqual(1, manifest['progress']['failure_codes'].get('missing_json_array',0))

    def test_exhausted_rescue_writes_labeled_final_attempts_to_failure_checkpoint(self):
        _, calls, manifest, checkpoint = self.run_rescue(['not JSON'], True)
        self.assertEqual(2, len(calls))
        self.assertEqual(2, manifest['progress']['llm_calls'])
        self.assertEqual(2, manifest['progress']['failure_codes'].get('missing_json_array',0))
        attempts = checkpoint['failed']['attempts']
        self.assertEqual(2, len(attempts))
        self.assertTrue(all(a['pass'] == 'segment_context_rescue' for a in attempts))
        self.assertTrue(all(a['outcome'] == 'response_rejected' and a['failure_codes'] == ['missing_json_array'] for a in attempts))

    def test_rescue_replaces_the_original_rejection(self):
        _, _, _, checkpoint = self.run_rescue(['bad rescue'], True)
        failed = checkpoint['failed']
        self.assertEqual(['missing_json_array'], failed['failure_codes'])
        self.assertEqual('retries_exhausted', failed['stop_reason'])
        self.assertEqual(['bad rescue'] * 2, [a['rejected_reply'] for a in failed['attempts']])


class ProviderSplitTests(unittest.TestCase):
    halves = [' '.join(f'{word} {i} glowed.' for i in range(32)) for word in ('Lamp', 'Star')]
    source = '\n\n'.join(halves)

    def test_rate_envelopes_and_size_signals_keep_main_subdivision(self):
        for status, error in (
                (401, {}),
                (401, {'code': 'invalid_api_key', 'trace': {'status': 429}}),
                (403, {'message': 'private account'}),
                (404, {'code': 'prompt_too_long'}),
                (403, {'code': 'permission_error', 'message': 'Model not found'}),
                (504, {'code': 'invalid_api_key'}),
                (400, {'code': 'invalid_api_key', 'message': 'Please wait and try again'}),
                (500, {'code': 'unsupported_parameter', 'param': 'temperature'}),
                (401, {'code': 'invalid_api_key', 'message': 'Use a smaller batch.'}),
                (403, {'type': 'overloaded_error'}),
                (401, {'code': 'content_policy_violation'}),
                (404, {'code': 'model_not_found', 'metadata': {'raw': '{"error":{"status":429}}'}}),
                (400, {'code': 'unsupported_parameter'}),
                (400, {'code': 'unsupported_parameter', 'param': 'max_tokens'}),
                (422, {'code': 'unsupported_parameter', 'param': 'seed', 'message': 'At most four items'}),
                (500, {'type': 'unsupported_parameter', 'param': 'seed', 'message': 'Rate limited'}),
                (502, {'code': 'unsupported_parameter', 'param': 'seed',
                       'metadata': {'raw': '{"error":{"type":"rate_limit_error"}}'}}),
                # The harness appends " private-marker" (or an outer message key
                # on nested dicts), so these remain ambiguous and verify redaction.
                (400, {'code': 'invalid_api_key', 'message': 'Your access token expired'}),
                (400, {'code': 'model_not_found', 'message': 'Model long-context-demo does not exist'}),
                (422, {'type': 'authentication_error', 'message': 'The bearer token is invalid'}),
                (502, {'error': {'code': 'invalid_api_key', 'message': 'This token expired.'}}),
                (400, {'code': 'rate_limit_exceeded'}),
                (400, {'type': 'rate_limit_error'}),
                (400, {'code': 400, 'metadata': {'raw': '{"error":{"code":"rate_limit_exceeded"}}'}}),
                (400, {'code': 'unsupported_parameter', 'message': 'Maximum context length exceeded'}),
                (500, {'code': 'unsupported_parameter', 'message': 'Too many input tokens'}),
                (500, {'code': 'unsupported_parameter', 'message': 'Reduce request size'}),
                (500, {'code': 'unsupported_parameter', 'type': 'context_length_exceeded'}),
                (502, {'code': 'prompt_too_long', 'error': {'code': 'model_not_found'}}),
                (502, {'error': {'code': 'unfamiliar'}})):
            calls = []

            def respond(request, status=status, error=error, calls=calls):
                prompt = json.loads(request.content)['messages'][-1]['content']
                parts = [part for part in self.halves if part in prompt]
                calls.append(len(parts))
                if len(parts) == 2:
                    message = error.get('message', '') + ' private-marker'
                    return httpx2.Response(status, json={'error': {**error, 'message': message}})
                content = json.dumps([{'type': 'NARRATOR', 'text': parts[0]}])
                return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': content}}]})

            params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off', api_retry_limit=1)
            with self.subTest(status=status, error=error), patch('time.sleep'), \
                    OpenAI(api_key='fixture', max_retries=1, base_url='http://provider.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client, \
                    contextlib.redirect_stdout(io.StringIO()):
                attempts = []
                rows = tp.segment_chunk_adaptively(client, 'fixture', self.source, params, attempt_sink=attempts)
                self.assertEqual([2] * (4 if status >= 500 else 1) + [1, 1], calls)
                self.assertNotIn('private-marker', json.dumps(attempts))
                self.assertEqual(self.halves, [row['text'] for row in rows])

    def test_refusal_reader_names_its_stream_read(self):
        """Rule 16: the helper that consumes an unread body is named read_, not get_."""
        import llm_provider

        self.assertFalse(hasattr(llm_provider, 'get_script_refusal'))
        self.assertFalse(hasattr(llm_provider, '_get_script_response_body'))
        body = json.dumps({'error': {'code': 'unsupported_parameter', 'param': 'seed'}}).encode()
        response = httpx2.Response(502, stream=httpx2.ByteStream(body),
                                   request=httpx2.Request('POST', 'http://provider.test/v1/chat/completions'))
        self.assertFalse(response.is_closed)
        with llm_provider.apply_script_split_policy():
            self.assertEqual('unsupported_parameter', llm_provider.read_script_refusal(response))
        self.assertTrue(response.is_closed)

    def test_shared_caller_keeps_failover_after_script_refusal(self):
        from generate_script import call_llm_for_entries
        from llm_provider import FailoverClient

        for status, code, primary_calls in ((500, 'context_length_exceeded', 4),
                                             (400, 'prompt_too_long', 1), (502, 'unsupported_parameter', 4)):
            calls = []

            def primary(request, calls=calls, status=status, code=code):
                calls.append('primary')
                return httpx2.Response(status, json={'error': {'code': code, 'param': 'seed'} if status == 502
                                                      else {'code': code}})

            def secondary(request, calls=calls):
                calls.append('secondary')
                return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': '[{"type":"NARRATOR","text":"Hello."}]'}}]})

            params = LLMGenParams(max_tokens=500, structured_output='off', api_retry_limit=1, segmentation='llm')
            with self.subTest(code=code), patch('time.sleep'), contextlib.redirect_stdout(io.StringIO()), \
                    OpenAI(api_key='fixture', max_retries=1, base_url='http://primary.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(primary))) as first, \
                    OpenAI(api_key='fixture', max_retries=1, base_url='http://secondary.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(secondary))) as second:
                if status == 502:
                    self.assertEqual([], tp.segment_chunk_adaptively(first, 'a', self.source, params))
                    self.assertEqual(['primary'], calls)
                    calls.clear()
                client = FailoverClient(first, 'a', second, 'b')
                rows = call_llm_for_entries(client, 'a', 'Read.', 'Hello.', params,
                                            log_name='fixture.log', label='SHARED')
                self.assertEqual(['primary'] * primary_calls + ['secondary'], calls)
                self.assertEqual([{'type': 'NARRATOR', 'text': 'Hello.'}], rows)

    def test_provider_body_absent_from_diagnostics_and_recovery(self):
        from ruijerd_script_recovery_admission import build_recovery_detail
        marker = 'private-provider-marker'

        def respond(request):
            return httpx2.Response(401, json={'error': {'message': marker}})

        for segmentation, mode, collect in (('llm', 'ordinary', False), ('llm', 'compact', False),
                                            ('llm', 'ordinary', True), ('quotes', 'ordinary', False)):
            params = LLMGenParams(max_tokens=500, segmentation=segmentation, structured_output='off',
                                  pass1_format=mode)
            with self.subTest(segmentation=segmentation, mode=mode, collect=collect), \
                    tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as log, \
                    OpenAI(api_key='fixture', base_url='http://provider.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
                output = str(Path(tmp) / 'book.json')
                expected = tp.PassExhausted if segmentation == 'quotes' else RuntimeError
                with (contextlib.nullcontext() if collect else self.assertRaises(expected)) as caught:
                    tp.run_three_pass(client, 'fixture', '"First." "Second."', params, 6000,
                                      output_path=output, collect_all_failures=collect, on_exhaustion='keep')
                checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
                manifest = Path(tp.three_pass_manifest_path(output)).read_text()
                failed = checkpoint['diagnostic_failures'][0] if collect else checkpoint['failed']
                last = failed['attempts'][-1]
                self.assertEqual(('auth', 401), (last['error_category'], last['http_status']))
                detail = {} if collect else build_recovery_detail(checkpoint)
                self.assertNotIn(marker, json.dumps([checkpoint, detail]) + manifest + log.getvalue()
                                 + ('' if collect else str(caught.exception)))

    def test_schema_fallback_does_not_log_the_refusal_body(self):
        from generate_script import create_completion
        calls = []

        def respond(request):
            calls.append(json.loads(request.content))
            if 'response_format' in calls[-1]:
                return httpx2.Response(400, json={'error': {'message': 'response_format unsupported private-marker'}})
            return httpx2.Response(200, json={'choices': []})

        with contextlib.redirect_stdout(io.StringIO()) as log, \
                OpenAI(api_key='fixture', base_url='http://provider.test/v1',
                       http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
            create_completion(client, {'type': 'json_object'}, model='fixture',
                              messages=[{'role': 'user', 'content': 'Hello.'}])
        self.assertEqual([True, False], ['response_format' in call for call in calls])
        self.assertNotIn('private-marker', log.getvalue())

    def test_only_complete_permanent_messages_prevent_subdivision(self):
        for status, control, mixed in (
                (401, {'code': 'invalid_api_key', 'message': 'Bad credential.'},
                 {'message': 'Bad credential. Send one document per call.'}),
                (401, {'code': 'authentication_error', 'message': 'API key revoked.'},
                 {'message': 'API key revoked. Try a smaller request.'}),
                (403, {'type': 'permission_error', 'message': 'Credential lacks access. Ref 517.'},
                 {'message': 'Credential lacks access. Service is warming up.'}),
                (403, {'code': 'permission_denied'}, {'code': 'insufficient_permissions'}),
                (401, {'code': 'invalid_api_key'}, {'type': 'session_expired'}),
                (401, {'code': 'invalid_api_key'}, {'error': {'message': 'Another tenant holds the lease.'}}),
                (401, {'code': 'invalid_api_key', 'message': 'Your access token expired'},
                 {'message': 'Your access token expired. Send one document per call.'}),
                (401, {'type': 'authentication_error', 'message': 'The bearer token is invalid'},
                 {'message': 'The bearer token is invalid. Try a smaller request.'}),
                (404, {'code': 'model_not_found', 'message': 'Model amber-v2 does not exist.'},
                 {'message': 'Model amber-v2 does not exist. Warming up.'}),
                (404, {'code': 'model_not_found', 'message': 'Model does not exist.'},
                 {'message': 'No model is loaded.'}),
                (500, {'code': 'unsupported_parameter', 'param': 'seed',
                       'message': 'This model does not accept seed.'},
                 {'message': 'This model does not accept seed. Use separate envelopes.'}),
                (422, {'code': 'unsupported_parameter', 'param': 'seed'},
                 {'metadata': {'raw': 'This zone has been evacuated.'}}),
                (422, {'code': 'unsupported_parameter', 'param': 'seed'},
                 {'param': 'num_predict'}),
                (422, {'code': 'unsupported_parameter', 'param': 'seed', 'message': 'Seed is not supported.'},
                 {'param': 'reasoning_effort'})):
            for permanent, error in ((False, {**control, **mixed}), (True, control)):
                self._check_wire_refusal(status, json.dumps({'error': error}), permanent=permanent)

        # Ambiguous responses must follow the normal split path.
        for status, body in (
                (401, {'message': 'Invalid API key'}),
                (404, {'code': 'model_not_found'}),
                (404, {'code': 'model_not_found', 'message': 'Model warming does not exist.'}),
                (404, {'code': 'not_found', 'message': 'Model amber-v2 does not exist.'}),
                (400, {'type': 'unsupported_parameter', 'param': 'seed'}),
                (500, {'code': 'model_not_found', 'message': 'Model does not exist.'}),
                (500, {'message': 'reasoning_effort high is not supported.'}),
                (500, {'message': 'reasoning_effort high is not supported. Engine is compiling.'})):
            self._check_wire_refusal(status, json.dumps({'error': body}), permanent=False)

    def test_explicit_credential_and_model_refusals_stop_without_split(self):
        """#3365: credential tokens and model IDs with size-like words still stop."""
        for status, body in (
                (400, {'code': 'invalid_api_key', 'message': 'Your access token expired.'}),
                (400, {'code': 'invalid_api_key', 'message': 'Your access token expired'}),
                (400, {'code': 'invalid_api_key', 'message': 'Bad credential.'}),
                (400, {'code': 'invalid_api_key', 'type': 'authentication_error',
                       'message': 'Your oauth token has expired. Ref 42.'}),
                (401, {'code': 'invalid_api_key', 'message': 'Your access token expired'}),
                (401, {'type': 'authentication_error', 'message': 'The bearer token is invalid'}),
                (403, {'code': 'permission_denied', 'type': 'permission_error',
                       'message': 'Your API key has been revoked.'}),
                (422, {'type': 'authentication_error', 'message': 'The bearer token is invalid'}),
                (502, {'error': {'code': 'invalid_api_key', 'message': 'This token expired.'}}),
                (400, {'code': 'model_not_found', 'message': 'Model long-context-demo does not exist.'}),
                (400, {'code': 'model_not_found', 'message': 'Model long-context-demo does not exist'}),
                (400, {'code': 'model_not_found',
                       'message': "The model 'max-window-token-limit-v2' does not exist."}),
                (404, {'code': 'model_not_found', 'message': 'Model context-length-128k does not exist.'}),
                (422, {'code': 'model_not_found', 'message': 'Model token_limit_max_length does not exist'}),
                (500, {'code': 'invalid_api_key', 'message': 'Your access token expired.'}),
                (400, {'code': 'invalid_api_key', 'type': 'invalid_request_error',
                       'message': 'Your access token expired.'}),
                (403, {'code': 'permission_denied', 'type': 'invalid_request_error',
                       'message': 'Your API key has been revoked.'}),
                (400, {'code': 'unsupported_parameter', 'param': 'reasoning_effort', 'message': ''})):
            self._check_wire_refusal(status, json.dumps({'error': body}), permanent=True)

        # Real size, transient, mixed, wrong-code, and empty non-401/403 controls still split.
        for status, body in (
                (400, {'code': 'context_length_exceeded', 'message': 'Maximum context length exceeded'}),
                (502, {'code': 'context_length_exceeded', 'message': 'Maximum context length exceeded'}),
                (400, {'code': 'invalid_api_key', 'message': 'Maximum context length exceeded'}),
                (400, {'code': 'invalid_api_key', 'message': 'Your access token expired. Send one document per call.'}),
                (400, {'code': 'invalid_api_key', 'type': 'permission_error',
                       'message': 'Your access token expired.'}),
                (400, {'code': 'invalid_api_key', 'param': 'max_tokens',
                       'message': 'Your access token expired.'}),
                (404, {'code': 'invalid_api_key', 'message': 'Bad credential.'}),
                (404, {'code': 'unsupported_parameter', 'param': 'seed'}),
                (502, {'code': 'invalid_api_key', 'message': ''}),
                (400, {'code': 'model_not_found', 'message': 'Model long-context-demo does not exist. Warming up.'}),
                (400, {'code': 'model_not_found', 'message': 'Model endpoint does not exist.'}),
                (502, {'error': {'code': 'invalid_api_key', 'message': 'This token expired.'}, 'message': 'outer'}),
                (400, {'code': 'invalid_api_key', 'message': 'Your access token expired..'}),
                (401, {'code': 'unsupported_parameter', 'param': 'seed', 'message': ''}),
                (401, {'code': 'unsupported_parameter', 'param': 'seed', 'message': 'Seed is not supported.'}),
                (401, {'code': 'unsupported_parameter', 'param': 'reasoning_effort', 'message': ''}),
                (401, {'code': 'unsupported_parameter', 'param': 'reasoning_effort',
                       'message': 'reasoning_effort high is not supported.'}),
                (403, {'code': 'unsupported_parameter', 'param': 'seed', 'message': ''}),
                (403, {'code': 'unsupported_parameter', 'param': 'seed', 'message': 'Seed is not supported.'}),
                (403, {'code': 'unsupported_parameter', 'param': 'reasoning_effort', 'message': ''}),
                (403, {'code': 'unsupported_parameter', 'param': 'reasoning_effort',
                       'message': 'reasoning_effort high is not supported.'})):
            self._check_wire_refusal(status, json.dumps({'error': body}), permanent=False)

    def test_only_numeric_references_are_inert(self):
        message = 'Bad credential. Ref 737.'
        for suffix in ('', ' BATCH1_PASSAGE_ONLY', ' EDGE429_REQUEST_RATE', ' E413_PAYLOAD_BOUND',
                       ' POOL3_WARM_RESTART', ' QUEUE503_ALL_SLOTS_BUSY', ' CTX8_CONTEXT_CAPACITY'):
            raw = json.dumps({'error': {'code': 'invalid_api_key', 'message': message + suffix}})
            self._check_wire_refusal(401, raw, permanent=not suffix)

    def test_duplicate_fields_preserve_subdivision_at_every_depth(self):
        refusal = '"message":"Revoked x-api-key. Ref 712."'
        size = '"message":"Admit just one excerpt."'
        for envelope in ('{"code":"invalid_api_key",%s}',
                         '{"error":{"code":"invalid_api_key",%s}}',
                         '{"error":{"error":{"code":"invalid_api_key",%s}}}'):
            self._check_wire_refusal(401, envelope % refusal, permanent=True)
            for fields in (size + ',' + refusal, refusal + ',' + size, refusal + ',' + refusal,
                           '"param":null,"param":null,' + refusal):
                self._check_wire_refusal(401, envelope % fields, permanent=False)

    def test_unsupported_parameter_requires_a_name(self):
        for param, message in (('seed', ''), ('seed', 'Seed is not supported.'),
                               ('reasoning_effort', 'reasoning_effort high is not supported.')):
            control = {'code': 'unsupported_parameter', 'message': message, 'param': param}
            for error in (control, {**control, 'param': None}, {'code': control['code'], 'message': message},
                          {'param': param, 'message': message}):
                self._check_wire_refusal(400, json.dumps({'error': error}), permanent=error == control)

    def test_unloaded_worker_retries_at_original_size(self):
        for sdk_retries in (0, 1):
            for status, message in ((500, 'No model is loaded.'), (404, 'Model does not exist.')):
                raw = json.dumps({'error': {'code': 'model_not_found', 'message': message}})
                self._check_wire_refusal(status, raw, permanent=status == 404, retry=True, sdk_retries=sdk_retries)

    def test_gateway_parse_failures_keep_the_sdk_retry(self):
        # No app retry can mask losing the SDK's full-size retry.
        for body in (b'{"error":{"detail":[{}]}}',
                     b'{"error":{"detail":' + b'[' * 1100 + b'{}' + b']' * 1100 + b'}}'):
            self._check_wire_refusal(502, body, permanent=False, retry=True, sdk_retries=1, app_retries=0)
        self._check_wire_refusal(502, b'{"error":{"code":"unsupported_parameter","param":"seed"}}',
                                 permanent=True, sdk_retries=1, app_retries=0)

    def test_unreadable_refusal_is_not_evidence_for_stopping(self):
        raw = b'{"error":{"code":"unsupported_parameter","param":"seed"}}'
        self._check_wire_refusal(502, raw, permanent=True, sdk_retries=1, app_retries=0)
        for stage in ('stream_error', 'json'):
            with self.subTest(stage=stage):
                self._check_wire_refusal(502, raw if stage == 'stream_error' else b'{"error":',
                                         permanent=False, retry=True, sdk_retries=1,
                                         app_retries=0, broken_stage=stage)

    def test_slow_unread_502_reaches_the_sdk_retry_within_bound(self):
        # Real HTTP/1.1 stalled 502 peeks synchronously with a bounded socket
        # timeout (zero daemon threads, immediate server EOF on close) and
        # arbitrary non-socket generator streams are never entered.
        import socket
        import threading
        import time

        req_count = [0]
        release_stall = threading.Event()
        eof_recorded = threading.Condition()
        server_saw_eof = []
        created_threads = []
        real_thread = threading.Thread

        def track_thread(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            created_threads.append(thread)
            return thread

        def stall_handler(conn, req_index, _body):
            req_count[0] += 1
            if req_index % 2 == 1:
                conn.sendall(
                    b'HTTP/1.1 502 Bad Gateway\r\n'
                    b'Content-Type: application/json\r\n'
                    b'Content-Length: 60\r\n\r\n'
                )
                conn.settimeout(0.05)
                t0 = time.monotonic()
                eof_at = None
                while not release_stall.is_set() and time.monotonic() - t0 < 3.0:
                    try:
                        if conn.recv(1) == b'':
                            eof_at = time.monotonic() - t0
                            break
                    except socket.timeout:
                        continue
                    except OSError:
                        eof_at = time.monotonic() - t0
                        break
                with eof_recorded:
                    server_saw_eof.append(eof_at)
                    eof_recorded.notify()
            else:
                payload = json.dumps({'choices': [{'index': 0, 'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': '[{"type":"NARRATOR","text":"ok"}]'}}]}).encode()
                conn.sendall(
                    f'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n'
                    f'Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n'.encode()
                    + payload
                )

        responses = []
        closed_before_request = []

        def check_closed(_request):
            # The client runs this before it sends a request. Requests 2, 4 and 6 are the
            # retries (#4516). The server must also see each close, and until this returns
            # the client cannot make up for a missing one.
            closed = all(response.is_closed for response in responses)
            stalled = (len(closed_before_request) + 1) // 2
            with eof_recorded:
                seen = eof_recorded.wait_for(lambda: len(server_saw_eof) >= stalled, timeout=1.0)
            closed_before_request.append((closed, seen))

        srv, port, stop, server_threads = self._start_tcp_http_server(stall_handler)
        try:
            import llm_provider
            elapsed_list = []
            with patch('time.sleep'), \
                    patch.object(threading, 'Thread', side_effect=track_thread), \
                    OpenAI(api_key='fixture', max_retries=1, timeout=4.0,
                           base_url=f'http://127.0.0.1:{port}/v1') as client:
                client._client.event_hooks['request'].append(check_closed)
                client._client.event_hooks['response'].append(responses.append)
                client._should_stream_response_body = Mock(return_value=True)
                for _ in range(3):
                    started = time.monotonic()
                    with llm_provider.apply_script_split_policy():
                        llm_provider.begin_script_attempt()
                        resp = client.chat.completions.create(
                            model='fixture',
                            messages=[{'role': 'user', 'content': 'hi'}],
                        )
                    elapsed_list.append(time.monotonic() - started)
                    self.assertTrue(resp.choices)
            self.assertEqual([(True, True)] * 6, closed_before_request, '(client closed, server saw EOF) per request')
            # Only the server's accept/handler threads may be spawned — zero peek threads.
            peek_threads = [t for t in created_threads if 'peek' in (t.name or '')]
            self.assertEqual([], peek_threads)
            # 1 accept thread + 1 handler thread per TCP connection (no extra client threads).
            self.assertEqual(req_count[0], len([t for t in created_threads if t.name != 'accept']))
            self.assertEqual(6, req_count[0])
            self.assertTrue(all(elapsed < 1.0 for elapsed in elapsed_list), elapsed_list)
            # The retry can finish before the stalled handler records EOF.
            with eof_recorded:
                self.assertTrue(eof_recorded.wait_for(lambda: len(server_saw_eof) >= 3, timeout=1.0), server_saw_eof)
            self.assertEqual(3, len(server_saw_eof))
            self.assertTrue(all(eof is not None and eof < 1.0 for eof in server_saw_eof), server_saw_eof)
        finally:
            release_stall.set()
            stop.set()
            srv.close()
            for t in server_threads:
                t.join(2.0)

        # Count requests at close so a slow client setup cannot look like a
        # stalled body. Record reads even if the caller swallows the error.
        events = []

        class QuickRelayBody(httpx2.SyncByteStream):
            def __iter__(self):
                events.append('read')
                return iter((b'{}',))

            def close(self):
                events.append(('close', send.call_count))

        class BlockingBody(QuickRelayBody):
            def __iter__(self):
                events.append('read')
                raise AssertionError('arbitrary blocking SyncByteStream must not be entered')

        for phase in ('segment', 'attribute'):
            for label, factory in (('quick', QuickRelayBody), ('blocking', BlockingBody)):
                with self.subTest(phase=phase, body=label), patch.object(
                        httpx2.MockTransport, 'handle_request', autospec=True,
                        side_effect=httpx2.MockTransport.handle_request) as send:
                    events.clear()
                    calls, attempts = self._run_streamed_502(phase, None, None, body=factory,
                                                             once=True, app_retries=0)
                    self.assertEqual([('close', 1)], events)
                    self.assertEqual([2, 2], calls)
                    self.assertEqual(['accepted'], [a['outcome'] for a in attempts])

    def test_unread_502_close_failure_stays_an_app_failure(self):
        # Arbitrary SyncByteStream generators are never entered during peek, so
        # close() runs exactly once with no GeneratorExit or double-close.
        events = []

        class ClosingBody(httpx2.SyncByteStream):
            def __iter__(self):
                events.append('read body')
                yield b'{"error":{"code":"relay_unavailable","message":"The relay is saturated."}}'

            def close(self):
                events.append('close failed')
                raise httpx2.CloseError('Synthetic relay failed while releasing response')

        for phase in ('segment', 'attribute'):
            with self.subTest(phase=phase):
                events.clear()
                calls, attempts = self._run_streamed_502(phase, None, None, body=ClosingBody,
                                                         once=True, app_retries=0)
                self.assertEqual([2, 1, 1], calls)
                self.assertEqual(['close failed'], events)
                self.assertEqual(['api_error'], [a['outcome'] for a in attempts
                                                 if a['outcome'] != 'accepted'])

        close_events = []

        class OversizedCloseErrorStream(httpx2.SyncByteStream):
            def __iter__(self):
                try:
                    yield b'A' * 5000
                    yield b'B' * 5000
                except BaseException as exc:
                    close_events.append(f'iter_baseexc:{type(exc).__name__}')
                    self.close()
                    raise

            def close(self):
                close_events.append('close_called')
                raise httpx2.CloseError('close boom on oversized')

        import llm_provider
        stderr_buf = io.StringIO()
        with patch('time.sleep'), contextlib.redirect_stderr(stderr_buf), \
                OpenAI(api_key='fixture', max_retries=1, base_url='http://provider.test/v1',
                       http_client=httpx2.Client(transport=httpx2.MockTransport(
                           lambda req: httpx2.Response(502, stream=OversizedCloseErrorStream())))) as client:
            client._should_stream_response_body = Mock(return_value=True)
            with llm_provider.apply_script_split_policy():
                llm_provider.begin_script_attempt()
                with self.assertRaises(httpx2.CloseError):
                    client.chat.completions.create(model='fixture', messages=[{'role': 'user', 'content': 'hi'}])
        self.assertEqual(['close_called'], close_events)
        self.assertEqual('', stderr_buf.getvalue())

    def test_declined_sdk_retry_keeps_the_body_read_error(self):
        # A failed refusal read must not replace the SDK's own body-read error.
        expected = {
            ('timeout', 'false'): ([2, 2, 1, 1], ['timeout', 'timeout']),
            ('timeout', 'true'): ([2, 2, 2, 2, 1, 1], ['timeout', 'timeout']),
            ('read', 'false'): ([2, 1, 1], ['content_policy']),
            ('read', 'true'): ([2, 2, 1, 1], ['content_policy']),
        }
        failures = {'timeout': lambda: httpx2.ReadTimeout('Synthetic relay timed out while reading'),
                    'read': lambda: httpx2.ReadError('Synthetic relay body failed its safety policy')}
        for (failure, header), (sizes, categories) in expected.items():
            for phase in ('segment', 'attribute'):
                with self.subTest(failure=failure, header=header, phase=phase):
                    calls, attempts = self._run_streamed_502(phase, header, failures[failure])
                    self.assertEqual(sizes, calls)
                    self.assertEqual(categories, [a['error_category'] for a in attempts
                                                  if a['outcome'] != 'accepted'])
        # #3373: an unread exact seed refusal behind one SDK retry stops after
        # the first request for both real HTTP/1.1 TCP streams and ByteStream.
        raw = b'{"error":{"code":"unsupported_parameter","param":"seed"}}'
        for phase in ('segment', 'attribute'):
            with self.subTest(phase=phase, control='seed_bytestream'):
                calls, attempts = self._run_streamed_502(
                    phase, None, None, body=lambda: httpx2.ByteStream(raw))
                self.assertEqual([2], calls)
                self.assertTrue(attempts[0].get('permanent'))
                self.assertEqual('error.llm.unsupported_parameter', attempts[0].get('message_key'))
            with self.subTest(phase=phase, control='seed_tcp'):
                calls, attempts = self._run_tcp_streamed_502(phase, 502, [raw])
                self.assertEqual([2], calls)
                self.assertTrue(attempts[0].get('permanent'))
                self.assertEqual('error.llm.unsupported_parameter', attempts[0].get('message_key'))

    def test_streamed_refusal_bounded_peek_protections(self):
        import gzip
        import llm_provider

        seed_raw = b'{"error":{"code":"unsupported_parameter","param":"seed"}}'
        bom_seed_raw = b'\xef\xbb\xbf' + seed_raw
        effort_raw = (b'{"error":{"code":"unsupported_parameter","param":"reasoning_effort",'
                      b'"message":"reasoning_effort high is not supported."}}')
        nested_auth_raw = b'{"error":{"error":{"code":"invalid_api_key","message":"This token expired."}}}'
        relay_raw = b'{"error":{"code":"relay_unavailable","message":"The relay is saturated."}}'

        for label, status, chunks, expected_key in (
                ('effort_502', 502, [effort_raw], 'error.llm.unsupported_parameter'),
                ('effort_500', 500, [effort_raw], 'error.llm.effort_unsupported'),
                ('nested_auth_502', 502, [nested_auth_raw], 'error.llm.auth'),
                ('multichunk_seed_502', 502, [seed_raw[:25], seed_raw[25:]], 'error.llm.unsupported_parameter'),
                ('bom_split_seed_502', 502, [bom_seed_raw[:2], bom_seed_raw[2:15], bom_seed_raw[15:]],
                 'error.llm.unsupported_parameter')):
            for phase in ('segment', 'attribute'):
                with self.subTest(case=label, phase=phase):
                    calls, attempts = self._run_tcp_streamed_502(phase, status, chunks)
                    self.assertEqual([2], calls)
                    self.assertTrue(attempts[0].get('permanent'))
                    self.assertEqual(expected_key, attempts[0].get('message_key'))

        oversized = b' ' * 9000 + seed_raw
        gzip_iterated = []

        class GzipSeedBody(httpx2.SyncByteStream):
            def __iter__(self):
                gzip_iterated.append(True)
                yield gzip.compress(seed_raw)

        bad_bodies = (
            ('oversized_body', lambda: httpx2.ByteStream(oversized), {}),
            ('oversized_cl', lambda: httpx2.ByteStream(seed_raw), {'content-length': '9000'}),
            ('negative_cl', lambda: httpx2.ByteStream(seed_raw), {'content-length': '-1'}),
            ('bad_cl', lambda: httpx2.ByteStream(seed_raw), {'content-length': 'abc'}),
            ('gzip', GzipSeedBody, {'content-encoding': 'gzip'}),
            ('retry_after', lambda: httpx2.ByteStream(seed_raw), {'retry-after': '1'}),
            ('retry_after_ms', lambda: httpx2.ByteStream(seed_raw), {'retry-after-ms': '500'}),
            ('invalid_json', lambda: httpx2.ByteStream(b'{bad'), {}),
            ('duplicate_key', lambda: httpx2.ByteStream(
                b'{"error":{"code":"unsupported_parameter","param":"max_tokens","param":"seed"}}'), {}),
            ('deep_json', lambda: httpx2.ByteStream(
                b'{"error":{"detail":' + b'[' * 1100 + b'{}' + b']' * 1100 + b'}}'), {}),
            ('invalid_utf8', lambda: httpx2.ByteStream(
                b'{"error":{"code":"unsupported_parameter","param":"seed","message":"\xff"}}'), {}),
        )
        for label, factory, headers in bad_bodies:
            with self.subTest(case=label):
                gzip_iterated.clear()
                calls, attempts = self._run_streamed_502('segment', None, None, body=factory,
                                                         headers=headers, once=True)
                self.assertEqual([2, 2], calls)
                self.assertEqual([], [a for a in attempts if a['outcome'] != 'accepted'])
                if label == 'gzip':
                    self.assertEqual([], gzip_iterated)

        # Real TCP oversized chunked body is never misclassified as a refusal.
        calls, attempts = self._run_tcp_streamed_502(
            'segment', 502, [seed_raw, b' ' * 9000], once=True)
        self.assertEqual([2, 2], calls)
        self.assertEqual([], [a for a in attempts if a['outcome'] != 'accepted'])

        # Mixed retry sequence (transient first, exact refusal second) still
        # follows the retry-history rule rather than treating request 2 as request 1.
        seq = iter([relay_raw, seed_raw, seed_raw])
        calls, _ = self._run_streamed_502('segment', None, None, body=lambda: httpx2.ByteStream(next(seq)))
        self.assertEqual([2, 2, 2, 1, 1], calls)

        # Already-consumed 502 uses the buffered check; unread refusal closes the
        # stream and keeps its exact body; unread non-refusal leaves _content unset
        # and stays open so close() or read() releases the stream exactly once.
        with llm_provider.apply_script_split_policy(), \
                OpenAI(api_key='fixture', max_retries=1, base_url='http://provider.test/v1') as client:
            consumed = httpx2.Response(502, stream=httpx2.ByteStream(seed_raw))
            consumed.read()
            self.assertFalse(client._should_retry(consumed))
            unread_refusal = httpx2.Response(502, stream=httpx2.ByteStream(seed_raw))
            self.assertIs(False, client._should_retry(unread_refusal))
            self.assertTrue(unread_refusal.is_stream_consumed)
            self.assertTrue(unread_refusal.is_closed)
            self.assertEqual(seed_raw, unread_refusal.content)
            unread_relay = httpx2.Response(502, stream=httpx2.ByteStream(relay_raw))
            self.assertTrue(client._should_retry(unread_relay))
            self.assertFalse(unread_relay.is_closed)
            self.assertFalse(hasattr(unread_relay, '_content'))
            self.assertEqual(relay_raw, unread_relay.read())
            self.assertTrue(unread_relay.is_closed)

    def test_streamed_refusal_boundary_and_header_guards(self):
        """Pin header, size, stream-shape, replay, pool, timeout, and deadline guards."""
        import socket
        import time
        import llm_provider
        from openai._base_client import _RequestBodyReplay

        seed_raw = b'{"error":{"code":"unsupported_parameter","param":"seed"}}'
        exact_8192 = seed_raw + b' ' * (8192 - len(seed_raw))
        over_8193 = seed_raw + b' ' * (8193 - len(seed_raw))

        class NotSyncStream:
            def __iter__(self):
                yield seed_raw

        class SubclassByteStream(httpx2.ByteStream):
            pass

        with llm_provider.apply_script_split_policy(), \
                OpenAI(api_key='fixture', max_retries=1, base_url='http://provider.test/v1') as client:
            self.assertIsNone(llm_provider.read_script_refusal(
                SimpleNamespace(status_code=503, body=json.loads(seed_raw))))
            closed_retry_after = httpx2.Response(502, headers={'retry-after': '1'}, content=seed_raw)
            self.assertIsNone(llm_provider.read_script_refusal(closed_retry_after))

            retry_true_headers = httpx2.Headers([(b'x-should-retry', b'true')])
            unread_retry_true = httpx2.Response(502, headers=retry_true_headers, stream=httpx2.ByteStream(seed_raw))
            self.assertIs(True, client._should_retry(unread_retry_true))
            self.assertFalse(unread_retry_true.is_closed)
            unread_retry_true.close()

            unread_503 = httpx2.Response(503, stream=httpx2.ByteStream(seed_raw))
            self.assertIs(True, client._should_retry(unread_503))
            self.assertFalse(unread_503.is_closed)
            unread_503.close()

            for header, value in (('retry-after', '0'), ('retry-after-ms', '0')):
                with self.subTest(zero_header=header):
                    resp = httpx2.Response(502, headers={header: value}, stream=httpx2.ByteStream(seed_raw))
                    self.assertIs(False, client._should_retry(resp))
                    self.assertTrue(resp.is_stream_consumed)
                    self.assertTrue(resp.is_closed)

        # Stream-shape, content-encoding, content-length, and byte-cap boundaries.
        consumed = httpx2.Response(502, stream=httpx2.ByteStream(seed_raw))
        consumed.read()
        self.assertIsNone(llm_provider._read_bounded_script_response_body(consumed))
        self.assertIsNone(llm_provider._read_bounded_script_response_body(
            SimpleNamespace(is_stream_consumed=False, stream=NotSyncStream(), headers={})))
        self.assertIsNone(llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, stream=SubclassByteStream(seed_raw))))

        # Non-HTTP/1.1 httpcore-like wrapper is never peeked.
        class NonH11CoreStream(httpx2.SyncByteStream):
            def __iter__(self):
                raise AssertionError('non-HTTP/1.1 pool stream must not be entered')

        class FakeBoundStream(httpx2.SyncByteStream):
            def __init__(self, inner):
                self._httpcore_stream = inner

            def __iter__(self):
                yield from self._httpcore_stream

        self.assertIsNone(llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, stream=FakeBoundStream(NonH11CoreStream()))))

        identity_headers = httpx2.Headers([(b'content-encoding', b' IDENTITY ')])
        self.assertEqual(seed_raw, llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, headers=identity_headers, stream=httpx2.ByteStream(seed_raw))))
        self.assertIsNone(llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, headers={'content-encoding': 'zstd'}, stream=httpx2.ByteStream(seed_raw))))
        self.assertEqual(seed_raw, llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, headers={'content-length': str(len(seed_raw))}, stream=httpx2.ByteStream(seed_raw))))
        self.assertEqual(b'', llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, headers={'content-length': '0'}, stream=httpx2.ByteStream(b''))))
        self.assertEqual(exact_8192, llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, headers={'content-length': '8192'}, stream=httpx2.ByteStream(exact_8192))))
        self.assertIsNone(llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, headers={'content-length': '8193'}, stream=httpx2.ByteStream(over_8193))))
        self.assertIsNone(llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, stream=httpx2.ByteStream(over_8193))))

        # _PrefixReplayStream replays chunks then delegates remaining reads and single close.
        import h11

        def make_conn(raw_reads, *, req_read_timeout=None, initial_bytes=b'', their_state=None):
            h11_conn = h11.Connection(h11.CLIENT)
            h11_conn.send(h11.Request(method='POST', target='/v1/chat',
                                      headers=[('host', 'x'), ('content-length', '2')]))
            h11_conn.send(h11.Data(data=b'{}'))
            h11_conn.send(h11.EndOfMessage())
            if initial_bytes:
                h11_conn.receive_data(initial_bytes)
                h11_conn.next_event()  # consume Response header event
            if their_state is not None:
                h11_conn._cstate.states[h11.SERVER] = their_state

            timeout_calls = []
            read_calls = []
            sock_box = SimpleNamespace(
                _timeout=4.0,
                gettimeout=lambda: sock_box._timeout,
                settimeout=lambda value: (timeout_calls.append(value), setattr(sock_box, '_timeout', value)),
            )
            read_iter = iter(raw_reads)

            def fake_read(_max_bytes, timeout=None):
                read_calls.append(timeout)
                item = next(read_iter, b'')
                if isinstance(item, BaseException):
                    raise item
                return item

            net = SimpleNamespace(
                read=fake_read,
                get_extra_info=lambda name: sock_box if name == 'socket' else None,
            )
            conn = SimpleNamespace(_h11_state=h11_conn, _network_stream=net, READ_NUM_BYTES=65536)
            extensions = {} if req_read_timeout is None else {'timeout': {'read': req_read_timeout}}
            http11_stream = SimpleNamespace(_request=SimpleNamespace(extensions=extensions))
            return http11_stream, conn, sock_box, timeout_calls, read_calls

        replay_events = []

        class RemainingStream(httpx2.SyncByteStream):
            elapsed = 'elapsed-marker'

            def __iter__(self):
                replay_events.append('iter_remaining')
                yield b'tail'

            def close(self):
                replay_events.append('close')

        replay = llm_provider._PrefixReplayStream(RemainingStream(), [b'head'], eof=False)
        self.assertEqual('elapsed-marker', replay.elapsed)
        self.assertEqual([b'head', b'tail'], list(replay))
        replay.close()
        self.assertEqual(['iter_remaining', 'close'], replay_events)

        replay_events.clear()
        replay_eof = llm_provider._PrefixReplayStream(RemainingStream(), [b'only'], eof=True)
        self.assertEqual([b'only'], list(replay_eof))
        replay_eof.close()
        self.assertEqual(['close'], replay_events)

        class PlainStream(httpx2.SyncByteStream):
            def __iter__(self):
                return iter(())

        self.assertIsNone(llm_provider._PrefixReplayStream(PlainStream(), [], eof=True).elapsed)
        with self.assertRaises(TypeError):
            llm_provider._PrefixReplayStream(PlainStream(), [], True)

        # Direct _iter_wrapped_streams cycle and termination guards.
        import itertools
        leaf = SimpleNamespace()
        self.assertEqual([leaf], list(itertools.islice(llm_provider._iter_wrapped_streams(leaf), 5)))
        cyc_a = SimpleNamespace()
        cyc_b = SimpleNamespace(_stream=cyc_a)
        cyc_a._stream = cyc_b
        self.assertEqual([cyc_a, cyc_b], list(itertools.islice(llm_provider._iter_wrapped_streams(cyc_a), 5)))

        # Direct _find_http11_stream and _find_in_memory_bytestream negative guards.
        valid_h11 = make_conn([])[1]._h11_state
        valid_net = SimpleNamespace(read=lambda _n, timeout=None: b'')
        for label, bad_conn in (
                ('no_h11', SimpleNamespace(_network_stream=valid_net, READ_NUM_BYTES=65536)),
                ('no_read', SimpleNamespace(_h11_state=valid_h11, _network_stream=SimpleNamespace(), READ_NUM_BYTES=65536)),
                ('no_read_num_bytes', SimpleNamespace(_h11_state=valid_h11, _network_stream=valid_net))):
            with self.subTest(bad_http11_conn=label):
                self.assertIsNone(llm_provider._find_http11_stream(SimpleNamespace(_connection=bad_conn)))
        bad_bs = httpx2.ByteStream((b'x' for _ in ()))
        self.assertIsNone(llm_provider._find_in_memory_bytestream(bad_bs))

        # Direct unit check: _read_bounded_script_response_body wraps completed HTTP/1.1
        # streams in _PrefixReplayStream(eof=True) without issuing another network read.
        h_done, conn_done, _, _, done_reads = make_conn(
            [AssertionError('must not read after EndOfMessage')],
            initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 2\r\n\r\n{}')

        class DoneHttp11Stream(httpx2.SyncByteStream):
            _connection = conn_done
            _request = h_done._request

            def __iter__(self):
                raise AssertionError('must not re-enter completed HTTP/1.1 stream')

        done_resp = httpx2.Response(502, stream=DoneHttp11Stream())
        self.assertEqual(b'{}', llm_provider._read_bounded_script_response_body(done_resp))
        self.assertEqual([], done_reads)
        self.assertIsInstance(done_resp.stream, llm_provider._PrefixReplayStream)
        self.assertTrue(done_resp.stream._eof)

        # Non-SyncByteStream carrying HTTP/1.1 attributes is rejected before peeking.
        h_fake, conn_fake, _, _, _ = make_conn(
            [], initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 2\r\n\r\n{}')

        class FakeNotSyncWithH11:
            _connection = conn_fake
            _request = h_fake._request

            def __iter__(self):
                raise AssertionError('non-SyncByteStream must not be entered')

        self.assertIsNone(llm_provider._read_bounded_script_response_body(
            SimpleNamespace(is_stream_consumed=False, stream=FakeNotSyncWithH11(), headers={})))

        # content-encoding lexicographically below "identity" (e.g. gzip) is rejected on ByteStream.
        self.assertIsNone(llm_provider._read_bounded_script_response_body(
            httpx2.Response(502, headers={'content-encoding': 'gzip'}, stream=httpx2.ByteStream(seed_raw))))

        # _read_bounded_script_response_body forwards http11_stream request timeout and
        # leaves response.stream unwrapped when 0 bytes were read and EOF was not reached.
        h_zero, conn_zero, _, _, zero_reads = make_conn(
            [AssertionError('must not read with zero request read timeout')],
            req_read_timeout=0.0,
            initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 50\r\n\r\n')

        class ZeroTimeoutHttp11Stream(httpx2.SyncByteStream):
            _connection = conn_zero
            _request = h_zero._request

            def __iter__(self):
                raise AssertionError('must not iterate unread stream')

        zero_stream = ZeroTimeoutHttp11Stream()
        zero_resp = httpx2.Response(502, stream=zero_stream)
        with patch.object(llm_provider.time, 'monotonic', return_value=10.0):
            self.assertIsNone(llm_provider._read_bounded_script_response_body(zero_resp))
        self.assertEqual([], zero_reads)
        self.assertIs(zero_resp.stream, zero_stream)

        # Content-Length: 0 HTTP/1.1 stream (chunks=[], reached_eof=True) is still wrapped with eof=True.
        h_empty, conn_empty, _, _, empty_reads = make_conn(
            [AssertionError('must not read after Content-Length: 0')],
            initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n')

        class EmptyHttp11Stream(httpx2.SyncByteStream):
            _connection = conn_empty
            _request = h_empty._request

            def __iter__(self):
                raise AssertionError('must not re-enter completed empty HTTP/1.1 stream')

        empty_resp = httpx2.Response(502, stream=EmptyHttp11Stream())
        self.assertEqual(b'', llm_provider._read_bounded_script_response_body(empty_resp))
        self.assertEqual([], empty_reads)
        self.assertIsInstance(empty_resp.stream, llm_provider._PrefixReplayStream)
        self.assertTrue(empty_resp.stream._eof)

        # Real TCP rewind()==False: lossless replay, closed response, zero leaked pool slots.
        from openai import InternalServerError
        oversized_9kb = b'{"error":{"message":"' + b'A' * 9000 + b'"}}'
        small_nonrefusal = b'{"error":{"code":"relay_unavailable","message":"busy"}}'
        for label, payload in (
                ('oversized_9kb', oversized_9kb),
                ('over_8193', over_8193),
                ('small_nonrefusal', small_nonrefusal)):
            def chunked_handler(conn, _idx, _body, payload=payload):
                conn.sendall(
                    b'HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\n'
                    b'Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n'
                )
                for off in range(0, len(payload), 4096):
                    part = payload[off:off + 4096]
                    conn.sendall(f'{len(part):x}\r\n'.encode() + part + b'\r\n')
                conn.sendall(b'0\r\n\r\n')

            srv, port, stop, threads = self._start_tcp_http_server(chunked_handler)
            try:
                with self.subTest(rewind_false=label), patch('time.sleep'), \
                        patch.object(_RequestBodyReplay, 'rewind', return_value=False), \
                        OpenAI(api_key='fixture', max_retries=1, timeout=3.0,
                               base_url=f'http://127.0.0.1:{port}/v1') as client:
                    client._should_stream_response_body = Mock(return_value=True)
                    with llm_provider.apply_script_split_policy():
                        llm_provider.begin_script_attempt()
                        with self.assertRaises(InternalServerError) as caught:
                            client.chat.completions.create(
                                model='fixture', messages=[{'role': 'user', 'content': 'hi'}])
                    resp = caught.exception.response
                    self.assertTrue(hasattr(resp, '_content'), 'non-refusal response body was not read')
                    self.assertEqual(payload, resp.content)
                    self.assertTrue(resp.is_closed)
                    self.assertEqual(0, len(client._client._transport._pool._requests))
                    self.assertGreaterEqual(resp.elapsed.total_seconds(), 0.0)
            finally:
                stop.set()
                srv.close()
                for t in threads:
                    t.join(2.0)

        # Real TCP exact_8192 chunked refusal stops at 1 request.
        exact_reqs = [0]

        def exact_handler(conn, _idx, _body):
            exact_reqs[0] += 1
            conn.sendall(
                b'HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\n'
                b'Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n'
            )
            for part in (exact_8192[:4096], exact_8192[4096:]):
                conn.sendall(f'{len(part):x}\r\n'.encode() + part + b'\r\n')
            conn.sendall(b'0\r\n\r\n')

        srv, port, stop, threads = self._start_tcp_http_server(exact_handler)
        try:
            with patch('time.sleep'), \
                    OpenAI(api_key='fixture', max_retries=1, timeout=3.0,
                           base_url=f'http://127.0.0.1:{port}/v1') as client:
                client._should_stream_response_body = Mock(return_value=True)
                with llm_provider.apply_script_split_policy():
                    llm_provider.begin_script_attempt()
                    with self.assertRaises(InternalServerError) as caught:
                        client.chat.completions.create(
                            model='fixture', messages=[{'role': 'user', 'content': 'hi'}])
                self.assertEqual(1, exact_reqs[0])
                self.assertEqual(exact_8192, caught.exception.response.content)
                self.assertTrue(caught.exception.response.is_closed)
                self.assertEqual(0, len(client._client._transport._pool._requests))
        finally:
            stop.set()
            srv.close()
            for t in threads:
                t.join(2.0)

        # Real TCP slow-split 502 with rewind()==False preserves both chunks losslessly.
        part1 = b'{"error":{"code":"relay_unavailable",'
        part2 = b'"message":"The relay is saturated."}}'
        full_body = part1 + part2

        def slow_split_handler(conn, _idx, _body):
            conn.sendall(
                f'HTTP/1.1 502 Bad Gateway\r\nContent-Type: application/json\r\n'
                f'Content-Length: {len(full_body)}\r\nConnection: close\r\n\r\n'.encode()
            )
            time.sleep(0.02)
            conn.sendall(part1)
            time.sleep(0.35)
            conn.sendall(part2)

        srv, port, stop, threads = self._start_tcp_http_server(slow_split_handler)
        try:
            with patch.object(_RequestBodyReplay, 'rewind', return_value=False), \
                    OpenAI(api_key='fixture', max_retries=1, timeout=3.0,
                           base_url=f'http://127.0.0.1:{port}/v1') as client:
                client._should_stream_response_body = Mock(return_value=True)
                with llm_provider.apply_script_split_policy():
                    llm_provider.begin_script_attempt()
                    with self.assertRaises(InternalServerError) as caught:
                        client.chat.completions.create(
                            model='fixture', messages=[{'role': 'user', 'content': 'hi'}])
                resp = caught.exception.response
                self.assertEqual(full_body, resp.content)
                self.assertTrue(resp.is_closed)
                self.assertEqual(0, len(client._client._transport._pool._requests))
        finally:
            stop.set()
            srv.close()
            for t in threads:
                t.join(2.0)

        # Real TCP Content-Length: 0 keep-alive 502 followed by 200 OK reuses pool cleanly.
        ok_body = json.dumps({'choices': [{'index': 0, 'finish_reason': 'stop',
            'message': {'role': 'assistant', 'content': 'ok'}}]}).encode()

        def cl0_keepalive_handler(conn, _idx, _body):
            conn.sendall(b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n')
            # Drain second request on the same keep-alive connection.
            if self._read_http_request(conn) is not None:
                conn.sendall(
                    f'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n'
                    f'Content-Length: {len(ok_body)}\r\nConnection: keep-alive\r\n\r\n'.encode()
                    + ok_body
                )

        srv, port, stop, threads = self._start_tcp_http_server(cl0_keepalive_handler)
        try:
            with patch('time.sleep'), \
                    OpenAI(api_key='fixture', max_retries=1, timeout=3.0,
                           base_url=f'http://127.0.0.1:{port}/v1') as client:
                client._should_stream_response_body = Mock(return_value=True)
                with llm_provider.apply_script_split_policy():
                    llm_provider.begin_script_attempt()
                    resp = client.chat.completions.create(
                        model='fixture', messages=[{'role': 'user', 'content': 'hi'}])
                self.assertEqual('ok', resp.choices[0].message.content)
                self.assertEqual(0, len(client._client._transport._pool._requests))
        finally:
            stop.set()
            srv.close()
            for t in threads:
                t.join(2.0)

        # Real TCP truncated Content-Length and invalid chunk framing preserve RemoteProtocolError.
        for label, wire in (
                ('truncated_cl', b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{"err'),
                ('bad_chunk', b'HTTP/1.1 502 Bad Gateway\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\nZZZ\r\n')):
            def bad_wire_handler(conn, _idx, _body, wire=wire):
                conn.sendall(wire)

            srv, port, stop, threads = self._start_tcp_http_server(bad_wire_handler)
            try:
                with self.subTest(bad_wire=label), patch('time.sleep'), \
                        patch.object(_RequestBodyReplay, 'rewind', return_value=False), \
                        OpenAI(api_key='fixture', max_retries=1, timeout=3.0,
                               base_url=f'http://127.0.0.1:{port}/v1') as client:
                    client._should_stream_response_body = Mock(return_value=True)
                    with llm_provider.apply_script_split_policy():
                        llm_provider.begin_script_attempt()
                        with self.assertRaises(httpx2.RemoteProtocolError):
                            client.chat.completions.create(
                                model='fixture', messages=[{'role': 'user', 'content': 'hi'}])
                    self.assertEqual(0, len(client._client._transport._pool._requests))
            finally:
                stop.set()
                srv.close()
                for t in threads:
                    t.join(2.0)

        # Direct unit checks for _peek_http11_body budget capping, timeout restore,
        # deadline enforcement after a Data event, and SEND_RESPONSE EOF guard.
        # Request read timeout shorter than 0.25 caps read budget and restores socket timeout.
        h_stream, conn, sock_box, timeout_calls, read_calls = make_conn(
            [socket.timeout('slow')], req_read_timeout=0.05,
            initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 50\r\n\r\n')
        chunks, eof = llm_provider._peek_http11_body(h_stream, conn)
        self.assertEqual(([], False), (chunks, eof))
        self.assertEqual(1, len(read_calls))
        self.assertAlmostEqual(0.05, read_calls[0], delta=0.02)
        self.assertEqual([4.0], timeout_calls)
        self.assertEqual(4.0, sock_box._timeout)

        # Request read timeout == 0 avoids network read when h11 needs data (remaining == 0.0).
        h_stream, conn, _, _, read_calls = make_conn(
            [b'never'], req_read_timeout=0.0,
            initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 50\r\n\r\n')
        with patch.object(llm_provider.time, 'monotonic', return_value=10.0):
            self.assertEqual(([], False), llm_provider._peek_http11_body(h_stream, conn))
        self.assertEqual([], read_calls)

        # Clock reaching deadline right after a Data event stops before reading a
        # second already-buffered Data chunk and returns eof=False.
        h_stream, conn, _, _, read_calls = make_conn(
            [], req_read_timeout=0.25,
            initial_bytes=(b'HTTP/1.1 502 Bad Gateway\r\nTransfer-Encoding: chunked\r\n\r\n'
                           b'5\r\nhello\r\n5\r\nworld\r\n'))
        with patch.object(llm_provider.time, 'monotonic', side_effect=[10.0, 10.25]):
            chunks, eof = llm_provider._peek_http11_body(h_stream, conn)
        self.assertEqual(([b'hello'], False), (chunks, eof))
        self.assertEqual([], read_calls)

        # Empty read while their_state is SEND_RESPONSE stops without feeding EOF to h11.
        h_stream, conn, _, _, read_calls = make_conn([], their_state=h11.SEND_RESPONSE)
        self.assertEqual(([], False), llm_provider._peek_http11_body(h_stream, conn))
        self.assertEqual(1, len(read_calls))
        self.assertEqual(h11.SEND_RESPONSE, conn._h11_state.their_state)

        # Negative req_read_timeout is ignored so the default 0.25s budget still runs.
        h_stream, conn, _, _, read_calls = make_conn(
            [socket.timeout('slow')], req_read_timeout=-0.5,
            initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 50\r\n\r\n')
        with patch.object(llm_provider.time, 'monotonic', return_value=10.0):
            self.assertEqual(([], False), llm_provider._peek_http11_body(h_stream, conn))
        self.assertEqual([0.25], read_calls)

        # If sock.gettimeout() fails with OSError, finally must not call sock.settimeout(None).
        h_stream, conn, _, timeout_calls, read_calls = make_conn(
            [socket.timeout('slow')], req_read_timeout=0.05,
            initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 50\r\n\r\n')
        def fail_gettimeout():
            raise OSError('no timeout')
        bad_sock = SimpleNamespace(
            gettimeout=fail_gettimeout,
            settimeout=lambda value: timeout_calls.append(value),
        )
        conn._network_stream.get_extra_info = lambda name: bad_sock if name == 'socket' else None
        self.assertEqual(([], False), llm_provider._peek_http11_body(h_stream, conn))
        self.assertEqual(1, len(read_calls))
        self.assertEqual([], timeout_calls)

        # Exact 8193-byte HTTP/1.1 body exceeds _SCRIPT_REFUSAL_MAX_BYTES even in one Data event.
        h_stream, conn, _, _, read_calls = make_conn(
            [AssertionError('must not read after oversize')],
            initial_bytes=(f'HTTP/1.1 502 Bad Gateway\r\nContent-Length: {len(over_8193)}\r\n\r\n'.encode()
                           + over_8193))
        self.assertEqual(([over_8193], False), llm_provider._peek_http11_body(h_stream, conn))
        self.assertEqual([], read_calls)

        # Clock strictly past deadline right after a Data event stops before the next chunk.
        h_stream, conn, _, _, read_calls = make_conn(
            [], req_read_timeout=0.25,
            initial_bytes=(b'HTTP/1.1 502 Bad Gateway\r\nTransfer-Encoding: chunked\r\n\r\n'
                           b'5\r\nhello\r\n5\r\nworld\r\n'))
        with patch.object(llm_provider.time, 'monotonic',
                          side_effect=itertools.chain([10.0], itertools.repeat(10.30))):
            self.assertEqual(([b'hello'], False), llm_provider._peek_http11_body(h_stream, conn))
        self.assertEqual([], read_calls)

        # h11.PAUSED is treated as EOF without issuing a network read.
        h_paused, conn_paused, _, _, paused_reads = make_conn(
            [AssertionError('must not read on PAUSED')])
        conn_paused._h11_state = SimpleNamespace(next_event=lambda: h11.PAUSED)
        self.assertEqual(([], True), llm_provider._peek_http11_body(h_paused, conn_paused))
        self.assertEqual([], paused_reads)

        # Any unexpected h11 event stops immediately with eof=False instead of looping.
        ev_iter = iter([object()])
        h_other, conn_other, _, _, other_reads = make_conn(
            [AssertionError('must not read on unexpected event')])
        def next_unexpected():
            try:
                return next(ev_iter)
            except StopIteration:
                raise AssertionError('looped past unexpected h11 event') from None
        conn_other._h11_state = SimpleNamespace(next_event=next_unexpected)
        self.assertEqual(([], False), llm_provider._peek_http11_body(h_other, conn_other))
        self.assertEqual([], other_reads)

        # Clock strictly past deadline on NEED_DATA avoids calling network_stream.read().
        h_past, conn_past, _, _, past_reads = make_conn(
            [AssertionError('must not read when remaining < 0')],
            req_read_timeout=0.25,
            initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\nContent-Length: 50\r\n\r\n')
        with patch.object(llm_provider.time, 'monotonic', side_effect=[10.0, 10.30]):
            self.assertEqual(([], False), llm_provider._peek_http11_body(h_past, conn_past))
        self.assertEqual([], past_reads)

        # Empty read while their_state is SEND_BODY feeds EOF to h11 so close-delimited body completes.
        h_close, conn_close, _, _, close_reads = make_conn(
            [b''], initial_bytes=b'HTTP/1.1 502 Bad Gateway\r\n\r\n{}')
        self.assertEqual(([b'{}'], True), llm_provider._peek_http11_body(h_close, conn_close))
        self.assertEqual(1, len(close_reads))

        # Non-empty read while their_state is SEND_RESPONSE is still passed to receive_data().
        received_send_resp = []
        h_sr, conn_sr, _, _, sr_reads = make_conn([b'x'])
        conn_sr._h11_state = SimpleNamespace(
            their_state=h11.SEND_RESPONSE,
            next_event=lambda: h11.PAUSED if received_send_resp else h11.NEED_DATA,
            receive_data=lambda data: received_send_resp.append(data),
        )
        self.assertEqual(([], True), llm_provider._peek_http11_body(h_sr, conn_sr))
        self.assertEqual(1, len(sr_reads))
        self.assertEqual([b'x'], received_send_resp)

    @staticmethod
    def _read_http_request(conn):
        conn.settimeout(3.0)
        data = b''
        while b'\r\n\r\n' not in data:
            chunk = conn.recv(4096)
            if not chunk:
                return None
            data += chunk
        head, rest = data.split(b'\r\n\r\n', 1)
        length = 0
        for line in head.decode('latin-1').split('\r\n')[1:]:
            if line.lower().startswith('content-length:'):
                length = int(line.split(':', 1)[1].strip())
        while len(rest) < length:
            chunk = conn.recv(4096)
            if not chunk:
                break
            rest += chunk
        return rest

    @classmethod
    def _start_tcp_http_server(cls, handler):
        import socket
        import threading

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(('127.0.0.1', 0))
        srv.listen(32)
        port = srv.getsockname()[1]
        stop = threading.Event()
        req_num = [0]
        threads = []

        def accept_loop():
            srv.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break

                def run_conn(c=conn):
                    try:
                        body = cls._read_http_request(c)
                        if body is None:
                            return
                        req_num[0] += 1
                        handler(c, req_num[0], body)
                    except OSError:
                        pass
                    finally:
                        with contextlib.suppress(OSError):
                            c.close()

                t = threading.Thread(target=run_conn, name='handler', daemon=True)
                threads.append(t)
                t.start()

        accept_thread = threading.Thread(target=accept_loop, name='accept', daemon=True)
        threads.append(accept_thread)
        accept_thread.start()
        return srv, port, stop, threads

    def _run_tcp_streamed_502(self, phase, status, chunks, *, once=False, app_retries=1):
        from tests.test_recovery_validation_matrix import _prompt_batch

        names = {'North.': 'NELL', 'South.': 'OMAR'}
        calls = []
        attempts = []

        def handler(conn, _req_index, body):
            messages = json.loads(body)['messages']
            prompt = messages[-1]['content']
            if phase == 'segment':
                parts = [part for part in self.halves if part in prompt]
                calls.append(len(parts))
                reply = [{'type': 'NARRATOR', 'text': part} for part in parts]
            else:
                batch = _prompt_batch(prompt)
                if 'instruct' in messages[0]['content'].lower():
                    reply = [{'n': row['n'], 'instruct': 'Quiet.'} for row in batch]
                else:
                    calls.append(len(batch))
                    reply = [{'n': row['n'], 'speaker': names[row.get('head', row.get('text'))]}
                             for row in batch]
            if calls[-1] == 2 and not (once and len(calls) > 1):
                conn.sendall(
                    f'HTTP/1.1 {status} Error\r\nContent-Type: application/json\r\n'
                    f'Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n'.encode()
                )
                for chunk in chunks:
                    conn.sendall(f'{len(chunk):x}\r\n'.encode() + chunk + b'\r\n')
                conn.sendall(b'0\r\n\r\n')
                return
            payload = json.dumps({'choices': [{'index': 0, 'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': json.dumps(reply)}}]}).encode()
            conn.sendall(
                f'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n'
                f'Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n'.encode()
                + payload
            )

        srv, port, stop, threads = self._start_tcp_http_server(handler)
        try:
            params = LLMGenParams(max_tokens=500, segmentation='llm' if phase == 'segment' else 'quotes',
                                  structured_output='off', api_retry_limit=app_retries, temperature=0.2,
                                  retry_initial_delay_seconds=0, retry_max_delay_seconds=0)
            with patch('time.sleep'), contextlib.redirect_stdout(io.StringIO()), \
                    OpenAI(api_key='fixture', max_retries=1, timeout=4.0,
                           base_url=f'http://127.0.0.1:{port}/v1') as client:
                client._should_stream_response_body = Mock(return_value=True)
                if phase == 'segment':
                    try:
                        tp.segment_chunk_adaptively(client, 'fixture', self.source, params, attempt_sink=attempts)
                    except tp.PassExhausted:
                        pass
                else:
                    try:
                        tp.run_three_pass(client, 'fixture', '"North." "South."', params, 6000,
                                          on_exhaustion='keep', attribute_batch_size=2,
                                          attribution_attempt_sink=attempts,
                                          cast=_load_orchestration_fixture_cast(tuple(names.values())))
                    except tp.PassExhausted:
                        pass
        finally:
            stop.set()
            srv.close()
            for t in threads:
                t.join(2.0)
        return calls, attempts

    def _run_streamed_502(self, phase, header, failure, raw=None, body=None, once=False,
                          app_retries=1, status=502, headers=None):
        from tests.test_recovery_validation_matrix import _prompt_batch

        class ErrorBody(httpx2.SyncByteStream):
            def __iter__(self):
                if raw is not None:
                    yield raw
                    return
                yield b'{"error":'
                raise failure()

        names = {'North.': 'NELL', 'South.': 'OMAR'}
        calls = []
        attempts = []

        def respond(request):
            messages = json.loads(request.content)['messages']
            prompt = messages[-1]['content']
            if phase == 'segment':
                parts = [part for part in self.halves if part in prompt]
                calls.append(len(parts))
                reply = [{'type': 'NARRATOR', 'text': part} for part in parts]
            else:
                batch = _prompt_batch(prompt)
                if 'instruct' in messages[0]['content'].lower():
                    reply = [{'n': row['n'], 'instruct': 'Quiet.'} for row in batch]
                else:
                    calls.append(len(batch))
                    reply = [{'n': row['n'], 'speaker': names[row.get('head', row.get('text'))]}
                             for row in batch]
            if calls[-1] == 2 and not (once and len(calls) > 1):
                req_headers = dict(headers or {})
                if header is not None:
                    req_headers['x-should-retry'] = header
                return httpx2.Response(status, headers=req_headers, stream=(body or ErrorBody)())
            return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': json.dumps(reply)}}]})

        params = LLMGenParams(max_tokens=500, segmentation='llm' if phase == 'segment' else 'quotes',
                              structured_output='off', api_retry_limit=app_retries, temperature=0.2,
                              retry_initial_delay_seconds=0, retry_max_delay_seconds=0)
        with patch('time.sleep'), contextlib.redirect_stdout(io.StringIO()), \
                OpenAI(api_key='fixture', max_retries=1, base_url='http://provider.test/v1',
                       http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
            # Expose the unconsumed error stream to the retry decision.
            client._should_stream_response_body = Mock(return_value=True)
            if phase == 'segment':
                try:
                    tp.segment_chunk_adaptively(client, 'fixture', self.source, params, attempt_sink=attempts)
                except tp.PassExhausted:
                    pass
            else:
                try:
                    tp.run_three_pass(client, 'fixture', '"North." "South."', params, 6000,
                                      on_exhaustion='keep', attribute_batch_size=2,
                                      attribution_attempt_sink=attempts,
                                      cast=_load_orchestration_fixture_cast(tuple(names.values())))
                except tp.PassExhausted:
                    pass
        return calls, attempts

    def _check_wire_refusal(self, status, raw, *, permanent, retry=False, sdk_retries=0,
                            app_retries=None, broken_stage=None):
        from tests.test_recovery_validation_matrix import _prompt_batch

        names = {'North.': 'NELL', 'South.': 'OMAR'}
        for phase in ('segment', 'attribute'):
            calls = []
            broken = Mock(side_effect=RuntimeError('parser limit'))

            def respond(request, phase=phase, calls=calls, broken=broken):
                messages = json.loads(request.content)['messages']
                prompt = messages[-1]['content']
                if phase == 'segment':
                    parts = [part for part in self.halves if part in prompt]
                    calls.append(len(parts))
                    reply = [{'type': 'NARRATOR', 'text': part} for part in parts]
                else:
                    batch = _prompt_batch(prompt)
                    if 'instruct' in messages[0]['content'].lower():
                        reply = [{'n': row['n'], 'instruct': 'Quiet.'} for row in batch]
                    else:
                        calls.append(len(batch))
                        reply = [{'n': row['n'], 'speaker': names[row.get('head', row.get('text'))]}
                                 for row in batch]
                if calls[-1] == 2 and (not retry or len(calls) == 1):
                    if broken_stage:
                        if broken_stage == 'stream_error':
                            class FailingStream(httpx2.SyncByteStream):
                                def __iter__(self):
                                    broken()
                                    yield raw
                            return httpx2.Response(status, stream=FailingStream())
                        return httpx2.Response(status, stream=httpx2.ByteStream(raw))
                    return httpx2.Response(status, content=raw, headers={'content-type': 'application/json'})
                return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': json.dumps(reply)}}]})

            params = LLMGenParams(max_tokens=500, segmentation='llm' if phase == 'segment' else 'quotes',
                                  structured_output='off',
                                  api_retry_limit=int(retry) if app_retries is None else app_retries)
            with self.subTest(status=status, raw=raw, phase=phase, sdk_retries=sdk_retries), patch('time.sleep'), \
                    OpenAI(api_key='fixture', max_retries=sdk_retries, base_url='http://provider.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client, \
                    contextlib.redirect_stdout(io.StringIO()):
                if broken_stage:
                    if broken_stage == 'stream_error':
                        import llm_provider
                        real_peek = llm_provider._peek_http11_body

                        def broken_peek(h_stream, conn, broken=broken, real_peek=real_peek):
                            broken_h11 = SimpleNamespace(
                                next_event=broken,
                                their_state=conn._h11_state.their_state,
                                receive_data=conn._h11_state.receive_data,
                            )
                            broken_conn = SimpleNamespace(
                                _h11_state=broken_h11,
                                _network_stream=conn._network_stream,
                                READ_NUM_BYTES=conn.READ_NUM_BYTES,
                            )
                            return real_peek(h_stream, broken_conn)

                        with patch_family(LLM_PROVIDER_FAMILY, '_peek_http11_body', side_effect=broken_peek):
                            tcp_calls, _ = self._run_tcp_streamed_502(phase, status, [raw], once=True)
                        self.assertEqual([2, 2], tcp_calls)
                        broken.assert_called()
                        continue
                    # Expose the unconsumed error stream to the retry decision.
                    client._should_stream_response_body = Mock(return_value=True)
                if phase == 'segment':
                    rows = tp.segment_chunk_adaptively(client, 'fixture', self.source, params)
                    self.assertEqual([] if permanent else self.halves, [row['text'] for row in rows])
                else:
                    args = (client, 'fixture', '"North." "South."', params, 6000)
                    options = dict(on_exhaustion='keep', cast=_load_orchestration_fixture_cast(tuple(names.values())))
                    if permanent:
                        with self.assertRaises(tp.PassExhausted):
                            tp.run_three_pass(*args, **options)
                    else:
                        try:
                            rows = tp.run_three_pass(*args, **options)
                        except tp.PassExhausted as exc:
                            self.fail(f'unexpected permanent stop: {exc}')
                        self.assertEqual(list(names.values()), [row['speaker'] for row in rows])
                self.assertEqual([2] if permanent else ([2, 2] if retry else [2, 1, 1]), calls)
                if broken_stage == 'stream_error':
                    broken.assert_called()

    def test_diagnostic_resume_keeps_narration_instruction_after_context_outage(self):
        for south_failed in (False, True):
            with self.subTest(south_failed=south_failed):
                self._check_context_outage(south_failed)

    def _check_context_outage(self, south_failed):
        from llm_provider import FailoverClient
        from tests.test_recovery_validation_matrix import _prompt_batch

        names = {'North.': 'NELL', 'Nell paused.': 'NARRATOR', 'South.': 'OMAR'}
        calls = []
        resumed = False

        def respond(request):
            messages = json.loads(request.content)['messages']
            batch = _prompt_batch(messages[-1]['content'])
            texts = [row.get('head', row.get('text')) for row in batch]
            if 'instruct' in messages[0]['content'].lower():
                calls.append(('instruct', texts))
                reply = [{'n': row['n'], 'instruct': 'Firm.' if resumed else 'Quiet.'} for row in batch]
            else:
                calls.append(('attribute', texts))
                if not resumed and len(batch) > 1:
                    return httpx2.Response(400, json={'error': {'code': 'context_length_exceeded'}})
                if not resumed and (texts == ['Nell paused.'] or (south_failed and texts == ['South.'])):
                    raise httpx2.ConnectError('offline', request=request)
                reply = [{'n': row['n'], 'speaker': names[text]} for row, text in zip(batch, texts, strict=True)]
            return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': json.dumps(reply)}}]})

        with tempfile.TemporaryDirectory() as tmp, \
                OpenAI(api_key='fixture', max_retries=0, base_url='http://provider.test/v1',
                       http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as sdk, \
                contextlib.redirect_stdout(io.StringIO()), patch('time.sleep'):
            output = str(Path(tmp) / 'book.json')
            params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
            client = FailoverClient(sdk, 'fixture', sdk, 'secondary')
            client.failover({'category': 'connection_error', 'status_code': None})
            options = dict(attribute_batch_size=3, on_exhaustion='fallback', output_path=output,
                           cast=_load_orchestration_fixture_cast(('NELL', 'OMAR')), collect_all_failures=True)
            args = (client, 'fixture', '"North." Nell paused. "South."', params, 6000)
            tp.run_three_pass(*args, **options)
            checkpoint = Path(tp.three_pass_checkpoint_path(output))
            manifest = Path(tp.three_pass_manifest_path(output))
            first = json.loads(checkpoint.read_text())
            self.assertIn(('attribute', ['Nell paused.']), calls)
            self.assertIn(('attribute', ['South.']), calls)
            self.assertEqual([(2, 'api_error')] if south_failed else [],
                             [(f['entry'], f['reason']) for f in first['diagnostic_failures']])
            self.assertEqual('incomplete' if south_failed else 'complete', json.loads(manifest.read_text())['status'])
            self.assertEqual('Quiet.', first['annotated'][1]['instruct'])
            # Also resume an older checkpoint that wrongly marked context as a target.
            first['diagnostic_failures'].append({'pass': 'attribute', 'entry': 1, 'reason': 'api_error'})
            checkpoint.write_text(json.dumps(first))
            calls.clear()
            resumed = True
            result = tp.run_three_pass(*args, **options)
            final = json.loads(checkpoint.read_text())
            self.assertEqual([('attribute', ['Nell paused.', 'South.']), ('instruct', ['South.'])]
                             if south_failed else [], calls)
            self.assertEqual(list(names.values()), [row['speaker'] for row in result])
            self.assertEqual('Firm.' if south_failed else 'Quiet.', result[2]['instruct'])
            self.assertEqual(first['annotated'][:2], final['annotated'][:2])
            self.assertEqual([], final['diagnostic_failures'])
            self.assertEqual('complete', json.loads(manifest.read_text())['status'])

    def test_secondary_split_resume_preserves_accepted_sibling_and_its_instruction(self):
        for failed_index in (0, 1):
            for votes in (1, 3):
                with self.subTest(failed_index=failed_index, votes=votes):
                    self._check_secondary_resume(failed_index, votes)

    def test_later_sibling_reply_clears_only_its_own_outage(self):
        for failed_index in (0, 1):
            with self.subTest(failed_index=failed_index):
                self._check_secondary_resume(failed_index, 3, first_both_offline=True)

    def _check_secondary_resume(self, failed_index, votes, first_both_offline=False):
        from llm_provider import FailoverClient
        from tests.test_recovery_validation_matrix import _prompt_batch

        names = {'North.': 'NELL', 'South.': 'OMAR'}
        failed_text = list(names)[failed_index]
        calls = []
        resumed = False

        def respond(request):
            messages = json.loads(request.content)['messages']
            batch = _prompt_batch(messages[-1]['content'])
            texts = [row.get('head', row.get('text')) for row in batch]
            if 'instruct' in messages[0]['content'].lower():
                calls.append(('instruct', texts))
                reply = [{'n': row['n'], 'instruct': 'Firm.' if resumed else 'Quiet.'} for row in batch]
            else:
                calls.append(('attribute', texts))
                if not resumed and len(batch) > 1:
                    return httpx2.Response(400, json={'error': {'code': 'context_length_exceeded'}})
                if not resumed and (texts == [failed_text] or (first_both_offline and len(calls) <= 3)):
                    raise httpx2.ConnectError('offline', request=request)
                reply = [{'n': row['n'], 'speaker': names[failed_text if resumed else text]}
                         for row, text in zip(batch, texts, strict=True)]
            return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': json.dumps(reply)}}]})

        with tempfile.TemporaryDirectory() as tmp, \
                OpenAI(api_key='fixture', max_retries=0, base_url='http://provider.test/v1',
                       http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as sdk, \
                contextlib.redirect_stdout(io.StringIO()), patch('time.sleep'):
            output = str(Path(tmp) / 'book.json')
            params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
            client = FailoverClient(sdk, 'fixture', sdk, 'secondary')
            client.failover({'category': 'connection_error', 'status_code': None})
            options = dict(attribute_batch_size=2, on_exhaustion='fallback', output_path=output,
                           cast=_load_orchestration_fixture_cast(tuple(names.values())),
                           collect_all_failures=True, attribution_votes=votes)
            args = (client, 'fixture', '"North." "South."', params, 6000)
            attempts = []
            tp.run_three_pass(*args, **options, attribution_attempt_sink=attempts)
            checkpoint = Path(tp.three_pass_checkpoint_path(output))
            first = json.loads(checkpoint.read_text())
            self.assertEqual([('attribute', list(names)), ('attribute', ['North.']),
                              ('attribute', ['South.'])] * votes + [('instruct', list(names))], calls)
            self.assertEqual([(failed_index, 'api_error', attempts[1 + failed_index]['request_id'])],
                             [(f['entry'], f['reason'], f.get('request_id'))
                              for f in first['diagnostic_failures']])
            calls.clear()
            resumed = True
            result = tp.run_three_pass(*args, **options)
            final = json.loads(checkpoint.read_text())
            self.assertEqual([('attribute', [failed_text])] * votes + [('instruct', [failed_text])], calls)
            expected = list(names.values())
            if first_both_offline:
                # The first fallback still supplies the rows, even though a
                # later vote proves the sibling had a working connection.
                expected[1 - failed_index] = 'UNKNOWN'
            self.assertEqual(expected, [row['speaker'] for row in result])
            self.assertEqual('Firm.', result[failed_index]['instruct'])
            self.assertEqual(first['annotated'][1 - failed_index], final['annotated'][1 - failed_index])
            self.assertEqual([], final['diagnostic_failures'])

    def test_diagnostic_fallback_records_every_affected_row(self):
        params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
        for policy, size, failures in (
                ('keep', 1, [ConnectionError('offline')] * 2),
                ('fallback', 2, [ConnectionError('offline')])):
            client, calls = client_for(failures + [
                json.dumps([{'n': 0, 'instruct': 'Quiet.'}, {'n': 1, 'instruct': 'Firm.'}])])
            with self.subTest(policy=policy, failures=failures), tempfile.TemporaryDirectory() as tmp, \
                    contextlib.redirect_stdout(io.StringIO()):
                output = str(Path(tmp) / 'book.json')
                rows = tp.run_three_pass(client, 'fixture', '"First." "Second."', params, 6000,
                                         attribute_batch_size=size, on_exhaustion=policy,
                                         collect_all_failures=True, output_path=output)
                checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
                manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
                self.assertEqual([(0, 'api_error'), (1, 'api_error')],
                                 [(f['entry'], f['reason']) for f in checkpoint['diagnostic_failures']
                                  if f['pass'] == 'attribute'])
                self.assertEqual(manifest['diagnostic_failures'], checkpoint['diagnostic_failures'])
                self.assertEqual('incomplete', manifest['status'])
                self.assertEqual(['UNKNOWN', 'UNKNOWN'], [row['speaker'] for row in rows])
                self.assertEqual(len(failures) + 1, len(calls))

    def test_raised_vote_keeps_main_subdivision(self):
        """A vote that receives a reply or non-outage failure still subdivides."""
        for policy in ('keep', 'fail'):
            for votes in (3, 5):
                for position in range(votes):
                    for diagnostics in (False, True):
                        for sibling in ('accepted', 'busy', 'malformed'):
                            with self.subTest(policy=policy, votes=votes, position=position,
                                              diagnostics=diagnostics, sibling=sibling):
                                self._check_raised_vote(policy, votes, position, diagnostics, sibling)

    def _check_raised_vote(self, policy, votes, position, diagnostics, sibling):
        from tests.test_recovery_validation_matrix import _prompt_batch

        seeds = tp.vote_seeds(votes)
        names = {'North.': 'NELL', 'South.': 'OMAR'}
        calls = []

        def respond(request):
            payload = json.loads(request.content)
            batch = _prompt_batch(payload['messages'][-1]['content'])
            texts = [row.get('head', row.get('text')) for row in batch]
            if 'instruct' in payload['messages'][0]['content'].lower():
                calls.append(('instruct', len(texts)))
                content = json.dumps([{'n': row['n'], 'instruct': 'Even.'} for row in batch])
            else:
                calls.append((payload['seed'], len(texts)))
                if len(texts) > 1 and (payload['seed'] == seeds[position] or sibling == 'offline'):
                    raise httpx2.ConnectError('offline', request=request)
                if len(texts) > 1 and sibling == 'busy':
                    return httpx2.Response(400, json={'error': {'code': 'resource_busy'}})
                if len(texts) > 1 and sibling == 'malformed':
                    content = 'No array.'
                else:
                    content = json.dumps([{'n': row['n'], 'speaker': names[text]} for row, text in zip(batch, texts, strict=True)])
            return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': content}}]})

        with tempfile.TemporaryDirectory() as tmp, patch('time.sleep'), contextlib.redirect_stdout(io.StringIO()), \
                OpenAI(api_key='fixture', max_retries=0, base_url='http://provider.test/v1',
                       http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
            output = str(Path(tmp) / 'book.json')
            params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
            rows = tp.run_three_pass(client, 'fixture', '"North." "South."', params, 6000,
                                     on_exhaustion=policy, attribute_batch_size=2, attribution_votes=votes,
                                     collect_all_failures=diagnostics, output_path=output,
                                     cast=_load_orchestration_fixture_cast(('NELL', 'OMAR')))
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
        # Main's path: the window subdivides and each row gets every vote.
        # When vote 0 disconnects, #3371 checks vote 1 before ruling out an outage.
        pairs = [call for call in calls if call[1] == 2 and call[0] != 'instruct']
        expected_pairs = seeds[:2] if position == 0 else (seeds[:position + 1] if sibling == 'accepted' else seeds[:1])
        self.assertEqual(expected_pairs,
                         list(dict.fromkeys(seed for seed, _ in pairs)))
        self.assertEqual(seeds * 2,
                         [seed for seed, size in calls if size == 1])
        self.assertEqual(('instruct', 2), calls[-1])
        self.assertEqual([('North.', 'NELL'), ('South.', 'OMAR')],
                         [(row['text'], row['speaker']) for row in rows])
        self.assertEqual(('complete', 'done', None, []),
                         (manifest['status'], checkpoint['stage'], checkpoint.get('failed'),
                          checkpoint['diagnostic_failures']))

    def test_voted_full_outage_stops_without_subdividing(self):
        """#3371: a voted keep/fail window stops after every vote disconnects."""
        from tests.test_recovery_validation_matrix import _prompt_batch

        for votes in (2, 3, 5):
            seeds = tp.vote_seeds(votes)
            for policy in ('keep', 'fail'):
                for diagnostics in (False, True):
                    for api_retry_limit in ((0, 1) if votes == 3 and policy == 'keep' and not diagnostics else (0,)):
                        calls = []

                        def respond(request, calls=calls):
                            payload = json.loads(request.content)
                            calls.append((payload.get('seed'), len(_prompt_batch(payload['messages'][-1]['content']))))
                            raise httpx2.ConnectError('offline', request=request)

                        with self.subTest(votes=votes, policy=policy, diagnostics=diagnostics,
                                          api_retry_limit=api_retry_limit), \
                                tempfile.TemporaryDirectory() as tmp, patch('time.sleep'), \
                                contextlib.redirect_stdout(io.StringIO()), \
                                OpenAI(api_key='fixture', max_retries=0, base_url='http://provider.test/v1',
                                       http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
                            output = str(Path(tmp) / 'book.json')
                            params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off',
                                                  api_retry_limit=api_retry_limit,
                                                  retry_initial_delay_seconds=0, retry_max_delay_seconds=0)
                            if diagnostics:
                                rows = tp.run_three_pass(
                                    client, 'fixture', '"North." "South."', params, 6000,
                                    on_exhaustion=policy, attribute_batch_size=2, attribution_votes=votes,
                                    collect_all_failures=True, output_path=output,
                                    cast=_load_orchestration_fixture_cast(('NELL', 'OMAR')))
                                self.assertEqual([], rows)
                                checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
                                manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
                                self.assertEqual('incomplete', manifest['status'])
                                self.assertEqual([(0, 'api_error'), (1, 'api_error')],
                                                 [(f['entry'], f['reason']) for f in checkpoint['diagnostic_failures']])
                            else:
                                expected_exc = RuntimeError if policy == 'keep' else tp.PassExhausted
                                with self.assertRaisesRegex(expected_exc, 'attribute LLM unavailable'):
                                    tp.run_three_pass(
                                        client, 'fixture', '"North." "South."', params, 6000,
                                        on_exhaustion=policy, attribute_batch_size=2, attribution_votes=votes,
                                        output_path=output, cast=_load_orchestration_fixture_cast(('NELL', 'OMAR')))
                                checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
                                self.assertEqual(('attribute_failed', [0, 1]),
                                                 (checkpoint['stage'], checkpoint['failed']['indices']))
                            expected = [(seed, 2) for seed in seeds for _ in range(api_retry_limit + 1)]
                            self.assertEqual(expected, calls)

    def test_voted_partial_outage_after_first_disconnect_still_subdivides(self):
        from tests.test_recovery_validation_matrix import _prompt_batch

        seeds = tp.vote_seeds(3)
        names = {'North.': 'NELL', 'South.': 'OMAR'}
        for pattern in (['offline', 'accepted', 'accepted'],
                        ['offline', 'busy', 'offline'],
                        ['offline', 'malformed', 'offline'],
                        ['offline', 'offline', 'accepted']):
            for policy in ('keep', 'fail'):
                calls = []

                def respond(request, calls=calls, pattern=pattern):
                    payload = json.loads(request.content)
                    batch = _prompt_batch(payload['messages'][-1]['content'])
                    texts = [row.get('head', row.get('text')) for row in batch]
                    if 'instruct' in payload['messages'][0]['content'].lower():
                        calls.append(('instruct', len(texts)))
                        content = json.dumps([{'n': row['n'], 'instruct': 'Even.'} for row in batch])
                    else:
                        seed = payload['seed']
                        calls.append((seed, len(texts)))
                        if len(texts) > 1:
                            action = pattern[seeds.index(seed)]
                            if action == 'offline':
                                raise httpx2.ConnectError('offline', request=request)
                            if action == 'busy':
                                return httpx2.Response(400, json={'error': {'code': 'resource_busy'}})
                            if action == 'malformed':
                                content = 'No array.'
                            else:
                                content = json.dumps([{'n': row['n'], 'speaker': names[t]}
                                                      for row, t in zip(batch, texts, strict=True)])
                        else:
                            content = json.dumps([{'n': row['n'], 'speaker': names[t]}
                                                  for row, t in zip(batch, texts, strict=True)])
                    return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                        'message': {'role': 'assistant', 'content': content}}]})

                with self.subTest(pattern=pattern, policy=policy), patch('time.sleep'), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        OpenAI(api_key='fixture', max_retries=0, base_url='http://provider.test/v1',
                               http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
                    params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off',
                                          api_retry_limit=0)
                    rows = tp.run_three_pass(
                        client, 'fixture', '"North." "South."', params, 6000,
                        on_exhaustion=policy, attribute_batch_size=2, attribution_votes=3,
                        cast=_load_orchestration_fixture_cast(tuple(names.values())))
                    self.assertEqual(['NELL', 'OMAR'], [row['speaker'] for row in rows])
                    self.assertEqual(seeds * 2, [seed for seed, size in calls if size == 1])
                    stop_at = next(i for i, action in enumerate(pattern) if action != 'offline') + 1
                    self.assertEqual(seeds[:stop_at],
                                     list(dict.fromkeys(seed for seed, size in calls if size == 2 and seed != 'instruct')))

        # Direct exhaustion_sink shape guards: partial or missing outage evidence stops immediately.
        params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
        batch = [{'type': 'dialogue', 'text': 'North.'}, {'type': 'dialogue', 'text': 'South.'}]
        outage = {'outcome': 'api_error', 'transport_failure': True}
        for label, sinks, expect_calls, expect_observed, expect_sink in (
                ('all_outage', [[(0, outage), (1, outage)]] * 3, 3, 3, [(0, outage), (1, outage)]),
                ('missing_pos', [[(0, outage)]], 1, 1, []),
                ('partial_none', [[(0, outage), (1, outage)], [(0, outage), (1, None)]], 2, 2, []),
                ('extra_dup', [[(0, outage), (1, outage), (0, outage)]], 1, 1, [])):
            calls = []
            sink = []

            def fake(*args, calls=calls, sinks=sinks, **kwargs):
                idx = len(calls)
                calls.append(args[3].seed)
                kwargs['exhaustion_sink'].extend(sinks[min(idx, len(sinks) - 1)])
                raise tp.PassExhausted('offline')

            with self.subTest(direct=label), patch_family(_TP_FAMILY, 'attribute_batch', fake), \
                    self.assertRaises(tp.PassExhausted) as caught:
                tp.attribute_batch_voted(None, 'fixture', batch, params, [], votes=3, exhaustion_sink=sink)
            self.assertEqual(expect_calls, len(calls))
            self.assertEqual(expect_observed, caught.exception.votes_observed)
            self.assertEqual(expect_sink, sink)

        # Direct _is_full_batch_outage boundary checks (size 0, 1, >256, tuple arity).
        self.assertFalse(sylphiette_annotate_steps._is_full_batch_outage([], 0))
        self.assertTrue(sylphiette_annotate_steps._is_full_batch_outage([(0, outage)], 1))
        self.assertTrue(sylphiette_annotate_steps._is_full_batch_outage([(i, outage) for i in range(300)], 300))
        self.assertFalse(sylphiette_annotate_steps._is_full_batch_outage([(0, outage, 'extra'), (1, outage)], 2))
        self.assertFalse(sylphiette_annotate_steps._is_full_batch_outage([(0,), (1, outage)], 2))

        # First vote outage followed by a non-raising vote records the observed vote count.
        calls = []
        sink = []

        def outage_then_reply(*args, **kwargs):
            calls.append(args[3].seed)
            if len(calls) == 1:
                kwargs['exhaustion_sink'].extend([(0, outage), (1, outage)])
                raise tp.PassExhausted('offline')
            return [{'type': 'dialogue', 'text': 'North.', 'speaker': 'NELL'},
                    {'type': 'dialogue', 'text': 'South.', 'speaker': 'OMAR'}]

        with patch_family(_TP_FAMILY, 'attribute_batch', outage_then_reply), \
                self.assertRaises(tp.PassExhausted) as caught:
            tp.attribute_batch_voted(None, 'fixture', batch, params, [], votes=3, exhaustion_sink=sink)
        self.assertEqual(2, len(calls))
        self.assertEqual(2, caught.exception.votes_observed)
        self.assertEqual([], sink)

        # Full outage across all votes with no caller exhaustion_sink still raises cleanly.
        def always_outage(*args, **kwargs):
            kwargs['exhaustion_sink'].extend([(0, outage), (1, outage)])
            raise tp.PassExhausted('offline')

        with patch_family(_TP_FAMILY, 'attribute_batch', always_outage), \
                self.assertRaises(tp.PassExhausted) as caught:
            tp.attribute_batch_voted(None, 'fixture', batch, params, [], votes=3)
        self.assertEqual(3, caught.exception.votes_observed)

    def test_raised_vote_reports_how_many_votes_ran(self):
        """Only a failure on the last configured vote can cover every vote."""
        params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
        for votes in (3, 5):
            for position in range(votes):
                calls = []

                def fake(*args, calls=calls, position=position, **kwargs):
                    calls.append(args[3].seed)
                    if len(calls) == position + 1:
                        raise tp.PassExhausted('offline')
                    kwargs['exhaustion_sink'].append((0, None))
                    return [{'type': 'dialogue', 'text': 'North.', 'speaker': 'UNKNOWN'}]

                with self.subTest(votes=votes, position=position), patch_family(_TP_FAMILY, 'attribute_batch', fake), \
                        self.assertRaises(tp.PassExhausted) as caught:
                    tp.attribute_batch_voted(None, 'fixture', [{'type': 'dialogue', 'text': 'North.'}],
                                             params, [], votes=votes, exhaustion_sink=[])
                self.assertEqual(position + 1, caught.exception.votes_observed)
                self.assertEqual(tp.vote_seeds(votes)[:position + 1], calls)

    def test_full_outage_does_not_continue_after_prior_fallback(self):
        """A fallback reply on vote 1 prevents vote 2's outage from deferring to vote 3."""
        params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
        batch = [{'type': 'dialogue', 'text': 'North.'}, {'type': 'dialogue', 'text': 'South.'}]
        outage = {'outcome': 'api_error', 'transport_failure': True}
        calls = []
        sink = []

        def fallback_then_full_outage(*args, **kwargs):
            calls.append(args[3].seed)
            if len(calls) == 1:
                kwargs['exhaustion_sink'].append((0, None))
                return [{'type': 'dialogue', 'text': 'North.', 'speaker': 'UNKNOWN'},
                        {'type': 'dialogue', 'text': 'South.', 'speaker': 'OMAR'}]
            kwargs['exhaustion_sink'].extend([(0, outage), (1, outage)])
            raise tp.PassExhausted('offline')

        with patch_family(_TP_FAMILY, 'attribute_batch', fallback_then_full_outage), \
                self.assertRaises(tp.PassExhausted) as caught:
            tp.attribute_batch_voted(None, 'fixture', batch, params, [], votes=3, exhaustion_sink=sink)
        self.assertEqual(tp.vote_seeds(3)[:2], calls)
        self.assertEqual(2, caught.exception.votes_observed)
        self.assertEqual([], sink)

    def test_voted_fallback_requeues_only_unanimous_outages(self):
        for reply in ('malformed', 'busy'):
            for position in range(3):
                votes = [reply] * 3
                votes[position] = 'offline'
                with self.subTest(votes=votes):
                    self._check_voted_fallback(votes)
        self._check_voted_fallback(['offline'] * 3)

    def _check_voted_fallback(self, votes):
        calls = []
        seeds = tp.vote_seeds(len(votes))
        offline = all(vote == 'offline' for vote in votes)
        resumed = False

        def respond(request):
            payload = json.loads(request.content)
            if 'instruct' in payload['messages'][0]['content'].lower():
                calls.append('instruct')
                content = json.dumps([{'n': n, 'instruct': 'Firm.' if resumed else 'Quiet.'} for n in range(2)])
            else:
                seed = payload['seed']
                calls.append(seed)
                if resumed:
                    content = json.dumps([{'n': 0, 'speaker': 'NELL'}, {'n': 1, 'speaker': 'OMAR'}])
                else:
                    vote = votes[seeds.index(seed)]
                    if vote == 'offline':
                        raise httpx2.ConnectError('offline', request=request)
                    if vote == 'busy':
                        return httpx2.Response(400, json={'error': {'code': 'resource_busy'}})
                    content = 'No array.'
            return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': content}}]})

        with tempfile.TemporaryDirectory() as tmp, patch('time.sleep'), contextlib.redirect_stdout(io.StringIO()), \
                OpenAI(api_key='fixture', max_retries=0, base_url='http://provider.test/v1',
                       http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
            output = str(Path(tmp) / 'book.json')
            params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
            args = (client, 'fixture', '"North." "South."', params, 6000)
            options = dict(collect_all_failures=True, on_exhaustion='fallback', output_path=output,
                           attribution_votes=3, cast=_load_orchestration_fixture_cast(('NELL', 'OMAR')))
            checkpoint = Path(tp.three_pass_checkpoint_path(output))
            manifest = Path(tp.three_pass_manifest_path(output))
            rows = tp.run_three_pass(*args, **options)
            first = json.loads(checkpoint.read_text())
            expected_calls = seeds + ['instruct']
            self.assertEqual(expected_calls, list(dict.fromkeys(calls)))
            self.assertEqual(['UNKNOWN', 'UNKNOWN'], [row['speaker'] for row in rows])
            self.assertEqual('complete' if 'malformed' in votes else 'incomplete',
                             json.loads(manifest.read_text())['status'])
            self.assertEqual([(0, 'api_error'), (1, 'api_error')] if offline else [],
                             [(f['entry'], f['reason']) for f in first['diagnostic_failures']])
            calls.clear()
            resumed = True
            result = tp.run_three_pass(*args, **options)
            final = json.loads(checkpoint.read_text())
            self.assertEqual(expected_calls if offline else [], calls)
            self.assertEqual('complete', json.loads(manifest.read_text())['status'])
            self.assertEqual([], final['diagnostic_failures'])
            self.assertEqual(['Firm.' if offline else 'Quiet.'] * 2, [row['instruct'] for row in result])
            if not offline:
                self.assertEqual(first['annotated'], final['annotated'])

    def test_diagnostic_fallback_retries_only_without_http(self):
        for problem, status in (('malformed', 'complete'), ('busy', 'incomplete'),
                                ('mixed', 'complete'), ('offline', 'incomplete')):
            calls = []

            def respond(request, calls=calls, problem=problem):
                messages = json.loads(request.content)['messages']
                if 'instruct' in messages[0]['content'].lower():
                    calls.append('instruct')
                    content = json.dumps([{'n': n, 'instruct': 'Quiet.'} for n in range(2)])
                else:
                    calls.append('attribute')
                    if problem == 'busy':
                        return httpx2.Response(400, json={'error': {'code': 'resource_busy'}})
                    if problem == 'offline' or (problem == 'mixed' and len(calls) > 1):
                        raise httpx2.ConnectError('offline', request=request)
                    content = 'No array.'
                return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': content}}]})

            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as tmp, patch('time.sleep'), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    OpenAI(api_key='fixture', max_retries=0, base_url='http://provider.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
                output = str(Path(tmp) / 'book.json')
                params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
                args = (client, 'fixture', '"First." "Second."', params, 6000)
                options = dict(collect_all_failures=True, on_exhaustion='fallback', output_path=output)
                rows = tp.run_three_pass(*args, **options)
                self.assertEqual(['UNKNOWN', 'UNKNOWN'], [row['speaker'] for row in rows])
                self.assertEqual(status, json.loads(Path(tp.three_pass_manifest_path(output)).read_text())['status'])
                checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
                self.assertEqual([0, 1] if problem == 'offline' else [],
                                 [f['entry'] for f in checkpoint['diagnostic_failures']])
                calls.clear()
                self.assertEqual(rows, tp.run_three_pass(*args, **options))
                self.assertEqual(['attribute', 'instruct'] if problem == 'offline' else [], calls)

    def test_diagnostic_fallback_resume_retries_only_failed_speakers_and_instructions(self):
        params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
        source = '"First." "Second." "Third." "Fourth."'
        names = ('ALICE', 'BOB', 'CARA', 'DORA')
        speakers = [json.dumps([{'n': n, 'speaker': name} for n, name in enumerate(pair)])
                    for pair in (names[:2], names[2:])]
        before, _ = client_for([speakers[0], ConnectionError('offline'),
                                json.dumps([{'n': n, 'instruct': 'Quiet.'} for n in range(4)])])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = str(Path(tmp) / 'book.json')
            options = dict(attribute_batch_size=2, on_exhaustion='fallback', output_path=output,
                           cast=_load_orchestration_fixture_cast(names), collect_all_failures=True)
            tp.run_three_pass(before, 'fixture', source, params, 6000, **options)
            checkpoint = Path(tp.three_pass_checkpoint_path(output))
            initial = json.loads(checkpoint.read_text())
            client, calls = client_for([speakers[1], json.dumps([{'n': 0, 'instruct': 'Firm.'},
                                                                 {'n': 1, 'instruct': 'Soft.'}])])
            rows = tp.run_three_pass(client, 'fixture', source, params, 6000, **options)
            final = json.loads(checkpoint.read_text())
            self.assertEqual(list(names), [r['speaker'] for r in rows])
            self.assertEqual(['Quiet.', 'Quiet.', 'Firm.', 'Soft.'], [r['instruct'] for r in rows])
            self.assertEqual(2, len(calls))
            self.assertEqual([2, 3], [f['entry'] for f in initial['diagnostic_failures']])
            self.assertEqual(initial['segmented'], final['segmented'])
            self.assertEqual(initial['annotated'][:2], final['annotated'][:2])
            self.assertEqual([], final['diagnostic_failures'])
            self.assertEqual('complete', json.loads(Path(tp.three_pass_manifest_path(output)).read_text())['status'])

    def test_permanent_segment_error_keeps_cause_without_split_or_provider_body(self):
        for mode, status, message, cause in (
                ('ordinary', 400, {'code': 'unsupported_parameter', 'param': 'seed'}, 'error.llm.unsupported_parameter'),
                ('ordinary', 401, {'code': 'invalid_api_key', 'message': 'Bad credential.'}, 'error.llm.auth'),
                ('ordinary', 403, {'type': 'permission_error'}, 'Forbidden'),
                ('ordinary', 500, {'code': 'unsupported_parameter', 'param': 'seed'}, 'error.llm.unsupported_parameter'),
                ('compact', 401, {'code': 'invalid_api_key', 'message': 'Invalid API key'}, 'Unauthorized'),
                ('ordinary', 404, {'code': 'model_not_found', 'message': 'Model does not exist.'}, 'Not Found'),
                ('ordinary', 500, {'code': 'unsupported_parameter', 'param': 'reasoning_effort',
                                   'message': 'reasoning_effort "medium" is not supported'}, 'error.llm.effort_unsupported'),
                ('ordinary', 500, {'code': 'unsupported_parameter', 'param': 'reasoning_effort',
                                   'message': 'Conflicting thinking settings: enable_thinking=false with reasoning_effort=medium'},
                 'error.llm.thinking_disabled')):
            calls = []

            def respond(request, calls=calls, status=status, message=message):
                calls.append(request)
                return httpx2.Response(status, json={'error': message})

            with self.subTest(mode=mode, status=status, cause=cause), patch('time.sleep'), \
                    tempfile.TemporaryDirectory() as tmp, \
                    OpenAI(api_key='fixture', base_url='http://provider.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client, \
                    contextlib.redirect_stdout(io.StringIO()) as log:
                output = str(Path(tmp) / 'book.json')
                params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off',
                                      pass1_format=mode)
                with self.assertRaises(RuntimeError) as caught:
                    tp.run_three_pass(client, 'fixture', self.source, params, 6000, output_path=output)
                self.assertEqual(1, len(calls))
                self.assertNotIn('Adaptive split', log.getvalue())
                self.assertIn(f'HTTP {status}', str(caught.exception))
                self.assertIn(cause, str(caught.exception))
                self.assertNotIn('Bad credential.', str(caught.exception) + log.getvalue())
                checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
                self.assertEqual('segment_failed', checkpoint['stage'])
                failed = checkpoint['failed']
                self.assertEqual('api_error', failed['stop_reason'])
                attempt, = failed['attempts']
                self.assertEqual('segment_compact' if mode == 'compact' else 'segment', attempt['pass'])
                self.assertEqual(status, attempt['http_status'])
                self.assertEqual(sorted(attempt['failure_codes']), failed['failure_codes'])
                if cause.startswith('error.llm.'):
                    import llm_provider
                    from ruijerd_script_recovery_admission import build_recovery_detail
                    detail = build_recovery_detail(checkpoint)
                    expected_error = llm_provider._REASONING_EFFORT_MESSAGES[cause]
                    self.assertEqual(cause, attempt['message_key'])
                    self.assertEqual({'category': attempt['error_category'], 'http_status': status,
                                      'outcome': 'api_error', 'error': expected_error,
                                      'message_key': cause, 'message_values': {}},
                                     detail['last_error'])
                    self.assertEqual(cause, detail['attempts'][0]['message_key'])
                    self.assertEqual({}, detail['attempts'][0]['message_values'])
                    self.assertEqual(expected_error, detail['attempts'][0]['error'])
                    self.assertNotIn('Bad credential.', json.dumps(detail))

    def test_smaller_segments_still_recover_size_transient_and_mixed_failures(self):
        for failure in ('context', 'prompt_too_long', 'unfamiliar', 400, 413, 'budget', 429, 500, 'timeout', 'mixed'):
            calls = []

            def respond(request, calls=calls, failure=failure):
                prompt = json.loads(request.content)['messages'][-1]['content']
                parts = [part for part in self.halves if part in prompt]
                calls.append(len(parts))
                if len(parts) == 2 and not (failure == 'mixed' and len(calls) == 1):
                    if failure == 'timeout':
                        raise httpx2.ReadTimeout('offline', request=request)
                    if failure in ('context', 'prompt_too_long', 'unfamiliar', 'mixed'):
                        code = {'context': 'context_length_exceeded', 'mixed': 'unsupported_parameter'}.get(
                            failure, failure)
                        return httpx2.Response(400, json={'error': {'code': code, 'param': 'seed'} if failure == 'mixed'
                                                       else {'code': code}})
                    return httpx2.Response(failure, json={'error': {}})
                content = 'bad' if len(parts) == 2 else json.dumps([{'type': 'NARRATOR', 'text': parts[0]}])
                return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': content}}]})

            def budget(*args, failure=failure, **kwargs):
                if failure == 'budget' and self.source in args[2][-1]['content']:
                    raise tp.TokenBudgetError('too long')
                return get_effective_max_tokens(*args, **kwargs)

            with self.subTest(failure=failure), contextlib.redirect_stdout(io.StringIO()), \
                    patch_family((badigadi_llm, generate_script), 'get_effective_max_tokens', side_effect=budget), \
                    OpenAI(api_key='fixture', max_retries=0, base_url='http://provider.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
                params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off',
                                      api_retry_limit=1, temperature=0.2)
                resolutions, attempts = [], []
                rows = tp.segment_chunk_adaptively(client, 'fixture', self.source, params,
                                                   resolution_sink=resolutions, attempt_sink=attempts)
                root_calls = 2 if failure in (429, 500, 'timeout', 'mixed') else 1
                if failure == 'budget':
                    self.assertEqual('context_budget', attempts[0]['error_category'])
                    root_calls = 0
                if failure == 'prompt_too_long':
                    self.assertEqual('api_error', attempts[0]['error_category'])
                self.assertEqual([2] * root_calls + [1, 1], calls)
                self.assertEqual(['adaptive_split'], resolutions)
                self.assertEqual(self.halves, [row['text'] for row in rows])

    def test_permanent_error_is_local_to_the_current_piece(self):
        previous = {'outcome': 'accepted'}
        attempts = [previous]
        params = LLMGenParams(max_tokens=500, segmentation='llm', structured_output='off')
        refusal = RuntimeError('private account')
        refusal.status_code = 401
        refusal.body = {"code": "invalid_api_key"}
        with patch_family((badigadi_llm, generate_script), 'create_completion', side_effect=refusal) as send, \
                contextlib.redirect_stdout(io.StringIO()):
            rows = tp.segment_chunk_adaptively(None, 'fixture', self.source, params, attempt_sink=attempts)
        self.assertEqual([], rows)
        self.assertEqual(1, send.call_count)
        self.assertEqual(['accepted', 'api_error'], [a['outcome'] for a in attempts])

    def test_disconnected_attribution_saves_whole_window_after_retry_budget(self):
        def disconnected(**kwargs):
            calls.append(kwargs)
            raise ConnectionError('offline')

        calls = []
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=disconnected)))
        params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as log:
            output = str(Path(tmp) / 'book.json')
            with self.assertRaises(tp.PassExhausted) as caught:
                tp.run_three_pass(client, 'fixture', '"First." "Second." "Third."', params, 6000,
                                  output_path=output, cast=_load_orchestration_fixture_cast())
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
            manifest = json.loads(Path(tp.three_pass_manifest_path(output)).read_text())
        self.assertEqual(4, len(calls))
        self.assertNotIn('subdividing', log.getvalue())
        self.assertIn('LLM unavailable', str(caught.exception))
        self.assertEqual('attribute_failed', checkpoint['stage'])
        failed = checkpoint['failed']
        self.assertEqual([0, 1, 2], failed['indices'])
        self.assertEqual(['First.', 'Second.', 'Third.'], [row['text'] for row in failed['entries']])
        self.assertEqual(['connection_error'] * 4, [a['error_category'] for a in failed['attempts']])
        self.assertEqual('failed', manifest['status'])
        self.assertEqual(4, manifest['progress']['llm_calls'])

    def test_attribution_outage_after_an_accepted_window_keeps_the_prefix(self):
        client, calls = client_for([json.dumps([{'n': 0, 'speaker': 'ALICE'}, {'n': 1, 'speaker': 'BOB'}]),
                                    ConnectionError('offline')])
        params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = str(Path(tmp) / 'book.json')
            with self.assertRaises(RuntimeError):
                tp.run_three_pass(client, 'fixture', '"First." "Second." "Third." "Fourth."', params, 6000,
                                  attribute_batch_size=2, on_exhaustion='keep', output_path=output,
                                  cast=_load_orchestration_fixture_cast(('ALICE', 'BOB')))
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
        self.assertEqual([2, 3], checkpoint['failed']['indices'])
        self.assertEqual(['ALICE', 'BOB', None, None], [r and r['speaker'] for r in checkpoint['named']])
        self.assertEqual(2, len(calls))

    def test_attribution_size_errors_and_malformed_replies_recover_on_smaller_batches(self):
        context = RuntimeError('context window exceeded')
        context.status_code = 400
        oversized = RuntimeError('too large')
        oversized.status_code = 413
        for failures in ([context], [oversized], [tp.TokenBudgetError('too long')], ['bad'] * 4):
            client, calls = client_for(failures + [
                json.dumps([{'n': 0, 'speaker': name}]) for name in ('ALICE', 'BOB')] + [
                json.dumps([{'n': 0, 'instruct': 'Quiet.'}, {'n': 1, 'instruct': 'Firm.'}])])
            params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', temperature=0.2)
            with self.subTest(failures=failures), contextlib.redirect_stdout(io.StringIO()) as log:
                rows = tp.run_three_pass(client, 'fixture', '"First." "Second."', params, 6000,
                                         cast=_load_orchestration_fixture_cast(('ALICE', 'BOB')))
                self.assertIn('subdividing 2 -> 1 + 1', log.getvalue())
                self.assertEqual(len(failures) + 3, len(calls))
                self.assertEqual(['ALICE', 'BOB'], [row['speaker'] for row in rows])

    def test_attribution_gateway_context_and_empty_choices_subdivide(self):
        for policy, status, payload in (
                ('keep', 401, {'error': {'code': 'context_length_exceeded'}}),
                ('keep', 404, {'error': {'code': 'model_not_found', 'error': {'code': 'prompt_too_long'}}}),
                ('keep', 403, {'type': 'error', 'error': {'type': 'rate_limit_error'}}),
                ('keep', 400, {'error': {'code': 'unsupported_parameter', 'param': 'max_tokens'}}),
                ('keep', 400, {'error': {'code': 'context_length_exceeded',
                                         'message': 'reasoning_effort high is not supported for this context'}}),
                ('keep', 500, {'error': {'message': 'reasoning_effort high is not supported for this batch'}}),
                ('keep', 500, {'error': {'code': 'context_length_exceeded'}}),
                ('keep', 400, {'error': {'message': "Input length exceeds the model's limit"}}),
                ('keep', 200, {'choices': []}),
                ('keep', 500, {'error': {'message': 'unfamiliar'}}),
                ('keep', 500, {'error': {'message': 'Gateway context limit'}}),
                ('keep', 500, {'error': {'code': 'unsupported_parameter', 'message': 'Maximum context length'}}),
                ('keep', 400, {'error': {'code': 'unsupported_parameter', 'message': 'Input size'}}),
                ('keep', 200, None)):
            calls = []
            effort = 'reasoning_effort' in str(payload)
            failures = 2 if status in (200, 500) and not effort else 1
            replies = iter([[{'n': 0, 'speaker': name}] for name in ('ALICE', 'BOB')] + [
                [{'n': 0, 'instruct': 'Quiet.'}, {'n': 1, 'instruct': 'Firm.'}]])

            def respond(request, calls=calls, status=status, payload=payload, replies=replies):
                calls.append(json.loads(request.content)['messages'])
                if calls[-1] == calls[0]:
                    if payload is None:
                        return httpx2.Response(200, content='{"choices": [', headers={'content-type': 'application/json'})
                    return httpx2.Response(status, json=payload)
                return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': json.dumps(next(replies))}}]})

            params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=1)
            with self.subTest(status=status, policy=policy, payload=payload), \
                    contextlib.redirect_stdout(io.StringIO()) as log, \
                    OpenAI(api_key='fixture', max_retries=0, base_url='http://provider.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
                rows = tp.run_three_pass(client, 'fixture', '"First." "Second."', params, 6000,
                                         on_exhaustion=policy, cast=_load_orchestration_fixture_cast(('ALICE', 'BOB')))
                self.assertIn('subdividing 2 -> 1 + 1', log.getvalue())
                self.assertEqual(failures + 3, len(calls))
                self.assertEqual(['ALICE', 'BOB'], [row['speaker'] for row in rows])

    def test_attribution_http_history_survives_sdk_and_schema_retries(self):
        class SlowBody(httpx2.SyncByteStream):
            def __iter__(self):
                yield b'{'
                raise httpx2.ReadTimeout('body timed out')

        for scenario, parent_calls in (('gateway', 2), ('body', 2), ('schema', 3),
                                       ('mixed', 2), ('app_retry', 4), ('offline', 2)):
            calls = []
            attempts = []
            replies = iter([[{'n': 0, 'speaker': name}] for name in ('ALICE', 'BOB')] + [
                [{'n': 0, 'instruct': 'Quiet.'}, {'n': 1, 'instruct': 'Firm.'}]])

            def respond(request, calls=calls, scenario=scenario, replies=replies):
                payload = json.loads(request.content)
                calls.append(payload['messages'])
                if calls[-1] == calls[0]:
                    if scenario in ('gateway', 'mixed', 'app_retry') and len(calls) == 1:
                        return httpx2.Response(502, json={'error': {'code': 'upstream_error'}})
                    if scenario == 'mixed':
                        return httpx2.Response(502, json={'error': {'code': 'model_not_found'}})
                    if scenario == 'body':
                        return httpx2.Response(200, stream=SlowBody())
                    if scenario == 'schema' and 'response_format' in payload:
                        return httpx2.Response(400, json={'error': {'message': 'response_format unsupported'}})
                    raise httpx2.ConnectError('offline', request=request)
                return httpx2.Response(200, json={'choices': [{'index': 0, 'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': json.dumps(next(replies))}}]})

            params = LLMGenParams(max_tokens=500, segmentation='quotes', api_retry_limit=int(scenario == 'app_retry'),
                                  structured_output='auto' if scenario == 'schema' else 'off')
            with self.subTest(scenario=scenario), contextlib.redirect_stdout(io.StringIO()), patch('time.sleep'), \
                    OpenAI(api_key='fixture', max_retries=1, base_url='http://provider.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
                def generate(params=params, attempts=attempts):
                    return tp.run_three_pass(client, 'fixture', '"First." "Second."', params, 6000,
                                             on_exhaustion='keep', attribution_attempt_sink=attempts,
                                             cast=_load_orchestration_fixture_cast(('ALICE', 'BOB')))

                if scenario == 'offline':
                    with self.assertRaisesRegex(RuntimeError, 'LLM unavailable'):
                        generate()
                    self.assertTrue(attempts[0].get('transport_failure'))
                    self.assertEqual(parent_calls, len(calls))
                else:
                    self.assertEqual(['ALICE', 'BOB'], [row['speaker'] for row in generate()])
                    self.assertFalse(attempts[0].get('transport_failure'))
                    if scenario == 'app_retry':
                        self.assertTrue(attempts[1].get('transport_failure'))
                    self.assertEqual(parent_calls + 3, len(calls))
                self.assertEqual(parent_calls, calls.count(calls[0]))

    def test_attribution_http_errors_are_not_transport_outages(self):
        for policy, status, payload, expected_calls in (
                ('keep', 404, {'error': {'code': 'model_not_found', 'message': 'Model does not exist.'}}, 1),
                ('fallback', 200, {'choices': []}, 2)):
            calls = []

            def respond(request, calls=calls, status=status, payload=payload):
                calls.append(request)
                return httpx2.Response(status, json=payload)

            params = LLMGenParams(max_tokens=500, segmentation='quotes', structured_output='off', api_retry_limit=1)
            with self.subTest(status=status), patch('time.sleep'), contextlib.redirect_stdout(io.StringIO()), \
                    OpenAI(api_key='fixture', max_retries=1, base_url='http://provider.test/v1',
                           http_client=httpx2.Client(transport=httpx2.MockTransport(respond))) as client:
                with self.assertRaisesRegex(tp.PassExhausted, 'attribution failed for a 2-entry batch'):
                    tp.run_three_pass(client, 'fixture', '"First." "Second."', params, 6000, on_exhaustion=policy)
                self.assertEqual(expected_calls, len(calls))

    def test_diagnostic_outage_records_all_rows_without_subdivision(self):
        params = LLMGenParams(max_tokens=500, segmentation='quotes', api_retry_limit=0)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch_family((badigadi_llm, generate_script), 'create_completion', side_effect=ConnectionError('offline')) as send:
            output = str(Path(tmp) / 'book.json')
            rows = tp.run_three_pass(None, 'fixture', '"First." "Second."', params, 6000,
                                     output_path=output, collect_all_failures=True)
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
        self.assertEqual(1, send.call_count)
        self.assertEqual([], rows)
        self.assertEqual([(0, 'api_error'), (1, 'api_error')],
                         [(f['entry'], f['reason']) for f in checkpoint['diagnostic_failures']])


class SegmentFailureEvidenceTests(unittest.TestCase):
    def run_failure(self, source, replies, *, collect=False, usage=None, **options):
        replies = iter(replies)
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            text, finish = next(replies)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=text), finish_reason=finish)], usage=usage)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = LLMGenParams(max_tokens=500, structured_output='off', api_retry_limit=0, **options)
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(log):
            output = str(Path(tmp) / 'book.json')
            with (contextlib.nullcontext() if collect else self.assertRaises(RuntimeError)) as caught:
                tp.run_three_pass(client, 'fixture', source, params, 6000,
                                  output_path=output, collect_all_failures=collect)
            self.checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text())
            self.manifest = Path(tp.three_pass_manifest_path(output)).read_text()
        self.log = log.getvalue()
        self.error = '' if collect else str(caught.exception)
        self.calls = calls
        return self.checkpoint['diagnostic_failures'][0] if collect else self.checkpoint['failed']

    def test_truncated_reply_at_the_token_ceiling_stops_for_budget(self):
        failed = self.run_failure('Rain fell.', [('[{"type":"NARRATOR","text":"Rain', 'length')],
                                  temperature=0.2, hard_max_tokens=500)
        self.assertEqual(['malformed_json'], failed['failure_codes'])
        self.assertEqual('token_budget_exhausted', failed['stop_reason'])

    def test_reasoning_overflow_takes_precedence_over_length_finish(self):
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=500, total_tokens=510,
                                completion_tokens_details=SimpleNamespace(reasoning_tokens=500))
        # The first empty reply gets one larger budget before overflow is final.
        failed = self.run_failure('Rain fell.', [('', 'length')] * 2, usage=usage, temperature=0.2)
        self.assertEqual(2, len(self.calls))
        self.assertEqual(['reasoning_overflow'], failed['failure_codes'])
        self.assertEqual('reasoning_overflow', failed['stop_reason'])

    def test_source_cut_stops_before_any_provider_attempt(self):
        hold = {'code': 'unresolved_source_cut', 'message': 'Held by the cut plan.'}
        with patch_family(_TP_FAMILY, 'get_admitted_segment_cut', return_value=hold):
            failed = self.run_failure('Rain fell.', [])
        self.assertEqual([], self.calls)
        self.assertEqual([], failed['attempts'])
        self.assertEqual(['unresolved_source_cut'], failed['failure_codes'])
        self.assertEqual('source_cut', failed['stop_reason'])

    def test_failure_without_a_blocker_has_a_stop_reason_and_nonempty_code(self):
        with patch_family(_TP_FAMILY, 'segment_chunk_adaptively', return_value=[]):
            failed = self.run_failure('Rain fell.', [])
        self.assertEqual([], failed['attempts'])
        self.assertEqual('split_exhausted', failed['stop_reason'])
        self.assertEqual(['segment_exhausted'], failed['failure_codes'])
        self.assertIn('segment_exhausted', self.error)

    def test_failure_without_a_blocker_preserves_reported_codes(self):
        def fail(*args, failure_sink, **kwargs):
            failure_sink.append({'output_source_ratio', 'low_source_token_recall'})
            return []

        with patch_family(_TP_FAMILY, 'segment_chunk_adaptively', side_effect=fail):
            failed = self.run_failure('Rain fell.', [])
        self.assertEqual('split_exhausted', failed['stop_reason'])
        self.assertEqual(['low_source_token_recall', 'output_source_ratio'], failed.get('failure_codes'))

    def test_failed_response_log_cannot_bypass_the_rejected_reply_limit(self):
        reply = 'z' * 8192 + 'PRIVATE_TAIL'
        with tempfile.TemporaryDirectory() as tmp:
            # The sibling request log can be created, but the reply path is a directory.
            path = Path(tmp) / 'reply.log'
            path.mkdir()
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(path)):
                failed = self.run_failure('Rain fell.', [(reply, 'stop')], temperature=0)
        attempt, = failed['attempts']
        self.assertTrue(attempt['response_log_error'])
        self.assertNotIn('request_log_error', attempt)
        self.assertEqual(reply[:8192], attempt['rejected_reply'])
        self.assertEqual(len(reply), attempt['reply_characters'])
        self.assertNotIn('raw_response', attempt)
        self.assertNotIn('PRIVATE_TAIL', json.dumps(self.checkpoint))

    def test_later_split_failure_replaces_truncated_parent_and_locates_reply(self):
        left = ' '.join(f'Lantern {i} glowed.' for i in range(28))
        prefix = ' '.join(f'Cloud {i} drifted.' for i in range(28))
        wrong = 'The sky cleared.'
        right = prefix + ' ' + wrong + ' "Stay here."'
        source = left + '\n\n  ' + right
        good = json.dumps([{'type': 'NARRATOR', 'text': left}])
        bad = json.dumps([{'type': 'NARRATOR', 'text': prefix}, {'type': 'SPOKEN', 'text': wrong},
                          {'type': 'SPOKEN', 'text': 'Stay here.'}])
        failed = self.run_failure(source, [('[]', 'length'), (good, 'stop'), (bad, 'stop'), (bad, 'stop')],
                                  temperature=0.1, hard_max_tokens=500)
        self.assertEqual(4, len(self.calls))
        self.assertEqual([left, right], tp.split_failed_chunk(failed['source']))
        self.assertEqual(['quote_region_misclassified'], failed['failure_codes'])
        self.assertIn('quote_region_misclassified', self.error)
        self.assertNotIn('malformed_json', self.error)
        self.assertEqual('split_exhausted', failed['stop_reason'])
        root, accepted, *rejected = failed['attempts']
        from ruijerd_script_recovery_admission import build_recovery_detail
        detail = build_recovery_detail(self.checkpoint)
        self.assertEqual('split_exhausted', detail['stop_reason'])
        self.assertFalse(detail['attempts'][1].get('quote_rules'))
        self.assertEqual({'quote_region_misclassified': ['unquoted_must_be_narrator']},
                         detail['attempts'][-1]['quote_rules'])
        self.assertEqual('[]', root['rejected_reply'])
        self.assertNotIn('rejected_reply', accepted)
        self.assertEqual((0, len(left)), (accepted['piece_start'], accepted['piece_end']))
        offset = failed['source'].index(wrong)
        for attempt in rejected:
            self.assertEqual(bad, attempt['rejected_reply'])
            self.assertEqual(right, failed['source'][attempt['piece_start']:attempt['piece_end']])
            self.assertEqual(failed['rejection_evidence'], attempt['rejection_evidence'])
            evidence, = attempt['rejection_evidence']
            self.assertEqual(('quote_region_misclassified', 'unquoted_must_be_narrator', offset),
                             (evidence['check'], evidence['rule'], evidence['offset']))
        self.assertIn(f'offset={offset} ', self.log)
        self.assertNotIn(bad, self.log + self.manifest + self.error)

    def test_accepted_regex_salvage_clears_rejection_even_if_a_sibling_fails(self):
        left, right = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star')]
        good = json.dumps([{'type': 'NARRATOR', 'text': left}])
        truncated = ('[]', 'length')
        with patch_family((badigadi_json_repair, generate_script), 'get_json_array_parse_result', return_value=(None, {'method': 'unparsed'})):
            replies = [truncated] + [(good, 'stop')] * 5 + [truncated]
            failed = self.run_failure(left + '\n\n' + right, replies,
                                      temperature=0.2, hard_max_tokens=500)
        accepted, = [a for a in failed['attempts'] if a['outcome'] == 'accepted']
        self.assertTrue(accepted['parse_provenance']['salvage_used'])
        self.assertEqual(['malformed_json'], accepted['recovery_codes'])
        for key in ('rejected_reply', 'reply_characters', 'stop_reason'):
            self.assertNotIn(key, accepted)
        self.assertEqual('[]', failed['attempts'][-1]['rejected_reply'])

    def test_ordinary_parse_reports_unresolved_repair(self):
        bad = json.dumps([{'type': 'NARRATOR', 'text': 'Ra\u0436n fell.'}], ensure_ascii=False)
        failed = self.run_failure('Rain fell.', [(bad, 'stop')] * 5, temperature=0.2)
        last = failed['attempts'][-1]
        self.assertFalse(last['parse_provenance']['salvage_used'])
        self.assertEqual(['unresolved_deterministic_repairs'], last.get('failure_codes'))
        self.assertEqual(['unresolved_deterministic_repairs'], failed.get('failure_codes'))

    def test_regex_salvage_reports_unresolved_repair_instead_of_parse_failure(self):
        # An unsupported Cyrillic letter in an otherwise Latin word.
        bad = json.dumps([{'type': 'NARRATOR', 'text': 'Ra\u0436n fell.'}], ensure_ascii=False)
        with patch_family((badigadi_json_repair, generate_script), 'get_json_array_parse_result', return_value=(None, {'method': 'unparsed'})):
            failed = self.run_failure('Rain fell.', [(bad, 'stop')] * 5, temperature=0.2)
        last = failed['attempts'][-1]
        self.assertTrue(last['parse_provenance']['salvage_used'])
        self.assertEqual(['unresolved_deterministic_repairs'], last['failure_codes'])
        self.assertEqual(last['failure_codes'], failed['failure_codes'])

    def test_opposite_rules_survive_regex_salvage(self):
        source = 'Mara waited. "Go now."'
        bad = json.dumps([{'type': 'SPOKEN', 'text': 'Mara waited.'},
                          {'type': 'NARRATOR', 'text': 'Go now.'}])
        with patch_family((badigadi_json_repair, generate_script), 'get_json_array_parse_result', return_value=(None, {'method': 'unparsed'})):
            failed = self.run_failure(source, [(bad, 'stop')] * 5, temperature=0.3)
        self.assertIn('Regex-salvaged response failed quality validation', self.log)
        self.assertEqual(['quote_region_misclassified'], failed['failure_codes'])
        self.assertEqual(['unquoted_must_be_narrator', 'quoted_must_be_spoken'],
                         [item['rule'] for item in failed['rejection_evidence']])
        self.assertEqual(failed['rejection_evidence'], failed['attempts'][-1]['rejection_evidence'])
        from ruijerd_script_recovery_admission import build_recovery_detail
        self.assertEqual(['unquoted_must_be_narrator', 'quoted_must_be_spoken'],
                         build_recovery_detail(self.checkpoint)['quote_rules']['quote_region_misclassified'])

    def test_recovery_exposes_only_the_matching_quote_rules(self):
        from ruijerd_script_recovery_admission import build_recovery_detail
        code = 'quote_region_misclassified'
        for wrong, rule in (('NARRATOR', 'quoted_must_be_spoken'), ('SPOKEN', 'unquoted_must_be_narrator')):
            with self.subTest(wrong=wrong):
                rows = [{'type': wrong, 'text': text} for text in ('Mara waited.', 'Go now.')]
                failed = self.run_failure('Mara waited. "Go now."', [(json.dumps(rows), 'stop')] * 5,
                                          temperature=0.2)
                self.assertEqual([rule], [item['rule'] for item in failed['rejection_evidence']])
                for record in [failed, *failed['attempts']]:
                    record['rejection_evidence'].extend([
                        {'rule': rule, 'check': code, 'span': 'PRIVATE'},
                        {'rule': 'PRIVATE', 'check': code}, {'rule': rule, 'check': 'PRIVATE'}, None])
                detail = build_recovery_detail(self.checkpoint)
                for record in [detail, *detail['attempts']]:
                    self.assertEqual({code: [rule]}, record['quote_rules'])
                self.assertNotIn('PRIVATE', json.dumps(detail))
                self.assertNotIn('rejection_evidence', json.dumps(detail))
                failed['stop_reason'] = 'PRIVATE'
                failed['failure_codes'] = ['missing_json_array']
                failed['attempts'][0]['rejection_evidence'] = {'rule': 'PRIVATE'}
                detail = build_recovery_detail(self.checkpoint)
                self.assertFalse(detail.get('quote_rules'))
                self.assertFalse(detail['attempts'][0].get('quote_rules'))
                self.assertFalse(detail.get('stop_reason'))
                self.assertNotIn('PRIVATE', json.dumps(detail))

    def test_repeat_guard_and_retry_budget_are_distinct_and_private(self):
        from ruijerd_script_recovery_admission import build_recovery_detail
        reply = 'PRIVATE_REPLY' + 'z' * 9000
        for temperature, count, reason in ((0, 1, 'deterministic_repeat'), (0.2, 5, 'retries_exhausted')):
            with self.subTest(temperature=temperature):
                failed = self.run_failure('Rain fell.', [(reply, 'stop')] * 5, temperature=temperature)
                self.assertEqual(count, len(self.calls))
                self.assertEqual(reason, failed['stop_reason'])
                self.assertEqual(count, len(failed['attempts']))
                for attempt in failed['attempts']:
                    self.assertEqual(reply[:8192], attempt['rejected_reply'])
                    self.assertEqual(len(reply), attempt['reply_characters'])
                detail = build_recovery_detail(self.checkpoint)
                self.assertEqual(['missing_json_array'], detail['failure_codes'])
                self.assertEqual(reason, detail['stop_reason'])
                public = json.dumps(detail) + self.manifest + self.log + self.error
                for private in ('PRIVATE_REPLY', 'rejected_reply', 'piece_start', 'rejection_evidence'):
                    self.assertNotIn(private, public)

    def test_guard_after_changed_feedback_records_both_attempts(self):
        rows = [{'type': 'NARRATOR', 'text': 'Rain fell.'}, {'type': 'NARRATOR', 'text': 'Go now.'}]
        replies = [(json.dumps(rows), 'stop'), (json.dumps(rows, separators=(',', ':')), 'stop')]
        failed = self.run_failure('Rain fell. "Go now."', replies, temperature=0)
        self.assertEqual(2, len(self.calls))
        self.assertIn('identical prompt', self.log)
        self.assertEqual([text for text, _ in replies], [a['rejected_reply'] for a in failed['attempts']])
        self.assertEqual('deterministic_repeat', failed['stop_reason'])

    def test_collect_all_keeps_compact_and_full_replies_only_in_checkpoint(self):
        failed = self.run_failure('Rain fell.', [('PRIVATE_LABELS', 'stop'), ('PRIVATE_ROWS', 'stop')],
                                  temperature=0, pass1_format='compact', collect=True)
        self.assertEqual('deterministic_repeat', failed['stop_reason'])
        self.assertEqual(['PRIVATE_LABELS', 'PRIVATE_ROWS'], [a['rejected_reply'] for a in failed['attempts']])
        self.assertEqual(['segment_compact', 'segment'], [a['pass'] for a in failed['attempts']])
        self.assertNotIn('PRIVATE_', self.manifest + self.log)
        self.assertNotIn('attempts', json.loads(self.manifest)['diagnostic_failures'][0])

    def test_near_miss_recovery_leaves_only_the_failed_sibling_blocking(self):
        words = [f'word{i}' for i in range(100)]
        left = ' '.join(words)
        for i in range(0, len(words), 25):
            words[i], words[i + 1] = words[i + 1], words[i]
        near = (json.dumps([{'type': 'NARRATOR', 'text': ' '.join(words)}]), 'stop')
        right = ' '.join(f'cloud{i}' for i in range(80))
        bad = ('no array', 'stop')
        failed = self.run_failure(left + '\n\n' + right, [bad, near, near, bad], temperature=0)
        self.assertIn('accepted as trigram-only near-miss', self.log)
        self.assertIn('low_ordered_trigram_recall', failed['attempts'][1]['failure_codes'])
        self.assertEqual(['missing_json_array'], failed['failure_codes'])

    def test_both_failed_halves_contribute_chunk_relative_evidence(self):
        parts = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star')]
        source = parts[0] + ' "Stop."\n\n' + parts[1] + ' "Wait."'
        replies = [('no array', 'stop')]
        for part, speech in zip(parts, ('Stop.', 'Wait.'), strict=True):
            bad = json.dumps([{'type': 'NARRATOR', 'text': part}, {'type': 'NARRATOR', 'text': speech}])
            replies.extend([(bad, 'stop')] * 2)
        failed = self.run_failure(source, replies, temperature=0)
        self.assertEqual([source.index('Stop.'), source.index('Wait.')],
                         [item['offset'] for item in failed['rejection_evidence']])

    def test_left_piece_starts_after_leading_whitespace(self):
        # Exercise the splitter directly, before any book-level whitespace normalization.
        left, right = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star')]
        source = '  \t' + left + '\n\n' + right
        client, _ = client_for(['no array'])
        attempts = []
        with contextlib.redirect_stdout(io.StringIO()):
            tp.segment_chunk_adaptively(client, 'fixture', source, LLMGenParams(temperature=0),
                                        attempt_sink=attempts)
        root, first, second = attempts
        self.assertEqual(0, root['piece_start'])
        self.assertEqual(source.index(left), first['piece_start'])
        self.assertEqual(left, source[first['piece_start']:first['piece_end']])
        self.assertEqual(right, source[second['piece_start']:second['piece_end']])

    def test_nested_recombination_places_evidence_in_the_original_chunk(self):
        parts = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star', 'Moon', 'Fire')]
        source = '\n\n'.join(parts)
        left, right = '\n\n'.join(parts[:2]), '\n\n'.join(parts[2:])
        validate = tp.validate_segment_for_params

        def reject_right_seam(text, entries, *args, **kwargs):
            if text == right:
                return {'passed': False, 'metrics': {}, 'findings': [{'code': 'output_source_ratio'}],
                        'rejection_evidence': [{'check': 'output_source_ratio', 'offset': right.index('Fire')}]}
            return validate(text, entries, *args, **kwargs)

        good = [(json.dumps([{'type': 'NARRATOR', 'text': part}]), 'stop') for part in (left, *parts[2:])]
        bad = ('no array', 'stop')
        with patch_family(_TP_FAMILY, 'validate_segment_for_params', side_effect=reject_right_seam):
            failed = self.run_failure(source, [bad, good[0], bad, *good[1:]], temperature=0)
        self.assertEqual('recombination_rejected', failed['stop_reason'])
        evidence, = failed['rejection_evidence']
        self.assertEqual(source.index('Fire'), evidence['offset'])

    def test_recombination_failure_has_its_own_code(self):
        parts = [' '.join(f'{word} {i} glowed.' for i in range(28)) for word in ('Lamp', 'Star')]
        source = '\n\n'.join(parts)
        good = [(json.dumps([{'type': 'NARRATOR', 'text': part}]), 'stop') for part in parts]
        validate = tp.validate_segment_for_params

        def reject_seam(text, entries, *args, **kwargs):
            if text == source:
                return {'passed': False, 'metrics': {}, 'findings': [{'code': 'output_source_ratio'}]}
            return validate(text, entries, *args, **kwargs)

        with patch_family(_TP_FAMILY, 'validate_segment_for_params', side_effect=reject_seam):
            failed = self.run_failure(source, [('bad', 'stop'), *good], temperature=0)
        self.assertIn('recombination REJECTED', self.log)
        self.assertEqual(['output_source_ratio'], failed['failure_codes'])
        self.assertIn('output_source_ratio', self.error)
        self.assertEqual('recombination_rejected', failed['stop_reason'])

    def test_nested_repeated_pieces_keep_both_blockers_after_a_good_sibling(self):
        text = ' '.join(f'Tile {i} fell.' for i in range(34))
        part = text + ' "Stop now."'
        source = '\n\n'.join([part] * 4)
        good = (json.dumps([{'type': 'NARRATOR', 'text': text}, {'type': 'SPOKEN', 'text': 'Stop now.'}]), 'stop')
        wrong = (good[0].replace('SPOKEN', 'NARRATOR'), 'stop')
        bad = ('no array', 'stop')
        failed = self.run_failure(source, [bad, bad, bad, good, bad, wrong, wrong, good], temperature=0)
        self.assertEqual(8, len(self.calls))
        self.assertEqual(['missing_json_array', 'quote_region_misclassified'], failed['failure_codes'])
        self.assertEqual('split_exhausted', failed['stop_reason'])
        self.assertEqual('accepted', failed['attempts'][-1]['outcome'])
        third = 2 * (len(part) + 2)
        self.assertEqual(third, failed['attempts'][-2]['piece_start'])
        self.assertEqual(third + part.index('Stop now.'), failed['rejection_evidence'][0]['offset'])

    def test_attempt_limit_reports_dropped_history(self):
        part = ' '.join(f'Tile {i} fell.' for i in range(34))
        failed = self.run_failure('\n\n'.join([part] * 4),
                                  [(f'bad {i}', 'stop') for i in range(35)], temperature=0.2)
        self.assertEqual(35, len(self.calls))
        self.assertEqual(20, len(failed['attempts']))
        self.assertEqual(15, failed['attempts_omitted'])
        self.assertEqual('bad 15', failed['attempts'][0]['rejected_reply'])
        self.assertEqual('bad 34', failed['attempts'][-1]['rejected_reply'])

    def test_provider_path_stays_in_local_checkpoint(self):
        from ruijerd_script_recovery_admission import build_recovery_detail
        with tempfile.TemporaryDirectory() as tmp:
            with patch_family((badigadi_llm, generate_script), 'create_completion', side_effect=OSError(tmp)):
                failed = self.run_failure('Rain fell.', [], temperature=0)
            self.assertIn(tmp, failed['attempts'][0]['error'])
            detail = build_recovery_detail(self.checkpoint)
            self.assertNotIn(tmp, json.dumps(detail) + self.log + self.error + self.manifest)
            self.assertEqual('api_error', detail['last_error']['category'])
            self.assertEqual('api_error', failed['stop_reason'])
