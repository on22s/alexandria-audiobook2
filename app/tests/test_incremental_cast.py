"""Synthetic regression coverage for the opt-in cast discovery contract (#1931)."""
import contextlib
import hashlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx2
import openai
from hypothesis import example, given, strategies as st

import cast_list
import paul_cast_parts
from tests import hypothesis_profile
from tests.refactor_patch_helpers import patch_family
from generate_script import LLMGenParams
from three_pass_generate import build_attribute_request, get_attribute_sizing_request, get_cast_from_data, three_pass_fingerprint
from attribution_prompt_variants import VARIANTS, build_variant_request
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY
import badigadi_artifacts
import badigadi_llm
import generate_script


class Client:
    def __init__(self, replies, action=None):
        self.replies = iter(replies)
        self.requests = []
        self.action = action
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.action:
            self.action(len(self.requests))
        reply = next(self.replies)
        if isinstance(reply, BaseException):
            raise reply
        content, reason = reply if isinstance(reply, tuple) else (json.dumps(reply), 'stop')
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content=content))], usage=None)


ALICE = [{'name': 'ALICE', 'aliases': ['THE PILOT']}]
BOB = [{'name': 'BOB', 'aliases': ['THE COOK']}]


def completion(content):
    return httpx2.Response(200, json={
        'id': 'fixture', 'object': 'chat.completion', 'created': 0, 'model': 'fixture',
        'choices': [{'index': 0, 'finish_reason': 'stop',
                     'message': {'role': 'assistant', 'content': content}}],
    })


class IncrementalCastTests(unittest.TestCase):
    def test_windows_cover_every_character_once_and_obey_bound(self):
        rng = random.Random(1931)
        for _ in range(250):
            limit = rng.randrange(3, 100)
            text = ''.join('a' + ''.join(rng.choice('a 😀界') for _ in range(rng.randrange(limit - 2)))
                           + '\n\n' for _ in range(rng.randrange(1, 20)))
            windows = list(cast_list.iter_source_windows(text, limit))
            self.assertEqual(text, ''.join(part for _, _, part in windows))
            cursor = 0
            for start, end, part in windows:
                self.assertEqual(cursor, start)
                self.assertEqual(text[start:end], part)
                self.assertTrue(0 < len(part) <= limit)
                cursor = end
            self.assertEqual(len(text), cursor)

    def test_merge_preserves_prior_aliases_and_is_idempotent(self):
        prior = ALICE + BOB
        addition = [{'name': 'THE PILOT', 'aliases': ['CAPTAIN ALICE']}]
        merged, dropped, contested = cast_list.merge_cast_window(prior, addition)
        self.assertEqual(ALICE + BOB, prior)
        self.assertEqual(['THE PILOT', 'CAPTAIN ALICE'], merged[0]['aliases'])
        self.assertEqual((merged, [], frozenset()), cast_list.merge_cast_window(merged, addition))
        self.assertEqual([], dropped)
        self.assertEqual(frozenset(), contested)

    def test_generated_merge_sequences_preserve_every_nonconflicting_identity(self):
        rng = random.Random(1931)
        for _ in range(100):
            contributions = [[{'name': f'PERSON {index}', 'aliases': [f'ALIAS {index}']}]
                             for index in range(rng.randrange(1, 15))]
            rng.shuffle(contributions)
            accumulated = []
            for contribution in contributions:
                before = json.loads(json.dumps(accumulated))
                accumulated, dropped, contested = cast_list.merge_cast_window(accumulated, contribution)
                self.assertEqual([], dropped)
                self.assertEqual(frozenset(), contested)
                self.assertEqual(before, accumulated[:-1])
                self.assertEqual((accumulated, [], frozenset()), cast_list.merge_cast_window(accumulated, contribution))
            parsed = get_cast_from_data(accumulated)
            self.assertEqual(len(contributions), len(parsed['names']))
            self.assertEqual(len(contributions), len(parsed['alias_to_name']))
            conflict = [{'name': 'ANOTHER PERSON', 'aliases': [accumulated[0]['aliases'][0]]}]
            merged_conflict, conflict_dropped, conflict_contested = cast_list.merge_cast_window(accumulated, conflict)
            self.assertEqual(len(accumulated) + 1, len(merged_conflict))
            self.assertEqual([], merged_conflict[0]['aliases'])
            self.assertEqual([], merged_conflict[-1]['aliases'])
            self.assertEqual(2, len(conflict_dropped))
            self.assertEqual(1, len(conflict_contested))

    def test_conflicting_alias_claims_drop_alias_rather_than_merge_people(self):
        merged, dropped, contested = cast_list.merge_cast_window(ALICE, [{'name': 'BOB', 'aliases': ['THE PILOT']}])
        self.assertEqual([{'name': 'ALICE', 'aliases': []}, {'name': 'BOB', 'aliases': []}], merged)
        self.assertEqual(
            [('THE PILOT', 'ALICE', 'more than one character claims it'),
             ('THE PILOT', 'BOB', 'more than one character claims it')],
            dropped)
        self.assertEqual(frozenset({'thepilot'}), contested)
        merged, dropped, contested = cast_list.merge_cast_window(ALICE, [{'name': 'BOB', 'aliases': ['NARRATOR', 'UNKNOWN']}])
        self.assertEqual(ALICE + [{'name': 'BOB', 'aliases': []}], merged)
        self.assertEqual(2, len(dropped))
        self.assertEqual(frozenset(), contested)

    def test_each_window_receives_entire_prior_roster_and_budget(self):
        text = 'Alice, The Pilot.\n\nWait.\n\nBob, The Cook.\n\n'
        client = Client([ALICE, [], BOB])
        cast, windows, dropped = cast_list.request_incremental_cast(client, 'fixture', text, 20, 12000)
        self.assertEqual(ALICE + BOB, cast)
        self.assertEqual([], dropped)
        self.assertEqual([(0, 19), (19, 26), (26, len(text))], [(w['start'], w['end']) for w in windows])
        for request in client.requests[1:]:
            prompt = request['messages'][0]['content']
            self.assertIn('ALICE', prompt)
            self.assertIn('THE PILOT', prompt)
            self.assertEqual(12000, request['max_tokens'])

    def test_truncated_even_valid_json_is_discarded_and_empty_window_can_retry(self):
        client = Client([(json.dumps(ALICE), 'length'), [], BOB])
        cast, windows, _ = cast_list.request_incremental_cast(
            client, 'fixture', 'Alice, The Pilot.\n\nBob, The Cook.\n\n', 20, 4000)
        self.assertEqual(BOB, cast)
        self.assertEqual(2, windows[0]['attempts'])
        self.assertEqual(['length'], windows[0]['discarded_finish_reasons'])
        self.assertNotIn('ALICE', client.requests[-1]['messages'][0]['content'])

    def run_main(self, source, out, client, *extra, config=None, output=None):
        output = output or io.StringIO()
        with patch('config_settings.load_app_config', return_value=config or {}), \
                patch('lmstudio_settings.get_active_llm_config', return_value={'model_name': 'fixture'}), \
                patch('llm_provider.make_run_client', return_value=client), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            return cast_list.main([str(source), '--out', str(out), *extra])

    def test_incremental_cast_keeps_a_choir_spelling_across_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            first = 'Le chœur se rassemble.\n\n'
            source.write_text(first + 'Le choeur et Mara.', encoding='utf8')
            choir = {'name': 'LE CHŒUR', 'aliases': []}
            client = Client([[choir], [{**choir, 'aliases': ['LE CHOEUR', 'MARA']}]])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'responses.log')):
                self.assertEqual(0, self.run_main(source, out, client, '--incremental', '--source-chars', str(len(first))))
            self.assertEqual(2, len(client.requests))
            self.assertEqual([{**choir, 'aliases': ['LE CHOEUR']}, {'name': 'MARA', 'aliases': []}],
                             json.loads(out.read_bytes())['cast'])

    def test_malformed_window_retries_only_that_prompt_and_records_actual_discards(self):
        for bad in ('oops', '[{"name":"AL","aliases":false}]', '[{"name":" "}]', None, 42, '[' * 2000):
            with self.subTest(bad=str(bad)[:40]), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('Alice, The Pilot.\n\nBob, The Cook.\n\n', encoding='utf8')
                client = Client([ALICE, (bad, 'stop'), (json.dumps(ALICE), 'length'), BOB])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'responses.log')):
                    self.assertEqual(0, self.run_main(source, out, client, '--incremental', '--source-chars', '20'))
                saved = json.loads(out.read_bytes())
                self.assertEqual(ALICE + BOB, saved['cast'])
                self.assertEqual([1, 3], [w['attempts'] for w in saved['provenance']['windows']])
                self.assertEqual(['stop', 'length'], saved['provenance']['windows'][1]['discarded_finish_reasons'])
                # #3419: attempt 2 carries the parse error; attempt 3 after length uses the base prompt.
                self.assertIn('could not be parsed', client.requests[2]['messages'][0]['content'])
                self.assertEqual(client.requests[1], client.requests[3])
                self.assertIn('THE PILOT', client.requests[1]['messages'][0]['content'])

    def test_exhausted_window_saves_only_capped_private_reply_and_safe_diagnostics(self):
        for body, reason in (('private-reply' + 'x' * 5000 + 'private-tail', 'invalid JSON'),
                             ('[{"name":"private-reply","aliases":0}]', 'invalid cast entries')):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('Alice, The Pilot.\n\nWait.\n\nBob, The Cook.\n\n', encoding='utf8')
                out.write_bytes(b'previous complete cast')
                private, diagnostic = Path(directory) / 'responses.log', Path(directory) / 'diagnostics.log'
                client = Client([ALICE, ('[]', 'length'), (body, 'stop'), (body, 'stop'), BOB])
                output = io.StringIO()
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(private)) as log_path, \
                        patch('review_startup.get_failure_log_path', return_value=diagnostic):
                    code = self.run_main(source, out, client, '--incremental', '--source-chars', '20', output=output)
                self.assertEqual(1, code)
                self.assertEqual(b'previous complete cast', out.read_bytes())
                self.assertEqual(2 + cast_list.MAX_ATTEMPTS, len(client.requests))
                saved = json.loads(Path(str(out) + '.partial.json').read_bytes())
                self.assertEqual(ALICE + BOB, saved['accepted_rows'])
                self.assertNotIn('private-reply', json.dumps(saved))
                self.assertEqual(['length', 'stop', 'stop'],
                                 saved['provenance']['windows'][1]['discarded_finish_reasons'])
                self.assertIn('THE PILOT', client.requests[-1]['messages'][0]['content'])
                self.assertIn('window 2/3', output.getvalue())
                self.assertIn(reason, output.getvalue())
                self.assertNotIn('private-reply', output.getvalue())
                log_path.assert_called_with('llm_responses.log')
                log = private.read_text(encoding='utf8')
                self.assertIn('private-reply', log)
                self.assertNotIn('private-tail', log)
                self.assertIn('window 2/3', log)
                self.assertIn('attempt 3/3', log)
                evidence = diagnostic.read_text(encoding='utf8')
                self.assertNotIn('private-reply', evidence)
                event = json.loads(evidence.splitlines()[-1])
                self.assertEqual((2, 3), (event['run']['window'], event['run']['windows']))
                self.assertEqual(3, event['run']['attempts'])
                self.assertEqual(reason.replace(' ', '_').lower(), event['category'])

    def test_malformed_then_truncated_replies_share_one_limit_and_save_final_cause(self):
        terminal = '[{"name":"PRIVATE-CUTOFF' + 'x' * 5000 + 'PRIVATE-TAIL"}]'
        for first in (('bad', 'stop'), ('[]', 'length')):
            with self.subTest(first=first), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('a.\n\nb.\n\n', encoding='utf8')
                client = Client([ALICE, first, ('[]', 'length'), (terminal, 'length'), BOB])
                private, diagnostic = Path(directory) / 'responses.log', Path(directory) / 'diagnostics.log'
                output = io.StringIO()
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(private)), \
                        patch('review_startup.get_failure_log_path', return_value=diagnostic), \
                        patch.object(paul_cast_parts, 'parse_cast_list', wraps=cast_list.parse_cast_list) as parse:
                    code = self.run_main(source, out, client, '--incremental', '--source-chars', '4', output=output)
                self.assertEqual(1, code)
                self.assertEqual(4, len(client.requests))
                self.assertEqual(2 if first[1] == 'stop' else 1, parse.call_count)
                self.assertFalse(out.exists())
                self.assertIn('finish_reason=length', output.getvalue())
                self.assertNotIn('on all', output.getvalue())
                evidence = diagnostic.read_text(encoding='utf8')
                self.assertNotIn('PRIVATE-', output.getvalue() + evidence)
                event = json.loads(evidence.splitlines()[-1])
                self.assertEqual((2, 'length', 3), (event['run']['window'], event['category'], event['run']['attempts']))
                log = private.read_text(encoding='utf8')
                self.assertIn('window 2/2 | attempt 3/3 | length', log)
                self.assertIn('PRIVATE-CUTOFF', log)
                self.assertNotIn('PRIVATE-TAIL', log)

    def test_nontext_sdk_replies_keep_distinct_private_evidence_and_safe_reasons(self):
        marker = 'PRIVATE-PART'
        for body, reason, excerpt in (
                ([{'type': 'text', 'text': marker + 'x' * 5000 + 'PRIVATE-TAIL'}], 'invalid list content', marker),
                ({'text': marker}, 'invalid object content', marker),
                (42, 'invalid number content', '42'), (False, 'invalid boolean content', 'false'),
                (None, 'missing content', 'null'), ('', 'empty content', '""')):
            handle = Mock(side_effect=lambda request, body=body: completion(body))

            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as directory, openai.OpenAI(
                    api_key='synthetic', base_url='https://fixture.invalid/v1', max_retries=0,
                    http_client=httpx2.Client(transport=httpx2.MockTransport(handle))) as client:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('Synthetic dialogue.', encoding='utf8')
                out.write_bytes(b'previous complete cast')
                private, diagnostic = Path(directory) / 'responses.log', Path(directory) / 'diagnostics.log'
                output = io.StringIO()
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(private)), \
                        patch('review_startup.get_failure_log_path', return_value=diagnostic):
                    code = self.run_main(source, out, client, '--no-incremental', output=output)
                self.assertEqual(1, code)
                self.assertEqual(3, handle.call_count)
                self.assertEqual(b'previous complete cast', out.read_bytes())
                self.assertIn(reason, output.getvalue())
                evidence = diagnostic.read_text(encoding='utf8')
                self.assertNotIn(marker, output.getvalue() + evidence)
                self.assertEqual(reason.replace(' ', '_'), json.loads(evidence.splitlines()[-1])['category'])
                log = private.read_text(encoding='utf8')
                self.assertEqual(3, log.count(excerpt))
                self.assertNotIn('PRIVATE-TAIL', log)

    def test_provider_status_and_transport_errors_are_safe_and_preserve_cast(self):
        for failure, category in ((503, 'server_error'), ('connection', 'connection_error'),
                                  ('timeout', 'timeout'), ('after-malformed', 'server_error')):
            replies = iter([json.dumps(ALICE), 'private-malformed'] if failure == 'after-malformed' else [])

            def respond(request, failure=failure, replies=replies):
                content = next(replies, None)
                if content is not None:
                    return completion(content)
                if failure in (503, 'after-malformed'):
                    return httpx2.Response(503, json={'error': {'message': 'private-provider-body'}})
                error = httpx2.ConnectError if failure == 'connection' else httpx2.ReadTimeout
                raise error('private-provider-body')

            handle = Mock(side_effect=respond)
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory, openai.OpenAI(
                    api_key='synthetic', base_url='https://fixture.invalid/v1', max_retries=0,
                    http_client=httpx2.Client(transport=httpx2.MockTransport(handle))) as client:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('Alice, The Pilot.\n\nBob, The Cook.\n\n', encoding='utf8')
                out.write_bytes(b'previous complete cast')
                output = io.StringIO()
                mode = '--incremental' if category == 'server_error' else '--no-incremental'
                private = Path(directory) / 'responses.log'
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(private)):
                    code = self.run_main(source, out, client, mode, '--source-chars', '20', output=output)
                self.assertEqual(1, code)
                self.assertEqual(3 if failure == 'after-malformed' else 1, handle.call_count)
                if failure == 'after-malformed':
                    calls = [call.args[0].content for call in handle.call_args_list]
                    self.assertIn(b'THE PILOT', calls[1])
                    self.assertIn(b'could not be parsed', calls[2])
                    self.assertIn('private-malformed', private.read_text(encoding='utf8'))
                self.assertEqual(b'previous complete cast', out.read_bytes())
                self.assertIn(category, output.getvalue())
                if category == 'server_error':
                    self.assertIn('HTTP 503', output.getvalue())
                for forbidden in ('Traceback', 'private-provider-body', 'private-malformed', 'fixture.invalid'):
                    self.assertNotIn(forbidden, output.getvalue())

    def test_client_setup_refuses_without_disclosing_the_endpoint(self):
        for endpoint, key, message in (
                ('https://private-host.invalid/v1', '', 'API key'),
                ('https://private-host.invalid：112/v1', '', 'base URL'),
                ('https://private-host.invalid:bad/v1', 'synthetic', 'base URL')):
            with self.subTest(endpoint=endpoint), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('Synthetic dialogue.', encoding='utf8')
                out.write_bytes(b'previous complete cast')
                output = io.StringIO()
                profile = {'base_url': endpoint, 'model_name': 'fixture', 'api_key': key}
                with patch('config_settings.load_app_config', return_value={}), \
                        patch('lmstudio_settings.get_active_llm_config', return_value=profile), \
                        patch('httpx2.Client.send', side_effect=AssertionError('unexpected request')), \
                        contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                    self.assertEqual(1, cast_list.main([str(source), '--out', str(out)]))
                self.assertEqual(b'previous complete cast', out.read_bytes())
                self.assertNotIn('private-host', output.getvalue())
                self.assertIn(message, output.getvalue())

    def test_finish_metadata_stays_private_and_only_one_line_names_a_refused_label(self):
        name = 'PRIVATE-LABEL'      # If the cast is empty, the owner of the book must see who was refused and why (#3974).
        unattested = [{'name': name, 'aliases': ['NARRATOR']}]
        for mode, replies, reason in (
                ('--incremental', [('[]', 'interrupted:' + name)], 'did not complete'),
                ('--incremental', [unattested, []], 'cast is empty'),
                ('--no-incremental', [unattested], 'cast is empty')):
            with self.subTest(mode=mode, reason=reason, calls=len(replies)), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('a.\n\nb.\n\n', encoding='utf8')
                out.write_bytes(b'previous complete cast')
                private = Path(directory) / 'responses.log'
                output = io.StringIO()
                client = Client(replies)
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(private)):
                    self.assertEqual(1, self.run_main(source, out, client, mode, '--source-chars', '4', output=output))
                self.assertEqual(len(replies), len(client.requests))
                self.assertEqual(b'previous complete cast', out.read_bytes())
                lines = [line for line in output.getvalue().splitlines() if name in line]
                self.assertEqual([f'Left out {name}: the text that the model read does not have this name.'] if reason == 'cast is empty' else [], lines)
                self.assertNotIn('NARRATOR', output.getvalue())
                self.assertIn(reason, output.getvalue())
                self.assertIn(name, private.read_text(encoding='utf8'))

    def test_a_name_that_only_one_part_refused_is_not_left_out(self):
        """The first part has only "the porter", and a later part has "Porter" (#3974). So PORTER is in the cast."""
        porter = [{'name': 'PORTER', 'aliases': []}]
        with tempfile.TemporaryDirectory() as directory:
            source, out, output = Path(directory) / 'book.txt', Path(directory) / 'cast.json', io.StringIO()
            source.write_text('Then the porter sat.\n\nThen Porter spoke up.\n\n', encoding='utf8')
            client = Client([porter, porter])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'responses.log')):
                self.assertEqual(0, self.run_main(source, out, client, '--incremental', '--source-chars', '24', output=output))
            self.assertEqual((2, ['PORTER']), (len(client.requests), [row['name'] for row in json.loads(out.read_text(encoding='utf8'))['cast']]))
            self.assertIn('refused 1 unattested cast name(s)', output.getvalue())
            self.assertNotIn('Left out', output.getvalue())

    def test_failure_cancellation_empty_result_and_stale_source_preserve_final(self):
        for failure in ('bad', 'truncated', 'cancel', 'empty', 'stale', 'identity'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('Synthetic line.\n\n' * 5, encoding='utf8')
                out.write_bytes(b'previous complete cast')
                action = (lambda n: source.write_text('changed', encoding='utf8')) if failure == 'stale' else None
                replies = {'bad': [('oops', 'stop')] * (5 * cast_list.MAX_ATTEMPTS), 'truncated': [(json.dumps(ALICE), 'length')] * 3, 'cancel': [ALICE, KeyboardInterrupt()], 'empty': [[]] * 10, 'stale': [ALICE] * 10, 'identity': [ALICE] * 10}[failure]
                client = Client(replies, action)
                extra = ['--incremental', '--source-chars', '20']
                if failure == 'identity':
                    extra += ['--source-sha256', '0' * 64]
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'responses.log')):
                    code = self.run_main(source, out, client, *extra)
                self.assertNotEqual(0, code)
                self.assertEqual(b'previous complete cast', out.read_bytes())
                if failure == 'identity':
                    self.assertEqual([], client.requests)
                else:
                    self.assertEqual({'bad': 5 * cast_list.MAX_ATTEMPTS, 'truncated': 3, 'cancel': 2,
                                      'empty': 5, 'stale': 5}[failure], len(client.requests))

    def test_opt_in_removes_whole_book_limit_and_records_complete_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            source.write_text('Alice, The Pilot.\n\n' * 5, encoding='utf8')
            client = Client([ALICE] * 20)
            with patch.object(cast_list, 'MAX_SOURCE_CHARS', 30):
                self.assertEqual(0, self.run_main(source, out, client, '--incremental', '--source-chars', '20', '--max-tokens', '12000'))
            document = json.loads(out.read_text(encoding='utf8'))
            provenance = document['provenance']
            self.assertTrue(provenance['incremental'])
            self.assertEqual(12000, provenance['max_tokens'])
            self.assertEqual(20, provenance['source_chars'])
            self.assertEqual('paragraph-v1', provenance['window_boundary_policy'])
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), provenance['source_sha256'])
            self.assertEqual(provenance['prepared_source_chars'], provenance['windows'][-1]['end'])

    def test_incremental_completion_metadata_does_not_invent_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            source.write_text('Alice, The Pilot, spoke.', encoding='utf8')
            self.assertEqual(0, self.run_main(source, out, Client([ALICE]), '--incremental'))
            provenance = json.loads(out.read_text(encoding='utf8'))['provenance']
            self.assertIsNone(provenance['finish_reason'])
            self.assertEqual('accepted_window_responses_only', provenance['usage_scope'])
            self.assertEqual({'prompt_tokens': None, 'completion_tokens': None}, provenance['usage'])
            self.assertEqual('stop', provenance['windows'][0]['finish_reason'])

    def test_usage_aggregates_only_observed_accepted_window_responses(self):
        for missing in (False, True):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('Alice, The Pilot.\n\nBob, The Cook.\n\n', encoding='utf8')
                client = Client([ALICE, BOB])
                original_create = client.create
                def create(**kwargs):
                    response = original_create(**kwargs)
                    response.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=(None if missing and len(client.requests) == 2 else 5))
                    return response
                client.chat.completions.create = create
                self.assertEqual(0, self.run_main(source, out, client, '--incremental', '--source-chars', '20'))
                usage = json.loads(out.read_text(encoding='utf8'))['provenance']['usage']
                self.assertEqual({'prompt_tokens': 20, 'completion_tokens': None if missing else 10}, usage)

    def test_no_choices_reply_is_refused_without_publishing(self):
        """Both callers catch RuntimeError: a provider reply with no choices, or
        a choice with no message, must land in that path, not escape as an
        IndexError/AttributeError traceback (#2276)."""
        for label, build_reply in (
                ('empty choices', lambda: SimpleNamespace(choices=[], usage=None)),
                ('missing choices', lambda: SimpleNamespace(choices=None, usage=None)),
                ('choice without a message', lambda: SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason='stop', message=None)],
                    usage=None))):
            class UnusableReplies:
                def __init__(self):
                    self.calls = 0
                    self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

                def create(self, **kwargs):
                    self.calls += 1
                    return build_reply()

            for extra in (['--incremental'], ['--no-incremental']):
                with self.subTest(reply=label, extra=extra), tempfile.TemporaryDirectory() as directory:
                    source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                    source.write_text('Synthetic dialogue.', encoding='utf8')
                    out.write_bytes(b'previous complete cast')
                    client = UnusableReplies()
                    output = io.StringIO()
                    with patch('config_settings.load_app_config', return_value={}), \
                         patch('lmstudio_settings.get_active_llm_config',
                               return_value={'model_name': 'fixture'}), \
                         patch('llm_provider.make_run_client', return_value=client), \
                         contextlib.redirect_stdout(output):
                        code = cast_list.main([str(source), '--out', str(out), *extra])
                    self.assertEqual(1, code)
                    self.assertEqual(b'previous complete cast', out.read_bytes())
                    self.assertIn('no choices', output.getvalue())
                    self.assertEqual(1, client.calls)


    def test_interrupted_finish_reasons_preserve_previous_complete_cast(self):
        for reason in ('content_filter', None, 'tool_calls'):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('Synthetic dialogue.', encoding='utf8')
                out.write_bytes(b'previous complete cast')
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'responses.log')):
                    self.assertEqual(1, self.run_main(source, out, Client([(json.dumps(ALICE), reason)]), '--incremental'))
                self.assertEqual(b'previous complete cast', out.read_bytes())

    def test_conflict_between_windows_drops_conflicting_alias_and_saves_cast(self):
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            source.write_text('Alice, The Pilot.\n\nBob, The Pilot.\n\n', encoding='utf8')
            output = io.StringIO()
            client = Client([ALICE, [{'name': 'BOB', 'aliases': ['THE PILOT']}]])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'responses.log')):
                code = self.run_main(source, out, client, '--incremental', '--source-chars', '20', output=output)
            self.assertEqual(0, code)
            saved = json.loads(out.read_text(encoding='utf8'))
            self.assertEqual([{'name': 'ALICE', 'aliases': []}, {'name': 'BOB', 'aliases': []}], saved['cast'])
            self.assertEqual([('THE PILOT', 'ALICE'), ('THE PILOT', 'BOB')],
                             [(row['alias'], row['name']) for row in saved['provenance']['dropped_aliases']])

    def test_alias_sizing_requires_source_identity_when_enabled(self):
        from ruijerd_batch_script_jobs import get_cast_sizing_settings
        self.assertEqual({}, get_cast_sizing_settings({}, None))
        with self.assertRaisesRegex(ValueError, 'source-bound cast path'):
            get_cast_sizing_settings({'cast_aliases': True}, None)

    def test_reply_shapes_use_the_same_name_and_alias_validation(self):
        row = {'NaME': ' Alice ', 'ALIASES': [' the pilot ', '', '\u200b']}
        for data, expected in (
                ({'speakers': [row]}, ALICE),
                ({'count': 1, 'roles': ALICE}, ALICE),
                ({'cast': []}, []),
                ([' alice ', 'bob'], [{'name': 'ALICE', 'aliases': []}, {'name': 'BOB', 'aliases': []}]),
                ([json.dumps(row), json.dumps(BOB[0])], ALICE + BOB),
                ([row], ALICE),
                ([{'NAME': 'A', 'Aliases': None}], [{'name': 'A', 'aliases': []}])):
            with self.subTest(data=data):
                self.assertEqual(expected, cast_list.parse_cast_list('\n'.join(['```json', json.dumps(data), '```'])))

    def test_only_fold_cast_fields_when_lowercase_name_is_missing(self):
        for raw, expected in (
                ('{"name":"Alice","NAME":"Bob","ALIASES":["Skip"]}', {'name': 'Alice'}),
                ('{"name":"Alice","ALIASES":false,"note":"x","NOTE":"y"}', {'name': 'Alice'}),
                ('{"name":"Alice","NAME":"Alice","note":{"a":1,"A":2}}', {'name': 'Alice'}),
                ('{"name":"Alice","aliases":[],"aliases":["Pilot"]}', {'name': 'Alice', 'aliases': ['Pilot']}),
                ('{"name":"Alice","aliases":[],"Aliases":["Pilot"]}', {'name': 'Alice'}),
                ('{"Name":"Alice","NAME":"Alice","note":1,"NOTE":2,"extra":{"a":1,"A":2},'
                 '"Aliases":["Pilot"],"ALIASES":["Pilot"]}', {'name': 'Alice', 'aliases': ['Pilot']})):
            with self.subTest(raw=raw):
                canonical = cast_list.parse_cast_list(json.dumps([expected]))
                self.assertEqual(canonical, cast_list.parse_cast_list('[' + raw + ']'))
                self.assertEqual(canonical, cast_list.parse_cast_list(json.dumps(['  ' + raw])))
        for raw in ('[{"NAME":"Alice","NAME":"Bob"}]', '[{"name":null,"Name":"Alice"}]',
                    '{"cast":[],"cast":[]}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                cast_list.parse_cast_list(raw)

    def test_nonstandard_json_constants_are_bare_names(self):
        for label in ('Infinity', '-Infinity', 'NaN'):
            with self.subTest(label=label):
                canonical = cast_list.parse_cast_list(json.dumps([{'name': label}]))
                self.assertEqual([{'name': label.upper(), 'aliases': []}], canonical)
                self.assertEqual(canonical, cast_list.parse_cast_list(json.dumps([label])))
        for encoded in ('null', '12', '[]'):
            with self.subTest(encoded=encoded), self.assertRaises(ValueError):
                cast_list.parse_cast_list(json.dumps([encoded]))

    def test_null_and_empty_alias_variants_agree(self):
        for first, second in ((None, []), ([], None), (None, ['Pilot']), (['Pilot'], None)):
            row = {'NAME': 'Umber', 'ALIASES': first, 'Aliases': second}
            for item in (row, json.dumps(row)):
                with self.subTest(item=item):
                    if first or second:
                        with self.assertRaises(ValueError):
                            cast_list.parse_cast_list(json.dumps([item]))
                    else:
                        self.assertEqual([{'name': 'UMBER', 'aliases': []}],
                                         cast_list.parse_cast_list(json.dumps([item])))

    def test_delimited_labels_match_their_canonical_names(self):
        labels = [' [Station Operator]', '"Sparrow" Voss', 'Officer 7']
        canonical = cast_list.parse_cast_list(json.dumps([{'name': label} for label in labels]))
        self.assertEqual(canonical, cast_list.parse_cast_list(json.dumps(labels)))

    def test_ambiguous_casts_and_malformed_encoded_rows_are_refused(self):
        encoded = json.dumps(ALICE[0])
        for data in ({'cast': ALICE, 'others': []}, {'cast': {'people': ALICE}},
                     {'cast': ALICE, 'other': {'people': BOB}}, {'NAME': 'A', 'roles': ALICE},
                     {'ALIASES': ['B']}, [{'people': ALICE}],
                     [ALICE[0], 'B'], ['A', encoded], [encoded, 'B'], ['{bad'], ['[{}]'], ['"A"'],
                     ['A', '\u200b'], [json.dumps({'name': 0})], {'cast': [{'Name': ' '}]},
                     ['A', '  {bad'], ['null'], ['true'], ['3.14'], ['A', '[]'], ['A', '"B"'],
                     [{'Name': 'A', 'NAME': 'B'}], [{'Name': 'A', 'aliases': [], 'ALIASES': ['B']}],
                     [{'Name': 'A', 'Aliases': False}], [{'Name': 'A', 'Aliases': [0]}]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                cast_list.parse_cast_list(json.dumps(data))
        # A repeated wrapper key carries two values for one list; main
        # refuses these, so the wrapper shape must not unwrap either order.
        for raw in ('{"people": [{"name": "Rill"}], "people": null}',
                    '{"people": null, "people": [{"name": "Rill"}]}',
                    '{"people": [{"name": "Rill"}], "People": []}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                cast_list.parse_cast_list(raw)
        self.assertEqual([{'name': 'RILL', 'aliases': []}],
                         cast_list.parse_cast_list('{"people": [{"name": "Rill"}]}'))

    def test_partial_build_records_each_refusal_and_counts_only_accepted_usage(self):
        for failed in ({1}, {2}, {3}, {1, 3}, {1, 2, 3}):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                parts = ('Alice, The Pilot.\n\n', 'Bob, The Cook.\n\n', 'Carol spoke.\n\n')
                source.write_text(''.join(parts), encoding='utf8')
                rows = [ALICE, BOB, [{'name': 'CAROL', 'aliases': []}]]
                replies = []
                for i, row in enumerate(rows, 1):
                    replies.extend([('bad', 'stop')] * cast_list.MAX_ATTEMPTS if i in failed else [row])
                client = Client(replies)
                create = client.create

                def with_usage(create=create, **kwargs):
                    reply = create(**kwargs)
                    reply.usage = SimpleNamespace(prompt_tokens=20, completion_tokens=10)
                    return reply

                client.chat.completions.create = with_usage
                output = io.StringIO()
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'private')), \
                        patch('review_startup.get_failure_log_path', return_value=Path(directory) / 'diagnostic'):
                    code = self.run_main(source, out, client, '--incremental', '--source-chars', '20', output=output)
                self.assertEqual(1, code)
                self.assertFalse(out.exists())
                partial = Path(str(out) + '.partial.json')
                self.assertTrue(partial.is_file(), output.getvalue())
                saved = json.loads(partial.read_bytes())
                kept = [row[0] for i, row in enumerate(rows, 1) if i not in failed]
                self.assertEqual(kept, saved['accepted_rows'])
                summary = output.getvalue().splitlines()[-1]
                self.assertIn(partial.name, summary)
                meta = saved['provenance']
                self.assertIs(meta['complete'], False)
                self.assertEqual(len(replies), meta['attempts'])
                self.assertEqual({'prompt_tokens': 20 * len(kept) if kept else None,
                                  'completion_tokens': 10 * len(kept) if kept else None}, meta['usage'])
                self.assertEqual(3, len(meta['windows']))
                expected_spans = [(0, len(parts[0])),
                                  (len(parts[0]), len(parts[0]) + len(parts[1])),
                                  (len(parts[0]) + len(parts[1]), sum(map(len, parts)))]
                for i, window in enumerate(meta['windows'], 1):
                    self.assertEqual(expected_spans[i - 1], (window['start'], window['end']))
                    if i in failed:
                        self.assertEqual(('refused', i, 'invalid JSON', cast_list.MAX_ATTEMPTS),
                                         (window['status'], window['window'], window['reason'], window['attempts']))
                        self.assertIn(f'Cast window {i}/3: invalid JSON', output.getvalue())
                        self.assertIn(f'{i} (invalid JSON)', summary)
                    else:
                        self.assertEqual('completed', window['status'])

    def test_terminal_failure_keeps_partial_only_after_a_content_refusal(self):
        malformed = [('private-invalid', 'stop')] * 3
        timeout = TimeoutError('private-provider')
        for case, middle, final, reason in (
                ('timeout', malformed, [timeout], 'timeout'),
                ('truncated', malformed, [('private-cut', 'length')] * 3, 'length'),
                ('retry then timeout', malformed, [('private-cut', 'length'), timeout], 'timeout'),
                ('interrupted', malformed, [('[]', 'private-reason')], 'incomplete reply'),
                ('provider error', malformed, [ValueError('private-detail')], 'request failed'),
                ('standalone', [BOB], [timeout], None),
                ('cancel', malformed, [KeyboardInterrupt()], None),
                ('changed', malformed, [timeout], None)):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                extra = 'Dan.\n\n' if case == 'retry then timeout' else ''
                p1, p2, p3 = 'Alice, The Pilot.\n\n', 'Bob, The Cook.\n\n', 'Carol.\n\n'
                source.write_text(p1 + p2 + p3 + extra, encoding='utf8')
                previous = b'{ "cast": [{"name": "PRIOR", "aliases": []}] }\n'
                out.write_bytes(previous)
                partial = Path(str(out) + '.partial.json')
                replies = [ALICE, *middle, *final]

                def change_source(count, source=source, replies=replies):
                    if count == len(replies):
                        source.write_text('changed', encoding='utf8')

                client = Client(replies, change_source if case == 'changed' else None)
                output = io.StringIO()
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'private')), \
                        patch('review_startup.get_failure_log_path', return_value=Path(directory) / 'diagnostic'):
                    code = self.run_main(source, out, client, '--incremental', '--source-chars', '20', output=output)
                self.assertEqual(1, code)
                self.assertEqual(previous, out.read_bytes())
                self.assertEqual(len(replies), len(client.requests))
                self.assertNotIn('private-', output.getvalue())
                if case == 'changed':
                    self.assertEqual('changed', source.read_text(encoding='utf8'))
                if reason is None:
                    self.assertFalse(partial.exists())
                    continue
                self.assertTrue(partial.is_file(), output.getvalue())
                self.assertNotIn(b'private-', partial.read_bytes())
                saved = json.loads(partial.read_bytes())
                self.assertEqual(ALICE, saved['accepted_rows'])
                self.assertNotIn('cast', saved)
                meta = saved['provenance']
                self.assertIs(meta['complete'], False)
                self.assertEqual(len(replies), meta['attempts'])
                accepted, bad, terminal = meta['windows']
                self.assertEqual('completed', accepted['status'])
                self.assertEqual([(2, 'refused', 'invalid JSON', len(p1), len(p1) + len(p2), 3),
                                  (3, 'refused', reason, len(p1) + len(p2), len(p1) + len(p2) + len(p3) + len(extra), len(final))],
                                 [(w['window'], w['status'], w['reason'], w['start'], w['end'], w['attempts'])
                                  for w in (bad, terminal)])
                discarded = [reply[1] for reply in final if isinstance(reply, tuple) and reply[1] == 'length']
                self.assertEqual(discarded, terminal['discarded_finish_reasons'])
                self.assertEqual('length' if reason == 'length' else None, terminal['finish_reason'])
                self.assertIn(f'2 (invalid JSON), 3 ({reason})', output.getvalue())

    def build_with_last_reply(self, reason, *flags, before=(), chars='40'):
        """The exit code, the task log, the private log, the kept cast and the partial file of a build."""
        with tempfile.TemporaryDirectory() as directory:
            source, out, output = Path(directory) / 'book.txt', Path(directory) / 'cast.json', io.StringIO()
            source.write_text('Alice, The Pilot.\n\nBob, The Cook.\n\n', encoding='utf8')
            out.write_bytes(b'previous complete cast')
            private, partial = Path(directory) / 'responses.log', Path(str(out) + '.partial.json')
            client = Client([*before, (json.dumps(ALICE), reason)])
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(private)), \
                    patch('review_startup.get_failure_log_path', return_value=Path(directory) / 'diagnostic'):
                code = self.run_main(source, out, client, *(flags or ['--incremental']), '--source-chars', chars, output=output)
            self.assertEqual(len(before) + 1, len(client.requests))
            return (code, output.getvalue(), private.read_text(encoding='utf8') if private.exists() else '',
                    out.read_bytes() == b'previous complete cast', partial.read_text(encoding='utf8') if partial.exists() else '')

    def assert_names_the_way_out(self, text):
        labels = json.loads((Path(cast_list.__file__).parent / 'static/i18n/ui.en.json').read_text(encoding='utf8'))
        for key in ('setup.cast.incremental.label', 'setup.expert.label', 'setup.strategy.heading-title', 'setup.save-bar.save'):
            self.assertIn(labels[key], text)      # The text has to name the controls as Setup shows them.
        steps = [text.find(step) for step in (
            'Wait until no batch is running', 'Clear "', 'That book would start over and lose its saved progress',
            'check it for missing characters', 'turn the option on again before you resume other books')]
        self.assertEqual(sorted(steps), steps, text)
        self.assertNotIn(-1, steps, text)

    def test_a_reply_without_stop_says_why_and_how_to_go_on(self):
        """Some servers send no finish reason. A build in parts needs "stop", and a whole-book build does not (#4636)."""
        expected = None
        for reason in (None, '', 'STOP', 'eos', 'PRIVATE-REASON\nError: forged line', 7, ['PRIVATE-REASON'], {'PRIVATE-REASON': 1}):
            with self.subTest(reason=reason):
                code, text, private, kept, partial = self.build_with_last_reply(reason)
                self.assertEqual((1, True, ''), (code, kept, partial))
                self.assertIn('Error: cast build refused: Cast window 1/1 did not complete: the provider did not report "stop"', text)
                self.assertTrue(text.endswith('. Nothing was saved.\n'), text)
                self.assert_names_the_way_out(text)
                expected = expected or text
                self.assertEqual(expected, text)        # So nothing of the reason is in it.
                self.assertIn(json.dumps(reason), private)
        code, text, _, kept, _ = self.build_with_last_reply(None, '--no-incremental')
        self.assertEqual((0, False), (code, kept), text)

    def test_a_reason_that_openai_documents_is_named_without_the_whole_book_advice(self):
        for reason in ('content_filter', 'tool_calls', 'function_call'):      # A whole-book build would keep such a reply.
            with self.subTest(reason=reason):
                code, text, _, kept, partial = self.build_with_last_reply(reason)
                self.assertEqual((1, True, ''), (code, kept, partial))
                self.assertIn(f'Cast window 1/1 did not complete: the provider ended the reply with "{reason}", not with "stop"', text)
                self.assertIn('Try again or use another model. Nothing was saved.', text)
                self.assertNotIn('Setup', text)

    def test_a_reply_at_the_token_limit_keeps_its_own_message(self):
        code, text, _, kept, _ = self.build_with_last_reply('length', before=[(json.dumps(ALICE), 'length')] * 2)
        self.assertEqual((1, True), (code, kept))
        self.assertIn('Cast window 1/1: cast list truncated at max_tokens=8000 on the final attempt of 3', text)
        self.assertNotIn('Setup', text)        # A whole-book build has the same limit.

    def test_a_partial_cast_also_says_why_the_last_reply_was_refused(self):
        for reason, words in ((None, 'the provider did not report "stop"'), ('PRIVATE-REASON', 'the provider did not report "stop"'),
                              ('content_filter', 'the provider ended the reply with "content_filter"')):
            with self.subTest(reason=reason):
                code, text, _, kept, partial = self.build_with_last_reply(reason, before=[('oops', 'stop')] * 3, chars='20')
                self.assertEqual((1, True), (code, kept))
                self.assertIn(f'WARNING: Cast window 2/2 did not complete: {words}', text)
                self.assertIn('. The cast is partial.\n', text)
                self.assertIn('Refused windows: 1 (invalid JSON), 2 (incomplete reply).', text)
                self.assertNotIn('Nothing was saved', text)
                self.assertNotIn('PRIVATE', text + partial)

    @given(st.one_of(st.none(), st.text(), st.integers(), st.lists(st.text(), max_size=2)))
    @example(None)
    @example('stopped: "PRIVATE-REASON"')
    def test_no_text_of_an_unknown_reason_reaches_the_message(self, reason):
        known = {'stop', 'length', 'content_filter', 'tool_calls', 'function_call'}
        if isinstance(reason, str) and reason in known:
            return
        messages = []
        for finish_reason in (None, reason):
            with patch.object(paul_cast_parts, 'log_malformed_cast_reply'), self.assertRaises(ValueError) as refused:
                cast_list.request_incremental_cast(Client([('[]', finish_reason)]), 'fixture', 'Alice.', 20, 100)
            messages.append(str(refused.exception))
        self.assertEqual(messages[0], messages[1])
        self.assertIn('did not report "stop"', messages[0])

    def test_uses_shared_hypothesis_profile(self):
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS],
                         list(hypothesis_profile.given_test_settings(sys.modules[__name__]).values()))

    def test_null_or_empty_provider_choices_refuse_like_a_missing_reply(self):
        """#3363: null, empty, numeric and object `choices` take the missing-reply path through the real SDK."""
        def reply(content=None, choices=None):
            if choices is None:
                return completion(content)
            return httpx2.Response(200, json={'id': 'fixture', 'object': 'chat.completion', 'created': 0,
                                              'model': 'fixture', 'choices': choices})

        malformed = [reply('private-invalid')] * 3
        for case, middle, choices, kept in (
                ('null after refusal', malformed, [None], True),
                ('empty after refusal', malformed, [], True),
                ('number after refusal', malformed, 73, True),
                ('object after refusal', malformed,
                 {'first': {'index': 0, 'finish_reason': 'stop', 'message': None}}, True),
                ('null standalone', [reply(json.dumps(BOB))], [None], False),
                ('empty standalone', [reply(json.dumps(BOB))], [], False),
                ('number standalone', [reply(json.dumps(BOB))], 73, False),
                ('object standalone', [reply(json.dumps(BOB))],
                 {'first': {'index': 0, 'finish_reason': 'stop', 'message': None}}, False)):
            replies = iter([reply(json.dumps(ALICE)), *middle, reply(choices=choices)])
            handle = Mock(side_effect=lambda request, replies=replies: next(replies))
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory, openai.OpenAI(
                    api_key='synthetic', base_url='https://fixture.invalid/v1', max_retries=0,
                    http_client=httpx2.Client(transport=httpx2.MockTransport(handle))) as client:
                source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
                source.write_text('Alice, The Pilot.\n\nBob, The Cook.\n\nCarol.\n\n', encoding='utf8')
                previous = b'{ "cast": [{"name": "PRIOR", "aliases": []}] }\n'
                out.write_bytes(previous)
                partial = Path(str(out) + '.partial.json')
                output = io.StringIO()
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'private')), \
                        patch('review_startup.get_failure_log_path', return_value=Path(directory) / 'diagnostic'):
                    code = self.run_main(source, out, client, '--incremental', '--source-chars', '20', output=output)
                self.assertEqual(1, code)
                self.assertEqual(2 + len(middle), handle.call_count)
                self.assertEqual(previous, out.read_bytes())
                self.assertNotIn('Traceback', output.getvalue())
                self.assertNotIn('private-', output.getvalue())
                if not kept:
                    self.assertFalse(partial.exists())
                    continue
                saved = json.loads(partial.read_bytes())
                self.assertEqual(ALICE, saved['accepted_rows'])
                accepted, bad, terminal = saved['provenance']['windows']
                self.assertEqual('completed', accepted['status'])
                self.assertEqual([(2, 'refused', 'invalid JSON', 3), (3, 'refused', 'no choices or message', 1)],
                                 [(w['window'], w['status'], w['reason'], w['attempts']) for w in (bad, terminal)])
                self.assertIsNone(terminal['finish_reason'])
                self.assertIn('2 (invalid JSON), 3 (no choices or message)', output.getvalue())

    def test_partial_report_refuses_nonatomic_replacement(self):
        import errno
        import os

        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            source.write_text('a.\n\nb.\n\n', encoding='utf8')
            out.write_bytes(b'previous')
            partial = Path(str(out) + '.partial.json')
            partial.write_bytes(b'earlier report')
            client = Client([ALICE] + [('bad', 'stop')] * cast_list.MAX_ATTEMPTS)
            replace = os.replace

            def refuse_report(temp, target):
                if Path(target) == partial:
                    raise OSError(errno.EXDEV, 'cross-device replacement')
                return replace(temp, target)

            output = io.StringIO()
            with patch('utils.os.replace', side_effect=refuse_report), \
                    patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'private')), \
                    patch('review_startup.get_failure_log_path', return_value=Path(directory) / 'diagnostic'):
                code = self.run_main(source, out, client, '--incremental', '--source-chars', '4', output=output)
            self.assertEqual(1, code)
            self.assertIn('could not save', output.getvalue())
            self.assertEqual(b'previous', out.read_bytes())
            self.assertEqual(b'earlier report', partial.read_bytes())

    def test_partial_write_rechecks_source_under_the_authoritative_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            source.write_text('a.\n\nb.\n\n', encoding='utf8')
            out.write_bytes(b'previous')
            partial = Path(str(out) + '.partial.json')
            client = Client([ALICE] + [('bad', 'stop')] * cast_list.MAX_ATTEMPTS)

            @contextlib.contextmanager
            def changed_lock(path):
                if Path(path) == out:
                    source.write_text('changed while waiting', encoding='utf8')
                yield

            with patch_family((cast_list, paul_cast_parts), 'file_lock', changed_lock), \
                    patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'private')), \
                    patch('review_startup.get_failure_log_path', return_value=Path(directory) / 'diagnostic'):
                self.assertEqual(1, self.run_main(source, out, client, '--incremental', '--source-chars', '4'))
            self.assertEqual('changed while waiting', source.read_text(encoding='utf8'))
            self.assertEqual(b'previous', out.read_bytes())
            self.assertFalse(partial.exists())

    def test_merge_drops_alias_matching_an_established_canonical_name(self):
        merged, dropped, contested = cast_list.merge_cast_window(ALICE, [{'name': 'BOB', 'aliases': ['ALICE']}])
        self.assertEqual(ALICE + [{'name': 'BOB', 'aliases': []}], merged)
        self.assertEqual([('ALICE', 'BOB', "it is another character's name")], dropped)
        self.assertEqual(frozenset(), contested)

    def test_incremental_main_keeps_established_name_and_adds_new_character_when_alias_collides(self):
        """#3369: window 2 alias matching window 1 canonical name drops only the alias and adds BOB."""
        w1 = 'Alice spoke in window one.\n\n'
        w2 = 'Bob spoke to Alice now.\n'
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            source.write_text(w1 + w2, encoding='utf-8')
            client = Client([
                [{'name': 'ALICE', 'aliases': []}],
                [{'name': 'BOB', 'aliases': ['ALICE']}],
            ])
            stdout = io.StringIO()
            with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(directory) / 'responses.log')):
                code = self.run_main(source, out, client, '--incremental', '--source-chars', str(len(w1)), output=stdout)
            self.assertEqual(0, code, stdout.getvalue())
            saved = json.loads(out.read_text(encoding='utf-8'))
            self.assertEqual([{'name': 'ALICE', 'aliases': []}, {'name': 'BOB', 'aliases': []}], saved['cast'])
            self.assertEqual(
                [{'alias': 'ALICE', 'name': 'BOB', 'reason': "it is another character's name"}],
                saved['provenance']['dropped_aliases'])
            self.assertIn("Dropped alias ALICE from BOB: it is another character's name.", stdout.getvalue())

    def test_invalid_reply_shapes_are_rejected(self):
        for data in ([{'name': 4}], [{'name': 'A', 'aliases': 'B'}], [{'name': 'A', 'aliases': [5]}]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                cast_list.parse_cast_list(json.dumps(data))

    def test_full_prompt_overflow_is_refused_without_dropping_roster(self):
        client = Client([ALICE, BOB])
        from llm_request_budget import get_prompt_token_estimate
        first = cast_list.build_incremental_prompt('Alice, The Pilot.\n\n', [])
        limit = get_prompt_token_estimate([{'role': 'user', 'content': first}])
        with self.assertRaises(ValueError):
            cast_list.request_incremental_cast(
                client, 'fixture', 'Alice, The Pilot.\n\nBob, The Cook.\n\n', 20, 100, limits={'max_input_tokens': limit})
        self.assertEqual(1, len(client.requests))


    def test_real_manual_and_http_wrappers_receive_identical_validated_windows(self):
        from llm_provider import ManualClient, ConfiguredOpenAI
        from utils import atomic_json_write
        recorded = []
        text = 'Alice, The Pilot.\n\nBob, The Cook.\n\n'
        with tempfile.TemporaryDirectory() as directory:
            manual = ManualClient(directory)
            replies = iter([ALICE, BOB])
            def answer(_seconds):
                request = json.loads(Path(manual.pending_path).read_text(encoding='utf8'))
                recorded.append(request)
                atomic_json_write({'id': request['id'], 'content': json.dumps(next(replies))}, manual.response_path)
            with patch('llm_provider.time.sleep', side_effect=answer):
                manual_cast, _, _ = cast_list.request_incremental_cast(manual, 'fixture', text, 20, 12000)
            raw = Client([ALICE, BOB])
            http = ConfiguredOpenAI(raw, {}, limits={'max_output_tokens': 16000})
            http_cast, _, _ = cast_list.request_incremental_cast(http, 'fixture', text, 20, 12000)
            self.assertEqual(manual_cast, http_cast)
            self.assertEqual([r['messages'] for r in recorded], [r['messages'] for r in raw.requests])
            self.assertTrue(all(r['params']['max_tokens'] == 12000 for r in recorded))
            self.assertFalse(Path(manual.pending_path).exists())

    def test_saved_configuration_drives_cli_defaults_and_explicit_off_wins(self):
        from cast_list_settings import get_cast_list_settings
        from config_settings import GenerationConfig
        self.assertEqual({'incremental': True, 'source_chars': 30000, 'max_tokens': 8000}, get_cast_list_settings({}))
        config = {'generation': {'cast_list_incremental': True, 'cast_list_source_chars': 20, 'cast_list_max_tokens': 12345}}
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            source.write_text('Alice, The Pilot.\n\n' * 5, encoding='utf8')
            client = Client([ALICE] * 10)
            self.assertEqual(0, self.run_main(source, out, client, config=config))
            self.assertTrue(all(r['max_tokens'] == 12345 for r in client.requests))
            self.assertGreater(len(client.requests), 1)
            client = Client([ALICE])
            self.assertEqual(0, self.run_main(source, out, client, '--no-incremental', config=config))
            self.assertEqual(1, len(client.requests))
        for settings in ({'cast_list_incremental': 'true'}, {'cast_list_source_chars': True}, {'cast_list_source_chars': 0}, {'cast_list_max_tokens': -1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                GenerationConfig(**settings)

    def test_source_change_while_waiting_for_publication_lock_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory) / 'book.txt', Path(directory) / 'cast.json'
            source.write_text('Alice, The Pilot.\n\n' * 5, encoding='utf8')
            out.write_bytes(b'old complete cast')
            @contextlib.contextmanager
            def changed_lock(_path):
                source.write_text('changed while waiting', encoding='utf8')
                yield
            with patch_family((cast_list, paul_cast_parts), 'file_lock', changed_lock):
                code = self.run_main(source, out, Client([ALICE] * 10), '--incremental', '--source-chars', '20')
            self.assertEqual(1, code)
            self.assertEqual(b'old complete cast', out.read_bytes())
            self.assertEqual('changed while waiting', source.read_text(encoding='utf8'))


class ExperimentalPass2AliasTests(unittest.TestCase):
    def test_opt_in_without_cast_reports_missing_alias_evidence(self):
        from three_pass_generate import run_three_pass
        for enabled in (False, True):
            output = io.StringIO()
            with patch_family(THREE_PASS_FAMILY, 'validate_instruct_context_chars', side_effect=RuntimeError('fixture stop')), contextlib.redirect_stdout(output):
                with self.assertRaisesRegex(RuntimeError, 'fixture stop'):
                    run_three_pass(None, 'fixture', 'Synthetic dialogue.', LLMGenParams(cast_aliases=enabled), 3000)
            self.assertEqual(enabled, 'no cast aliases loaded' in output.getvalue())

    def test_every_variant_and_custom_preset_gets_explicit_alias_evidence(self):
        batch = [{'type': 'SPOKEN', 'text': 'A synthetic greeting.'}]
        cast = get_cast_from_data(ALICE)
        params = LLMGenParams(cast_aliases=True, cast_alias_groups=cast['alias_groups'])
        for variant in VARIANTS:
            for texts in (None, {'system': 'Synthetic instruction', 'user': 'Attribute {batch} to {roster}', 'example': ''}):
                with self.subTest(variant=variant, custom=bool(texts)):
                    actual = build_variant_request(variant, batch, params, ['ALICE'], cast['alias_groups'], surround={'before': '', 'after': ''}, texts=texts)
                    sized = get_attribute_sizing_request(batch, params, ['ALICE'], None, {'before': '', 'after': ''}, variant, texts, cast)
                    self.assertEqual(actual, sized)
                    self.assertIn('THE PILOT', actual[1])
                    self.assertEqual(1, actual[1].count('VALIDATED CAST ALIASES'))
        legacy = build_attribute_request(batch, LLMGenParams(), ['ALICE'])
        opted = build_attribute_request(batch, params, ['ALICE'])
        self.assertNotIn('THE PILOT', legacy[1])
        self.assertIn('THE PILOT', opted[1])
        self.assertEqual(legacy, build_attribute_request(batch, LLMGenParams(cast_aliases=False, cast_alias_groups=cast['alias_groups']), ['ALICE']))

    def test_actual_canonical_transport_gets_aliases_and_canonicalizes_speaker(self):
        from three_pass_generate import attribute_batch
        client = Client([[{'n': 0, 'speaker': 'THE PILOT'}]])
        cast = get_cast_from_data(ALICE)
        result = attribute_batch(client, 'fixture', [{'type': 'SPOKEN', 'text': 'A synthetic greeting.'}],
                                 LLMGenParams(cast_aliases=True, structured_output='off'), ['ALICE'], cast=cast)
        self.assertEqual('ALICE', result[0]['speaker'])
        self.assertIn('THE PILOT', client.requests[0]['messages'][-1]['content'])

    def test_checkpoint_identity_changes_only_on_opt_in(self):
        base = dict(source_text='Synthetic source.', model_name='m', chunk_size=3000)
        legacy = three_pass_fingerprint(**base, params=LLMGenParams())
        self.assertEqual(legacy, three_pass_fingerprint(**base, params=LLMGenParams(cast_alias_groups=[['ALICE', 'THE PILOT']])))
        self.assertNotEqual(legacy, three_pass_fingerprint(**base, params=LLMGenParams(cast_aliases=True)))


if __name__ == '__main__':
    unittest.main()
