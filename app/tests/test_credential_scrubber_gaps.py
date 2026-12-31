"""Keys stay out of error text in the formats and routers in #4709 and #4735."""
import asyncio
from contextlib import contextmanager
from importlib import import_module
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import BackgroundTasks, HTTPException
from hypothesis import example, given, strategies as st

import ariel_render_errors as render
import diagnostics
import readalong_export
from routers import dataset_builder, editor, script, voice_design, voicelab
from tests import hypothesis_profile  # noqa: F401  (loads the bounded profile)
from tests import test_batch_script_worker_failure as batch_harness
from tests import test_dataset_builder_regressions as dataset_harness
from tests import test_log_privacy_followups as editor_harness
from tests import test_voicelab_cpu_admission as voicelab_harness
from tests.refactor_patch_helpers import get_editor_family, patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from utils import file_lock

HIDDEN = diagnostics.REDACTED
KEY = 'sk-Synthetic0123456789'
VALUE = 'headPart/tailPart'  # shortening a path first would keep "tailPart"
LEAK = f'server refused {KEY} with access_token={VALUE}'
SAFE = f'server refused {HIDDEN} with access_token={HIDDEN}'
ROUTERS = ('ariel_batch_audio', 'ariel_exports', 'ariel_readalong', 'ariel_reports', 'dataset_builder',
           'editor', 'ruijerd_script_batch', 'ruijerd_script_generation', 'ruijerd_script_status',
           'script', 'voice_design', 'voicelab')
# Text that can stand directly before a key: nothing, or an escape that ends in a letter or digit.
ESCAPES = ('', '\n', r'\n', r'\r\n', r'\t', r'\u0022', r'\x00', '%0A', '%22',
           '\x1b[31m', '\x1b[0;1;31m', '\x1b[38;5;196m', '\x1b[38:5:196m', '\x1b[2K', '\x1b[?25l', '\x1b[m',
           r'\x1b[m', r'\x1B[0K', r'\u001b[m', r'\u001B[0K', r'\033[m', r'\e[m', '^[[m', '[31m')
# Line breaks and tabs written out as text. Hex digits can be uppercase or lowercase.
LINE_BREAKS = (r'\n', r'\r', r'\t', r'\x09', r'\x0a', r'\x0A', r'\x0d', r'\x0D', r'\X0A', r'\u0009', r'\u000a',
               r'\u000A', r'\u000d', r'\u000D', '%09', '%0a', '%0A', '%0d', '%0D')
LABELS = ('OPENAI_API_KEY=', 'GITHUB_TOKEN=', 'aws_secret_access_key = ', 'access_token=', 'refresh_token: ',
          'api_token=', 'auth_token=', 'bearer_token=', 'hf_token=', 'session_token=', 'accessToken=',
          'client_secret=', 'access_key=', 'private_key=', 'secret_key=', 'DB_PASSWORD=', 'passwd=', 'passphrase: ',
          'api_key=', 'token=', 'bearer=', 'x-api-key: ', '/v1/chat?key=', '?key=', '/v1?a=1&key=', '?a=1&amp;key=',
          r'?a=1\u0026key=', 'api_key\x1b[38:5:9m=\x1b[32m', 'api_key: \x1b[0m ')


class CredentialFormatGapTests(unittest.TestCase):
    def test_each_missed_format_is_masked_and_keeps_its_context(self):
        for text, expected in (
                (f'OPENAI_API_KEY={VALUE} rejected', f'OPENAI_API_KEY={HIDDEN} rejected'),
                (f'access_token={VALUE}, retry', f'access_token={HIDDEN}, retry'),
                (f'client_secret={VALUE}; retry', f'client_secret={HIDDEN}; retry'),
                (f'clientSecret={VALUE}; retry', f'clientSecret={HIDDEN}; retry'),
                ('password=secret: request failed', f'password={HIDDEN} request failed'),
                ('Bearer Sample0000000000secret= request failed', f'Bearer {HIDDEN} request failed'),
                (f'{KEY}/secret= request failed', f'{HIDDEN} request failed'),
                ('{"access_token": "two words", "safe": 1}', f'{{"access_token": "{HIDDEN}", "safe": 1}}'),
                (f'POST /v1/chat?key={VALUE}&model=gemma#top', f'POST /v1/chat?key={HIDDEN}&model=gemma#top'),
                (f'POST /v1/chat?key={VALUE}#top', f'POST /v1/chat?key={HIDDEN}#top'),
                (f"for url '/v1/chat?key={VALUE}'", f"for url '/v1/chat?key={HIDDEN}'"),
                ("for url 'https://host.example/v1?key=left'right&model=gemma'",
                 f"for url 'https://host.example/v1?key={HIDDEN}&model=gemma'"),
                (f"for url '/v1/chat?key={VALUE}', retry", f"for url '/v1/chat?key={HIDDEN}', retry"),
                (f"get('/v1/chat?key={VALUE}').", f"get('/v1/chat?key={HIDDEN}')."),
                (f"/v1/chat?key=''{VALUE}&a=1", f'/v1/chat?key={HIDDEN}&a=1'),
                (rf'"POST /v1/chat?key={VALUE}\"', rf'"POST /v1/chat?key={HIDDEN}\"'),
                (f'{KEY}/tail refused', f'{HIDDEN} refused'),
                (f'refused {KEY}+a/b.c==.', f'refused {HIDDEN}.'),
                (f'{KEY}-/tail', HIDDEN),
                (rf'{{"error": "bad\napi_key={VALUE}"}}', rf'{{"error": "bad\napi_key={HIDDEN}'),
                (rf'bad\n{KEY}\n', rf'bad\n{HIDDEN}\n'),
                (rf'bad\nBearer {VALUE}', rf'bad\nBearer {HIDDEN}'),
                (r'bad\nAuthorization: Basic dXNlcjpwYXNz', rf'bad\nAuthorization: {HIDDEN}'),
                ('HTTP_AUTHORIZATION=Basic dXNlcjpwYXNz', f'HTTP_AUTHORIZATION={HIDDEN}'),
                ('\x1b[36mAuthorization\x1b[0m: Basic dXNlcjpwYXNz',
                 f'\x1b[36mAuthorization\x1b[0m: {HIDDEN}'),
                (f'\x1b[31m{KEY}\x1b[0m refused', f'\x1b[31m{HIDDEN}\x1b[0m refused'),
                (f'\x1b[31mBearer \x1b[0m{VALUE}', f'\x1b[31mBearer {HIDDEN}'),
                ('\x1b[31mghp_Synthetic0123456789', f'\x1b[31m{HIDDEN}'),
                # A quote that is never closed must not use up the next label.
                ('token="cut off\napi_key="two words"', f'token="{HIDDEN}"api_key="{HIDDEN}"'),
                ("token='cut off\napi_key='two words'", f"token='{HIDDEN}'api_key='{HIDDEN}'"),
                (r'token=\"cut off api_key=\"two words\"', rf'token=\"{HIDDEN}\"api_key=\"{HIDDEN}\"'),
                ('cookie="cut off set-cookie="two words"', f'cookie="{HIDDEN}"set-cookie="{HIDDEN}"'),
                (f'api_key={KEY}&token="two words"', f'api_key={HIDDEN}token="{HIDDEN}"'),
                ('Bearer Sample0000000000Secret: retry', f'Bearer {HIDDEN}: retry'),
                (r'invalid token: api_key=\"two words\"', rf'invalid token: api_key=\"{HIDDEN}\"'),
                ('invalid token: api_key="two words"', f'invalid token: api_key="{HIDDEN}"'),
                (r'token="cut off\napi_key="two words"', rf'token="{HIDDEN}"\napi_key="{HIDDEN}"'),
                (r"token='cut off\napi_key='two words'", rf"token='{HIDDEN}'\napi_key='{HIDDEN}'"),
                (r'token=\"cut off\napi_key=\"two words\"', rf'token=\"{HIDDEN}\"\napi_key=\"{HIDDEN}\"'),
                (rf'api_key={VALUE}\npassword: {VALUE}', rf'api_key={HIDDEN}\npassword: {HIDDEN}'),
                (f'api_key={VALUE}%0Apassword: {VALUE}', f'api_key={HIDDEN}%0Apassword: {HIDDEN}'),
                (rf'api_key={VALUE}\x0apassword: {VALUE}', rf'api_key={HIDDEN}\x0apassword: {HIDDEN}'),
                (rf'api_key={VALUE}\u000apassword: {VALUE}', rf'api_key={HIDDEN}\u000apassword: {HIDDEN}'),
                (f'/v1/chat?key={VALUE}%0Apassword: {VALUE}', f'/v1/chat?key={HIDDEN}%0Apassword: {HIDDEN}'),
                (rf'OPENAI_API_KEY={VALUE}\r\n"secret": {VALUE}', rf'OPENAI_API_KEY={HIDDEN}\n"secret": {HIDDEN}'),
                (rf'api_key={VALUE}\nHF_API_KEY = {VALUE}', rf'api_key={HIDDEN}\nHF_API_KEY = {HIDDEN}'),
                (rf'api_key={VALUE}\n\"x-api-key\": {VALUE}', rf'api_key={HIDDEN}\n\"x-api-key\": {HIDDEN}'),
                (f'/v1/chat?key={VALUE}\x1b[0mpassword: {VALUE}', f'/v1/chat?key={HIDDEN}\x1b[0mpassword: {HIDDEN}'),
                (f'token={VALUE}\x1b[0mpassword: {VALUE}', f'token={HIDDEN}\x1b[0mpassword: {HIDDEN}'),
                # A quote after a label can also be the end of the value.
                ('password="my secret=" for "gemma"', f'password="{HIDDEN}" for "gemma"'),
                ("password='my secret:', user='bob'", f"password='{HIDDEN}', user='bob'"),
                (r'{\"password\": \"my secret=\", \"a\": \"b\"}', rf'{{\"password\": \"{HIDDEN}\", \"a\": \"b\"}}'),
                (r'"password=\"my secret=\"\nretry"', rf'"password=\"{HIDDEN}\"\nretry"'),
                ('{"password":"my secret:","a":"b"}', f'{{"password":"{HIDDEN}","a":"b"}}'),
                ("get('/v1?password=my-secret=') for 'gemma'", f"get('/v1?password={HIDDEN} for 'gemma'"),
                (f'{KEY}/api_key="two words"', f'{HIDDEN}api_key="{HIDDEN}"'),
                (f'Bearer {VALUE}/secret: {VALUE}', f'Bearer {HIDDEN}secret: {HIDDEN}')):
            with self.subTest(text=text):
                self.assertEqual(expected, diagnostics.get_redacted_credentials(text))

    def test_text_without_a_credential_keeps_every_character(self):
        digest = 'f' * 64
        for text in (f'expected_book_token={digest}', f'book_token: {digest}', 'job_token=12', 'bookToken=abc',
                     'eos_token=</s>', "'pad_token': '<pad>'", 'pad_token_id=151643', 'max_tokens=4096',
                     'prompt_tokens: 12', 'ms_per_token=3.5', 'valid_token: false', 'cache_key=abc',
                     "KeyError: 'key'", 'key=len', 'cache key: abc', 'monkey=banana', '?keys=1&sort_key=name',
                     'api_key_env', 'access_token is missing', 'the bearer went home', 'secretary: Jane', 'cookies: off',
                     'risk-assessment-for-the-quarter', r'C:\new\risk-assessment-for-the-quarter',
                     r'C:\new\task-list-for-the-whole-team', '[msk-cluster-production-eu-west-1]',
                     '50%desk-lamp-with-a-long-name', '\x1b[31mERROR\x1b[0m: file not found', r'line one\nline two',
                     f'\x1b[33mcommit\x1b[0m {"a" * 40}', 'sk-short/tail', 'File not found: prefs/nonsecret:notes.txt'):
            with self.subTest(text=text):
                self.assertEqual(text, diagnostics.get_redacted_credentials(text))

    def test_a_key_that_names_a_folder_keeps_the_file_name(self):
        self.assertEqual(f'/srv/{HIDDEN}/x.epub', diagnostics.get_redacted_credentials(f'/srv/{KEY}/x.epub'))

    def test_every_label_is_masked_after_every_escape(self):
        for escape in ESCAPES:
            for text, value in (*((escape + label, VALUE) for label in LABELS), (escape, KEY),
                                (escape + 'Bearer ', VALUE), (escape + 'Cookie: ', 'a=b; c=d')):
                with self.subTest(text=text):
                    self.assertEqual(f'Error 401: {text}{HIDDEN}',
                                     diagnostics.get_redacted_credentials(f'Error 401: {text}{value}'))

    @given(escape=st.sampled_from(ESCAPES), label=st.sampled_from(LABELS),
           value=st.text('abcXYZ019/+=_-', min_size=1, max_size=40))
    def test_a_labelled_value_is_masked_whole_after_any_escape(self, escape, label, value):
        text = 'Error 401: ' + escape + label
        masked = diagnostics.get_redacted_credentials(text + value + ' for gemma')
        self.assertEqual(text + HIDDEN + ' for gemma', masked)
        self.assertEqual(masked, diagnostics.get_redacted_credentials(masked))

    @given(escape=st.sampled_from(ESCAPES), body=st.text('abcXYZ019', min_size=16, max_size=40),
           tail=st.text('abcXYZ019/+=_-', max_size=20))
    @example(escape='', body='Synthetic0123456789', tail='==')
    def test_a_bare_key_is_masked_whole_after_any_escape(self, escape, body, tail):
        text = 'Error 401: ' + escape
        self.assertEqual(text + HIDDEN + ' for gemma',
                         diagnostics.get_redacted_credentials(f'{text}sk-{body}{tail} for gemma'))

    @given(pieces=st.lists(st.sampled_from(
        ('secret=', 'secret:', 'token=', 'api_key:', 'password=', 'Token', 'x', '9', '/', '.', '-', '_', '+', '=')), min_size=1))
    @example(pieces=['secret:'])
    @example(pieces=['x', '-', 'secret='])
    def test_a_value_that_looks_like_labels_is_masked_whole(self, pieces):
        value = ''.join(pieces)
        for text, secret in (
                ('api_key={} for "gemma"', value), ('access_token: {}, retry', value),
                ('"client_secret": "{}", "model": "gemma"', value), ("password='{}' for 'gemma'", 'my ' + value),
                (r'\"api_key\": \"{}\", \"model\": \"gemma\"', 'my ' + value)):
            with self.subTest(text=text):
                self.assertEqual(text.format(HIDDEN), diagnostics.get_redacted_credentials(text.format(secret)))
        token = 'Synthetic0123456789' + value.replace(':', '=')
        self.assertEqual(f'Bearer {HIDDEN} for gemma',
                         diagnostics.get_redacted_credentials(f'Bearer {token} for gemma'))

    def test_a_value_ends_at_a_label_after_any_written_line_break(self):
        for line_break in LINE_BREAKS:
            for start in ('api_key=', 'token: ', '/v1/chat?key='):
                for label in ('password: ', 'HF_API_KEY = ', '"secret": '):
                    with self.subTest(start=start, line_break=line_break, label=label):
                        self.assertEqual(
                            f'{start}{HIDDEN}{line_break}{label}{HIDDEN}',
                            diagnostics.get_redacted_credentials(f'{start}{VALUE}{line_break}{label}{VALUE}'))
            with self.subTest(line_break=line_break):  # no label follows, so the value goes on
                self.assertEqual(f'api_key={HIDDEN} for gemma', diagnostics.get_redacted_credentials(
                    f'api_key={VALUE}{line_break}{VALUE} for gemma'))
        for first, last in ((r'\r', r'\n'), (r'\x0d', r'\x0a'), (r'\x0D', r'\x0A'), (r'\u000d', r'\u000a'),
                            (r'\u000D', r'\u000A'), ('%0d', '%0a'), ('%0D', '%0A')):
            for label, kept in (('password: ', first + last), ('HF_API_KEY = ', last), ('"secret": ', last)):
                with self.subTest(line_break=first + last, label=label):
                    self.assertEqual(f'api_key={HIDDEN}{kept}{label}{HIDDEN}', diagnostics.get_redacted_credentials(
                        f'api_key={VALUE}{first}{last}{label}{VALUE}'))

    def test_a_displayed_url_hides_its_key_parameter(self):
        for name in ('key', 'KEY'):
            shown = diagnostics.sanitize_url_for_display(f'https://host.example/v1?{name}=opaque&model=gemma')
            self.assertEqual(f'https://host.example/v1?{name}=[REDACTED]&model=gemma', shown)
        for url in ('https://host.example/v1?keys=2', 'https://host.example/v1?sort_key=name'):
            self.assertEqual(url, diagnostics.sanitize_url_for_display(url))
        self.assertEqual('https://host.example/v1?access_token=[REDACTED]&engine=gemma',
                         diagnostics.sanitize_url_for_display(
                             'https://host.example/v1?access_token=opaque&engine=gemma'))
        self.assertEqual({'key': 'error.file.in_use'}, diagnostics.redact({'key': 'error.file.in_use'}))


class RouterFailureTextTests(unittest.TestCase):
    def assert_masked(self, text):
        for secret in (KEY, *VALUE.split('/')):
            self.assertNotIn(secret, str(text))

    def get_harness(self, case):
        case.setUp()
        self.addCleanup(case.doCleanups)
        return case

    def test_the_listed_routers_only_use_error_helpers_that_mask(self):
        for name in ROUTERS:
            used = [helper for helper in ('get_safe_error', 'get_safe_load_error', 'get_task_failure_text')
                    if helper in vars(import_module('routers.' + name))]
            self.assertTrue(used, name)
            for helper in used:
                with self.subTest(router=name, helper=helper):
                    self.assertIs(getattr(diagnostics, helper), getattr(import_module('routers.' + name), helper))

    def test_masking_helpers_keep_the_shared_text_of_an_error_without_a_key(self):
        import file_access
        import review_startup
        for helper, shared in ((diagnostics.get_safe_error, review_startup.get_safe_error),
                               (diagnostics.get_safe_load_error, review_startup.get_safe_load_error),
                               (diagnostics.get_task_failure_text, file_access.get_task_failure_text),
                               (diagnostics.get_shareable_text, review_startup.get_path_free_text)):
            for error in (ValueError('bad row\nsecond line'), ValueError('cannot read /srv/books/a.txt'), KeyError('uid'),
                          PermissionError(13, 'denied', '/srv/books/a.txt'), RuntimeError(''),
                          UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid start byte')):
                with self.subTest(helper=helper.__name__, error=error):
                    self.assertEqual(shared(error), helper(error))
            self.assert_masked(helper(ValueError(LEAK)))

    def test_render_workers(self):
        case = self.get_harness(editor_harness.EditorLogs())
        for endpoint, method, request in (
                (editor.generate_chunk_endpoint, 'generate_chunk_audio', 0),
                (editor.generate_batch_endpoint, 'generate_chunks_parallel', editor.BatchGenerateRequest(indices=[0])),
                (editor.generate_batch_fast_endpoint, 'generate_chunks_batch', editor.BatchGenerateRequest(indices=[0]))):
            with self.subTest(method=method), self.assertLogs(editor.logger, 'ERROR'):
                getattr(case.manager, method).side_effect = RuntimeError(LEAK)
                asyncio.run(endpoint(request, None))
                self.assertEqual(SAFE, case.run_job('audio')['error'])

    def test_returned_render_failure_keeps_fixed_advice_and_masks_the_reason(self):
        case = self.get_harness(editor_harness.EditorLogs())
        advice = 'Restore the missing voice/model asset before retrying.'
        for raw, shown in ((LEAK, SAFE), (advice, advice),
                           (f'Authorization: Basic {VALUE} {advice}', f'Authorization: {HIDDEN} {advice}')):
            with self.subTest(raw=raw):
                case.manager.generate_chunk_audio.return_value = False, raw
                asyncio.run(editor.generate_chunk_endpoint(0, None))
                state = case.run_job('audio')
                self.assertEqual(('failed', shown), (state['status'], state['error']))
                self.assert_masked(state['logs'])

    def test_editor_row_protects_slash_names_without_restoring_a_secret(self):
        speaker = 'Captain/SoldierOne'
        advice = 'Restore the missing voice/model asset before retrying.'
        for raw, shown in (
                (f'{speaker} lost /srv/audio/voice.wav. {LEAK}', f'{speaker} lost voice.wav. {SAFE}'),
                (f'{speaker} Authorization: Basic {VALUE} {advice}', f'{speaker} Authorization: {HIDDEN} {advice}'),
                (f'Bearer {speaker}', f'Bearer {HIDDEN}'),
                (f'Voice \ue000 failed for {speaker}: {LEAK}', f'Voice \ue000 failed for {speaker}: {SAFE}'),
                (f'Voice \ue000 failed for api_key=first/{speaker}', f'Voice \ue000 failed for api_key={HIDDEN}')):
            with self.subTest(raw=raw):
                row = dict(speaker=speaker, error=raw)
                self.assertEqual(dict(speaker=speaker, error=shown), render._get_path_free_row(row))
                self.assertEqual(raw, row['error'])

    def test_export_success_and_exact_cancellation_keep_their_contract(self):
        path = '/srv/audio/finished.m4b'
        self.assertEqual({'status': 'done', 'message': path}, render.get_export_task_result(True, path))
        cancelled = {'status': 'cancelled', 'message': 'Export cancelled'}
        self.assertEqual(cancelled, render.get_export_task_result(False, 'Export cancelled'))
        self.assertEqual(cancelled, render.get_export_task_error(render.ExportCancelled(LEAK)))
        self.assertEqual({'status': 'failed', 'message': 'Export cancelled: ' + SAFE},
                         render.get_export_task_result(False, 'Export cancelled: ' + LEAK))

    def test_export_and_readalong_workers(self):
        case = self.get_harness(editor_harness.EditorLogs())
        for key, method, endpoint, args in (
                ('audio', 'merge_audio', editor.merge_audio_endpoint, [None]),
                ('audacity_export', 'export_audacity', editor.export_audacity_endpoint, [None]),
                ('m4b_export', 'merge_m4b', editor.merge_m4b_endpoint, [editor.M4bExportRequest(), None]),
                ('chapter_export', 'export_chapters', editor.export_chapters, [editor.ChapterExportRequest(), None]),
                ('readalong_sidecar', 'build_sidecar_export', editor._start_readalong_sidecar, [None, None]),
                ('readaloud_epub', 'build_epub_export', editor._start_readaloud_epub, [None, None])):
            for outcome in (dict(side_effect=ValueError(LEAK)), dict(side_effect=None, return_value=(False, LEAK))):
                with self.subTest(task=key, **outcome), patch.object(readalong_export, 'build_sidecar_export') as sidecar, \
                        patch.object(readalong_export, 'build_epub_export') as epub, \
                        patch_family(get_editor_family(), '_save_readaloud_log'):
                    readalong = {'readalong_sidecar': sidecar, 'readaloud_epub': epub}.get(key)
                    (readalong or getattr(case.manager, method)).configure_mock(**outcome)
                    started = endpoint(*args)
                    if asyncio.iscoroutine(started):
                        asyncio.run(started)
                    state = case.run_job(key)
                    self.assertTrue(state['logs'][-1].endswith(': ' + SAFE), state['logs'][-1])
                    if key == 'audio':
                        self.assertEqual(SAFE, state['error'])
                    else:
                        self.assertEqual({'status': 'failed', 'message': SAFE}, state['result'])

    @given(prefix=st.sampled_from(('', r'\n', '%0A', '\x1b[31m', r'\x1b[31m')),
           tail=st.text(alphabet='abcXYZ0123456789-_', min_size=1, max_size=40))
    @example(prefix='', tail='rest')
    @example(prefix=r'\n', tail='rest')
    @example(prefix='%0A', tail='rest')
    @example(prefix='\x1b[31m', tail='rest')
    def test_slash_keys_are_masked_before_an_export_or_render_shortens_paths(self, prefix, tail):
        from review_startup import get_path_free_text
        message = f'Refused {prefix}api_key=first/{tail} retry'
        expected = get_path_free_text(f'Refused {prefix}api_key={HIDDEN} retry')
        for shown in (render.get_export_task_error(ValueError(message))['message'],
                      render.get_export_task_result(False, message)['message'],
                      render._get_render_error(message)):
            self.assertEqual(expected, shown)

    def test_delivery_review_masks_the_retry_refusal_and_the_get_and_post_conflicts(self):
        from routers import ruijerd_script_status as status
        snapshot = dict(entries=[dict(speaker='Guide', text='Wait.', instruct_unchecked=True)],
                        chunks=None, token='a' * 64)
        request = status.DeliveryRetryRequest(snapshot=snapshot['token'])
        for raw, shown in (
                ('Cannot load /srv/data/script.json\nmore', 'Cannot load script.json'),
                (LEAK, SAFE), (r'bad\napi_key=first/rest', 'napi_key=' + HIDDEN),
                ('bad%0Aapi_key=first/rest', 'bad%0Aapi_key=' + HIDDEN),
                ('bad\x1b[31mapi_key=first/rest', '<redacted>'),
                ('x' * 2100, 'x' * 2000 + '…[truncated]')):
            with self.subTest(raw=raw), patch('delivery_review.ensure_delivery_review_snapshot', return_value=snapshot), \
                    patch('delivery_review.get_delivery_retry_chunks', side_effect=ValueError(raw)):
                result = asyncio.run(status.get_delivery_review())
                self.assertFalse(result['retry_available'])
                self.assertEqual(shown, result['retry_refusal'])
                with self.assertRaises(HTTPException) as retry:
                    asyncio.run(status.retry_delivery_review(request, BackgroundTasks()))
                self.assertEqual((409, shown), (retry.exception.status_code, retry.exception.detail))
            with self.subTest(load=raw), patch('delivery_review.ensure_delivery_review_snapshot',
                                               side_effect=ValueError(raw)):
                with self.assertRaises(HTTPException) as load:
                    asyncio.run(status.get_delivery_review())
                self.assertEqual((409, shown), (load.exception.status_code, load.exception.detail))

    def test_editor_checks_and_report(self):
        case = self.get_harness(editor_harness.EditorLogs())
        for task, prefix in (('word_timing', 'Timing failed: '), ('speech_verification', 'Speech check failed: ')):
            failure, log = case.get_worker_refusal(task, ValueError(LEAK))
            self.assertEqual((SAFE, prefix + SAFE), (failure.detail, log))
        with patch('editor_word_timing.open_verified_word_audio', side_effect=ValueError(LEAK)), \
             self.assertRaises(HTTPException) as caught:
            editor.get_word_timing_audio(0, 'token', 'uid', 'digest')
        self.assertEqual(SAFE, caught.exception.detail)
        with patch('take_restoration.capture_restore_target'), self.assertLogs(editor.logger, 'ERROR'), \
             patch('take_restoration.restore_editor_take', side_effect=ValueError(LEAK)):
            asyncio.run(editor.restore_take_snapshot(0, Mock(), None))
            self.assertEqual('Restoration refused: ' + SAFE, case.run_job('audio')['logs'][-1])
        with patch.object(editor, '_load_voicelab_config', return_value={}), \
             patch_family(get_editor_family(), 'safe_load_json'), \
             patch.object(editor.voice_drift, 'get_speaker_model_python'), \
             patch.object(editor.voice_drift, 'check_voice_drift') as check:
            for outcome, line in ((dict(return_value={'error': LEAK}), 'NOT MEASURED: ' + SAFE),
                                  (dict(side_effect=ValueError(LEAK)), f'Voice-drift check error: ValueError ({SAFE})')):
                check.configure_mock(**outcome)
                asyncio.run(editor.drift_check_endpoint(editor.DriftCheckRequest(), None))
                self.assertEqual(line, case.run_job('drift_check')['logs'][-1])
        with patch_family(get_editor_family(), '_get_report_path'), \
             patch_family(get_editor_family(), 'get_review_report_info', return_value={'incomplete': False, 'content': ''}), \
             patch_family(get_editor_family(), '_llm_summarize_report', side_effect=RuntimeError(LEAK)):
            asyncio.run(editor.explain_report('report.md', None))
            self.assertEqual(SAFE, case.run_job('report_explanation')['error'])

    def test_dataset_builder_saves_the_masked_reason(self):
        self.get_harness(dataset_harness.DatasetBuilderRegressionTests())
        engine = SimpleNamespace(generate_voice_design=Mock(side_effect=RuntimeError(LEAK)))
        request = dataset_builder.DatasetSampleGenRequest(
            dataset_name='voice', sample_index=0, description='new voice', text='New text', seed=9)
        with patch.object(dataset_builder, 'project_manager', SimpleNamespace(get_engine=lambda: engine)), \
             patch.object(dataset_builder, 'check_global_gpu_lock'), patch.object(dataset_builder, 'claim_gpu_task'), \
             self.assertRaises(HTTPException):
            asyncio.run(dataset_builder.dataset_builder_generate_sample(request))
        self.assertEqual(SAFE, dataset_builder._load_builder_state('voice')['samples'][0]['error'])

    def test_script_batch_rows(self):
        def write(command, *_args, **_kwargs):
            Path(command[command.index('--output') + 1]).write_text('[{"text":"generated"}]')
            return 0, []

        @contextmanager
        def failing_unlock(path, *args, **kwargs):
            with file_lock(path, *args, **kwargs):
                yield
            raise OSError(LEAK)

        started, get_output = [], script.get_batch_script_output

        def refuse_once_started(*args):
            if started:
                raise ValueError(LEAK)
            return get_output(*args)

        for line, stream, options in (
                (f'[1] Failed: book-1.txt — {SAFE}', Mock(side_effect=RuntimeError(LEAK)), {}),
                (f"[1] Cleanup failed after 'book-1' was saved: {SAFE}", write, {'file_lock_factory': failing_unlock}),
                (f"[1] 'book-1' was saved, but its bracket choice was not recorded: {SAFE}", write,
                 {'overrides': {'save_batch_bracket_choice': Mock(side_effect=ValueError(LEAK))}}),
                (f'[1/1] Skipping — {SAFE}', write,
                 {'overrides': {'get_batch_script_output': refuse_once_started}, 'after_start': started.append})):
            with self.subTest(line=line):
                state, _, _ = batch_harness.BatchScriptWorkerFailureTests()._dispatch(['book-1.txt'], stream, **options)
                self.assertIn(line, state['logs'])

    def test_script_preflight_refusals(self):
        for name, call in (
                ('get_batch_script_request_jobs', lambda: script.generate_script_batch_preflight(
                    script.BatchScriptRequest(tasks=[script.BatchScriptTask(filename='book.txt')]))),
                ('start_book_preflight', lambda: script.book_preflight(BackgroundTasks()))):
            with self.subTest(name=name), patch_family(SCRIPT_ROUTER_FAMILY, 'load_app_config', return_value={}), \
                    patch_family(SCRIPT_ROUTER_FAMILY, name, side_effect=ValueError(LEAK)):
                with self.assertRaises(HTTPException) as caught:
                    asyncio.run(call())
                self.assertEqual((400, SAFE), (caught.exception.status_code, caught.exception.detail))

    def test_voice_deletion_recovery_warning(self):
        with patch.object(voice_design, 'get_files_aside', return_value=['voice.wav']), \
             patch.object(voice_design, 'file_lock', side_effect=TimeoutError(LEAK)), \
             self.assertLogs(voice_design.logger, 'WARNING') as captured, self.assertRaises(TimeoutError):
            voice_design.finish_interrupted_voice_deletions()
        self.assertIn(f'TimeoutError ({SAFE})', captured.output[0])
        self.assert_masked(captured.output)

    def test_voicelab_child_checks(self):
        report = json.dumps({'status': 'failed', 'errors': [LEAK]})
        for outcome, detail in (
                (dict(side_effect=OSError(LEAK)), f'Voice profiler preflight could not start: OSError ({SAFE})'),
                (dict(return_value=subprocess.CompletedProcess([], 1, report, '')), 'Voice profiler is not ready: ' + SAFE),
                (dict(return_value=subprocess.CompletedProcess([], 1, '', LEAK)), 'Voice profiler is not ready: ' + SAFE)):
            with self.subTest(detail=detail), patch.object(voicelab.subprocess, 'run', **outcome):
                with self.assertRaises(HTTPException) as caught:
                    voicelab._run_profiler_preflight(['python'], {})
                self.assertEqual(detail, caught.exception.detail)
        for outcome, detail in (
                (dict(side_effect=OSError(LEAK)), f'check could not start: OSError ({SAFE})'),
                (dict(return_value=subprocess.CompletedProcess([], 1, '', 'Traceback\n' + LEAK)), SAFE),
                (dict(return_value=subprocess.CompletedProcess([], 1, '', 'access_token:\n' + VALUE)), HIDDEN),
                (dict(return_value=subprocess.CompletedProcess(
                    [], 1, '', f'api_key={VALUE}%0Apassword: {VALUE}')),
                 f'api_key={HIDDEN}%0Apassword: {HIDDEN}'),
                (dict(return_value=subprocess.CompletedProcess([], 1, '', '')), 'exited with code 1'),
                (dict(return_value=subprocess.CompletedProcess([], 1, '', 'Traceback\n/srv/lib/llama.so is missing')),
                 'llama.so is missing')):
            with self.subTest(detail=detail), patch.object(voicelab.subprocess, 'run', **outcome):
                self.assertEqual((False, detail), voicelab._probe_llama_cpp('python'))

    def test_voicelab_stage_failures_and_run_history(self):
        case = self.get_harness(voicelab_harness.VoiceLabCpuAdmissionTests())
        for refusal, line in ((HTTPException(400, LEAK), '[name] aborted: ' + SAFE),
                              (None, f'[name] error launching: RuntimeError ({SAFE})')):
            with self.subTest(line=line):
                tasks = BackgroundTasks()
                asyncio.run(voicelab.voicelab_start(case.request(), tasks))
                with patch.object(voicelab, '_revalidate_voicelab_runtime', return_value=refusal), \
                     patch.object(voicelab, '_stream_subprocess_to_logs', side_effect=RuntimeError(LEAK)):
                    asyncio.run(tasks())
                self.assertIn(line, case.states['voicelab']['logs'])
        saved = [path.read_text(encoding='utf-8') for path in (case.root / 'history').glob('*.json')]
        self.assertEqual(2, len(saved))
        self.assertIn(HIDDEN, saved[0])
        self.assert_masked(saved)


if __name__ == '__main__':
    unittest.main()
