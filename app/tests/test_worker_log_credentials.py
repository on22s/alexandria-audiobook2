"""A line that a worker prints reaches the task log without its API key (#4718).

Every key is synthetic. Each test starts a real child process through the real
`core._stream_subprocess_to_logs`, and then reads the log file and the live log.
"""
import json
import string
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import core
from tests import hypothesis_profile  # noqa: F401

TAIL = 'SyntheticTail987654321'
# What a worker prints, and what the user may read of it.
SECRET_LINES = {
    'Error: 401 server refused key sk-abcdefghijklmnop{tail}': 'Error: 401 server refused key [REDACTED]',
    'Retrying with api_key=first/{tail}, attempt 2/5': 'Retrying with api_key=[REDACTED], attempt 2/5',
    'openai.AuthenticationError: Bearer abcdefghijklmnop/{tail} was refused':
        'openai.AuthenticationError: Bearer [REDACTED] was refused',
    'Authorization: Bearer first/{tail}': 'Authorization: [REDACTED]',
    '{{"x-api-key": "first/{tail}", "model": "small"}}': '{{"x-api-key": "[REDACTED]", "model": "small"}}',
    'GET https://reader:{tail}@books.example/v1 failed': 'GET https://[REDACTED]@books.example/v1 failed',
    'requests: password = "{tail}" (from .env)': 'requests: password = "[REDACTED]" (from .env)',
}
PLAIN_LINES = [
    'Reviewing batch 3/20', 'Progress: 12/40', '--- [4/10] Reviewing \'Plain Book\' ---',
    'Loading weights:  45%|████▌     | 9/20 [00:03<00:04,  2.61it/s]', 'Tokens: 512, max_tokens=4096',
    'Speaker changed: 7', "  File \"plain.py\", line 12, in main", '李雷：“你好。” 3/8',
    'sha256 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08',
]
WORKER = ('import json, sys\n'
          'for name, line in json.load(open(sys.argv[1], encoding="utf-8")):\n'
          '    print(line, file=getattr(sys, name), flush=True)\n')


def get_worker_command(folder, rows):
    """-> the command of a child that prints each (stream name, line) in order."""
    path = Path(folder, 'rows.json')
    path.write_text(json.dumps(rows), encoding='utf-8')
    return [sys.executable, '-u', '-c', WORKER, str(path)]


def get_streamed_logs(rows, log_prefix=''):
    """-> the lines in the log file, the lines in the live log, and the returned lines."""
    with tempfile.TemporaryDirectory() as folder:
        log_file = Path(folder, 'worker.log')
        state = {'logs': [], 'cancel': False, 'pid': None, 'process': None, 'paused': False}
        code, returned = core._stream_subprocess_to_logs(
            get_worker_command(folder, rows), folder, state, log_prefix=log_prefix, log_file=str(log_file))
        written = log_file.read_text(encoding='utf-8').splitlines()
    assert code == 0, returned
    return written, state['logs'], returned


def get_review_run(rows):
    """-> the state and the log file of a real failed review run whose worker prints `rows`."""
    state = {'status': 'idle', 'running': False, 'logs': [], 'cancel': False}
    with tempfile.TemporaryDirectory() as folder:
        log_file = Path(folder, 'review.log')
        command = get_worker_command(folder, rows)
        command[3] += 'sys.exit(1)\n'
        with patch.object(core, 'process_state', {'review': state}), patch.object(core, 'record_failure'), \
             patch.object(core, 'record_task_run_end'), \
             patch.object(core, '_init_task_log', return_value=str(log_file)):
            assert core.run_process(command, 'review', folder) == 1
        return state, log_file.read_text(encoding='utf-8').splitlines()


class WorkerLogCredentialTests(unittest.TestCase):
    def test_split_credentials_are_masked_once_in_both_logs(self):
        lines = ['API_KEY:', 'secret123', 'Progress: 3/8', 'Authorization:', 'Bearer short',
                 'Cookie:', 'session=one; other=two', 'OPENAI_API_KEY=', 'two words/with slashes',
                 'POST /v1?key=', 'other', 'book_token:', 'plain', 'password=secret=', 'Done']
        expected = ['API_KEY:', '[REDACTED]', 'Progress: 3/8', 'Authorization:', '[REDACTED]',
                    'Cookie:', '[REDACTED]', 'OPENAI_API_KEY=', '[REDACTED]', 'POST /v1?key=',
                    '[REDACTED]', 'book_token:', 'plain', 'password=[REDACTED]', 'Done']
        rows = [('stderr' if i % 2 else 'stdout', line) for i, line in enumerate(lines)]
        written, live, returned = get_streamed_logs(rows, '[2] ')
        self.assertEqual(['[2] ' + line for line in expected], written)
        self.assertEqual(written, live)
        self.assertEqual(['[2] ' + line for line in lines], returned)

    def test_pending_label_survives_empty_lines_and_stays_in_one_worker(self):
        state = {'logs': [], 'cancel': False}
        with tempfile.TemporaryDirectory() as folder:
            for lines in (['Header "x-api-key":', '', 'opaque', 'Authorization:'], ['Starting next book']):
                command = get_worker_command(folder, [('stdout', line) for line in lines])
                code, _ = core._stream_subprocess_to_logs(command, folder, state, max_logs=4)
                self.assertEqual(0, code)
        self.assertEqual(['Header "x-api-key":', '[REDACTED]', 'Authorization:', 'Starting next book'],
                         state['logs'])

    def test_marker_prefix_and_nested_fields_keep_the_reason_readable(self):
        payload = {'message': 'Disk full', 'kind': 'resume_misaligned', 'api_key': 'opaque',
                   'info': [{'sk-abcdefghijklmnop': ['access_token=first/tail', 7, None, False],
                             'x-api-key': {'private': 'opaque'}, 'detail': 'Authorization:\nBearer short'}]}
        line = 'warn Authorization: Basic short REVIEW_FAILURE_JSON: ' + json.dumps(payload)
        expected = {'message': 'Disk full', 'kind': 'resume_misaligned', 'api_key': '[REDACTED]',
                    'info': [{'[REDACTED]': ['access_token=[REDACTED]', 7, None, False],
                              'x-api-key': '[REDACTED]', 'detail': 'Authorization:\n[REDACTED]'}]}
        written, live, raw = get_streamed_logs([('stderr', line)], '[2] ')
        self.assertEqual(['[2] warn Authorization: [REDACTED] REVIEW_FAILURE_JSON: ' + json.dumps(expected)], written)
        self.assertEqual(written, live)
        self.assertEqual(['[2] ' + line], raw)
        self.assertEqual({'message': 'Disk full', 'kind': 'resume_misaligned'}, core._extract_review_failure(live))

    @given(tail=st.text(alphabet=string.ascii_letters + string.digits, min_size=1, max_size=24),
           depth=st.integers(min_value=0, max_value=8))
    @example(tail='SyntheticTail', depth=2)
    def test_marker_masks_names_and_values_at_any_depth(self, tail, depth):
        key = 'sk-abcdefghijklmnop' + tail
        data = {key: 'client_secret=first/' + tail, 'count': 2}
        expected = {'[REDACTED]': 'client_secret=[REDACTED]', 'count': 2}
        for _ in range(depth):
            data, expected = {'items': [data]}, {'items': [expected]}
        line = 'warn ' + key + ' REVIEW_FAILURE_JSON: ' + json.dumps(data)
        self.assertEqual('warn [REDACTED] REVIEW_FAILURE_JSON: ' + json.dumps(expected),
                         core._get_credential_free_log_line(line))

    def test_marker_scrubs_prefix_even_when_payload_is_clean_and_drops_shadowed_values(self):
        marker = 'REVIEW_FAILURE_JSON: '
        clean = '{"message":"disk full","detail":[1,true]}'
        self.assertEqual('warn [REDACTED] ' + marker + clean,
                         core._get_credential_free_log_line('warn sk-abcdefghijklmnop ' + marker + clean))
        repeated = marker + '{"message":"disk full","extra":{"k":"api_key=opaque","k":"last"}}'
        masked = core._get_credential_free_log_line(repeated)
        self.assertNotIn('opaque', masked)
        self.assertEqual(json.loads(repeated[len(marker):]), json.loads(masked[len(marker):]))

    def test_batch_status_masks_the_kind_read_from_raw_lines(self):
        line = 'REVIEW_FAILURE_JSON: {"message": "disk full", "kind": "api_key=first/tail"}'
        self.assertEqual({'message': 'disk full', 'kind': 'api_key=[REDACTED]'},
                         core._extract_review_failure([line]))

    def test_pending_label_handles_consecutive_labels_and_keeps_structured_markers(self):
        marker = 'REVIEW_FAILURE_JSON: ' + json.dumps({'message': 'Disk full', 'kind': 'resume_misaligned'})
        pause = f'{core.AUTO_PAUSE_MARKER} API retries exhausted'
        pause_label = f'{core.AUTO_PAUSE_MARKER} waiting for API_KEY:'
        lines = ['API_KEY:', 'Authorization:', 'Bearer short', 'Progress: 1/2',
                 'OPENAI_API_KEY=', marker, 'Progress: 2/2', 'Cookie:', pause,
                 pause_label, 'Progress: 3/4']
        expected = ['API_KEY:', '[REDACTED]', '[REDACTED]', 'Progress: 1/2',
                    'OPENAI_API_KEY=', marker, 'Progress: 2/2', 'Cookie:', pause,
                    pause_label, 'Progress: 3/4']
        written, live, _raw = get_streamed_logs([('stderr', line) for line in lines], '[1] ')
        self.assertEqual(['[1] ' + line for line in expected], written)
        self.assertEqual(written, live)
        self.assertEqual({'message': 'Disk full', 'kind': 'resume_misaligned'}, core._extract_review_failure(live))

    def test_already_redacted_guard_rejects_suffix_bypasses_and_blank_headers(self):
        import diagnostics
        for raw, expected in (
            ('OSError (client_secret=[REDACTED]): book.json', 'OSError (client_secret=[REDACTED]): book.json'),
            ('OSError (GET chat?key=[REDACTED]): book.json', 'OSError (GET chat?key=[REDACTED]): book.json'),
            ('api_key=[REDACTED]tail', 'api_key=[REDACTED]'),
            ('api_key=[REDACTED]&secret_part', 'api_key=[REDACTED]'),
            ('api_key=[REDACTED].secret_part', 'api_key=[REDACTED]'),
            ('/v1/chat?key=[REDACTED]tail&model=gemma', '/v1/chat?key=[REDACTED]&model=gemma'),
            ('Authorization:   ', 'Authorization:   '),
            ('Authorization:\n   \nBearer short\nProgress: 1/2', 'Authorization:\n   \n[REDACTED]\nProgress: 1/2'),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(expected, diagnostics.get_redacted_credentials(raw))
        self.assertFalse(diagnostics.is_pending_credential_label(None))
        self.assertFalse(diagnostics.is_pending_credential_label('Progress 3/8'))
        self.assertFalse(diagnostics.is_pending_credential_label('book_token:'))
        self.assertTrue(diagnostics.is_pending_credential_label('\x1b[31mAPI_KEY\x1b[0m:'))
        self.assertTrue(diagnostics.is_pending_credential_label('GET /v1?key='))
        raw_payload = {'sk-abcdefghijklmnop': ['access_token=first/tail', 3], 'api_key': {'nested': 'secret'}}
        snapshot = json.dumps(raw_payload)
        self.assertEqual(
            {'[REDACTED]': ['access_token=[REDACTED]', 3], 'api_key': '[REDACTED]'},
            diagnostics.get_redacted_credentials_data(raw_payload),
        )
        self.assertEqual(snapshot, json.dumps(raw_payload))

    def test_a_blank_header_or_a_masked_url_key_leaves_no_later_secret_readable(self):
        import diagnostics
        for raw, expected in (
            ('Cookie:\nX-Api-Key:\nopaque', 'Cookie:\n[REDACTED]\n[REDACTED]'),
            ('Cookie:\nexpired, api_key:\nopaque', 'Cookie:\n[REDACTED]\n[REDACTED]'),
            ('Authorization:\x1b[0m\nX-Api-Key:\nopaque', 'Authorization:\x1b[0m\n[REDACTED]\n[REDACTED]'),
            ('Proxy-Authorization:\x1b[0m\nAuthorization:\r\nopaque\nDone',
             'Proxy-Authorization:\x1b[0m\nAuthorization:\r\n[REDACTED]\nDone'),
            ('Cookie:\nCookie:\nopaque', 'Cookie:\nCookie:\n[REDACTED]'),
            ('Proxy-Authorization:\x1b[0m\n\x1b[1m\x1b[31mAuthorization:\nopaque',
             'Proxy-Authorization:\x1b[0m\n\x1b[1m\x1b[31mAuthorization:\n[REDACTED]'),
            ('Authorization=\x1b[0m\x1b[K\n, retrying', 'Authorization=\x1b[0m\x1b[K\n[REDACTED]'),
            ('Cookie:\n\x1b[0m', 'Cookie:\n\x1b[0m'),
            ('Set-Cookie:\npassword="two\nlines opaque"', 'Set-Cookie:\n[REDACTED]'),
            ('Cookie:\x1b[0m "a=1"; session=opaque', 'Cookie:[REDACTED]'),
            ('Authorization:\x1b[0m\nBearer opaque\nDone', 'Authorization:\x1b[0m\n[REDACTED]\nDone'),
            ('Authorization:\nBearer a,b opaque\nDone', 'Authorization:\n[REDACTED]\nDone'),
            ('GET /v1?key=sk-abcdefghijklmnop,opaque', 'GET /v1?key=[REDACTED]'),
            ('GET /v1?key=AKIAABCDEFGHIJKLMNOP;opaque', 'GET /v1?key=[REDACTED]'),
            ("GET /v1?key=[REDACTED]'opaque", 'GET /v1?key=[REDACTED]'),
            ('GET /v1?key=[REDACTED], retrying', 'GET /v1?key=[REDACTED], retrying'),
            ("open 'GET /v1?key=[REDACTED]', then stop", "open 'GET /v1?key=[REDACTED]', then stop"),
        ):
            with self.subTest(raw=raw):
                masked = diagnostics.get_redacted_credentials(raw)
                self.assertEqual(expected, masked)
                self.assertEqual(expected, diagnostics.get_redacted_credentials(masked))

    def test_a_header_name_split_from_its_value_stays_masked(self):
        import diagnostics
        for raw, expected in (
            ('Authorization\n: opaque', 'Authorization\n: [REDACTED]'),
            ('Authorization :\nX-Api-Key:\nopaque', 'Authorization :\n[REDACTED]\n[REDACTED]'),
            ('"Authorization"\r\n  : "opaque words"', '"Authorization"\r\n  : "[REDACTED]"'),
            ('Proxy-Authorization\x1b[0m\n= opaque', 'Proxy-Authorization\x1b[0m\n= [REDACTED]'),
            ('Cookie:\n"Authorization":\nopaque', 'Cookie:\n"Authorization":\n[REDACTED]'),
            ('Cookie:\n\\nAuthorization:\nopaque', 'Cookie:\n\\nAuthorization:\n[REDACTED]'),
            ('Cookie:\nexpired, Authorization:\nBearer opaque\nDone',
             'Cookie:\n[REDACTED]Authorization:\n[REDACTED]\nDone'),
            ('Authorization:\n"Set-Cookie:\nfirst\nopaque"', 'Authorization:\n"[REDACTED]"'),
            # A header name in a value or on a later line does not end the search for that value.
            ('api_key:\\nopaque\\nProxy-Authorization:', 'api_key:[REDACTED]\\nProxy-Authorization:'),
            ('api_key=%0Aopaque_COOKIE:', 'api_key=[REDACTED]'),
            ('GET /v1?key=%0Aopaque%0AProxy-Authorization:', 'GET /v1?key=[REDACTED]%0AProxy-Authorization:'),
        ):
            with self.subTest(raw=raw):
                masked = diagnostics.get_redacted_credentials(raw)
                self.assertEqual(expected, masked)
                self.assertEqual(expected, diagnostics.get_redacted_credentials(masked))

    def test_a_colored_label_still_masks_the_next_line(self):
        for label in ('\x1b[31mAPI_KEY:\x1b[0m', 'API_KEY=\x1b[0m\x1b[K', '\x1b[1mAuthorization:\x1b[0m'):
            with self.subTest(label=label):
                written, live, _raw = get_streamed_logs(
                    [('stderr', line) for line in (label, 'opaque', 'Progress: 1/2')])
                self.assertEqual(['[REDACTED]', 'Progress: 1/2'], written[1:])
                self.assertEqual(written, live)
        written, live, _raw = get_streamed_logs(
            [('stderr', line) for line in ('API_KEY:', '\x1b[31mAPI_KEY:\x1b[0m', 'opaque', 'Progress: 1/2')])
        self.assertEqual(['API_KEY:', '[REDACTED]', '[REDACTED]', 'Progress: 1/2'], written)
        self.assertEqual(written, live)

    def test_every_credential_shape_on_both_streams(self):
        for stream in ('stdout', 'stderr'):
            for prefix in ('', '[2] '):
                with self.subTest(stream=stream, prefix=prefix):
                    written, live, _returned = get_streamed_logs(
                        [(stream, line.format(tail=TAIL)) for line in SECRET_LINES], prefix)
                    expected = [prefix + line.format() for line in SECRET_LINES.values()]
                    self.assertEqual(expected, written)
                    self.assertEqual(expected, live)

    @given(rows=st.lists(st.tuples(
        st.sampled_from(['stdout', 'stderr']), st.sampled_from([*SECRET_LINES, *PLAIN_LINES]),
        st.text(alphabet=string.ascii_letters + string.digits, max_size=24)), min_size=1, max_size=12))
    @example(rows=[('stderr', 'Error: 401 server refused key sk-abcdefghijklmnop{tail}', '')])
    def test_a_key_is_masked_and_every_other_line_is_unchanged(self, rows):
        printed = [(stream, line.format(tail=TAIL + more) if line in SECRET_LINES else line)
                   for stream, line, more in rows]

        written, live, _returned = get_streamed_logs(printed)

        self.assertEqual(written, live)
        self.assertEqual(len(rows), len(written))
        for (_stream, line, _more), (_name, text), logged in zip(rows, printed, written, strict=True):
            if line in SECRET_LINES:
                self.assertNotIn(TAIL, logged)
                self.assertIn('[REDACTED]', logged)
            else:
                self.assertEqual(text.strip(), logged)

    def test_ordinary_lines_and_the_pause_marker_keep_their_text(self):
        pause = f'{core.AUTO_PAUSE_MARKER} API retries exhausted for 3/20'
        rows = [('stdout', line) for line in [*PLAIN_LINES, pause]]
        expected = ['[1] ' + line.strip() for _name, line in rows]
        self.assertEqual((expected,) * 3, get_streamed_logs(rows, '[1] '))

    def test_a_redrawn_progress_bar_keeps_its_steps(self):
        steps = [f'Loading: {done}/3' for done in range(1, 4)]
        self.assertEqual((steps,) * 3, get_streamed_logs([('stderr', '\r'.join(steps))]))

    def test_the_returned_lines_keep_the_text_that_the_parsers_read(self):
        # A sentence of a book can look like a password. The review report quotes it from this line.
        change = {'before': 'The password: "swordfish", he said.', 'after': 'The password: "swordfish," he said.'}
        preview = 'DIFF_PREVIEW_JSON: ' + json.dumps({'text_rewrites': [change], 'speaker_changes': []})
        written, live, returned = get_streamed_logs([('stdout', 'Reviewing batch 1/1'), ('stdout', preview)])
        self.assertEqual([change], core._extract_diff_highlights(returned)['text_rewrites'])
        self.assertEqual((['Reviewing batch 1/1'],) * 2, (written, live))

    def test_the_reason_of_a_failed_review_is_masked_and_stays_readable(self):
        reasons = {
            f'Server refused api_key=first/{TAIL}': 'Server refused api_key=[REDACTED]',
            f'Authorization: Bearer first/{TAIL}': 'Authorization: [REDACTED]',
            f'Header "x-api-key": "first/{TAIL}" refused': 'Header "x-api-key": "[REDACTED]" refused',
            # json.dumps writes the last sign before the key as \uff1a, which hides where the key starts.
            f'无效的密钥：sk-abcdefghijklmnop{TAIL}': '无效的密钥：[REDACTED]',
            'Checkpoint write failed: disk full': 'Checkpoint write failed: disk full',
            # Nothing follows the label, so there is nothing to mask. The end of the JSON is not a key.
            'The server wants another password:': 'The server wants another password:',
        }
        for reason, safe in reasons.items():
            with self.subTest(reason=reason):
                line = 'REVIEW_FAILURE_JSON: ' + json.dumps({'message': reason, 'kind': 'resume_misaligned'})
                state, written = get_review_run([('stdout', line)])
                self.assertEqual((safe, 'resume_misaligned'), (state['failure_message'], state['failure_kind']))
                logged = 'REVIEW_FAILURE_JSON: ' + json.dumps({'message': safe, 'kind': 'resume_misaligned'})
                self.assertEqual([logged], written)
                self.assertEqual(logged, state['logs'][0])
                # Batch review puts the number of the book before each line.
                written, live, _returned = get_streamed_logs([('stdout', line)], '[2] ')
                self.assertEqual((['[2] ' + logged],) * 2, (written, live))

    def test_a_malformed_review_reason_is_still_masked(self):
        line = 'REVIEW_FAILURE_JSON: {"message": api_key=first/%s}'
        written, live, _returned = get_streamed_logs([('stdout', line % TAIL)])
        self.assertEqual(([line.replace('first/%s}', '[REDACTED]')],) * 2, (written, live))


if __name__ == '__main__':
    unittest.main()
