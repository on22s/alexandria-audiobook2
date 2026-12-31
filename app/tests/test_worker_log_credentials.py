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
