"""An error that ends a background task leaves no API key in the run history or in the task log (#4697).

Every key is synthetic. The tests run the two real functions in core.py that
catch a failed task and write its reason.
"""
import errno
import json
import string
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

import core
from file_access import TakeCopyError, get_file_refusal, get_task_failure_text
from review_startup import get_safe_error
from tests import hypothesis_profile  # noqa: F401

SK_KEY = 'sk-abcdefghijklmnop1234'
TAIL = 'SyntheticTail987654321'
# What the error says, and what the user may read of it.
MESSAGES = {
    'server refused key ' + SK_KEY + ' {tail}': 'server refused key [REDACTED] {tail}',
    'No room at /srv/PrivateShelf/in.txt with api_key=first/{tail}': 'No room at in.txt with api_key=[REDACTED]',
    'GET /v1/chat?api_key=first/{tail} failed': 'GET chat?api_key=[REDACTED] failed',
    'Bearer abcdefghijklmnop/{tail} was refused': 'Bearer [REDACTED] was refused',
    'Authorization: Bearer first/{tail}': 'Authorization: [REDACTED]',
    '{{"x-api-key": "first/{tail}", "model": "small"}}': '{{"x-api-key": "[REDACTED]", "model": "small"}}',
}
KINDS = {
    'ValueError': ValueError,
    'OSError': lambda text: OSError(errno.EIO, text),
    'OSError without a number': OSError,
}


def get_written_reasons(error):
    """-> the reason in the run history, in the log of the task, and in the log of a worker task."""
    states = {'persona': {'running': True, 'status': 'running', 'logs': []},
              'review': {'running': True, 'status': 'running', 'logs': []}}
    with tempfile.TemporaryDirectory() as folder, \
         patch.object(core, 'process_state', states), patch.object(core, '_task_claims', {}), \
         patch.object(core, 'RUN_HISTORY_DIR', str(Path(folder, 'history'))), \
         patch.object(core, 'API_LOG_DIR', folder), patch.object(core, 'record_failure'), \
         patch.object(core, '_stream_subprocess_to_logs', side_effect=error), \
         patch.object(core.logger, 'error'):
        core._run_claimed_background_task('persona', Mock(side_effect=error))
        core.run_process(['worker'], 'review')
        [record] = [json.loads(path.read_text(encoding='utf-8')) for path in Path(folder, 'history').glob('*.json')]
    assert ['failed'] * 3 == [record['status'], states['persona']['status'], states['review']['status']]
    return record['error'], states['persona']['logs'][-1], states['review']['logs'][-1]


class BackgroundErrorCredentialTests(unittest.TestCase):
    @given(message=st.sampled_from(sorted(MESSAGES)), kind=st.sampled_from(sorted(KINDS)),
           tail=st.text(alphabet=string.ascii_letters + string.digits, min_size=1, max_size=24))
    @example(message='server refused key ' + SK_KEY + ' {tail}', kind='ValueError', tail='now')
    @example(message='No room at /srv/PrivateShelf/in.txt with api_key=first/{tail}', kind='ValueError', tail=TAIL)
    @example(message='No room at /srv/PrivateShelf/in.txt with api_key=first/{tail}', kind='OSError', tail=TAIL)
    def test_a_key_is_masked_before_its_label_can_be_cut_off(self, message, kind, tail):
        reason = MESSAGES[message].format(tail=tail)
        named = f'{kind.split()[0]} ({reason})'

        history, task_log, worker_log = get_written_reasons(KINDS[kind](message.format(tail=tail)))

        self.assertEqual(named if kind == 'OSError' else reason, history)
        self.assertEqual([f'Error: {named}'] * 2, [task_log, worker_log])

    def test_every_message_shape_and_error_kind(self):
        for message, reason in MESSAGES.items():
            for kind, build in KINDS.items():
                with self.subTest(message=message, kind=kind):
                    written = get_written_reasons(build(message.format(tail=TAIL)))
                    for text in written:
                        self.assertIn(reason.format(tail=TAIL), text)
                        self.assertNotIn(SK_KEY, text)
                        self.assertNotIn('PrivateShelf', text)

    def test_a_key_on_a_later_line_does_not_reach_the_run_history(self):
        history, task_log, worker_log = get_written_reasons(ValueError(f'refused\napi_key=first/{TAIL}'))
        self.assertEqual('refused\napi_key=[REDACTED]', history)
        self.assertEqual(['Error: ValueError (refused)'] * 2, [task_log, worker_log])

    def test_the_sentence_for_a_refused_file_masks_a_key_in_its_name(self):
        error = TakeCopyError(OSError(errno.EIO, 'Input/output error'), f'/srv/PrivateShelf/{SK_KEY}.wav')
        sentence = get_file_refusal(TakeCopyError(None, '[REDACTED].wav')).message
        self.assertIn('[REDACTED].wav', sentence)
        self.assertEqual((sentence, f'Error: TakeCopyError ({sentence})', f'Error: TakeCopyError ({sentence})'),
                         get_written_reasons(error))

    def test_an_error_without_a_key_keeps_its_text(self):
        errors = [
            ValueError(), ValueError('Settings changed. Run the check again.'), KeyError('speaker'),
            ValueError('Cannot read /srv/PrivateShelf/Plain.json'), ValueError('first line\nsecond line'),
            OSError('launch of /srv/PrivateShelf/tool failed'), OSError(errno.EIO, 'Input/output error'),
            FileNotFoundError(errno.ENOENT, 'No such file or directory', '/srv/PrivateShelf/Plain.json'),
            PermissionError(errno.EACCES, 'Permission denied', '/srv/PrivateShelf/Plain.json'),
            OSError(errno.ENAMETOOLONG, 'File name too long', '/srv/' + 'n' * 300),
            TakeCopyError(OSError(errno.EIO, 'Input/output error'), '/srv/PrivateShelf/take.wav'),
        ]
        for error in errors:
            with self.subTest(error=repr(error)):
                log = f'Error: {get_safe_error(error)}'
                self.assertEqual((get_task_failure_text(error), log, log), get_written_reasons(error))


if __name__ == '__main__':
    unittest.main()
