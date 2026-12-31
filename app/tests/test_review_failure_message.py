"""Fatal review errors reach task status, not just the CLI traceback (issue #2092).

The worker emits one ASCII marker line carrying the first line of any fatal
error and, only for the misaligned-resume refusal, a machine-readable kind.
core.run_process redacts, bounds and stores both on the task state; the status
route returns them to the SPA, which shows the message as text and offers Start
over only when the kind says the checkpoint is misaligned.
"""
import errno
import io
import json
import sys
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import core
import cliff_review_checkpoint
import review_script
import cliff_review_source_order
import cliff_speaker_dedupe
from tests.refactor_patch_helpers import patch_family
from routers import script
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.frontend_source import build_frontend_js_dir

APP = Path(__file__).resolve().parent.parent


def _resume_refusal_error():
    """Use the real fail-loud refusal, not a copy that can drift."""
    windows = [(0, 2), (2, 4)]
    entries = [{'speaker': 'N', 'text': 'Synthetic sentence.'}] * 4
    try:
        review_script.get_review_remaining_windows(windows, entries, 1)
    except review_script.ReviewResumeMisaligned as error:
        return error
    raise AssertionError('misaligned resume was not refused')


def _resume_refusal_message():
    return str(_resume_refusal_error())


def _emit(error_or_message):
    out = io.StringIO()
    with redirect_stdout(out):
        review_script.emit_review_failure(error_or_message)
    return out.getvalue().strip()


def _run_process_with(runs, state):
    def stream(command, cwd, current, **kwargs):
        code, lines = runs.pop(0)
        current['logs'].extend(lines)
        return code, lines

    stack = ExitStack()
    stack.enter_context(patch.object(core, 'process_state', {'review': state['review']}))
    stack.enter_context(patch.object(core, '_init_task_log', return_value=None))
    stack.enter_context(patch.object(core, '_stream_subprocess_to_logs', side_effect=stream))
    return stack


class ReviewFailureMarkerTests(unittest.TestCase):
    def test_cli_traceback_cannot_repeat_the_key_after_the_marker(self):
        child = """import argparse, runpy
def fail(*args, **kwargs):
    raise ValueError('refused api_key=first/SyntheticTail')
argparse.ArgumentParser.parse_args = fail
runpy.run_path('review_script.py', run_name='__main__')
"""
        state = {'logs': [], 'cancel': False}
        with tempfile.TemporaryDirectory() as folder, \
             patch.dict('os.environ', {'ALEXANDRIA_DATA_DIR': folder}):
            code, lines = core._stream_subprocess_to_logs([sys.executable, '-c', child], str(APP), state)
        self.assertNotEqual(0, code)
        self.assertIn('REVIEW_FAILURE_JSON:', '\n'.join(lines))
        self.assertIn('ValueError', '\n'.join(lines))
        self.assertNotIn('SyntheticTail', '\n'.join(lines))
        self.assertNotIn('SyntheticTail', '\n'.join(state['logs']))

    def test_worker_masks_credentials_before_shortening_paths(self):
        for error, expected in (
            (ValueError('bad api_key=first/tail\nsecond line'), 'bad api_key=[REDACTED]'),
            (ValueError('GET /v1/chat?key=first/tail failed'), 'GET chat?key=[REDACTED] failed'),
            (ValueError(r'bad\nsk-Synthetic0123456789'), 'n[REDACTED]'),
            (OSError(errno.EIO, 'client_secret=first/tail', '/srv/books/book.json'),
             'OSError (client_secret=[REDACTED]): book.json'),
            (OSError(errno.EIO, 'GET /v1/chat?key=first/tail', '/srv/books/book.json'),
             'OSError (GET chat?key=[REDACTED]): book.json'),
            (OSError(errno.EBADF, 'client_secret=first/tail', 9),
             'OSError (client_secret=[REDACTED]): 9'),
            (OSError(errno.EXDEV, 'denied', '/srv/api_key=first/tail', None, b'/srv/access_token=second/end'),
             'OSError (denied): api_key=[REDACTED] -> access_token=[REDACTED]'),
        ):
            with self.subTest(error=error):
                line = _emit(error)
                self.assertEqual({'message': expected}, json.loads(line.split(': ', 1)[1]))
                self.assertEqual(expected, core._extract_review_failure([line])['message'])

    def test_safe_traceback_masks_credentials_before_shortening_paths(self):
        import diagnostics
        try:
            try:
                raise OSError(errno.EIO, 'client_secret=first/InnerTail', '/srv/api_key=first/FileTail')
            except OSError as cause:
                raise ValueError('outer access_token=first/OuterTail') from cause
        except ValueError as caught:
            rendered = diagnostics.get_safe_traceback(caught)
        for leaked in ('InnerTail', 'FileTail', 'OuterTail', '/srv/'):
            self.assertNotIn(leaked, rendered)
        self.assertIn('client_secret=[REDACTED]', rendered)
        self.assertIn('api_key=[REDACTED]', rendered)
        self.assertIn('access_token=[REDACTED]', rendered)
        self.assertIn('test_review_failure_message.py', rendered)

        syntax = SyntaxError('bad syntax', ('/srv/api_key=first/SyntaxTail.py', 1, 1, 'x = "api_key=first/LineTail"'))
        syntax_rendered = diagnostics.get_safe_traceback(syntax)
        for leaked in ('SyntaxTail', 'LineTail', '/srv/'):
            self.assertNotIn(leaked, syntax_rendered)
        self.assertIn('api_key=[REDACTED]', syntax_rendered)

    def test_safe_traceback_masks_frame_filenames_chained_frames_and_bytes_filenames(self):
        import diagnostics
        import review_startup

        # Secret inside an executed frame's file name and inside a chained cause's frame.
        cause_path = '/srv/client_secret=first/CauseFrameTail.py'
        outer_path = '/srv/api_key=first/OuterFrameTail.py'
        cause = None
        try:
            exec(compile("raise RuntimeError('inner')", cause_path, 'exec'), {})
        except RuntimeError as inner:
            cause = inner
        try:
            exec(compile("raise ValueError('outer') from cause", outer_path, 'exec'),
                 {'cause': cause})
        except ValueError as caught:
            rendered = diagnostics.get_safe_traceback(caught)
        for leaked in ('CauseFrameTail', 'OuterFrameTail', '/srv/'):
            self.assertNotIn(leaked, rendered)
        self.assertIn('File "client_secret=[REDACTED]"', rendered)
        self.assertIn('File "api_key=[REDACTED]"', rendered)

        # Forged frame header in a chained __context__ frame must still be tokenized before formatting.
        def raise_after_context():
            raise ValueError('after context')

        forged_path = '/srv/api_key=first/Forged", line 9\nContextTail.py'
        try:
            try:
                exec(compile("raise RuntimeError('ctx')", forged_path, 'exec'), {})
            except RuntimeError:
                raise_after_context()
        except ValueError as caught:
            ctx_rendered = diagnostics.get_safe_traceback(caught)
        for leaked in ('Forged', 'ContextTail', '/srv/'):
            self.assertNotIn(leaked, ctx_rendered)
        self.assertIn('File "<redacted>"', ctx_rendered)

        # Bytes filenames decode cleanly without adding repr quotes and still mask secrets.
        plain_bytes = SyntaxError('bad syntax', (b'/srv/books/plain.py', 1, 1, 'x = 1'))
        self.assertIn('File "plain.py"', diagnostics.get_safe_traceback(plain_bytes))
        self.assertEqual(review_startup.get_path_free_traceback(plain_bytes),
                         diagnostics.get_safe_traceback(plain_bytes))

        secret_bytes = SyntaxError('bad syntax', (b'/srv/api_key=first/BytesTail.py', 1, 1, 'x = 1'))
        secret_bytes_rendered = diagnostics.get_safe_traceback(secret_bytes)
        self.assertNotIn('BytesTail', secret_bytes_rendered)
        self.assertNotIn('/srv/', secret_bytes_rendered)
        self.assertIn('File "api_key=[REDACTED]"', secret_bytes_rendered)

        # Plain errors with no credentials keep review_startup.get_path_free_traceback byte-identical.
        try:
            raise ValueError('plain failure at /srv/books/chapter.txt')
        except ValueError as plain_error:
            self.assertEqual(review_startup.get_path_free_traceback(plain_error),
                             diagnostics.get_safe_traceback(plain_error))

    def test_marker_round_trips_non_ascii_text_and_redacts_secrets(self):
        message = (f'レビュー \u2770 checkpoint /home/fakemitch/.pinokio '
                   f'api_key=secret-token123; unrelated failure')
        line = _emit(message)
        self.assertTrue(line.startswith('REVIEW_FAILURE_JSON: '), line)
        line.encode('ascii', 'strict')  # safe on a cp1252 Windows pipe
        parsed = core._extract_review_failure([line])
        self.assertIn('\u30ec\u30d3\u30e5\u30fc \u2770', parsed['message'])
        self.assertNotIn('/home/fakemitch', parsed['message'])
        self.assertNotIn('secret-token123', parsed['message'])
        self.assertIsNone(parsed['kind'], 'unrelated failures must not offer Start over')
        self.assertNotIn('kind', json.loads(line.split(': ', 1)[1]))

    def test_only_the_resume_refusal_carries_a_kind(self):
        parsed = core._extract_review_failure([_emit(_resume_refusal_error())])
        self.assertEqual(review_script.RESUME_MISALIGNED_KIND, parsed['kind'])
        self.assertEqual(_resume_refusal_message(), parsed['message'])

    def test_fatal_cli_path_emits_the_marker_and_reraises(self):
        block = (APP / 'review_script.py').read_text(encoding='utf-8')
        block = block[block.index('if __name__ == "__main__":'):]
        refusal = _resume_refusal_error()

        def failing_main():
            raise refusal

        events = []
        namespace = {
            '__name__': '__main__',
            'startup_event': lambda name, **kw: events.append(name),
            'main': failing_main,
            'emit_review_failure': review_script.emit_review_failure,
        }
        out = io.StringIO()
        with redirect_stdout(out):
            with self.assertRaises(review_script.ReviewResumeMisaligned):
                exec(compile(block, 'review_script.py', 'exec'), namespace)
        self.assertIn('cli_imports_complete', events)
        parsed = core._extract_review_failure(out.getvalue().splitlines())
        self.assertEqual(_resume_refusal_message(), parsed['message'])
        self.assertEqual(review_script.RESUME_MISALIGNED_KIND, parsed['kind'])

    def test_malformed_marker_is_ignored(self):
        self.assertIsNone(core._extract_review_failure(['REVIEW_FAILURE_JSON: not json']))
        self.assertIsNone(core._extract_review_failure(['REVIEW_FAILURE_JSON: {"message": ""}']))
        self.assertIsNone(core._extract_review_failure([]))

    def test_long_first_line_is_bounded_after_redaction(self):
        line = _emit('x' * 2000)
        message = core._extract_review_failure([line])['message']
        self.assertEqual(core._MAX_REVIEW_FAILURE_MESSAGE_CHARS, len(message))
        self.assertTrue(message.endswith('\u2026'), 'a truncated message must say so')

    def test_js_start_over_decision_uses_the_kind_literal_from_python(self):
        source = ((build_frontend_js_dir() / 'app-core.js')).read_text(encoding='utf-8')
        self.assertIn("status?.failure_kind === '" + review_script.RESUME_MISALIGNED_KIND + "'", source)
        self.assertNotIn('/start the review over/i', source)


class ReviewFailureStatusTests(unittest.TestCase):
    def test_run_process_stores_message_and_kind_and_clears_both(self):
        state = {'review': {'status': 'idle', 'running': False, 'logs': [], 'cancel': False}}
        runs = [
            (1, [_emit(_resume_refusal_error()), 'Task review failed with return code 1.']),
            (0, ['Task review completed successfully.']),
        ]
        with _run_process_with(runs, state):
            self.assertEqual(1, core.run_process(['synthetic-review'], 'review'))
            self.assertEqual('failed', state['review']['status'])
            self.assertEqual(_resume_refusal_message(), state['review']['failure_message'])
            self.assertEqual(review_script.RESUME_MISALIGNED_KIND,
                             state['review']['failure_kind'])
            core.run_process(['synthetic-review'], 'review')
        self.assertNotIn('failure_message', state['review'])
        self.assertNotIn('failure_kind', state['review'],
                         'a later non-fatal run must not keep a stale kind')

    def test_status_route_returns_both_fields(self):
        api = FastAPI()
        api.include_router(script.router)
        state = {'review': {'running': False, 'status': 'failed', 'logs': [],
                            'failure_message': _resume_refusal_message(),
                            'failure_kind': review_script.RESUME_MISALIGNED_KIND}}
        with patch_family(SCRIPT_ROUTER_FAMILY, 'process_state', state), TestClient(api) as client:
            response = client.get('/api/status/review')
        self.assertEqual(200, response.status_code)
        self.assertEqual(_resume_refusal_message(), response.json()['failure_message'])
        self.assertEqual(review_script.RESUME_MISALIGNED_KIND, response.json()['failure_kind'])

    def test_resume_refusal_reaches_status_through_the_real_route(self):
        streamed = [(1, [_emit(_resume_refusal_error()),
                         'Task review failed with return code 1.'])]
        with self._app_with_fake_worker(streamed) as client:
            response = client.post('/api/review_script', json={'dedupe_speakers': False})
            self.assertEqual(200, response.status_code, response.text)
            status = client.get('/api/status/review')
        self.assertEqual(200, status.status_code)
        self.assertEqual(_resume_refusal_message(), status.json()['failure_message'])
        self.assertEqual(review_script.RESUME_MISALIGNED_KIND, status.json()['failure_kind'])

    def test_exdev_write_refusal_reaches_status_through_the_marker(self):
        """The #2094 write failures need no special case to reach the UI."""
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / 'book.json')
            with ExitStack() as stack:
                stack.enter_context(patch_family(
                    (cliff_review_source_order, cliff_review_checkpoint, cliff_speaker_dedupe), 'atomic_json_write',
                    side_effect=OSError(errno.EXDEV, 'cross-device staged JSON publish')))
                stack.enter_context(patch_family(
                    (review_script, cliff_review_source_order, cliff_review_checkpoint, cliff_speaker_dedupe), 'record_failure'))
                with self.assertRaises(OSError) as refused:
                    review_script.save_checkpoint(
                        output, 1, 2, 10, 5, [{'text': 'synthetic progress'}],
                        {'entries_changed': 1}, None, [1], [], 'source-hash', 'output-hash')
            line = _emit(refused.exception)
            message = core._extract_review_failure([line])
            self.assertIn('could not be written atomically', message['message'])
            self.assertIsNone(message['kind'], 'a write failure is not a resume mismatch')

            state = {'review': {'status': 'idle', 'running': False, 'logs': [], 'cancel': False}}
            runs = [(1, [line, 'Task review failed with return code 1.'])]
            with _run_process_with(runs, state):
                core.run_process(['synthetic-review'], 'review')
            self.assertEqual(message['message'], state['review']['failure_message'])
            self.assertNotIn('failure_kind', state['review'])

    @staticmethod
    @contextmanager
    def _app_with_fake_worker(results):
        """Copy of the established review-route harness, with the real runner."""
        with ExitStack() as stack:
            yield ReviewFailureStatusTests._build_app_client(stack, results)

    @staticmethod
    def _build_app_client(stack, results):
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        source = Path(tmp) / 'annotated_script.json'
        config = Path(tmp) / 'config.json'
        entries = [{'speaker': 'N', 'text': 'Synthetic sentence.'},
                   {'speaker': 'N', 'text': 'Another synthetic sentence.'}]
        source.write_text(json.dumps(entries), encoding='utf-8')
        config.write_text(json.dumps({'llm_mode': 'local',
                                      'generation': {'review_batch_size': 25}}), encoding='utf-8')
        scripts_dir = Path(tmp) / 'scripts'
        scripts_dir.mkdir()
        (scripts_dir / 'book.json').write_text(json.dumps(entries), encoding='utf-8')
        state = {name: {**dict(row), 'running': False}
                 for name, row in core.process_state.items()}
        api = FastAPI()
        api.include_router(script.router)
        stack.enter_context(patch.object(core, 'process_state', state))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'process_state', state))
        stack.enter_context(patch.object(core, 'acquire_gpu_lock', return_value=None))
        stack.enter_context(patch.object(core, '_gpu_leases', {}))
        stack.enter_context(patch.object(core, '_task_claims', {}))
        stack.enter_context(patch.object(core, '_saved_book_publications', {}))
        stack.enter_context(patch.object(core, 'llm_is_on_this_gpu', return_value=False))
        stack.enter_context(patch.object(core, '_init_task_log', return_value=None))

        def stream(command, cwd, current, **kwargs):
            code, lines = results.pop(0)
            current['logs'].extend(lines)
            return code, lines

        stack.enter_context(patch.object(core, '_stream_subprocess_to_logs', side_effect=stream))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPT_PATH', str(source)))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'CONFIG_PATH', str(config)))
        stack.enter_context(patch.object(core, 'DATA_DIR', tmp))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPTS_DIR', str(scripts_dir)))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'CHARACTER_ALIASES_PATH', str(Path(tmp) / 'aliases.json')))
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, '_init_task_log', return_value=None))
        return stack.enter_context(TestClient(api))


if __name__ == '__main__':
    unittest.main()
