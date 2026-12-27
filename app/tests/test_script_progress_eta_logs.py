"""Script progress, ETA and log lines (#3346, #3297, #3337, #3327).

- A provider's unrecognized finish_reason never reaches the script task's
  status or log routes, but stays in the checkpoint and the response log.
- Step 1 counts a chunk as done only after its rows are accepted.
- The ETA names its unit (chunk or window), reports provider requests as a
  separate number, and times each step on its own.
- Each publisher caller logs lost pronunciation rules by count and line UID.

Fixtures are synthetic text only (Rule 27).
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import time
import types
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import generate_script
import three_pass_generate as tp
from generate_script import LLMGenParams
from tests import test_publication_keeps_work as keeps
from tests import test_task_log_redaction as redaction
from tests.test_support import write_three_pass_completion_manifest
import badigadi_llm
from tests.refactor_patch_helpers import patch_family

HOSTILE = 'Reply text QzHostile7 smuggled through the finish reason'
SOURCE = 'The room was cold. "Tell me the truth."'
SEGMENT_OK = [{'type': 'NARRATOR', 'text': 'The room was cold.'},
              {'type': 'SPOKEN', 'text': 'Tell me the truth.'}]


def reply(payload, finish_reason='stop'):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=json.dumps(payload)), finish_reason=finish_reason)], usage=None)


def make_client(create):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def get_rows(user):
    """The numbered rows a Step 2 or Step 3 request sends, else None (Step 1)."""
    match = re.search(r'\[\{"n":', user)
    return json.JSONDecoder().raw_decode(user[match.start():])[0] if match else None


def answer_rows(rows):
    attribute = 'type' in rows[0]
    return [{'n': row['n'], 'head': ' '.join(row['text'].split()[:3]),
             **({'speaker': 'ELENA' if row['type'] == 'SPOKEN' else 'NARRATOR'}
                if attribute else {'instruct': 'Neutral.'})} for row in rows]


def get_cast():
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'cast.json')
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump([{'name': 'ELENA', 'aliases': []}], handle)
        return tp.load_cast(path)


def run_pipeline(client, source=SOURCE, *, segmentation='llm', output=None, planned=None, max_tokens=500):
    out = io.StringIO()
    error = None
    with redirect_stdout(out):
        try:
            tp.run_three_pass(client, 'fixture', source,
                              LLMGenParams(max_tokens=max_tokens, temperature=0.1, segmentation=segmentation),
                              chunk_size=6000, planned_calls=planned or {1: 1, 2: 1, 3: 1},
                              cast=get_cast(), output_path=output)
        except (RuntimeError, tp.PassExhausted) as exc:
            error = exc
    return out.getvalue(), error


class FinishReasonDisplayTests(unittest.TestCase):
    def test_only_documented_identifiers_are_displayed(self):
        for value in ('stop', 'length', 'tool_calls', 'content_filter', 'function_call', None):
            self.assertEqual(value, generate_script.get_display_finish_reason(value))
        for value in (HOSTILE, 'STOP', '', ['stop'], {'reason': 'stop'}, 7):
            self.assertEqual('unrecognized', generate_script.get_display_finish_reason(value))

    def test_status_and_log_routes_omit_a_hostile_finish_reason_the_checkpoint_keeps(self):
        """The real Step 1 task path: the worker's stdout goes through core's
        stream-to-log code, then both public routes are read over HTTP."""
        import core
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import script

        def create(**kwargs):
            # Step 1 always drops the quoted line, so the chunk is refused and
            # its attempts are saved to the private checkpoint.
            return reply([row for row in redaction.SEGMENT_ROWS if row['type'] != 'SPOKEN'], HOSTILE)

        with tempfile.TemporaryDirectory() as tmp:
            root = redaction.make_root(tmp)
            cast = root / 'cast.json'
            cast.write_text(json.dumps([{'name': 'Quill Varnaby', 'aliases': []}]), encoding='utf-8')
            extra = ['--segmentation', 'llm', '--cast-file', str(cast)]
            command = ['python', '-u', str(Path(tp.__file__)), str(root / 'book.txt'),
                       '--output', str(root / 'out.json'), *extra]
            state = {'running': False, 'logs': [], 'cancel': False, 'pid': None, 'process': None,
                     'start_time': None}
            logs = root / 'logs' / 'api'
            logs.mkdir(parents=True)
            real_stream = core._stream_subprocess_to_logs

            def stream(_command, cwd, actual_state, **kwargs):
                text = redaction.run_three_pass(root, extra=extra, client=make_client(create))
                replay = root / 'worker_output.txt'
                replay.write_text(text, encoding='utf-8')
                return real_stream([sys.executable, '-c', redaction.REPLAY, str(replay), '1'],
                                   cwd, actual_state, **kwargs)

            app = FastAPI()
            app.include_router(script.router)
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}))
                stack.enter_context(patch.dict(core.process_state, {'script': state}))
                stack.enter_context(patch.object(core, 'API_LOG_DIR', str(logs)))
                stack.enter_context(patch.object(core, 'ROOT_DIR', str(root)))
                stack.enter_context(patch.object(core, 'REPORTS_DIR', str(root / 'reports')))
                stack.enter_context(patch.object(core, '_stream_subprocess_to_logs', side_effect=stream))
                stack.enter_context(patch.object(core, '_llm_summarize_report', side_effect=AssertionError))
                core.run_process(command, 'script')
                client = stack.enter_context(TestClient(app))
                status = client.get('/api/status/script')
                log = client.get('/api/logs/script')
            self.assertEqual((200, 200), (status.status_code, log.status_code))
            for body in (status.text, log.text):
                self.assertNotIn('QzHostile7', body)
            # The run reached the finish line and the refusal (Rule 21).
            self.assertIn('finish_reason=unrecognized', log.text)
            self.assertIn('finish_reason=unrecognized', json.dumps(status.json()))
            self.assertIn('not counted as done', log.text)
            checkpoint = Path(tp.three_pass_checkpoint_path(str(root / 'out.json'))).read_text(encoding='utf-8')
            self.assertEqual('segment_failed', json.loads(checkpoint)['stage'])
            self.assertIn(HOSTILE, checkpoint)
            responses = [path.read_text(encoding='utf-8') for path in root.iterdir()
                         if path.is_file() and path.suffix == '.log']
            self.assertTrue(any(f'finish_reason={HOSTILE}' in text for text in responses))


class Step1DoneTests(unittest.TestCase):
    def test_a_refused_chunk_is_not_printed_done_or_counted(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return reply(SEGMENT_OK[:1])

        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, 'book.json')
            text, error = run_pipeline(make_client(create), output=output)
            checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(output)).read_text(encoding='utf-8'))
        self.assertIsNotNone(error)
        self.assertTrue(calls)
        self.assertEqual(('segment_failed', 0), (checkpoint['stage'], checkpoint['chunks_done']))
        self.assertNotIn('chunk 1/1 done', text)
        self.assertNotIn('ETA: ', text)
        self.assertRegex(text, r'Step 1 \([^)]*\): chunk 1/1 failed after \d+\.\ds; not counted as done')

    def test_an_accepted_chunk_is_printed_done_and_counted_once(self):
        def create(**kwargs):
            rows = get_rows(kwargs['messages'][-1]['content'])
            return reply(answer_rows(rows) if rows else SEGMENT_OK)

        text, error = run_pipeline(make_client(create))
        self.assertIsNone(error)
        lines = text.splitlines()
        self.assertEqual(1, sum('chunk 1/1 done' in line for line in lines))
        self.assertNotIn('failed after', text)
        self.assertIn('(Step 1 of 3, 1 of 1 chunk done, 1 provider request this run)', text)


    def test_collect_mode_drops_a_refused_chunk_from_the_remaining_work(self):
        """Diagnostic runs go on past a refused chunk. It is neither done nor
        left to do, so the ETA still reaches the end of the run."""
        source = 'The room was cold. "Tell me the truth."\n\nThe door was open. "Come in now."'

        def create(**kwargs):
            user = kwargs['messages'][-1]['content']
            rows = get_rows(user)
            if rows:
                return reply(answer_rows(rows))
            if 'door was open' not in user:
                return reply(SEGMENT_OK[:1])
            return reply([{'type': 'NARRATOR', 'text': 'The door was open.'},
                          {'type': 'SPOKEN', 'text': 'Come in now.'}])

        out = io.StringIO()
        with redirect_stdout(out):
            tp.run_three_pass(make_client(create), 'fixture', source,
                              LLMGenParams(max_tokens=4096, temperature=0.1, segmentation='llm'),
                              chunk_size=40, planned_calls={1: 2, 2: 1, 3: 1}, cast=get_cast(),
                              collect_all_failures=True)
        text = out.getvalue()
        etas = [line for line in text.splitlines() if line.startswith('ETA: ')]
        self.assertIn('chunk 1/2 failed after', text)
        self.assertIn('chunk 2/2 done', text)
        self.assertEqual(3, len(etas), etas)
        self.assertIn('(Step 1 of 3, 1 of 1 chunk done,', etas[0])
        self.assertIn('[eta_seconds=0 fraction=1.000]', etas[-1])


class EtaUnitTests(unittest.TestCase):
    def test_a_retried_window_counts_once_and_its_requests_separately(self):
        calls = []

        def create(**kwargs):
            calls.append(1)
            rows = get_rows(kwargs['messages'][-1]['content'])
            if rows is None:
                return reply(SEGMENT_OK)
            if 'type' in rows[0] and len(calls) == 2:
                return reply([])  # one invalid Step 2 reply, then a valid one
            return reply(answer_rows(rows))

        text, error = run_pipeline(make_client(create))
        self.assertIsNone(error)
        etas = [line for line in text.splitlines() if line.startswith('ETA: ')]
        self.assertEqual(4, len(calls))
        self.assertEqual(3, len(etas), etas)
        self.assertIn('(Step 1 of 3, 1 of 1 chunk done, 1 provider request this run)', etas[0])
        self.assertIn('(Step 2 of 3, 1 of 1 window done, 3 provider requests this run)', etas[1])
        self.assertIn('(Step 3 of 3, 1 of 1 window done, 4 provider requests this run)', etas[2])
        self.assertNotIn('model call', '\n'.join(etas))

    def test_each_step_is_timed_on_its_own_windows(self):
        """Step 2 windows take 100 s and Step 3 windows 10 s on a fake clock.
        After the first of two Step 3 windows, one is left: about 10 s.
        A single rate for the run would say (200 + 10) / 3 = 70 s."""
        texts = [f'Utterance {index}.' for index in range(30)]
        source = 'Alice walked. ' + ' '.join(f'"{text}"' for text in texts)
        clock = [1000.0]
        fake_time = types.SimpleNamespace(**{name: getattr(time, name) for name in dir(time)
                                              if not name.startswith('_')})
        fake_time.time = lambda: clock[0]
        windows = {'attribute': 0, 'instruct': 0}

        def create(**kwargs):
            rows = get_rows(kwargs['messages'][-1]['content'])
            step = 'attribute' if 'type' in rows[0] else 'instruct'
            windows[step] += 1
            clock[0] += 100 if step == 'attribute' else 10
            return reply(answer_rows(rows))

        with patch.object(tp, 'time', fake_time):
            text, error = run_pipeline(make_client(create), source, segmentation='quotes',
                                       planned={1: 0, 2: 2, 3: 2}, max_tokens=4096)
        self.assertIsNone(error)
        self.assertEqual({'attribute': 2, 'instruct': 2}, windows)
        etas = [line for line in text.splitlines() if line.startswith('ETA: ')]
        self.assertEqual(4, len(etas), etas)
        # Before Step 3 starts it can only borrow the Step 2 rate: 3 windows x 100 s.
        self.assertIn('[eta_seconds=300 fraction=0.250]', etas[0])
        self.assertIn('(Step 3 of 3, 1 of 2 windows done, 3 provider requests this run)', etas[2])
        self.assertIn('[eta_seconds=10 fraction=0.750]', etas[2])

    def test_a_finished_step_keeps_its_own_rate(self):
        """A Step 1 unit still open while Step 2 runs is priced at Step 1's
        rate from its own units, not stretched by the time Step 2 took."""
        clock = [0.0]
        with patch.object(tp.time, 'time', lambda: clock[0]):
            progress = tp.RunProgress({1: 2, 2: 1, 3: 0})
            progress.note_call_started(1)
            clock[0] = 10
            progress.note_done(1)
            progress.note_call_started(2)
            clock[0] = 110
            progress.note_done(2)
            line = progress.eta_line(2)
            progress.note_dropped(1)
            dropped = progress.eta_line(2)
        self.assertIn('(Step 2 of 3, 1 of 1 window done) [eta_seconds=10 fraction=0.667]', line)
        self.assertIn('[eta_seconds=0 fraction=1.000]', dropped)

    def test_plan_line_names_chunks_and_windows(self):
        self.assertEqual('Plan: Step 1 ~ 3 chunks, Step 2 ~ 5 windows, Step 3 ~ 4 windows',
                         tp.plan_line({1: 3, 2: 5, 3: 4}))


class LostRuleLogTests(unittest.TestCase):
    """Each publisher caller logs the count and line UIDs, never the text."""
    seed = keeps.PublicationTests.seed
    CHANGED = [{**keeps.LINES[0], 'text': 'A different sentence.'}, keeps.LINES[1]]

    def assert_logged(self, text, old):
        line = next((line for line in text.splitlines()
                     if line.startswith('Pronunciation rules lost on publication:')), None)
        self.assertEqual(f"Pronunciation rules lost on publication: 1 line (line UIDs: {old[0]['uid']}). "
                         'The Editor lists them.', line)
        for words in (keeps.LINES[0]['text'], self.CHANGED[0]['text'], 'Ahn'):
            self.assertNotIn(words, text)

    def run_main(self, module, argv):
        entries = self.CHANGED

        def generate(*args, **kwargs):
            write_three_pass_completion_manifest(
                tp.three_pass_manifest_path(kwargs['output_path']), entries, run_id=kwargs['run_id'],
                status='publishing' if kwargs.get('defer_final_publication') else 'complete')
            return entries

        out = io.StringIO()
        single = generate_script
        with patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(self.root)}), \
             patch.object(sys, 'argv', [module.__name__, *argv]), redirect_stdout(out), redirect_stderr(out), \
             patch.object(module, 'ensure_ideal_settings',
                          return_value=(False, {'context_length': 32768, 'parallel': 1}, 'fixture')), \
             patch('llm_provider.make_llm_client', return_value=SimpleNamespace()), \
             patch_family((badigadi_llm, generate_script), 'process_chunk_adaptively', return_value=(entries, False)), \
             patch_family((badigadi_llm, generate_script), 'validate_chunk_quality', return_value={'passed': True}), \
             patch.object(single, 'build_final_generation_repair',
                          return_value=dict(entries=entries, unresolved=[], changes=[])), \
             patch.object(single, 'apply_dialogue_map', return_value=dict(entries=entries, convention=None)), \
             patch.object(single, 'passes_final_generation_gate', return_value=True), \
             patch.object(tp, 'make_run_client', return_value=object()), \
             patch.object(tp, 'run_three_pass', side_effect=generate):
            module.main()
        self.assertEqual(entries, json.loads(self.script.read_bytes()))
        return out.getvalue()

    def test_single_pass_cli_logs_lost_rules(self):
        old = self.seed(keeps.LINES)
        self.assert_logged(self.run_main(generate_script, [str(self.source), '--output', str(self.script)]), old)

    def test_three_pass_cli_logs_lost_rules(self):
        old = self.seed(keeps.LINES)
        self.assert_logged(self.run_main(tp, [str(self.source), '--output', str(self.script)]), old)

    def test_three_pass_app_run_logs_lost_rules(self):
        old = self.seed(keeps.LINES)
        self.assert_logged(self.run_main(tp, [
            str(self.source), '--active-book-token', self.token,
            '--active-source-sha256', self.digest, '--active-run-id', 'f' * 32]), old)

    def test_active_review_logs_lost_rules(self):
        from tests.test_review_checkpoint_disposition import run_review
        old = self.seed(keeps.LINES)
        with patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(self.root)}):
            result = run_review(self.root, self.script, [True] * 8, ctx=0, split_first=True)
        text = '\n'.join(result['lines'])
        uids = ', '.join(row['uid'] for row in old)
        self.assertIn(f'Pronunciation rules lost on publication: 2 lines (line UIDs: {uids}). '
                      'The Editor lists them.', text)

    def test_losses_without_a_plain_uid_are_counted_not_printed(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            generate_script.print_pronunciation_rule_losses([])
            generate_script.print_pronunciation_rule_losses(None)
        self.assertEqual('', out.getvalue())
        with contextlib.redirect_stdout(out):
            generate_script.print_pronunciation_rule_losses([
                {'line': 1, 'uid': 'abc123', 'reason': 'no_unique_match'},
                {'reason': 'unavailable'},
                {'line': 3, 'uid': 'text with spaces', 'reason': 'verification_failed'}])
        self.assertEqual('Pronunciation rules lost on publication: 3 lines (line UIDs: abc123); '
                         '2 could not be identified. The Editor lists them.\n', out.getvalue())


if __name__ == '__main__':
    unittest.main()
