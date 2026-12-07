"""Generation and review runs record their version and settings (#2729).

Each run writes one run_info line to the diagnostics log and a header block to
its task log. Users post both publicly, so the record is checked for paths,
endpoints, keys and book text. Fixtures are synthetic text only.
"""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import review_startup
import three_pass_generate as tp

NAME = 'Marigold Thistlewood'
SOURCE = (f'{NAME} opened the lantern shop at dawn. The kettle hummed on the stove. '
          'Rain tapped against the long window while the street woke slowly.')
SECRET = 'sk-fixtureSECRETfixtureSECRET0123'
CONFIG = {
    'llm_mode': 'remote',
    'llm_remote': {'model_name': '/home/tester/models/Private-Model-Q4.gguf',
                   'base_url': f'https://tester:{SECRET}@llm.private-host.example:8443/v1?api_key={SECRET}',
                   'api_key': SECRET,
                   'provider_headers': {'Authorization': 'Bearer ' + SECRET}},
    'generation': {'max_tokens': 4096},
}
# Anything shaped like a path, an endpoint, a host, a key or the book.
FORBIDDEN = re.compile(
    r'(^|["\s(])(/|~|\.\.?/)|[A-Za-z]:\\|\\|://|@|private-host|example|tester|SECRET|sk-'
    r'|Marigold|Thistlewood|lantern|kettle|' + re.escape(tempfile.gettempdir()))


def get_run_records(root, stage='run_info'):
    path = Path(root, 'logs', 'api', 'diagnostics-latest.log')
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return [record for record in records if record['stage'] == stage]


def get_header_blocks(log):
    lines = log.splitlines()
    blocks = []
    for index, line in enumerate(lines):
        if line == '# Run info':
            block = {}
            for item in lines[index + 1:]:
                if not item.startswith('#   '):
                    break
                for field in item[4:].split(' '):
                    key, value = field.split('=', 1)
                    try:
                        block[key] = json.loads(value)
                    except ValueError:
                        block[key] = value
            blocks.append(block)
    return blocks


def run_generation(root, *, fail_attribution=False, exhaust_attribution=False, config=CONFIG, extra=()):
    """Run the real generation CLI with scripted model passes; return its log."""
    source = Path(root, 'source.txt')
    source.write_text(SOURCE, encoding='utf-8')
    output = Path(root, 'out.json')
    argv = ['three_pass_generate', str(source), '--output', str(output), *extra]

    def segment(_client, _model, chunk, *_a, **_kw):
        return [{'type': 'SPOKEN', 'text': chunk}]

    def attribute(_client, _model, batch, *_a, **_kw):
        if fail_attribution:
            raise RuntimeError('fixture interruption')
        if exhaust_attribution:
            raise tp.PassExhausted('fixture exhaustion')
        return [{**row, 'speaker': 'NARRATOR'} for row in batch], [1.0] * len(batch)

    def instruct(_client, _model, batch, *_a, **_kw):
        return [{**row, 'instruct': 'Read naturally.'} for row in batch]

    log = io.StringIO()
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}))
        stack.enter_context(patch.object(tp.sys, 'argv', argv))
        stack.enter_context(patch.object(tp, 'load_app_config', return_value=config))
        stack.enter_context(patch.object(tp, 'ensure_ideal_settings',
                                         return_value=(None, {'context_length': 32768}, 'fixture')))
        stack.enter_context(patch.object(tp, 'make_run_client', return_value=object()))
        stack.enter_context(patch.object(tp, 'segment_chunk_adaptively', side_effect=segment))
        stack.enter_context(patch.object(tp, 'attribute_batch_voted', side_effect=attribute))
        stack.enter_context(patch.object(tp, 'instruct_batch', side_effect=instruct))
        stack.enter_context(redirect_stdout(log))
        try:
            tp.main()
        except SystemExit as exit_:
            if not (fail_attribution or exhaust_attribution):
                raise AssertionError(log.getvalue()) from exit_
    return log.getvalue()


class GenerationRunInfoTests(unittest.TestCase):
    def test_fresh_then_resumed_runs_record_the_path_taken(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = run_generation(tmp, fail_attribution=True, extra=('--segmentation', 'llm'))
            self.assertIn('fixture interruption', first)
            self.assertTrue(Path(tmp, 'out.json.threepass_checkpoint.json').exists())
            second = run_generation(tmp, extra=('--segmentation', 'llm'))
            self.assertIn('Resuming saved progress', second)
            records = [record['run'] for record in get_run_records(tmp)]
            self.assertEqual(['fresh', 'resumed'], [record['resume'] for record in records])
            self.assertEqual([['fresh'], ['resumed']],
                             [[block['resume'] for block in get_header_blocks(log)]
                              for log in (first, second)])
            for record, log in zip(records, (first, second)):
                self.assertEqual(record, get_header_blocks(log)[0])
                self.assertEqual('script', record['task'])
                self.assertEqual('llm', record['quote_mode'])
                self.assertEqual('model', record['pass1'])
                self.assertEqual(1, record['pass1_planned_calls'])
                self.assertEqual('remote', record['provider_mode'])
                self.assertEqual('openai_compatible', record['provider_kind'])
                self.assertEqual('Private-Model-Q4.gguf', record['model'])
                self.assertIs(record['first_person_narrator_set'], False)
                self.assertIsInstance(record['chunk_size'], int)

    def test_record_has_required_fields_and_nothing_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = run_generation(tmp)
            record = get_run_records(tmp)[0]
            for field in ('schema', 'task', 'resume', 'app_commit', 'app_dirty', 'quote_mode',
                          'auto_quote_classifier', 'quote_parser', 'pass1', 'chunk_size',
                          'provider_mode', 'provider_kind', 'model'):
                self.assertIn(field, record['run'])
            self.assertEqual('auto', record['run']['quote_mode'])
            self.assertEqual(tp.get_parser_identity(), record['run']['quote_parser'])
            header = [line for line in log.splitlines() if line.startswith('#   ')]
            self.assertEqual(record['run'], get_header_blocks(log)[0])
            self.assertLess(len(header), len(record['run']) // 2)
            for text in (json.dumps(record), *header):
                self.assertIsNone(FORBIDDEN.search(text), text)

    def test_resumed_job_names_the_classifier_it_replays(self):
        """An older job keeps its issued Auto policy, not today's default (#2690)."""
        old_plan = tp.GROUNDED_NATIVE_QUOTE_PLAN
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(tp, 'NATIVE_AUTO_QUOTE_PLAN', old_plan):
                self.assertIn('fixture interruption', run_generation(tmp, fail_attribution=True))
            self.assertIn('Resuming saved progress', run_generation(tmp))
            first, resumed = [record['run'] for record in get_run_records(tmp)]
        self.assertEqual(('fresh', 'resumed'), (first['resume'], resumed['resume']))
        for record in (first, resumed):
            self.assertEqual(tp.GROUNDED_AUTO_QUOTE_ROLES, record['auto_quote_classifier'])
            self.assertEqual(old_plan, record['auto_quote_policy'])
            self.assertNotIn('auto_quote_parser', record)
        with tempfile.TemporaryDirectory() as tmp:
            run_generation(tmp)
            current = get_run_records(tmp)[0]['run']
        self.assertIs(True, current['auto_quote_classifier'])
        self.assertEqual(tp.NATIVE_AUTO_QUOTE_PLAN, current['auto_quote_policy'])
        self.assertEqual(tp.get_parser_identity(), current['auto_quote_parser'])


    def test_retry_of_recorded_failures_is_recovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            diagnostic = ('--segmentation', 'llm', '--collect-all-failures')
            run_generation(tmp, exhaust_attribution=True, extra=diagnostic)
            checkpoint = json.loads(Path(tmp, 'out.json.threepass_checkpoint.json').read_text())
            self.assertTrue(checkpoint['diagnostic_failures'])
            run_generation(tmp, extra=diagnostic)
            self.assertEqual(['fresh', 'recovered'],
                             [record['run']['resume'] for record in get_run_records(tmp)])


class ReviewRunInfoTests(unittest.TestCase):
    def run_review(self, root, path, gates, **options):
        from tests.test_review_checkpoint_disposition import run_review
        with patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}):
            result = run_review(root, path, gates, **options)
        blocks = get_header_blocks('\n'.join(result['lines']))
        self.assertEqual(1, len(blocks))
        return blocks[0]

    def test_each_review_records_the_checkpoint_path_it_took(self):
        from tests.test_review_checkpoint_disposition import make_book

        class Interrupted(BaseException):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = make_book(root)
            with self.assertRaises(Interrupted):
                self.run_review(root, path, [True, Interrupted()], ctx=0)
            headers = [self.run_review(root, path, [True] * 4, ctx=0),
                       self.run_review(root, path, [True] * 4, ctx=0)]
            records = [record['run'] for record in get_run_records(tmp)]
        self.assertEqual(['fresh', 'resumed', 'reused'], [record['resume'] for record in records])
        self.assertEqual(records[1:], headers)
        for record in records:
            self.assertEqual('batch_review', record['task'])
            self.assertEqual('fixture', record['model'])
            self.assertEqual(('remote', 'openai_compatible'),
                             (record['provider_mode'], record['provider_kind']))
            self.assertEqual(('forward', 'entries', 0, 3),
                             (record['review_pass'], record['context_mode'],
                              record['context_size'], record['batch_size']))
            self.assertIsNone(FORBIDDEN.search(json.dumps(record)), record)

    def test_retry_after_failed_or_skipped_batches_is_recovered(self):
        """Batches an earlier attempt recorded as failed or skipped are rewound and retried."""
        from tests.test_review_checkpoint_disposition import make_book
        for label, first in (('failed', {'gates': [True] * 4, 'fail': (2,)}),
                             ('skipped', {'gates': [True, False], 'ctx': 0})):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = make_book(root)
                self.run_review(root, path, first.pop('gates'), **first)
                checkpoint = json.loads(Path(str(path) + '.review_checkpoint.json').read_text())
                self.assertTrue(checkpoint['failed_batches'])
                self.run_review(root, path, [True] * 4, ctx=first.get('ctx', 1))
                self.assertEqual(['fresh', 'recovered'],
                                 [record['run']['resume'] for record in get_run_records(tmp)])


class RunInfoBuilderTests(unittest.TestCase):
    def test_hostile_values_are_redacted(self):
        info = review_startup.get_run_info('review', 'fresh', config=CONFIG, llm=CONFIG['llm_remote'], settings={
            'source_path': '/home/tester/books/source.txt', 'windows_path': 'C:\\Users\\tester\\a.txt',
            'endpoint': 'http://10.1.2.3:1234/v1', 'host': 'tester@private-host', 'key': SECRET,
            'speaker': NAME, 'text': SOURCE, 'Not A Key': 1, 'chunk_size': 3000, 'mode': 'auto'})
        self.assertEqual(3000, info['chunk_size'])
        self.assertEqual('auto', info['mode'])
        self.assertNotIn('Not A Key', info)
        for key in ('source_path', 'windows_path', 'endpoint', 'host', 'key', 'speaker', 'text'):
            self.assertEqual('redacted', info[key], key)
        self.assertIsNone(FORBIDDEN.search(json.dumps(info) + review_startup.format_run_info(info)))

    def test_diagnostics_writer_sanitizes_run_fields_itself(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'trace.log')
            review_startup.ReviewStartupTrace(path).event(
                'run_info', run={'key': SECRET, 'path': '/home/tester/a.txt', 'chunk_size': 1})
            record = json.loads(path.read_text())
        self.assertEqual({'key': 'redacted', 'path': 'redacted', 'chunk_size': 1}, record['run'])

    def test_header_block_sanitizes_and_prints_plain_values(self):
        header = review_startup.format_run_info(
            {'task': 'script', 'resume': 'fresh', 'app_dirty': None, 'key': SECRET, 'path': '/home/tester/a'})
        self.assertEqual('# Run info\n#   task=script resume=fresh app_dirty=null key=redacted path=redacted',
                         header)

    def test_settings_cannot_replace_the_core_fields(self):
        info = review_startup.get_run_info('script', 'resumed', config={}, llm={'model_name': 'm1'},
                                           settings={'task': 'review', 'resume': 'fresh',
                                                     'model': 'other', 'app_commit': 'abc'})
        self.assertEqual(('script', 'resumed', 'm1'), (info['task'], info['resume'], info['model']))
        self.assertNotEqual('abc', info['app_commit'])

    def test_model_names_keep_their_id_and_drop_locations(self):
        get = review_startup.get_safe_model_name
        self.assertEqual('qwen/qwen3-14b', get('qwen/qwen3-14b'))
        self.assertEqual('model.gguf', get('/home/tester/models/model.gguf'))
        self.assertEqual('model.gguf', get('C:\\Users\\tester\\model.gguf'))
        self.assertEqual('model.gguf', get('org/dir/model.gguf'))
        self.assertEqual('redacted', get('tester@private-host'))
        self.assertEqual('redacted', get('http://private-host/model'))
        self.assertEqual('redacted', get(SECRET))
        self.assertIsNone(get(''))

    def test_provider_kind_and_mode(self):
        cases = [({'llm_mode': 'local'}, {'base_url': 'http://localhost:1234/v1'}, 'local', 'openai_compatible'),
                 ({'llm_mode': 'remote'}, {'base_url': 'https://api.openai.com/v1'}, 'remote', 'openai'),
                 ({'llm_mode': 'local'}, {'transport': 'manual', 'base_url': ''}, 'local', 'manual')]
        for config, llm, mode, kind in cases:
            with self.subTest(kind=kind):
                info = review_startup.get_run_info('script', 'fresh', config=config, llm=llm)
                self.assertEqual((mode, kind), (info['provider_mode'], info['provider_kind']))

    def test_unknown_resume_state_is_refused_and_recording_never_raises(self):
        with self.assertRaises(ValueError):
            review_startup.get_run_info('script', 'restarted', config={}, llm={})
        with patch.object(review_startup, 'report_diagnostic_sink_failure') as reported:
            self.assertIsNone(review_startup.record_run_info('script', 'restarted', config={}, llm={}))
        reported.assert_called_once()


class QuoteParserLoadTests(unittest.TestCase):
    def test_first_use_records_whether_the_parser_loaded(self):
        import quote_role_parser as parser
        for fails in (False, True):
            with self.subTest(fails=fails), tempfile.TemporaryDirectory() as tmp, \
                 patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': tmp}), \
                 patch.dict(parser._loaded, clear=True), redirect_stdout(io.StringIO()):
                with ExitStack() as stack:
                    if fails:
                        stack.enter_context(patch('spacy.load', side_effect=OSError('fixture')))
                    parser._ensure_parser()
                    parser._ensure_parser()
                records = [record['run'] for record in get_run_records(tmp, 'quote_parser_load')]
            self.assertEqual([{'quote_parser': parser.get_parser_identity(),
                               'quote_parser_loaded': not fails}], records)


class AppVersionTests(unittest.TestCase):
    def test_checkout_reports_commit_and_dirty_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
            git = ['git', '-c', 'user.name=fixture', '-c', 'user.email=fixture@invalid', '-C', tmp]
            subprocess.run(git + ['init', '-q'], check=True, env=env)
            Path(tmp, 'a.txt').write_text('one')
            subprocess.run(git + ['add', 'a.txt'], check=True, env=env)
            subprocess.run(git + ['commit', '-qm', 'fixture'], check=True, env=env)
            head = subprocess.run(git + ['rev-parse', 'HEAD'], check=True, env=env,
                                  capture_output=True, text=True).stdout.strip()
            self.assertEqual({'app_commit': head, 'app_dirty': False}, review_startup.get_app_version(tmp))
            Path(tmp, 'a.txt').write_text('two')
            self.assertEqual({'app_commit': head, 'app_dirty': True}, review_startup.get_app_version(tmp))
            # An untracked file is not an edit to the app.
            Path(tmp, 'a.txt').write_text('one')
            Path(tmp, 'b.txt').write_text('new')
            self.assertIs(False, review_startup.get_app_version(tmp)['app_dirty'])
            # An app folder without its own .git must not report the enclosing repository.
            Path(tmp, 'app').mkdir()
            self.assertEqual('unknown', review_startup.get_app_version(Path(tmp, 'app'))['app_commit'])

    def test_missing_checkout_or_git_gives_unknown_and_the_run_continues(self):
        unknown = {'app_commit': 'unknown', 'app_dirty': None}
        with tempfile.TemporaryDirectory() as tmp:
            # No .git here, though the folder may sit inside another repository.
            self.assertEqual(unknown, review_startup.get_app_version(tmp))
        for error in (FileNotFoundError('git'), PermissionError('git')):
            with self.subTest(error=type(error).__name__), \
                 patch('subprocess.Popen', side_effect=error):
                self.assertEqual(unknown, review_startup.get_app_version())

    def test_failing_or_hung_git_gives_unknown_without_sleeping(self):
        unknown = {'app_commit': 'unknown', 'app_dirty': None}
        real_popen = subprocess.Popen
        commit = 'print("' + 'a' * 40 + '")'
        cases = {
            'fails': lambda argv: 'raise SystemExit(128)',
            'hangs': lambda argv: 'import time; time.sleep(30)',
            # Closes its output before it exits, so the parent must wait for the exit.
            'exits_late': lambda argv: 'import os, time; os.close(1); os.close(2); time.sleep(0.3); raise SystemExit(1)',
            'status_fails': lambda argv: 'raise SystemExit(128)' if 'status' in argv else commit,
        }
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, '.git').mkdir()
            for name, get_code in cases.items():
                def fake_git(argv, **kwargs):
                    return real_popen([sys.executable, '-c', get_code(argv)], **kwargs)
                # time.sleep is patched as the review worker's tests patch it.
                with self.subTest(name), patch('subprocess.Popen', side_effect=fake_git), \
                     patch.object(review_startup, 'GIT_TIMEOUT_SECONDS', 0.5), \
                     patch('time.sleep') as sleep:
                    started = time.monotonic()
                    self.assertEqual(unknown, review_startup.get_app_version(tmp))
                    self.assertLess(time.monotonic() - started, 10)
                    sleep.assert_not_called()

    def test_run_continues_without_git(self):
        with tempfile.TemporaryDirectory() as tmp, patch('subprocess.Popen', side_effect=FileNotFoundError('git')):
            log = run_generation(tmp)
            self.assertEqual('unknown', get_run_records(tmp)[0]['run']['app_commit'])
            self.assertIn('Three-pass generation', log)
            self.assertTrue(Path(tmp, 'out.json').exists())


if __name__ == '__main__':
    unittest.main()
