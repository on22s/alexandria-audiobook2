"""Generation and review runs record their version and settings (#2729).

Each run writes one run_info line to the diagnostics log and a header block to
its task log. Users post both publicly, so the record is checked for paths,
endpoints, keys and book text. Fixtures are synthetic text only.
"""
import io
import itertools
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import review_startup
import three_pass_generate as tp
from tests.test_support import HANG_SECONDS
from tests.refactor_patch_helpers import patch_family
from tests.review_startup_family import REVIEW_STARTUP_FAMILY
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.frontend_source import build_frontend_js_dir
from tests.three_pass_family import THREE_PASS_FAMILY

NAME = 'Marigold Thistlewood'
SOURCE = (f'{NAME} opened the lantern shop at dawn. The kettle hummed on the stove. '
          'Rain tapped against the long window while the street woke slowly.')
SECRET = 'sk-fixtureSECRETfixtureSECRET0123'
CONFIG = {
    'llm_mode': 'remote',
    'llm_remote': {'model_name': '/srv/tester/models/Private-Model-Q4.gguf',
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


def run_generation(root, *, fail_attribution=False, exhaust_attribution=False, config=CONFIG, extra=(),
                   text=SOURCE, expect_exit=False):
    """Run the real generation CLI with scripted model passes; return its log."""
    source = Path(root, 'source.txt')
    source.write_text(text, encoding='utf-8')
    output = Path(root, 'out.json')
    argv = ['three_pass_generate', str(source), '--output', str(output), *extra]

    def segment(_client, _model, chunk, *_a, **_kw):
        if chunk == PAIRED:
            # The resumed worker checks this model reply. Only the command is speech.
            return [{'type': 'NARRATOR', 'text': 'He was known as “the Butcher” in the north.'},
                    {'type': 'SPOKEN', 'text': 'Run,'}, {'type': 'NARRATOR', 'text': 'Mara said.'}]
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
        stack.enter_context(patch_family(THREE_PASS_FAMILY, 'segment_chunk_adaptively', side_effect=segment))
        stack.enter_context(patch.object(tp, 'attribute_batch_voted', side_effect=attribute))
        stack.enter_context(patch_family(THREE_PASS_FAMILY, 'instruct_batch', side_effect=instruct))
        stack.enter_context(redirect_stdout(log))
        try:
            tp.main()
        except SystemExit as exit_:
            if not (fail_attribution or exhaust_attribution or expect_exit):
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
            lines = log.splitlines()
            start = lines.index('# Run info') + 1
            header = list(itertools.takewhile(lambda line: line.startswith('#   '), lines[start:]))
            self.assertEqual(record['run'], get_header_blocks(log)[0])
            self.assertLess(len(header), len(record['run']) // 2)
            for text in (json.dumps(record), *[line for line in lines if line.startswith('#')]):
                self.assertIsNone(FORBIDDEN.search(text), text)

    def test_resumed_job_names_the_classifier_it_replays(self):
        """An older job keeps its issued Auto policy, not today's default (#2690)."""
        old_plan = tp.GROUNDED_NATIVE_QUOTE_PLAN
        with tempfile.TemporaryDirectory() as tmp:
            with patch_family(THREE_PASS_FAMILY, 'NATIVE_AUTO_QUOTE_PLAN', old_plan):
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


    def test_modes_without_the_auto_classifier_log_no_classifier_or_parser(self):
        """Quotes and LLM runs record the policy the run uses, as the checkpoint does (#2756)."""
        text = ('"Open the shop," said the baker. The kettle hummed. '
                '"Rain again," she replied, and the street woke slowly.')
        for mode in ('quotes', 'llm'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                run_generation(tmp, fail_attribution=True, text=text,
                               extra=('--segmentation', mode, '--relocate-source-cuts'))
                record = get_run_records(tmp)[0]['run']
                from generation_checkpoint_deltas import get_generation_checkpoint_snapshot
                checkpoint, _ = get_generation_checkpoint_snapshot(
                    tp.three_pass_checkpoint_path(str(Path(tmp, 'out.json'))))
                fingerprint = checkpoint['fingerprint']
                self.assertIs(False, record['auto_quote_classifier'])
                self.assertEqual(tp.EVENT_PHRASE_RANK_CUT_PLAN if mode == "quotes" else tp.CONTEXT_BINARY_RANK_CUT_PLAN, record['relocate_source_cuts'])
                self.assertEqual(fingerprint['relocate_source_cuts'], record['relocate_source_cuts'])
                self.assertNotIn('auto_quote_parser', record)
                self.assertNotIn('auto_quote_parser', fingerprint)
        with tempfile.TemporaryDirectory() as tmp:
            run_generation(tmp, text=text, extra=('--relocate-source-cuts',))
            record = get_run_records(tmp)[0]['run']
        self.assertIs(True, record['auto_quote_classifier'])
        self.assertEqual(tp.CONTEXT_BINARY_AUTO_CUT_PLAN, record['relocate_source_cuts'])
        self.assertEqual(tp.get_parser_identity(), record['auto_quote_parser'])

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
            'source_path': '/srv/tester/books/source.txt', 'windows_path': 'C:\\Users\\tester\\a.txt',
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
                'run_info', run={'key': SECRET, 'path': '/srv/tester/a.txt', 'chunk_size': 1})
            record = json.loads(path.read_text())
        self.assertEqual({'key': 'redacted', 'path': 'redacted', 'chunk_size': 1}, record['run'])

    def test_header_block_sanitizes_and_prints_plain_values(self):
        header = review_startup.format_run_info(
            {'task': 'script', 'resume': 'fresh', 'app_dirty': None, 'key': SECRET, 'path': '/srv/tester/a'})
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
        self.assertEqual('model.gguf', get('/srv/tester/models/model.gguf'))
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
            self.assertEqual({'app_commit': 'unknown', 'app_dirty': None}, review_startup.get_app_version(tmp))
            Path(tmp, 'a.txt').write_text('one')
            subprocess.run(git + ['add', 'a.txt'], check=True, env=env)
            subprocess.run(git + ['commit', '-qm', 'fixture'], check=True, env=env)
            head = subprocess.run(git + ['rev-parse', 'HEAD'], check=True, env=env,
                                  capture_output=True, text=True).stdout.strip()
            # A caller's repository must not override the checkout passed to git -C.
            with patch.dict(os.environ, GIT_DIR=str(Path(tmp, 'missing.git'))):
                self.assertEqual({'app_commit': head, 'app_dirty': False}, review_startup.get_app_version(tmp))
            Path(tmp, 'a.txt').write_text('two')
            self.assertEqual({'app_commit': head, 'app_dirty': True}, review_startup.get_app_version(tmp))
            # An untracked file is not an edit to the app.
            Path(tmp, 'a.txt').write_text('one')
            Path(tmp, 'b.txt').write_text('new')
            self.assertIs(False, review_startup.get_app_version(tmp)['app_dirty'])
            subprocess.run(git + ['add', 'b.txt'], check=True, env=env)
            self.assertEqual({'app_commit': head, 'app_dirty': True}, review_startup.get_app_version(tmp))
            subprocess.run(git + ['commit', '-qm', 'second'], check=True, env=env)
            second = subprocess.run(git + ['rev-parse', 'HEAD'], check=True, env=env,
                                    capture_output=True, text=True).stdout.strip()
            self.assertNotEqual(head, second)
            self.assertEqual({'app_commit': second, 'app_dirty': False}, review_startup.get_app_version(tmp))
            subprocess.run(git + ['checkout', '-q', '--detach', head], check=True, env=env)
            self.assertEqual({'app_commit': head, 'app_dirty': False}, review_startup.get_app_version(tmp))
            # An app folder without its own .git must not report the enclosing repository.
            Path(tmp, 'app').mkdir()
            self.assertEqual('unknown', review_startup.get_app_version(Path(tmp, 'app'))['app_commit'])

    def test_git_status_preserves_commit_and_dirty_flag_with_non_utf8_names(self):
        # Use a real pipe so Popen decodes the bytes, including CRLF on Windows.
        real_popen = subprocess.Popen
        head = 'a' * 40
        oid = b'# branch.oid ' + head.encode('ascii')
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, '.git').mkdir()
            for output, expected in (
                (oid + b'\r\n# branch.head topic-\xff\r\n', {'app_commit': head, 'app_dirty': False}),
                (oid + b'\n# branch.head main\n1 .M tracked-\xfe\n', {'app_commit': head, 'app_dirty': True}),
                (b'# branch.head topic-\xff\n' + oid + b'\n1 M. staged\n', {'app_commit': head, 'app_dirty': True}),
                # A Unicode line separator in a name is not a Git record boundary.
                (oid + b'\n# branch.head topic-\xe2\x80\xa8part\n', {'app_commit': head, 'app_dirty': False}),
                # Ignoring a bad byte here would turn a malformed ID into a valid one.
                (oid + b'\xff\n', {'app_commit': 'unknown', 'app_dirty': None}),
            ):
                def fake_git(argv, output=output, **kwargs):
                    code = f"import os; os.write(2, b'warning-\\xff\\n'); os.write(1, {output!r})"
                    return real_popen([sys.executable, '-c', code], **kwargs)

                with self.subTest(output=output), patch('subprocess.Popen', side_effect=fake_git) as popen:
                    self.assertEqual(expected, review_startup.get_app_version(tmp))
                    popen.assert_called_once()
                    self.assertEqual(subprocess.DEVNULL, popen.call_args.kwargs['stderr'])
                    # A UTF-8 host would otherwise hide a fallback to the locale.
                    self.assertEqual('utf-8', popen.call_args.kwargs.get('encoding'))

    def test_one_fresh_git_status_per_call_even_across_roots(self):
        first = '0123456789abcdef' * 2 + '01234567'
        second = 'b' * 64
        unknown = {'app_commit': 'unknown', 'app_dirty': None}
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as other:
            Path(tmp, '.git').mkdir()
            Path(other, '.git').touch()  # Linked worktree
            with patch('subprocess.Popen') as popen:
                process = popen.return_value
                process.returncode = 0
                for root, output, expected in (
                    (tmp, f'# branch.oid {first}\n# branch.head main\n# branch.ab +1 -2\n\n# future field\n',
                     {'app_commit': first, 'app_dirty': False}),
                    (other, f'# branch.oid {second}\n# branch.head (detached)\n1 M. tracked\n',
                     {'app_commit': second, 'app_dirty': True}),
                    (tmp, f'# branch.oid {second}\n# branch.head main\nu UU conflict\n',
                     {'app_commit': second, 'app_dirty': True}),
                    # Porcelain v2 permits headers in any order.
                    (tmp, f'# branch.head main\n# branch.oid {first}\n',
                     {'app_commit': first, 'app_dirty': False}),
                    (tmp, '# branch.oid (initial)\n# branch.head main\n', unknown),
                    (tmp, '# branch.head main\n', unknown),
                    (tmp, f'# branch.oid {first}x\n', unknown),
                    (tmp, f'# branch.oid {first[:-1]}z\n', unknown),
                    (tmp, f'# branch.oid {first[:-1]}\n', unknown),
                    (tmp, f'# branch.oid {first}\n#not-a-header\n',
                     {'app_commit': first, 'app_dirty': True}),
                ):
                    with self.subTest(output=output):
                        popen.reset_mock()
                        process.communicate.return_value = (output, None)
                        self.assertEqual(expected, review_startup.get_app_version(root))
                        popen.assert_called_once()
                        self.assertEqual(
                            ('git', '--no-optional-locks', '-C', root, 'status', '--porcelain=v2',
                             '--branch', '--no-ahead-behind', '--untracked-files=no'),
                            popen.call_args.args[0],
                        )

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
        status = 'print("# branch.oid ' + 'a' * 40 + '")'
        cases = {
            'fails': lambda argv: 'raise SystemExit(128)',
            'hangs': lambda argv: 'import time; time.sleep(30)',
            # Closes its output before it exits, so the parent must wait for the exit.
            'exits_late': lambda argv: 'import os, time; os.close(1); os.close(2); time.sleep(0.3); raise SystemExit(1)',
            'partial_status': lambda argv: status + '; raise SystemExit(128)',
        }
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, '.git').mkdir()
            for name, get_code in cases.items():
                def fake_git(argv, **kwargs):
                    return real_popen([sys.executable, '-c', get_code(argv)], **kwargs)
                # time.sleep is patched as the review worker's tests patch it.
                with self.subTest(name), patch('subprocess.Popen', side_effect=fake_git), \
                     patch_family(REVIEW_STARTUP_FAMILY, 'GIT_TIMEOUT_SECONDS', 0.5), \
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



# Round 2 (#2729): per-chunk Step 1 decisions, Setup labels, run_end, and the
# leftovers from round 1. Synthetic text only.
UNPAIRED = ('\u201cWe walked for days.\n\n\u201cThen we stopped,\u201d Tom said.\n\n'
            'He was known as \u201cthe Butcher\u201d in the north. \u201cRun,\u201d Mara said.')
PAIRED = 'He was known as \u201cthe Butcher\u201d in the north. \u201cRun,\u201d Mara said.'
# Every quote keeps its default role, so the marks settle the chunk (#2735).
DEFAULT_ROLES = '\u201cWalk slowly,\u201d Kara said. \u201cStay close,\u201d Mara replied.'
# A closer that faces the wrong way: Auto cannot pair the marks (#2735).
WRONG_WAY = 'He said \u201cwait,\u201d and then \u201cstop.\u201c Mara nodded.'
NARRATION = 'The rain kept on through the night. Nobody in the house slept much at all.'


def get_block(log, title):
    lines = log.splitlines()
    start = lines.index('# ' + title) + 1
    return list(itertools.takewhile(lambda line: line.startswith('#   '), lines[start:]))


class Step1DecisionLogTests(unittest.TestCase):
    def test_each_chunk_logs_its_outcome_and_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = run_generation(tmp, text=UNPAIRED + '\n\n' + NARRATION, extra=('--chunk-size', '120'))
            summary = get_run_records(tmp, 'step1_summary')
        decisions = [line for line in log.splitlines() if line.startswith('Step 1 decision for chunk ')]
        # #2735: the multi-paragraph speech no longer switches Auto off, so
        # `the Butcher` is read as a name and the chunk goes to the model.
        self.assertEqual([
            'Step 1 decision for chunk 1 (of 2): sent to the model (reason: auto_quote_roles_disagree)',
            'Step 1 decision for chunk 2 (of 2): sent to the model (reason: no_quote_boundaries)'], decisions)
        self.assertEqual([{'chunks_total': 2, 'sent_to_model': 2, 'resolved_from_quote_marks': 0,
                           'held_by_cut_plan': 0, 'auto_skipped': 0, 'auto_unverified': 0,
                           'chunks_already_done': 0}],
                         [record['run'] for record in summary])
        self.assertEqual(['#   chunks_total=2 sent_to_model=2 resolved_from_quote_marks=0 held_by_cut_plan=0 '
                          'auto_skipped=0', '#   auto_unverified=0 chunks_already_done=0'],
                         get_block(log, 'Step 1 summary'))
        with tempfile.TemporaryDirectory() as tmp:
            log = run_generation(tmp, text=UNPAIRED + '\n\n' + NARRATION)
            summary = get_run_records(tmp, 'step1_summary')
        self.assertEqual([{'chunks_total': 1, 'sent_to_model': 1, 'resolved_from_quote_marks': 0,
                           'held_by_cut_plan': 0, 'auto_skipped': 0, 'auto_unverified': 0,
                           'chunks_already_done': 0}],
                         [record['run'] for record in summary])

    def test_summary_counts_auto_skips_and_unverified_chunks(self):
        """The two reasons Auto sets no roles each have their own count (#2735)."""
        with tempfile.TemporaryDirectory() as tmp:
            log = run_generation(tmp, text='\n\n'.join((NARRATION, DEFAULT_ROLES, WRONG_WAY)),
                                 extra=('--chunk-size', '80'))
            summary = get_run_records(tmp, 'step1_summary')
        decisions = [line for line in log.splitlines() if line.startswith('Step 1 decision for chunk ')]
        self.assertEqual([
            'Step 1 decision for chunk 1 (of 3): sent to the model (reason: no_quote_boundaries)',
            'Step 1 decision for chunk 2 (of 3): resolved from quote marks '
            '(reason: auto_quote_roles_skipped_no_auto_quote_spans)',
            'Step 1 decision for chunk 3 (of 3): sent to the model (reason: auto_quote_unverified)'], decisions)
        self.assertEqual([{'chunks_total': 3, 'sent_to_model': 2, 'resolved_from_quote_marks': 1,
                           'held_by_cut_plan': 0, 'auto_skipped': 1, 'auto_unverified': 1,
                           'chunks_already_done': 0}],
                         [record['run'] for record in summary])

    def test_summary_counts_a_held_chunk_apart(self):
        """A chunk the cut plan holds is neither sent nor resolved (#2743)."""
        hold = {'code': 'unresolved_source_cut', 'message': 'fixture hold'}
        real, real_plan = tp.get_admitted_segment_cut, tp.get_three_pass_planned_calls
        planned = []

        def plan(*args, **kwargs):
            # The CLI's own preflight refuses a held cut before the run starts.
            result = real_plan(*args, **kwargs)
            planned.append(True)
            return result

        text = '\n\n'.join((NARRATION, DEFAULT_ROLES, WRONG_WAY))
        # Chunk 3 goes to the model; chunk 2 is resolved from the quote marks.
        for held_index, sent, resolved in ((2, 1, 1), (1, 2, 0)):
            planned.clear()
            def held(records, index, **kwargs):
                if planned and index == held_index:
                    return hold
                return real(records, index, **kwargs)

            with self.subTest(held_chunk=held_index + 1), tempfile.TemporaryDirectory() as tmp, \
                    patch.object(tp, 'get_three_pass_planned_calls', side_effect=plan), \
                    patch_family(THREE_PASS_FAMILY, 'get_admitted_segment_cut', side_effect=held):
                log = run_generation(tmp, text=text, extra=('--chunk-size', '80'), expect_exit=True)
                summary = get_run_records(tmp, 'step1_summary')
                self.assertIn(f'Step 1 decision for chunk {held_index + 1} (of 3): held by the cut plan '
                              '(reason: unresolved_source_cut)', log)
                self.assertEqual([{'chunks_total': 3, 'sent_to_model': sent,
                                   'resolved_from_quote_marks': resolved,
                                   'held_by_cut_plan': 1, 'auto_skipped': 1, 'auto_unverified': 1,
                                   'chunks_already_done': 0}],
                                 [record['run'] for record in summary])

    def test_resumed_run_counts_the_chunks_it_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_generation(tmp, fail_attribution=True, text=PAIRED + '\n\n' + NARRATION,
                           extra=('--chunk-size', '120'))
            log = run_generation(tmp, text=PAIRED + '\n\n' + NARRATION, extra=('--chunk-size', '120'))
            first, resumed = [record['run'] for record in get_run_records(tmp, 'step1_summary')]
        self.assertEqual(0, first['chunks_already_done'])
        self.assertEqual(2, resumed['chunks_already_done'])
        self.assertEqual(0, first['auto_skipped'])
        self.assertNotIn('Step 1 decision', log)

    def test_preflight_sample_logs_decisions_but_writes_no_records(self):
        """Round 1 leftover 6 stays out of scope: preflight records nothing, not even a refusal."""
        with tempfile.TemporaryDirectory() as tmp:
            log = run_generation(tmp, extra=('--preflight',), expect_exit=True)
            self.assertIn('Step 1 decision for chunk 1 (of 1): sent to the model', log)
            self.assertEqual([], [record for stage in ('run_info', 'step1_summary')
                                  for record in get_run_records(tmp, stage)])
        with tempfile.TemporaryDirectory() as tmp:
            run_generation(tmp, extra=('--preflight', '--first-person-narrator', 'Zed'), expect_exit=True)
            self.assertEqual([], get_run_records(tmp))

    def test_decision_reason_names_the_auto_skip(self):
        from pass_quality import analyze_outer_quote_regions
        unpaired = analyze_outer_quote_regions(UNPAIRED, auto_quote_roles=tp.GROUNDED_AUTO_QUOTE_ROLES)
        paired = analyze_outer_quote_regions(PAIRED, auto_quote_roles=tp.GROUNDED_AUTO_QUOTE_ROLES)
        decide = tp.quote_regions_decision
        roles = {'auto_quote_roles': tp.GROUNDED_AUTO_QUOTE_ROLES}
        # #2735: the multi-paragraph speech keeps Auto on, so the issue's own
        # text now disagrees with the marks' split exactly as the short form does.
        self.assertEqual((None, None, 'auto_quote_roles_disagree'),
                         decide('auto', UNPAIRED, unpaired, with_reason=True, **roles))
        self.assertEqual((None, None), decide('auto', UNPAIRED, unpaired, **roles))
        self.assertEqual((None, None, 'auto_quote_roles_disagree'),
                         decide('auto', PAIRED, paired, with_reason=True, **roles))
        default = analyze_outer_quote_regions(DEFAULT_ROLES, auto_quote_roles=tp.GROUNDED_AUTO_QUOTE_ROLES)
        entries, resolution, reason = decide('auto', DEFAULT_ROLES, default, with_reason=True, **roles)
        self.assertEqual(('quote_presegmented', 'auto_quote_roles_skipped_no_auto_quote_spans'),
                         (resolution, reason))
        self.assertEqual((entries, resolution), decide('auto', DEFAULT_ROLES, default, **roles))
        wrong_way = analyze_outer_quote_regions(WRONG_WAY, auto_quote_roles=tp.GROUNDED_AUTO_QUOTE_ROLES)
        self.assertEqual((None, None, 'auto_quote_unverified'),
                         decide('auto', WRONG_WAY, wrong_way, with_reason=True, **roles))
        self.assertEqual('quote_presegmented_repaired',
                         decide('auto', WRONG_WAY, wrong_way, with_reason=True, auto_quote_roles=False)[1])
        self.assertEqual('segment_gate_passed',
                         decide('auto', UNPAIRED, unpaired, with_reason=True, auto_quote_roles=False)[2])
        self.assertEqual((None, None, 'llm_mode'), decide('llm', UNPAIRED, unpaired, with_reason=True))
        self.assertEqual((None, None, 'quote_gate_disabled'),
                         decide('auto', UNPAIRED, unpaired, False, with_reason=True))
        narration = analyze_outer_quote_regions(NARRATION, auto_quote_roles=tp.GROUNDED_AUTO_QUOTE_ROLES)
        self.assertEqual((None, None, 'no_quote_boundaries'),
                         decide('auto', NARRATION, narration, with_reason=True, **roles))
        self.assertEqual('no_quote_boundaries', decide('quotes', NARRATION, narration, with_reason=True)[2])


def get_ui_field_map():
    js = (build_frontend_js_dir() / 'app-core.js').read_text(encoding='utf-8')
    block = js[js.index('const generationControlFields = {'):]
    block = block[:block.index('};')]
    return dict(re.findall(r"'([a-z0-9-]+)': '([a-z0-9_]+)'", block))


def get_html_label(element_id):
    html = Path(tp.__file__).with_name('static').joinpath('index.html').read_text(encoding='utf-8')
    match = re.search(r'<label [^>]*for="' + re.escape(element_id) + r'"[^>]*>([^<]+)</label>', html)
    return re.sub(r'\s*\([^()]*\)$', '', match.group(1).strip())


REVIEW_SETUP_FIELDS = {'target_chars': ('review_target_chars', 'review-target-chars')}


class SetupLabelTests(unittest.TestCase):
    def test_labels_and_fields_match_the_setup_tab(self):
        fields = get_ui_field_map()
        for key, (field, element) in {**tp.GENERATION_SETUP_FIELDS, **REVIEW_SETUP_FIELDS}.items():
            with self.subTest(key):
                self.assertEqual(field, fields[element])
                self.assertEqual(get_html_label(element), review_startup.get_setup_label(element))

    def test_review_header_uses_the_same_label_map(self):
        import review_script
        source = Path(review_script.__file__).read_text(encoding='utf-8')
        for field, element in REVIEW_SETUP_FIELDS.values():
            self.assertIn(f"('{field}', '{element}')", source)

    def test_sources_follow_the_resolver(self):
        """A model profile value is reported as the source only when it is the value used."""
        setup = {'quote_mode': 'llm', 'chunk_size': 1111, 'pass1_format': 'ordinary',
                 'attribute_batch_size': 11, 'attribute_target_chars': 1100,
                 'attribute_context_chars': 1200, 'instruct_target_chars': 1300,
                 'instruct_context_chars': 1400, 'delivery_direction': 'gaps'}
        profile = {'quote_mode': 'quotes', 'chunk_size': 2222, 'pass1_format': 'compact',
                   'attribute_batch_size': 22, 'attribute_target_chars': 2100,
                   'attribute_context_chars': 2200, 'instruct_target_chars': 2300,
                   'instruct_context_chars': 2400, 'delivery_direction': 'directed'}
        resolved_key = {'quote_mode': 'segmentation'}
        for key, (field, _) in tp.GENERATION_SETUP_FIELDS.items():
            with self.subTest(key):
                profile_key = tp.MODEL_PROFILE_SETTINGS.get(key, resolved_key.get(key, key))
                model_profile = {profile_key: profile[key]}
                config = {'llm_mode': 'local', 'llm_local': {'model_name': 'fixture-model'},
                          'generation': {field: setup[key],
                                         'three_pass_model_profiles': {'fixture-model': model_profile}}}
                with patch_family(THREE_PASS_FAMILY, 'load_default_model_profiles', return_value={}):
                    settings = tp.resolve_three_pass_generation_settings(config)
                source = tp.get_generation_setting_sources(settings['model_profile'], {})[key + '_source']
                used = settings[resolved_key.get(key, key)]
                self.assertIn(used, (setup[key], profile[key]))
                self.assertEqual('model_profile' if used == profile[key] else 'setup', source)
                self.assertEqual('command_line',
                                 tp.get_generation_setting_sources(model_profile, {key: 1})[key + '_source'])

    def test_header_names_each_setting_under_its_label_and_source(self):
        config = json.loads(json.dumps(CONFIG))
        config['generation']['three_pass_model_profiles'] = {
            CONFIG['llm_remote']['model_name']: {'chunk_size': 1500}}
        config['generation']['three_pass_instruct_target_chars'] = 4000
        with tempfile.TemporaryDirectory() as tmp:
            log = run_generation(tmp, config=config)
            record = get_run_records(tmp)[0]['run']
        lines = log.splitlines()
        self.assertIn('#   Step 1: text per request (three_pass_chunk_size) = 1500 [model_profile]', lines)
        self.assertIn('#   Step 3: text per request (three_pass_instruct_target_chars) = 4000 [setup]', lines)
        self.assertIn('#   Step 1: dialogue detection (three_pass_segmentation) = auto [setup]', lines)
        self.assertEqual(('model_profile', 'setup'),
                         (record['chunk_size_source'], record['instruct_target_chars_source']))
        self.assertEqual(len(tp.GENERATION_SETUP_FIELDS), len(get_block(log, 'Setup fields (Setup-tab label '
                                                                         '(config field) = value [source])')))

    def test_review_header_labels_its_text_per_request(self):
        from tests.test_review_checkpoint_disposition import make_book, run_review
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': tmp}):
            root = Path(tmp)
            lines = run_review(root, make_book(root), [True] * 4, ctx=0)['lines']
        self.assertIn('#   Review: text per request (review_target_chars) = 1 [setup]', lines)


class RunEndTests(unittest.TestCase):
    def run_single(self, task, rc=0, *, cancel=False, lines=()):
        import core
        state = {'running': False, 'logs': [], 'cancel': cancel, 'pid': None, 'process': None,
                 'start_time': None, **({'status': 'idle'} if task == 'review' else {})}

        def stream(command, cwd, actual_state, **kwargs):
            actual_state['logs'].extend(lines)
            with open(kwargs['log_file'], 'a', encoding='utf-8') as handle:
                handle.write('worker output\n')
            return rc, list(lines)

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': tmp}))
            stack.enter_context(patch.dict(core.process_state, {task: state}))
            stack.enter_context(patch.object(core, 'API_LOG_DIR', tmp))
            stack.enter_context(patch.object(core, 'REPORTS_DIR', str(Path(tmp, 'reports'))))
            stack.enter_context(patch.object(core, '_stream_subprocess_to_logs', side_effect=stream))
            stack.enter_context(patch.object(core, '_llm_summarize_report', side_effect=AssertionError))
            core.run_process([sys.executable, '-u', '/srv/tester/app/three_pass_generate.py',
                              '/srv/tester/books/source.txt', '--first-person-narrator', NAME,
                              '--chunk-size', '3000', '--base-url', 'https://llm.private-host.example/v1'],
                             task)
            log = Path(tmp, f'{task}-latest.log').read_text(encoding='utf-8').splitlines()
            records = [record['run'] for record in get_run_records(tmp, 'run_end')]
        return log, records

    def assert_run_end(self, log, records, task, status):
        self.assertEqual(1, len(records))
        self.assertEqual((task, status), (records[0]['task'], records[0]['status']))
        self.assertIsInstance(records[0]['elapsed_seconds'], float)
        self.assertEqual(f"# run_end task={task} status={status} elapsed_seconds={records[0]['elapsed_seconds']}",
                         log[-1])
        self.assertEqual(1, sum(line.startswith('# run_end') for line in log))

    def test_single_runs_end_with_their_status(self):
        cases = [('script', {}, 'finished'), ('script', {'rc': 1}, 'failed'),
                 ('script', {'rc': -15, 'cancel': True}, 'cancelled'),
                 ('review', {'lines': ['Review complete: 2 -> 2 entries']}, 'finished'),
                 ('review', {'lines': ['Batches failed: 1']}, 'waiting'),
                 ('review', {'rc': 2}, 'failed')]
        for task, options, status in cases:
            with self.subTest(task=task, status=status):
                log, records = self.run_single(task, **options)
                self.assert_run_end(log, records, task, status)

    def test_task_log_command_line_names_no_path_url_or_name(self):
        log, _ = self.run_single('script')
        self.assertEqual('# <redacted> -u three_pass_generate.py <redacted> --first-person-narrator <redacted> '
                         '--chunk-size 3000 --base-url <redacted>', log[1])
        self.assertIsNone(FORBIDDEN.search(log[1]), log[1])

    def run_batch(self, task, statuses=(), *, cancel=False, error=None):
        import core
        state = {'running': True, 'logs': [], 'cancel': cancel, 'tasks': [], 'process': None, 'pid': None}

        def callback():
            core._init_task_log(task)
            state['tasks'] = [{'status': status} for status in statuses]
            if error is not None:
                raise error

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': tmp}))
            stack.enter_context(patch.dict(core.process_state, {task: state}))
            stack.enter_context(patch.object(core, 'API_LOG_DIR', tmp))
            stack.enter_context(patch.object(core, 'RUN_HISTORY_DIR', str(Path(tmp, 'runs'))))
            if error is not None:
                stack.enter_context(patch.object(core, 'record_failure'))
            core._run_claimed_background_task(task, callback)
            log = Path(tmp, f'{task}-latest.log').read_text(encoding='utf-8').splitlines()
            records = [record['run'] for record in get_run_records(tmp, 'run_end')]
        return log, records

    def test_batch_runs_end_with_their_status(self):
        cases = [('batch_script', {'statuses': ('done', 'skipped')}, 'finished'),
                 ('batch_review', {'statuses': ('done', 'incomplete')}, 'waiting'),
                 ('batch_review', {'statuses': ('done', 'failed', 'incomplete')}, 'failed'),
                 ('batch_script', {'statuses': ('done', 'cancelled'), 'cancel': True}, 'cancelled'),
                 ('batch_script', {'error': RuntimeError('fixture')}, 'failed')]
        for task, options, status in cases:
            with self.subTest(task=task, status=status):
                log, records = self.run_batch(task, **options)
                self.assert_run_end(log, records, task, status)

    def test_other_tasks_write_no_run_end(self):
        import core
        log, records = self.run_batch('voicelab', ('done',))
        self.assertEqual([], records)
        self.assertFalse(any(line.startswith('# run_end') for line in log))
        self.assertNotIn('lora_training', core.RUN_END_TASKS + core.BATCH_RUN_END_TASKS)

    def test_batch_refused_before_its_log_leaves_the_previous_log_alone(self):
        """#2743: the refused batch never started a log, so the file on disk is the last run's."""
        import core
        previous = ['# batch_script log - previous run',
                    '# run_end task=batch_script status=finished elapsed_seconds=1.0']
        state = {'running': True, 'logs': [], 'cancel': False, 'tasks': [], 'process': None, 'pid': None}

        def refused():
            raise TimeoutError('book state busy')

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': tmp}))
            stack.enter_context(patch.dict(core.process_state, {'batch_script': state}))
            stack.enter_context(patch.object(core, 'API_LOG_DIR', tmp))
            stack.enter_context(patch.object(core, 'RUN_HISTORY_DIR', str(Path(tmp, 'runs'))))
            stack.enter_context(patch.object(core, 'record_failure'))
            path = Path(tmp, 'batch_script-latest.log')
            path.write_text('\n'.join(previous) + '\n', encoding='utf-8')
            core._run_claimed_background_task('batch_script', refused)
            self.assertEqual(previous, path.read_text(encoding='utf-8').splitlines())
            records = [record['run'] for record in get_run_records(tmp, 'run_end')]
        self.assertEqual([('batch_script', 'failed')], [(r['task'], r['status']) for r in records])
        self.assertIs(False, state['running'])

    def test_failed_batch_log_write_keeps_run_end_out_of_the_previous_log(self):
        import core
        task = 'batch_review'
        state = {'running': True, 'logs': [], 'cancel': False, 'tasks': []}

        def start_log():
            with patch.object(core, 'open', create=True) as log:
                log.return_value.__enter__.return_value.write.side_effect = OSError('disk full')
                core._init_task_log(task)

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': tmp}))
            stack.enter_context(patch.dict(core.process_state, {task: state}))
            stack.enter_context(patch.object(core, 'API_LOG_DIR', tmp))
            stack.enter_context(patch.object(core, 'RUN_HISTORY_DIR', str(Path(tmp, 'runs'))))
            failure = stack.enter_context(patch.object(core, 'record_failure'))
            path = Path(tmp, 'batch_review-latest.log')
            path.write_bytes(b'previous run')
            core._run_claimed_background_task(task, start_log)
            self.assertEqual('task_log_create_failed', failure.call_args.args[0])
            self.assertEqual(b'previous run', path.read_bytes())
            self.assertEqual([task], [r['run']['task'] for r in get_run_records(tmp, 'run_end')])

    def test_run_end_failure_still_releases_the_task(self):
        """#2743: run_end runs ahead of the cleanup, so its failure must not escape."""
        import core
        for task in ('batch_script', 'script'):
            error = RuntimeError('diagnostics sink')
            with self.subTest(task=task), patch.object(core, 'record_failure') as failure, \
                    patch.object(review_startup, 'record_run_event', side_effect=error):
                # Either helper raises if the failure escapes the task's cleanup.
                log, records = (self.run_single(task) if task == 'script'
                                else self.run_batch(task, ('done',)))
                failure.assert_called_once()
                self.assertEqual(('task_run_end_failed', error), failure.call_args.args)
                self.assertEqual(task, failure.call_args.kwargs['task'])
                self.assertEqual([], records)
                self.assertFalse(any(line.startswith('# run_end') for line in log))

    def test_quiet_worker_flush_failure_warns_and_stops_writing(self):
        """#2743: a failed idle flush closes the file and warns, as a failed write does."""
        import builtins
        import core
        child = [sys.executable, '-u', '-c',
                 "import time\nprint('line A', flush=True)\ntime.sleep(1.0)\nprint('line B', flush=True)"]
        state = {'running': True, 'logs': ['older line'], 'cancel': False}
        handles = []

        class FullDisk:
            def __init__(self):
                self.written, self.closed = [], 0
                handles.append(self)

            def write(self, text):
                self.written.append(text)

            def flush(self):
                raise OSError(28, 'No space left on device')

            def close(self):
                self.closed += 1
                self.tail = list(state['logs'])

        with tempfile.TemporaryDirectory() as tmp, patch.dict(core.process_state, {'flush_fail': state}):
            log = str(Path(tmp, 'probe-latest.log'))
            real_open = builtins.open

            def fake_open(path, *args, **kwargs):
                return FullDisk() if str(path) == log else real_open(path, *args, **kwargs)

            with patch.object(core, 'open', fake_open, create=True), patch.object(core, 'record_failure'), \
                    patch.object(core, 'time', wraps=time) as clock:
                # Even a slow process launch must leave the first line for the idle flush.
                clock.time.return_value = 0
                core._stream_subprocess_to_logs(child, tmp, state, log_file=log, max_logs=2)
        warnings = [line for line in state['logs'] if line.startswith('WARNING: Log file write failed')]
        self.assertEqual(['WARNING: Log file write failed (OSError). Subsequent logs will only appear in memory.'],
                         warnings)
        self.assertEqual(['line A\n'], handles[0].written)
        self.assertEqual(1, handles[0].closed)
        self.assertEqual(['line A', *warnings], handles[0].tail)
        self.assertEqual([*warnings, 'line B'], state['logs'])

    def test_quiet_worker_lines_reach_the_file(self):
        """#2736: lines printed before the worker goes quiet are on disk while it waits."""
        import core
        child = [sys.executable, '-u', '-c',
                 "import os,sys,time\nprint('line A', flush=True)\ntime.sleep(1.5)\n"
                 "print('line B', flush=True)\nprint('line C', flush=True)\nprint('line D', flush=True)\n"
                 "end=time.monotonic()+200\n"
                 "while not os.path.exists(sys.argv[1]) and time.monotonic()<end: time.sleep(.05)\nprint('line E', flush=True)"]
        state = {'running': True, 'logs': [], 'cancel': False}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(core.process_state, {'flush_probe': state}):
            log = Path(tmp, 'probe-latest.log')
            go_on = Path(tmp, 'go-on')
            child.append(str(go_on))
            log.write_text('# header\n', encoding='utf-8')
            worker = threading.Thread(target=core._stream_subprocess_to_logs, args=(child, tmp, state),
                                      kwargs={'log_file': str(log)}, daemon=True)
            worker.start()
            deadline = time.monotonic() + HANG_SECONDS
            while 'line D' not in state['logs'] and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertIn('line D', state['logs'])
            # The worker prints line E only after go_on exists, so a line D in the
            # file was written while the worker was quiet.
            deadline = time.monotonic() + 30
            while 'line D' not in log.read_text(encoding='utf-8') and time.monotonic() < deadline:
                time.sleep(0.05)
            waiting = log.read_text(encoding='utf-8').splitlines()
            go_on.touch()
            worker.join(HANG_SECONDS)
            self.assertFalse(worker.is_alive(), 'the worker did not finish')
            finished = log.read_text(encoding='utf-8').splitlines()
        self.assertEqual(['# header', 'line A', 'line B', 'line C', 'line D'], waiting)
        self.assertEqual(waiting + ['line E'], finished)


class RedactedLogLineTests(unittest.TestCase):
    def test_generation_settings_line_names_the_model_file_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = run_generation(tmp)
        line = next(line for line in log.splitlines() if line.startswith('Three-pass generation:'))
        self.assertIn('model=Private-Model-Q4.gguf,', line)
        self.assertIsNone(FORBIDDEN.search(line), line)

    def test_review_connection_lines_name_no_endpoint_or_model_path(self):
        from tests import test_review_checkpoint_disposition as fixture
        hostile = {'base_url': CONFIG['llm_remote']['base_url'], 'model_name': CONFIG['llm_remote']['model_name']}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': tmp}), \
                patch.dict(fixture.CONFIG['llm_remote'], hostile):
            root = Path(tmp)
            lines = fixture.run_review(root, fixture.make_book(root), [True] * 4, ctx=0)['lines']
        self.assertIn('Connecting to: remote endpoint (address not logged)', lines)
        self.assertIn('Using model: Private-Model-Q4.gguf', lines)
        for line in lines:
            if line.startswith(('Connecting to:', 'Using model:')):
                self.assertIsNone(FORBIDDEN.search(line), line)

    def test_command_line_keeps_flags_numbers_and_ids(self):
        get = review_startup.get_safe_command_line
        run_id = 'ab' * 16
        self.assertEqual(f'<redacted> -u review_script.py --context-window 0 --active-run-id {run_id} '
                         '--ratio 0.5 <redacted> <redacted> <redacted>',
                         get(['C:\\Python\\python.exe', '-u', 'C:\\app\\review_script.py', '--context-window', 0,
                              '--active-run-id', run_id, '--ratio', '0.5', SECRET, 'book.txt',
                              'http://10.1.2.3:1234/v1']))

    def test_command_line_drops_the_source_digest(self):
        """A source digest identifies the book file; other digests stay (#2743)."""
        get = review_startup.get_safe_command_line
        digest, spec = 'cd' * 32, 'ef' * 32
        self.assertEqual(f'three_pass_generate.py --active-source-sha256 <redacted> --run-spec-digest {spec} '
                         '--source-sha256 <redacted> --chunk-size 3000',
                         get(['three_pass_generate.py', '--active-source-sha256', digest, '--run-spec-digest', spec,
                              '--source-sha256', digest, '--chunk-size', 3000]))


class RetryIntentTests(unittest.TestCase):
    def test_retry_of_a_failed_run_is_recovered(self):
        for intent, expected in (('retry', 'recovered'), ('generate', 'resumed')):
            with self.subTest(intent), tempfile.TemporaryDirectory() as tmp:
                self.assertIn('fixture interruption', run_generation(
                    tmp, fail_attribution=True, extra=('--segmentation', 'llm')))
                run_generation(tmp, extra=('--segmentation', 'llm', '--run-intent', intent))
                self.assertEqual(['fresh', expected],
                                 [record['run']['resume'] for record in get_run_records(tmp)])

    def test_fresh_run_stays_fresh_under_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_generation(tmp, extra=('--run-intent', 'retry'))
            self.assertEqual(['fresh'], [record['run']['resume'] for record in get_run_records(tmp)])

    def test_router_passes_retry_and_not_generate(self):
        from fastapi import BackgroundTasks
        from routers import script
        from tests import test_script_recovery_transaction as transactions
        from book_state_transaction import get_book_operation_token
        case = transactions.StartOverAdmissionTests()
        with case.fixture() as (root, source, checkpoint, manifest, state):
            data = json.loads(state.read_text())
            data.pop('script_generation_selection', None)
            state.write_text(json.dumps(data))
            tasks = BackgroundTasks()
            with patch_family(SCRIPT_ROUTER_FAMILY, 'get_script_recovery_manifest', return_value={'status': 'failed'}):
                confirmation = script.GenerateScriptRequest(
                    legacy_checkpoint_token=script.get_script_recovery_token(
                        script.get_current_generation_checkpoint()),
                    legacy_book_token=get_book_operation_token(str(root)))
                script.start_script_generation(tasks, str(source), confirmation, require_recovery=True)
            retry = tasks.tasks[0].args[2].args[0]
            for task, claim in list(transactions.core._task_claims.items()):
                transactions.core.release_gpu_task_claim(task, claim['id'])
            commands = []
            with patch_family(SCRIPT_ROUTER_FAMILY, 'run_process', side_effect=lambda command, task: commands.append(command)):
                script.start_script_generation(BackgroundTasks(), str(source),
                                               script.GenerateScriptRequest(start_over=True))
                for worker in case.start_over_workers.values():
                    worker.join(15)
        self.assertEqual('retry', retry[retry.index('--run-intent') + 1])
        self.assertEqual(1, len(commands))
        self.assertNotIn('--run-intent', commands[0])


class RefusalRecordTests(unittest.TestCase):
    def test_refusal_before_the_checkpoint_decision_is_recorded(self):
        def refuse(chars, params=None):
            if params is not None:  # inside run_three_pass, before its checkpoint decision
                raise RuntimeError('fixture refusal')
        with tempfile.TemporaryDirectory() as tmp, patch_family(THREE_PASS_FAMILY, 'validate_instruct_context_chars',
                                                               side_effect=refuse):
            log = run_generation(tmp, expect_exit=True)
            records = [record['run'] for record in get_run_records(tmp)]
        self.assertIn('Error: fixture refusal', log)
        self.assertEqual(1, len(records))
        record = records[0]
        self.assertEqual(('script', 'unknown', 'RuntimeError', 1),
                         (record['task'], record['resume'], record['refusal'], record['exit_code']))
        self.assertEqual(('remote', 'Private-Model-Q4.gguf'), (record['provider_mode'], record['model']))
        self.assertEqual(record, get_header_blocks(log)[0])
        self.assertIsNone(FORBIDDEN.search(json.dumps(record)))

    def test_message_refusals_record_a_reason_code_and_exit_1(self):
        """A refusal with a message exits 1; its code, not its text, tells it apart (#2743)."""
        for extra, reason in ((('--attribute-context-chars', '-1'), 'invalid_attribute_batch'),
                              (('--segmentation', 'quotes', '--relocate-source-cuts'), 'quote_coverage_refused')):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                log = run_generation(tmp, extra=extra, expect_exit=True)
                records = [record['run'] for record in get_run_records(tmp)]
                self.assertEqual([('script', 'unknown', reason, 1)],
                                 [(r['task'], r['resume'], r['refusal'], r['exit_code']) for r in records])
                self.assertEqual(records[0], get_header_blocks(log)[0])
                self.assertIsNone(FORBIDDEN.search(json.dumps(records[0])))

    def test_message_exits_resolve_to_the_status_the_process_returns(self):
        self.assertEqual([0, 0, 3, 1], [review_startup.get_exit_code(SystemExit(code))
                                         for code in (None, 0, 3, 'refused')])
        for flag in (True, False):
            status = review_startup.get_exit_code(SystemExit(flag))
            self.assertIs(type(status), int)
            self.assertEqual(int(flag), status)

    def test_pickled_refusal_keeps_the_reason_and_exit_message(self):
        refusal = review_startup.RunRefusal('saved_layout_unreadable', 'Cannot read layout.json')
        refusal = pickle.loads(pickle.dumps(refusal))
        self.assertEqual(('Cannot read layout.json',), refusal.args)
        self.assertEqual(('saved_layout_unreadable', 1, 'Cannot read layout.json'),
                         (review_startup.get_refusal_code(refusal), review_startup.get_exit_code(refusal),
                          str(refusal)))

    def test_generation_main_raises_no_bare_message_exit(self):
        """Every message refusal in the generation worker carries a reason code."""
        import ast
        import inspect
        import textwrap
        tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(tp.main))))
        bare = [node.lineno for node in ast.walk(tree)
                if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                and isinstance(node.exc.func, ast.Name) and node.exc.func.id == 'SystemExit']
        self.assertEqual([], bare)
        self.assertGreaterEqual(sum(isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                                    and getattr(node.exc.func, 'id', None) == 'RunRefusal'
                                    for node in ast.walk(tree)), 12)

    def test_refusal_before_the_config_loads_names_no_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_generation(tmp, extra=('--first-person-narrator', 'Zed'), expect_exit=True)
            records = [record['run'] for record in get_run_records(tmp)]
        self.assertEqual([('script', 'unknown', 'SystemExit', 2, None, None)],
                         [(r['task'], r['resume'], r['refusal'], r['exit_code'], r['provider_mode'], r['model'])
                          for r in records])

    def test_review_refusal_is_recorded_once(self):
        from tests.test_review_checkpoint_disposition import make_book, run_review
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': tmp}):
            root = Path(tmp)
            make_book(root)
            with self.assertRaises(SystemExit):
                run_review(root, root / 'scripts' / 'missing.json', [True] * 4)
            records = [record['run'] for record in get_run_records(tmp)]
        self.assertEqual([('batch_review', 'unknown', 'SystemExit')],
                         [(r['task'], r['resume'], r['refusal']) for r in records])

    def test_completed_runs_and_clean_exits_add_no_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_generation(tmp)
            run_generation(tmp, fail_attribution=True, extra=('--segmentation', 'llm'))
            self.assertEqual(['fresh', 'fresh'], [record['run']['resume'] for record in get_run_records(tmp)])

        @review_startup.record_run_refusal
        def clean_exit():
            review_startup.bind_run_context('script')
            raise SystemExit(0)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': tmp}):
            with self.assertRaises(SystemExit):
                clean_exit()
            self.assertEqual([], get_run_records(tmp))


if __name__ == '__main__':
    unittest.main()
