"""Task logs name no directory and quote no book text (#2744).

Testers post whole task logs publicly. #2729 made the run records safe; these
tests cover the older lines that still printed absolute paths, OS error text
and source lines. The end-to-end cases run a synthetic three-pass job and a
review job through core.run_process into a data directory whose path holds a
marker, on a book holding a marker sentence, and read every produced log.
Fixtures are synthetic text only (Rule 27).
"""
import errno
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import generate_script
import cliff_review_checkpoint
import review_script as review
import cliff_review_source_order
import cliff_speaker_dedupe
from tests.refactor_patch_helpers import patch_family
import three_pass_generate as tp
from review_startup import get_path_free_traceback, get_safe_error, get_safe_file_name, get_safe_load_error
from validation_reporting import format_validation_findings, get_text_fingerprint
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.three_pass_family import THREE_PASS_FAMILY
import badigadi_llm
import badigadi_artifacts

DIR_MARK = 'PrivDirMarkerQ7'
SENTENCE = 'Zephyrine marmalade drifted over the cobalt harbour'
# A pronoun keeps the marker line in Pass 2 so the bad speaker triggers a log entry.
BOOK = ('Quill Varnaby stood by the gate. Quill Varnaby waited.\n\n'
        f'"{SENTENCE}," he said.\n\n'
        'The gulls circled once and the bell rang twice across the water.\n')
SEGMENT_ROWS = [
    {'type': 'NARRATOR', 'text': 'Quill Varnaby stood by the gate. Quill Varnaby waited.'},
    {'type': 'SPOKEN', 'text': f'"{SENTENCE},"'},
    {'type': 'NARRATOR', 'text': 'he said.'},
    {'type': 'NARRATOR', 'text': 'The gulls circled once and the bell rang twice across the water.'},
]
CONFIG = {'llm_mode': 'local', 'llm_local': {'model_name': 'fixture', 'base_url': 'http://127.0.0.1:9/v1'},
          'generation': {'max_tokens': 4096}}


def make_root(tmp):
    root = Path(tmp, DIR_MARK)
    root.mkdir()
    return root


def assert_private_free(case, text, root):
    """No directory of the data root and no word of the marker sentence."""
    case.assertNotIn(DIR_MARK, text)
    case.assertNotIn(str(root.parent), text)
    for word in ('zephyrine', 'marmalade', 'cobalt'):
        case.assertNotIn(word, text.casefold())


def scripted_client():
    """One bad answer per pass, then good ones: Step 1 drops the quoted line,
    Step 2 names a speaker the book never writes."""
    calls = {'segment': 0, 'attribute': 0}

    def create(**kw):
        messages = kw.get('messages', [])
        system = messages[0]['content'] if messages else ''
        user = messages[-1]['content'] if messages else ''
        batch = re.search(r'\[\{"n".*\}\]', user, re.S)
        rows = json.loads(batch.group(0)) if batch else []
        spoken = {int(n) for n in re.findall(r'\|(\d+)\|"', user)}
        listed = spoken | {int(n) for n in re.findall(r'(?m)^\[(\d+)\] ', user)}
        if 'instruct' in system.lower() and rows and 'speaker' in rows[0]:
            payload = [{'n': row['n'], 'instruct': 'Neutral, even.'} for row in rows]
        elif listed:
            calls['attribute'] += 1
            name = 'ISAAC' if calls['attribute'] == 1 else 'QUILL VARNABY'
            payload = [{'n': n, 'speaker': name if n in spoken else 'NARRATOR'} for n in sorted(listed)]
        else:
            calls['segment'] += 1
            payload = [row for index, row in enumerate(SEGMENT_ROWS)
                       if calls['segment'] > 1 or index != 1]
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(payload)), finish_reason='stop')], usage=None)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


REPLAY = 'import sys; sys.stdout.write(open(sys.argv[1], encoding="utf-8").read()); sys.exit(int(sys.argv[2]))'


def run_task(task, root, command, worker):
    """core.run_process with the worker run in this process; return every log it produced.

    The worker's output is replayed by a child process through core's real
    stream-to-log path, so the task-log file and live log are the ones users post.
    """
    import core
    state = {'running': False, 'logs': [], 'cancel': False, 'pid': None, 'process': None,
             'start_time': None, **({'status': 'idle'} if task == 'review' else {})}
    logs = root / 'logs' / 'api'
    logs.mkdir(parents=True, exist_ok=True)
    real_stream = core._stream_subprocess_to_logs

    def stream(_command, cwd, actual_state, **kwargs):
        out = io.StringIO()
        code = 0
        with redirect_stdout(out), redirect_stderr(out):
            try:
                worker()
            except SystemExit as exit_:
                code = exit_.code or 0
        replay = root / 'worker_output.txt'
        replay.write_text(out.getvalue(), encoding='utf-8')
        return real_stream([sys.executable, '-c', REPLAY, str(replay), str(code)], cwd, actual_state, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}))
        stack.enter_context(patch.dict(core.process_state, {task: state}))
        stack.enter_context(patch.object(core, 'API_LOG_DIR', str(logs)))
        stack.enter_context(patch.object(core, 'ROOT_DIR', str(root)))
        stack.enter_context(patch.object(core, 'REPORTS_DIR', str(root / 'reports')))
        stack.enter_context(patch.object(core, '_stream_subprocess_to_logs', side_effect=stream))
        stack.enter_context(patch.object(core, '_llm_summarize_report', side_effect=AssertionError))
        # The raw request/response log is a local debug file, not a task log.
        stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', side_effect=lambda name: str(root / 'debug' / name)))
        (root / 'debug').mkdir(exist_ok=True)
        core.run_process(command, task)
    files = sorted(path for path in (root / 'logs').rglob('*') if path.is_file())
    return '\n'.join([path.read_text(encoding='utf-8') for path in files] + state['logs'])


def run_three_pass(root, *, extra=(), client=None):
    """The generation worker's own output (its task-log lines), run in process."""
    source = root / 'book.txt'
    if not source.exists():
        source.write_text(BOOK, encoding='utf-8')
    argv = ['three_pass_generate.py', str(source), '--output', str(root / 'out.json'), *extra]
    out = io.StringIO()
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}))
        stack.enter_context(patch.object(tp.sys, 'argv', argv))
        stack.enter_context(patch.object(tp, 'load_app_config', return_value=CONFIG))
        stack.enter_context(patch.object(tp, 'ensure_ideal_settings',
                                         return_value=(None, {'context_length': 32768}, 'fixture')))
        stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', side_effect=lambda name: str(root / name)))
        stack.enter_context(redirect_stdout(out))
        stack.enter_context(redirect_stderr(out))
        try:
            tp.main(client_factory=lambda *_a: client or scripted_client())
        except SystemExit as exit_:
            out.write(f'[exit {exit_.code}]\n')
    return out.getvalue()


def make_review_book(root):
    scripts = root / 'scripts'
    scripts.mkdir(exist_ok=True)
    path = scripts / 'book.json'
    path.write_text(json.dumps([
        {'speaker': 'QUILL', 'text': f'{SENTENCE}.', 'instruct': '', 'type': 'SPOKEN', 'uid': 'a'},
        {'speaker': 'NARRATOR', 'text': 'The bell rang twice.', 'instruct': '', 'type': 'NARRATOR', 'uid': 'b'},
        {'speaker': 'NARRATOR', 'text': 'The gulls circled once.', 'instruct': '', 'type': 'NARRATOR',
         'uid': 'c'}], indent=4))
    return path


class EndToEndTaskLogTests(unittest.TestCase):
    def test_three_pass_task_log_names_no_directory_or_book_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            cast = root / 'cast.json'
            cast.write_text(json.dumps([{'name': 'Quill Varnaby', 'aliases': []}]), encoding='utf-8')
            extra = ['--segmentation', 'llm', '--cast-file', str(cast)]
            command = ['python', '-u', str(Path(tp.__file__)), str(root / 'book.txt'),
                       '--output', str(root / 'out.json'), *extra]
            text = run_task('script', root, command, lambda: print(run_three_pass(root, extra=extra)))
            # The run reached every line this test is about (Rule 21).
            for line in ('Cast list: 1 characters from cast.json', 'SEGMENT failed quality validation',
                         'the passage at word', 'Rejected by rule=', 'source line sha256:',
                         'Wrote 4 entries to out.json', '# run_end task=script status=finished'):
                self.assertIn(line, text)
            assert_private_free(self, text, root)

    def test_review_task_log_names_no_directory_or_book_text(self):
        from tests.test_review_checkpoint_disposition import run_review
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            path = make_review_book(root)
            command = ['python', '-u', 'review_script.py', '--input', str(path), '--output', str(path)]

            def worker():
                with patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}):
                    print('\n'.join(run_review(root, path, [True] * 4, ctx=0)['lines']))

            text = run_task('review', root, command, worker)
            self.assertIn('Output saved to: book.json', text)
            assert_private_free(self, text, root)
            # The local report still gets the diff preview the log no longer carries.
            report, = (root / 'reports').glob('review_*.md')
            self.assertIn('ACCEPTED1', report.read_text(encoding='utf-8'))


class ThreePassLineTests(unittest.TestCase):
    def test_wrote_line_names_the_output_file_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            log = run_three_pass(root)
        self.assertIn('Wrote 3 entries to out.json\n', log)
        assert_private_free(self, log, root)

    def test_refusing_publication_names_the_partial_file_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            with patch.object(tp, 'get_three_pass_publication_blocker', return_value='fixture blocker'):
                log = run_three_pass(root)
        self.assertIn('Refusing publication: fixture blocker; wrote 3 entries to out.json.partial.json\n', log)
        assert_private_free(self, log, root)

    def test_cast_list_line_names_the_cast_file_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            cast = root / 'cast.json'
            cast.write_text(json.dumps([{'name': 'Quill Varnaby', 'aliases': []}]), encoding='utf-8')
            log = run_three_pass(root, extra=['--cast-file', str(cast)])
        self.assertRegex(log, r'Cast list: 1 characters from cast\.json \(sha256 [0-9a-f]{12}\)')
        assert_private_free(self, log, root)

    def test_unreadable_or_invalid_cast_file_names_no_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            bad = root / 'bad_cast.json'
            bad.write_text('{"cast": 7}', encoding='utf-8')
            missing = run_three_pass(root, extra=['--cast-file', str(root / 'missing.json')])
            invalid = run_three_pass(root, extra=['--cast-file', str(bad)])
        self.assertIn('--cast-file: FileNotFoundError (No such file or directory)', missing)
        self.assertIn('--cast-file: cast file bad_cast.json: ', invalid)
        for log in (missing, invalid):
            assert_private_free(self, log, root)

    def test_a_cast_validation_error_naming_a_path_names_the_file_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            cast = root / 'cast.json'
            cast.write_text('[]', encoding='utf-8')
            error = ValueError(f'cast file {cast}: names must be strings')
            with patch.object(tp, 'load_cast', side_effect=error):
                log = run_three_pass(root, extra=['--cast-file', str(cast)])
        self.assertIn('--cast-file: cast file cast.json: names must be strings', log)
        assert_private_free(self, log, root)

    def test_non_utf8_source_notice_names_the_file_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            source = root / 'book.txt'
            source.write_bytes('The caf\u00e9 bell rang twice across the water.\n'.encode('cp1252'))
            lines = []
            tp.get_prepared_source_with_preprocessing(str(source), report=lines.append)
        self.assertEqual(1, len(lines), lines)
        self.assertRegex(lines[0], r'^Read book\.txt as \S+ \(not valid UTF-8\)$')


class ReviewLineTests(unittest.TestCase):
    def test_missing_script_names_the_file_only(self):
        self.assertIn('Error: script not found: gone.json. Generate a script first.',
                      self.run_missing('gone.json'))

    def test_a_file_name_with_spaces_or_other_scripts_stays_readable(self):
        # The user's own file name stays; the directories around it do not.
        name = 'The Gull Bell \u9418\u306e\u97f3.json'
        self.assertIn(f'Error: script not found: {name}. Generate a script first.', self.run_missing(name))

    def run_missing(self, name):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            out = io.StringIO()
            argv = ['review', '--input', str(root / 'scripts' / name)]
            with patch.object(review.sys, 'argv', argv), \
                    patch.object(review, 'get_runtime_data_dir', return_value=str(root)), \
                    patch.object(review, 'load_app_config', return_value=CONFIG), \
                    patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}), \
                    redirect_stdout(out), self.assertRaises(SystemExit):
                review.main()
            assert_private_free(self, out.getvalue(), root)
        return out.getvalue()

    def test_output_line_names_the_file_only(self):
        from tests.test_review_checkpoint_disposition import run_review
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            path = make_review_book(root)
            with patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}):
                lines = run_review(root, path, [True] * 4, ctx=0)['lines']
        self.assertIn('Output saved to: book.json', lines)
        # Raw worker output: core keeps its diff-preview marker out of the log
        # (the end-to-end test covers that), so check paths only here.
        self.assertNotIn(DIR_MARK, '\n'.join(lines))

    def test_checkpoint_save_failures_name_the_file_and_error_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            output = str(root / 'book.json')
            name = Path(review._checkpoint_path(output)).name
            denied = PermissionError(errno.EACCES, 'fixture denied', review._checkpoint_path(output))
            exdev = OSError(errno.EXDEV, 'fixture cross-device', review._checkpoint_path(output))
            out = io.StringIO()
            with patch_family((cliff_review_source_order, cliff_review_checkpoint, cliff_speaker_dedupe), 'atomic_json_write', side_effect=denied), redirect_stdout(out):
                review.save_checkpoint(output, 1, 2, 10, 5, [{'text': 'x'}], {}, None, [1], [], 'source-hash')
            with patch_family((cliff_review_source_order, cliff_review_checkpoint, cliff_speaker_dedupe), 'atomic_json_write', side_effect=exdev), \
                    patch_family((review, cliff_review_source_order, cliff_review_checkpoint, cliff_speaker_dedupe), 'record_failure'), self.assertRaises(OSError) as caught:
                review.save_checkpoint(output, 1, 2, 10, 5, [{'text': 'x'}], {}, None, [1], [], 'source-hash')
        self.assertIn('WARNING: Failed to save checkpoint: PermissionError (fixture denied).', out.getvalue())
        self.assertIn(f'could not be written atomically at {name} (errno', str(caught.exception))
        for text in (out.getvalue(), str(caught.exception)):
            assert_private_free(self, text, root)

    def test_checkpoint_clear_failure_names_the_file_and_error_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            output = str(root / 'book.json')
            Path(review._checkpoint_path(output)).write_text('{}', encoding='utf-8')
            error = PermissionError(errno.EACCES, 'fixture denied', review._checkpoint_path(output))
            out = io.StringIO()
            with patch.object(cliff_review_checkpoint, 'remove_generation_shard_checkpoint', side_effect=error), \
                    redirect_stdout(out):
                review.clear_checkpoint(output)
        self.assertIn(f'WARNING: Failed to clear checkpoint {Path(review._checkpoint_path(output)).name}: '
                      'PermissionError (fixture denied).', out.getvalue())
        assert_private_free(self, out.getvalue(), root)

    def test_companion_change_names_the_file_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            source = root / 'in.json'
            source.write_text('[]', encoding='utf-8')
            target = root / 'book.json'
            voice = root / 'book.voice_config.json'
            voice.write_text('{}', encoding='utf-8')
            cases = {'changed': {'path': str(voice), 'sha256': '0' * 64},
                     'created': {'path': str(voice), 'sha256': None}}
            for label, identity in cases.items():
                with self.subTest(label), self.assertRaises(ValueError) as caught:
                    review.publish_standalone_review(str(source), str(target), [], {},
                                                     expected_companions={'voice': identity})
                self.assertEqual(f'Review companion was {label} during review: book.voice_config.json'
                                 if label == 'created' else
                                 'Review companion changed during review: book.voice_config.json',
                                 str(caught.exception))

    def test_voice_remap_failures_name_the_file_and_error_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            config = root / 'voice_config.json'

            def remap(**options):
                out = io.StringIO()
                with redirect_stdout(out):
                    try:
                        review._remap_voice_config(str(config), {'ALICE': 'BETTY'}, **options)
                    except (OSError, ValueError) as error:
                        out.write(f'raised {error}')
                return out.getvalue()

            denied = PermissionError(errno.EACCES, 'fixture denied', str(config))
            exdev = OSError(errno.EXDEV, 'fixture cross-device', str(config))
            cases = {
                'disappeared': ({'strict': True, 'expected_sha256': '0' * 64}, None, None,
                                'required voice config voice_config.json disappeared'),
                'invalid': ({'strict': True, 'expected_sha256': '0' * 64}, '[]', None,
                            'Invalid voice configuration at voice_config.json'),
                'exdev': ({}, '{"ALICE": {}}', ('atomic_json_write', exdev),
                          'written atomically at voice_config.json (errno'),
                'strict write': ({'strict': True}, '{"ALICE": {}}', ('atomic_json_write', denied),
                                 'written to voice_config.json (PermissionError (fixture denied))'),
                'warn write': ({}, '{"ALICE": {}}', ('atomic_json_write', denied),
                               'failed to write voice_config.json: PermissionError (fixture denied)'),
                'strict lock': ({'strict': True}, '{"ALICE": {}}', ('file_lock', TimeoutError('busy at ' + str(config))),
                                'could not lock voice_config.json (TimeoutError (busy at voice_config.json))'),
                'warn lock': ({}, '{"ALICE": {}}', ('file_lock', TimeoutError('busy at ' + str(config))),
                              'could not lock voice_config.json for speaker remap '
                              '(TimeoutError (busy at voice_config.json))'),
            }
            for label, (options, content, failure, expected) in cases.items():
                with self.subTest(label), ExitStack() as stack:
                    if content is None:
                        config.unlink(missing_ok=True)
                    else:
                        config.write_text(content, encoding='utf-8')
                    stack.enter_context(patch_family((review, cliff_review_source_order, cliff_review_checkpoint, cliff_speaker_dedupe), 'record_failure'))
                    if failure:
                        stack.enter_context(patch_family(
                            (cliff_review_source_order, cliff_review_checkpoint, cliff_speaker_dedupe),
                            failure[0], side_effect=failure[1]))
                    text = remap(**options)
                    self.assertIn(expected, text)
                    assert_private_free(self, text, root)


class NicknameLineTests(unittest.TestCase):
    """find_nicknames runs inside batch review and writes to its task log."""

    EVIDENCE = f'The text says "{SENTENCE}" and QV is Quill.'

    def run_main(self, root, script, aliases, append=True, found=({}, {})):
        import find_nicknames
        out = io.StringIO()
        argv = ['find_nicknames.py', '--input', str(script), '--aliases-file', str(aliases)] + ['--append'] * append
        llm = {'model_name': '/srv/tester/models/Private-Model-Q4.gguf', 'base_url': 'http://127.0.0.1:9/v1'}
        with ExitStack() as stack:
            stack.enter_context(patch.object(find_nicknames.sys, 'argv', argv))
            stack.enter_context(patch.object(find_nicknames, 'get_runtime_data_dir', return_value=str(root)))
            stack.enter_context(patch.object(find_nicknames, 'load_app_config', return_value=CONFIG))
            stack.enter_context(patch.object(find_nicknames, 'get_active_llm_config', return_value=llm))
            stack.enter_context(patch.object(find_nicknames, 'ensure_ideal_settings',
                                             return_value=(None, {'loaded': True, 'context_length': 8192}, 'fixture')))
            stack.enter_context(patch.object(find_nicknames, 'make_run_client', return_value=object()))
            stack.enter_context(patch.object(find_nicknames, 'ensure_cached_or_benchmarked_concurrency',
                                             return_value=1))
            stack.enter_context(patch.object(find_nicknames, 'find_nicknames', return_value=found))
            stack.enter_context(redirect_stdout(out))
            try:
                find_nicknames.main()
            except SystemExit as exit_:
                out.write(f'[exit {exit_.code}]')
        return out.getvalue()

    def test_nickname_lines_name_files_and_model_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            script = root / 'book.json'
            script.write_text(json.dumps([{'speaker': 'QUILL', 'text': 'Hello.'}]), encoding='utf-8')
            missing = self.run_main(root, root / 'gone.json', root / 'aliases.json')
            unreadable = self.run_main(root, script, root)
            unreadable_new = self.run_main(root, script, root, append=False)
            saved = self.run_main(root, script, root / 'aliases.json')
        self.assertIn('Error: script not found: gone.json', missing)
        self.assertIn('Error: invalid alias registry: IsADirectoryError (Is a directory)', unreadable)
        # Without --append the registry loader reports its own ValueError.
        self.assertIn('Error: invalid alias registry: Alias registry must contain a valid JSON object',
                      unreadable_new)
        self.assertIn('Using model: Private-Model-Q4.gguf', saved)
        self.assertIn('Alias file saved to: aliases.json (0 total entries)', saved)
        for log in (missing, unreadable, unreadable_new, saved):
            assert_private_free(self, log, root)
            self.assertNotIn('/srv/tester', log)


    def test_alias_evidence_stays_out_of_the_nickname_task_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            script = root / 'book.json'
            script.write_text(json.dumps([{'speaker': 'QUILL VARNABY', 'text': 'Hello.'}]), encoding='utf-8')
            found = ({'QV': 'QUILL VARNABY'}, {'QV': self.EVIDENCE})
            text = run_task('nicknames', root, ['python', '-u', 'find_nicknames.py'],
                            lambda: print(self.run_main(root, script, root / 'aliases.json', found=found)))
        # The alias line reached both the log file and the live log (Rule 21).
        self.assertEqual(2, text.count("'QV' -> 'QUILL VARNABY'"), text)
        self.assertNotIn('NICKNAME_EVIDENCE_JSON', text)
        assert_private_free(self, text, root)

    def test_nickname_status_delivers_reasons_only_for_the_successful_run(self):
        import asyncio
        import core
        from routers import script
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            book = root / 'book.json'
            book.write_text(json.dumps([{'speaker': 'QUILL', 'text': 'Hello.'}]), encoding='utf-8')
            output = self.run_main(root, book, root / 'aliases.json',
                                   found=({'QV': 'QUILL'}, {'QV': self.EVIDENCE}))
            replay = root / 'stdout.txt'
            replay.write_text(output, encoding='utf-8')
            state = dict(core.process_state['nicknames'], running=False, cancel=False)
            with patch.dict(core.process_state, nicknames=state), patch.object(core, 'API_LOG_DIR', str(root)):
                for code in (0, 1):
                    core.run_process([sys.executable, '-c', REPLAY, str(replay), str(code)], 'nicknames')
                    status = asyncio.run(script.get_status('nicknames'))
                    expected = [{'variant': 'QV', 'canonical': 'QUILL', 'evidence': self.EVIDENCE}]
                    self.assertEqual(expected if not code else [], status.get('discovered_aliases', []))
                    self.assertNotIn(SENTENCE, str(status['logs']))
                    self.assertNotIn(SENTENCE, (root / 'nicknames-latest.log').read_text(encoding='utf-8'))

    def test_nickname_claim_and_publication_refusal_clear_the_previous_result(self):
        import asyncio
        import core
        from routers import script
        old = [{'variant': 'QV', 'canonical': 'QUILL', 'evidence': self.EVIDENCE}]
        state = dict(core.process_state['nicknames'], discovered_aliases=old)
        with patch.dict(core.process_state, nicknames=state):
            with core._gpu_lock:
                core._publish_task_claim_state('nicknames', False)
            self.assertNotIn('discovered_aliases', asyncio.run(script.get_status('nicknames')))
            state.update(running=False, discovered_aliases=old)
            refusal = script.HTTPException(status_code=409, detail='No published script')
            with patch_family(SCRIPT_ROUTER_FAMILY, '_require_published_script', side_effect=refusal):
                self.assertEqual(1, script._run_published_script_process(['find_nicknames.py'], 'nicknames'))
            status = asyncio.run(script.get_status('nicknames'))
            self.assertEqual('failed', status['status'])
            self.assertNotIn('discovered_aliases', status)
            self.assertNotIn(SENTENCE, str(status['logs']))

    def test_discovery_keeps_safe_pairs_when_book_admission_fails(self):
        import find_nicknames
        from book_state_transaction import BookTransactionError
        for error in (TimeoutError(), BookTransactionError('damaged journal')):
            with self.subTest(error=type(error)), tempfile.TemporaryDirectory() as tmp:
                root = make_root(tmp)
                book = root / 'annotated_script.json'
                book.write_text('[{"speaker":"QUILL","text":"Hello."}]')
                aliases = root / 'character_aliases.json'
                aliases.write_text('{"Doc":"OTHER"}')
                found = ({'QV': 'QUILL', 'Doc': 'QUILL'}, {'QV': self.EVIDENCE, 'Doc': 'A title.'})
                with patch.object(find_nicknames, 'ensure_book_state', side_effect=error):
                    self.run_main(root, book, aliases, found=found)
                self.assertEqual({'QV': 'QUILL', 'Doc': 'OTHER'}, json.loads(aliases.read_text()))
                self.assertFalse(aliases.with_suffix('.reasons.json').exists())

    def test_nickname_reasons_follow_the_saved_book_and_survive_a_restart(self):
        from fastapi.testclient import TestClient
        from routers import script, scripts_library
        from tests import test_saved_book_publication as publication
        with publication.SavedBookPublicationTests().fixture() as (root, api), ExitStack() as stack:
            book = root / 'annotated_script.json'
            aliases = root / 'character_aliases.json'
            companion = aliases.with_suffix('.reasons.json').name
            ignored = subprocess.run(['git', 'check-ignore', '--no-index', companion, 'app/' + companion],
                                     cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
            self.assertEqual([companion, 'app/' + companion], ignored.stdout.splitlines(), ignored.stderr)
            for name in ('AUDIOBOOK_PATH', 'M4B_PATH', 'CHUNKS_PATH'):
                stack.enter_context(patch.object(scripts_library, name, str(root / Path(getattr(scripts_library, name)).name)))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(root)))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPT_PATH', str(book)))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, 'CHARACTER_ALIASES_PATH', str(aliases)))
            api.include_router(script.router)
            client = stack.enter_context(TestClient(api))
            editor = '/api/character_aliases?include_reasons=true'
            expected = [{'variant': 'QV', 'canonical': 'Alice', 'evidence': self.EVIDENCE}]
            self.assertEqual({'aliases': {}, 'discovered_aliases': []}, client.get(editor).json())
            import find_nicknames
            from book_state_transaction import is_book_state_admitted
            from utils import file_lock

            def locked_registry(path, **kwargs):
                self.assertTrue(is_book_state_admitted(root))
                return file_lock(path, **kwargs)

            for module in (find_nicknames, script):
                with (patch_family(SCRIPT_ROUTER_FAMILY, 'file_lock', side_effect=locked_registry) if module is script else patch.object(module, 'file_lock', side_effect=locked_registry)) as lock:
                    if module is find_nicknames:
                        self.run_main(root, book, aliases, found=({'QV': 'Alice'}, {'QV': self.EVIDENCE}))
                    else:
                        self.assertEqual(expected, client.get(editor).json()['discovered_aliases'])
                    self.assertEqual(aliases, Path(lock.call_args.args[0]))
            self.assertEqual({'QV': 'Alice'}, client.get('/api/character_aliases').json())
            state = root / 'state.json'
            published = state.read_bytes()
            state.write_text(json.dumps(dict(json.loads(published), script_selection_pending=True)))
            self.assertEqual([], client.get(editor).json()['discovered_aliases'])
            state.write_bytes(published)
            aliases.write_text('{"QV":"OTHER"}')
            self.assertEqual([], client.get(editor).json()['discovered_aliases'])
            aliases.write_text('{"QV":"Alice"}')
            self.assertEqual(200, client.post('/api/scripts/save', json={'name': 'copy'}).status_code)
            # Same text and same alias pair, but a different book id and no saved reasons.
            (root / 'scripts' / 'other.json').write_bytes(book.read_bytes())
            for name, reasons in (('other', []), ('copy', expected)):
                loaded = client.post('/api/scripts/load', json={'name': name})
                self.assertEqual(200, loaded.status_code, loaded.text)
                self.assertEqual(reasons, client.get(editor).json()['discovered_aliases'])
            probe = ('import asyncio, json; from routers import script; '
                     'print(json.dumps(asyncio.run(script.get_character_aliases(include_reasons=True))))')
            result = subprocess.run([sys.executable, '-c', probe], cwd=Path(script.__file__).parents[1],
                                    env=dict(os.environ, ALEXANDRIA_DATA_DIR=str(root)),
                                    capture_output=True, text=True, timeout=60, check=True)
            self.assertEqual(expected, json.loads(result.stdout.splitlines()[-1])['discovered_aliases'])
            book.write_text('[{"speaker":"Alice","text":"Different words."}]')
            self.assertEqual([], client.get(editor).json()['discovered_aliases'])

    def test_batch_reasons_survive_review_but_not_correction_or_deletion(self):
        import core
        from tests import test_alias_registry_admission as admission
        from routers import script
        with admission.AliasRegistryAdmissionTests().fixture() as (root, aliases, client):
            library = root / 'scripts'
            library.mkdir()
            saved = library / 'copy.json'
            saved.write_text('[{"speaker":"QUILL","text":"Hello."}]')
            (library / 'copy.meta.json').write_text('{"book_id":"book"}')
            active = root / 'annotated_script.json'
            active.write_text('[{"speaker":"QV","text":"Hello."}]')
            editor = '/api/character_aliases?include_reasons=true'
            with patch.object(core, 'SCRIPTS_DIR', str(library)), patch_family(SCRIPT_ROUTER_FAMILY, 'SCRIPT_PATH', str(active)):
                found = ({'QV': 'QUILL', 'Doc': 'QUILL'}, {'QV': self.EVIDENCE, 'Doc': 'A title.'})
                # Another writer already set EXISTING to ROOT. A refused proposal
                # for QUILL must never become evidence for that human choice.
                self.run_main(root, saved, aliases, found=(
                    dict(found[0], EXISTING='QUILL'), dict(found[1], EXISTING='Rejected clue')))
                self.assertNotIn('EXISTING', json.loads(aliases.with_suffix('.reasons.json').read_text()))
                pairs = client.get('/api/character_aliases').json()
                self.assertEqual(200, client.post('/api/character_aliases', json=pairs).status_code)
                self.assertEqual([{'variant': v, 'canonical': 'QUILL', 'evidence': why}
                                  for v, why in found[1].items()], client.get(editor).json().get('discovered_aliases'))
                # Correct QV and remove Doc. Recreating either pair must not resurrect its reason.
                for replacement in ({'QV': 'OTHER'}, pairs):
                    self.assertEqual(200, client.post('/api/character_aliases', json=replacement).status_code)
                    self.assertEqual([], client.get(editor).json()['discovered_aliases'])

    def test_batch_review_report_keeps_the_evidence_its_log_drops(self):
        import core
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            script = root / 'book.json'
            script.write_text(json.dumps([{'speaker': 'QUILL VARNABY', 'text': 'Hello.'}]), encoding='utf-8')
            found = ({'QV': 'QUILL VARNABY'}, {'QV': self.EVIDENCE})
            replay = root / 'nicknames_output.txt'
            replay.write_text(self.run_main(root, script, root / 'aliases.json', found=found), encoding='utf-8')
            log_file = root / 'batch_review-latest.log'
            state = {'logs': [], 'cancel': False, 'pid': None, 'process': None}
            # Batch review streams each book's nickname step with a "[i] " prefix.
            rc, own = core._stream_subprocess_to_logs([sys.executable, '-c', REPLAY, str(replay), '0'],
                                                      str(root), state, log_prefix='[1] ',
                                                      log_file=str(log_file))
            posted = '\n'.join([log_file.read_text(encoding='utf-8')] + state['logs'])
        self.assertEqual(0, rc)
        aliases = [{**alias, 'book': 'Gull Book'} for alias in core._extract_new_aliases(own)]
        self.assertEqual([{'variant': 'QV', 'canonical': 'QUILL VARNABY', 'evidence': self.EVIDENCE,
                           'book': 'Gull Book'}], aliases)
        summary = core._format_pass_summary('Batch review', core._new_review_totals(), aliases, True)
        self.assertIn("'QV' -> 'QUILL VARNABY'  [Gull Book]", summary)
        self.assertIn("[1] 'QV' -> 'QUILL VARNABY'", posted)
        for text in (posted, summary):
            assert_private_free(self, text, root)
        # The Reports tab shows the batch review report, which keeps the reason.
        self.assertIn(self.EVIDENCE, '\n'.join(core._markdown_aliases_lines(aliases)))


DENY_OPEN = """import errno, os, runpy, sys
target, real_open = sys.argv[1], os.open
def denied(path, *args, **kwargs):
    if os.fspath(path) == target:
        raise PermissionError(errno.EACCES, 'Permission denied', os.fspath(path))
    return real_open(path, *args, **kwargs)
os.open = denied
sys.argv = ['review_script.py', '--input', target, '--output', target]
runpy.run_path('review_script.py', run_name='__main__')
"""


class FatalErrorTests(unittest.TestCase):
    """A fatal error names the file it hit, never the folders above it."""

    def test_relative_folders_are_cut_where_the_path_is_known(self):
        # The words before a relative path can also be ordinary prose (#3113).
        for name in ("Zq7 Dir/a.epub", "O'Zq7 Dir/a.epub", "d'Zq7 Dir/a.epub",
                     "'q' Zq7 Dir/a.epub", "chunk 3'Zq7 Dir/a.epub", "ファイル'Zq7 Dir/a.epub"):
            with self.subTest(name=name), patch.object(sys, 'argv', ['generate_script.py', name]), \
                    redirect_stdout(io.StringIO()) as out:
                with self.assertRaises(SystemExit):
                    generate_script.main()
                self.assertEqual('Processing book from: a.epub\nError: Input file not found: a.epub\n', out.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp, "Zq7 O'Brien Dir")
            root.mkdir()
            source, output = root / 'input.txt', root / 'saved.json'
            text = 'Anne waited for the boat. Then she went back to town.'
            source.write_text(text, encoding='utf-8')
            entries = [dict(speaker='NARRATOR', instruct='Neutral.', text=text)]
            with patch.object(sys, 'argv', ['generate_script.py', str(source), '--output', str(output)]), \
                    patch_family((badigadi_artifacts, generate_script), 'get_runtime_data_dir', return_value=tmp), \
                    patch.object(generate_script, 'load_app_config', return_value=CONFIG), \
                    patch.object(generate_script, 'ensure_ideal_settings', return_value=(False, {}, 'fixture')), \
                    patch.object(generate_script, 'make_run_client', return_value=None), \
                    patch_family((badigadi_llm, generate_script), 'process_chunk_adaptively', return_value=(entries, False)), \
                    redirect_stdout(io.StringIO()) as out:
                generate_script.main()
                self.assertIn('Output saved to: saved.json', out.getvalue())
                self.assertNotIn('Zq7', out.getvalue())
                source.write_text('\ufffd' * 100, encoding='utf-8')
                with self.assertRaises(SystemExit):
                    generate_script.main()
                self.assertIn('repair_source_encoding.py', out.getvalue())
                self.assertNotIn('Zq7', out.getvalue())

        name = "Zq7 O'Brien Dir/book.json"
        with patch('builtins.open', side_effect=OSError('denied')), self.assertRaises(ValueError) as caught:
            tp.load_default_model_profiles(name)
        self.assertEqual('Cannot load three-pass model profiles from book.json: denied', str(caught.exception))
        with patch('builtins.open', return_value=io.StringIO('[]')), self.assertRaises(ValueError) as caught:
            tp.load_default_model_profiles(name)
        self.assertEqual('Invalid three-pass model profiles in book.json: expected model-to-profile objects',
                         str(caught.exception))
        with patch('os.path.exists', return_value=True), patch_family(THREE_PASS_FAMILY, 'file_lock'), \
                patch_family(THREE_PASS_FAMILY, '_refuse_fenced_active_checkpoint'), \
                patch_family(THREE_PASS_FAMILY, 'load_generation_delta_checkpoint', side_effect=ValueError('bad data')), \
                self.assertRaises(RuntimeError) as caught:
            tp._load_three_pass_checkpoint(name, {})
        self.assertEqual(f'Invalid three-pass checkpoint {Path(tp.three_pass_checkpoint_path(name)).name}: bad data',
                         str(caught.exception))
        with patch('os.path.exists', return_value=True), patch('builtins.open', side_effect=OSError('denied')), \
                redirect_stdout(io.StringIO()), self.assertRaises(ValueError) as caught:
            review.dedupe_speakers(None, 'fixture', [{'speaker': 'Anne', 'text': 'Hello.'}], name)
        self.assertEqual('Invalid alias registry at book.json: denied', str(caught.exception))
        for folder in ("Zq7 Dir", "O'Zq7 Dir", "d'Zq7 Dir", "'q' Zq7 Dir", "chunk 3'Zq7 Dir", "ファイル'Zq7 Dir"):
            error = TimeoutError(f'Could not acquire file lock on {folder}/a.epub.lock within 5 seconds.')
            with self.subTest(folder=folder):
                self.assertEqual('TimeoutError (Could not acquire file lock on a.epub.lock within 5 seconds.)',
                                 get_safe_error(error))
        for text in ("Can't open a.mp3", "O'Brien's book", "progress 3/10 chunks"):
            self.assertEqual(text, review.get_review_failure_message(ValueError(text)))

    def test_traceback_keeps_format_counters_beside_private_paths(self):
        for counter in ("print('%d/%d' % (done, total), done // total)", 'f"bad chunk {i}/{n}: {reason}"'):
            with self.subTest(counter=counter), tempfile.TemporaryDirectory() as tmp:
                source = f"show({counter}, 'Zq7 Books / a.epub', 'Zq7 Dir/b.epub')"
                script = Path(tmp, 'worker.py')
                script.write_text(source + '\n', encoding='utf-8')
                try:
                    exec(compile(source, str(script), 'exec'), {})
                except NameError as error:
                    trace = get_path_free_traceback(error)
                self.assertIn(f"    show({counter}, ' a.epub', 'b.epub')\n", trace)
                self.assertNotIn('Zq7', trace)

    def test_worker_import_crashes_report_only_file_names(self):
        # Fail on the first worker import after the hook, before any model code.
        crash = """
import builtins, os, runpy, sys
worker, target = sys.argv[1:]
original = builtins.__import__
def fail(name, globals=None, *args, **kwargs):
    if (globals and os.path.basename(globals.get('__file__', '')) == worker
            and name != 'review_startup'):
        raise PermissionError(13, 'denied', target)
    return original(name, globals, *args, **kwargs)
builtins.__import__ = fail
runpy.run_path(os.path.abspath(worker), run_name='__main__')
"""
        for worker in ('three_pass_generate.py', 'generate_script.py', 'generate_personas.py',
                       'find_nicknames.py', 'train_lora.py', 'cast_list.py'):
            with self.subTest(worker=worker):
                target = os.path.join(os.sep, 'home', DIR_MARK, 'book.json')
                result = subprocess.run([sys.executable, '-c', crash, worker, target],
                                        cwd=Path(review.__file__).parent, text=True, capture_output=True, timeout=30)
                self.assertNotEqual(0, result.returncode)
                self.assertIn(f'File "{worker}", line ', result.stderr)
                self.assertIn("PermissionError: [Errno 13] denied: 'book.json'", result.stderr)
                self.assertNotIn(DIR_MARK, result.stderr)
                self.assertNotRegex(result.stderr, r'File "[^"]*[\\/]')

    def test_caught_training_failure_uses_the_same_filter(self):
        crash = """
import runpy, sys, voice_manifest
def deny(path):
    raise PermissionError(13, 'denied', path)
voice_manifest.validate_adapter_training_output = deny
sys.argv = ['train_lora.py', '--data_dir', '.', '--output_dir', sys.argv[1]]
runpy.run_path('train_lora.py', run_name='__main__')
"""
        result = subprocess.run([sys.executable, '-c', crash, f'/srv/{DIR_MARK}/adapter'],
                                cwd=Path(review.__file__).parent, text=True, capture_output=True, timeout=30)
        self.assertEqual(1, result.returncode)
        self.assertIn("[ERROR] [Errno 13] denied: 'adapter'", result.stdout)
        self.assertIn('File "train_lora.py", line ', result.stderr)
        self.assertIn("PermissionError: [Errno 13] denied: 'adapter'", result.stderr)
        self.assertNotIn(DIR_MARK, result.stdout + result.stderr)

    def test_traceback_keeps_only_the_leaf_even_with_quotes_or_windows_separators(self):
        for path in ('/srv/tester/The "Gull"/app/x.py', '/srv/tester/a", line 5, Gull/app/x.py',
                     r'C:\Users\tester\app\x.py'):
            with self.subTest(path=path):
                try:
                    exec(compile('raise ValueError("bad")', path, 'exec'))
                except ValueError as error:
                    trace = get_path_free_traceback(error)
                self.assertIn('File "x.py", line 1, in <module>', trace)
                self.assertNotIn('Gull', trace)
                self.assertNotIn('tester', trace)

    def test_traceback_filters_literal_paths_in_frame_source(self):
        try:
            raise OSError(2, 'No such file', b'My Zq7 Books/a.epub')
        except OSError as error:
            trace = get_path_free_traceback(error)
        self.assertIn("raise OSError(2, 'No such file', b'a.epub')", trace)
        self.assertIn("No such file: b'a.epub'", trace)
        self.assertNotIn('Zq7', trace)

    def test_traceback_keeps_frame_operators_and_separate_literals(self):
        with tempfile.TemporaryDirectory() as tmp:
            for source, expected in [
                    ('ratio = total/count', 'ratio = total/count'),
                    ('pct = 100*done//total', 'pct = 100*done//total'),
                    ("output = directory/'output.m4b'", "output = directory/'output.m4b'"),
                    ("current_manifest = check(stage/'manifest.json', stage).lstat()",
                     "current_manifest = check(stage/'manifest.json', stage).lstat()"),
                    ("show(b'Zq7 Dir/a.epub', b'Zq7 Other/b.epub', done // total)",
                     "show(b'a.epub', b'b.epub', done // total)"),
                    ("show('https://zq7host.example/a', 'Zq7 Books/b.epub')",
                     "show('<redacted>', 'b.epub')"),
                    ("show({'host': 'zq7host'}, 'Zq7 Books/b.epub')",
                     "show({<redacted>}, 'b.epub')"),
                    ("show('host=zq7host', 'zq7host', 'Zq7 Books/b.epub')",
                     "show('<redacted>', '<redacted>', 'b.epub')"),
                    ("ratio = total/count  # /srv/Zq7/a.epub", "ratio = total/count  # a.epub")]:
                with self.subTest(source=source):
                    script = Path(tmp, 'worker.py')
                    script.write_text(source + '\n', encoding='utf-8')
                    try:
                        exec(compile(source, str(script), 'exec'), dict(done=1, total=0, count=0, directory=None))
                    except (NameError, TypeError, ZeroDivisionError) as error:
                        trace = get_path_free_traceback(error)
                    else:
                        self.fail('Expected a traceback')
                    self.assertIn('    ' + expected + '\n', trace)
                    self.assertNotIn('Zq7', trace)

    def test_syntax_error_keeps_division_and_caret(self):
        path = '/srv/tester/x.py'
        try:
            compile('x = a / b +\n', path, 'exec')
        except SyntaxError as error:
            trace = get_path_free_traceback(error)
        self.assertIn('File "x.py", line 1', trace)
        self.assertRegex(trace, r'x = a / b \+\n +\^')
        self.assertNotIn('tester', trace)

    def test_syntax_error_source_hides_quoted_paths(self):
        for source, shown in (('open("/srv/tester/My Books/book.txt" +', 'open("book.txt" +'),
                              ("open(f'Zq7 Dir/{name}.epub'", "open(f'{name}.epub'"),
                              ("x = b'Zq7 dir / x/a.epub", "x = b'a.epub"),
                              ("x = rb'Zq7 dir/a.epub' / 2 +", "x = rb'a.epub' / 2 +"),
                              ("x = 'Zq7 Books / a.epub' +", "x = ' a.epub' +"),
                              (r"x = 'Zq7\\' / 2 +", "x = '<redacted>' / 2 +"),
                              ("x = a/ /home/alice/Zq7 Books / x/a.epub", "x = a.epub"),
                              (r'open(r"C:\tester\My Books\book.txt" +', 'open(r"book.txt" +'),
                              ('x = /srv/tester/My Books / +', 'x = <redacted> +'),
                              ('x = /srv/tester/My Books / Old/book.txt', 'x = book.txt'),
                              ("""x = /srv/tester/My Books / Old/book.txt + "it's""", """x = book.txt + "it's"""),
                              (r"x = '\'/srv/tester/My Books / Old/book.txt", "x = 'book.txt"),
                              (r"x = '\' /srv/tester/My Books / Old/book.txt", "x = 'book.txt"),
                              ('x = "/srv/tester/a.txt" / b +', 'x = "a.txt" / b +'),
                              ('x = a / b + /srv/tester/Old/book.txt', 'x = a / b + book.txt'),
                              ('x = /home/tester/book.txt +', 'x = book.txt +'),
                              ('open("/srv/tester/My Books / Old/book.txt', 'open("book.txt'),
                              ("open('/srv/tester/My Books / Old/book.txt", "open('book.txt"),
                              ("""x = "'" + '/srv/tester/My Books / Old/book.txt""", """x = "'" + 'book.txt"""),
                              ("""x = a / b + "it's""", """x = a / b + "it's"""),
                              ('open("/srv/tester/book.txt', 'open("book.txt'),
                              ('x = "\\"/srv/tester/My Books / Old/book.txt" +', 'x = "book.txt" +')):
            with self.subTest(source=source):
                try:
                    compile(source + '\n', 'worker.py', 'exec')
                except SyntaxError as error:
                    trace = get_path_free_traceback(error)
                self.assertIn(shown, trace)
                self.assertNotIn('tester', trace)
                self.assertNotIn('Zq7', trace)

    def test_a_fatal_review_error_names_the_file_in_its_marker_and_traceback(self):
        import core
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            book = root / 'home' / 'tester' / 'My Books' / 'book.json'
            book.parent.mkdir(parents=True)
            book.write_text('[]', encoding='utf-8')
            log_file = root / 'batch_review-latest.log'
            state = {'logs': [], 'cancel': False, 'pid': None, 'process': None}
            with patch.dict(os.environ, {'ALEXANDRIA_DATA_DIR': str(root)}):
                rc, own = core._stream_subprocess_to_logs(
                    [sys.executable, '-c', DENY_OPEN, str(book)], str(Path(review.__file__).parent),
                    state, log_prefix='[1] ', log_file=str(log_file))
            posted = '\n'.join([log_file.read_text(encoding='utf-8')] + state['logs'])
        self.assertNotEqual(0, rc)
        self.assertIn('REVIEW_FAILURE_JSON: {"message": "PermissionError (Permission denied): book.json"}',
                      posted)
        self.assertEqual('PermissionError (Permission denied): book.json',
                         core._extract_review_failure(own)['message'])
        # The traceback keeps its frames and the error, with file names only.
        self.assertRegex(posted, r'File "review_script\.py", line \d+, in main')
        self.assertIn("PermissionError: [Errno 13] Permission denied: 'book.json'", posted)
        self.assertNotRegex(posted, r'File "[^"]*[\\/]')
        self.assertNotIn(str(Path(review.__file__).parent), posted)
        self.assertNotIn('tester', posted)
        assert_private_free(self, posted, root)

    def test_a_failure_message_keeps_its_text_and_loses_its_folders(self):
        cases = {
            PermissionError(errno.EACCES, 'Permission denied', '/srv/tester/Books/book.json'):
                'PermissionError (Permission denied): book.json',
            PermissionError(errno.EACCES, 'denied', b'/srv/tester/book.json'):
                'PermissionError (denied): book.json',
            OSError(errno.EXDEV, 'Invalid cross-device link', 'C:\\Users\\tester\\a.tmp',
                    None, '/srv/tester/b.json'): 'OSError (Invalid cross-device link): a.tmp -> b.json',
            TimeoutError('Could not acquire file lock on /srv/tester/book.json.lock within 10 seconds.'):
                'TimeoutError (Could not acquire file lock on book.json.lock within 10 seconds.)',
            RuntimeError('Checkpoint /srv/tester/book.json is stale\nsecond line'):
                'Checkpoint book.json is stale',
            'Review stopped with exit code 2.': 'Review stopped with exit code 2.',
        }
        for error, expected in cases.items():
            with self.subTest(expected):
                self.assertEqual(expected, review.get_review_failure_message(error))

    def test_three_pass_errors_name_the_file_not_its_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_root(tmp)
            folder = root / 'home' / 'tester'
            folder.mkdir(parents=True)
            checkpoint = tp.three_pass_checkpoint_path(str(root / 'out.json'))
            Path(checkpoint).write_text('{}', encoding='utf-8')
            denied = PermissionError(errno.EACCES, 'Permission denied', checkpoint)
            with patch('generation_checkpoint_deltas.get_generation_checkpoint_snapshot', side_effect=denied):
                layout = run_three_pass(root)
            with patch.object(tp, 'get_output_source_cut_plan',
                              side_effect=lambda _path, _book, plan: (plan, None, None)), \
                    patch_family(THREE_PASS_FAMILY, 'load_generation_delta_checkpoint', side_effect=denied):
                unreadable = run_three_pass(root)
            os.remove(checkpoint)
            with patch_family(THREE_PASS_FAMILY, 'DEFAULT_MODEL_PROFILES_PATH', str(folder / 'profiles.json')):
                profiles = run_three_pass(root)
            changed = ValueError(f'Source {folder / "book.txt"} changed while it was read')
            with patch.object(tp, 'get_prepared_source_with_preprocessing', side_effect=changed):
                source = run_three_pass(root)
            config = PermissionError(errno.EACCES, 'Permission denied', str(folder / 'config.json'))
            with patch.object(tp, 'get_generation_config', side_effect=config):
                settings = run_three_pass(root)
        name = Path(checkpoint).name
        self.assertIn(f"Cannot read saved generation layout: [Errno 13] Permission denied: '{name}'", layout)
        self.assertIn(f"Error: Invalid three-pass checkpoint {name}: [Errno 13] Permission denied: '{name}'",
                      unreadable)
        self.assertIn('Error: Cannot load three-pass model profiles from profiles.json: ', profiles)
        self.assertIn("No such file or directory: 'profiles.json'", profiles)
        self.assertIn('Error: Source book.txt changed while it was read', source)
        self.assertIn("error: [Errno 13] Permission denied: 'config.json'", settings)
        for log in (layout, unreadable, profiles, source, settings):
            self.assertIn('[exit ', log)
            self.assertNotIn('tester', log)
            assert_private_free(self, log, root)


class BookTextLineTests(unittest.TestCase):
    FINDING = {'code': 'speaker_not_in_source', 'entry_number': 2, 'value': 'ISAAC',
               'source_line': SENTENCE, 'expected': 'an attested name',
               'message': 'The speaker does not appear in the source text.'}

    def test_log_rendering_names_the_line_by_fingerprint(self):
        rendered = format_validation_findings([self.FINDING], quote_source=False)
        self.assertEqual('The speaker does not appear in the source text. (entry 2; source line '
                         f'{get_text_fingerprint(SENTENCE)}; rejected="ISAAC"; expected=an attested name)',
                         rendered)
        # The fingerprint is what a local copy can be searched for.
        self.assertRegex(get_text_fingerprint(SENTENCE), r'^sha256:[0-9a-f]{12}$')

    def test_quoted_phrases_in_messages_become_fingerprints_in_the_log(self):
        finding = {'code': 'seam_duplicate_narration', 'message': f'The phrase "{SENTENCE}" appears twice.'}
        self.assertEqual(f'The phrase {get_text_fingerprint(SENTENCE)} appears twice.',
                         format_validation_findings([finding], quote_source=False))

    def test_a_quoted_phrase_holding_quote_marks_is_one_fingerprint(self):
        # A nested quote (#2568) once split the phrase into two hashes and
        # left the words between them in plain text.
        phrase = 'the sign read "Zephyrine Closed" today'
        message = f'The quoted term "{phrase}" appears 2 times in the rows but once in the source.'
        self.assertEqual(f'The quoted term {get_text_fingerprint(phrase)} appears 2 times in the rows '
                         'but once in the source.',
                         format_validation_findings([{'message': message}], quote_source=False))
        # An unpaired quote hides everything after it.
        self.assertEqual(f'The phrase {get_text_fingerprint(SENTENCE + " appears twice.")}',
                         format_validation_findings([{'message': f'The phrase "{SENTENCE} appears twice.'}],
                                                    quote_source=False))

    def test_a_speaker_name_stays_and_a_copied_line_does_not(self):
        copied = f'{SENTENCE}.'
        names = {'ISAAC': '"ISAAC"', 'MR. QUILL VARNABY': '"MR. QUILL VARNABY"',
                 'O\u2019VARNABY': '"O\u2019VARNABY"', '\u30ad\u30eb\u30fb\u30d0\u30eb': '"\u30ad\u30eb\u30fb\u30d0\u30eb"',
                 copied: f'{get_text_fingerprint(copied)} chars={len(copied)}',
                 # A short line keeps its full stop, which no name ends with.
                 'It rang twice.': f'{get_text_fingerprint("It rang twice.")} chars=14',
                 # Four words: longer than a speaker label, so hashed.
                 'Zephyrine marmalade drifted over': f'{get_text_fingerprint("Zephyrine marmalade drifted over")} '
                                                     'chars=32'}
        for value, shown in names.items():
            finding = {'code': 'speaker_contradicts_source_tag', 'entry_number': 3, 'value': value,
                       'source_line': SENTENCE, 'expected': 'QUILL',
                       'message': f'The source speech tag names QUILL, not {value}.'}
            with self.subTest(value):
                rendered = format_validation_findings([finding], quote_source=False)
                self.assertIn(f'; rejected={shown}; expected=QUILL)', rendered)
                note = generate_script.get_returned_values_note(
                    {'findings': [{'entry_number': 3, 'returned': value}]})
                self.assertEqual(f'; returned=[entry 3: {shown}]', note)
                self.assertNotIn('marmalade', rendered + note)
                # The retry prompt still names what the model answered.
                self.assertIn(f'rejected={json.dumps(value, ensure_ascii=False)}',
                              format_validation_findings([finding]))
        self.assertEqual('; returned=[entry 1: ""]',
                         generate_script.get_returned_values_note({'findings': [{'entry_number': 1, 'returned': ''}]}))

    def test_the_retry_request_the_model_receives_quotes_the_source_line(self):
        requests = []

        def create(**kw):
            requests.append(kw['messages'])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps([{'speaker': 'QUILL', 'text': SENTENCE}])), finish_reason='stop')], usage=None)

        verdicts = iter([{'passed': False, 'findings': [self.FINDING]}, {'passed': True, 'findings': []}])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(out), \
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', side_effect=lambda name: str(Path(tmp, name))):
            entries = generate_script.call_llm_for_entries(
                client, 'fixture', 'system', 'user', generate_script.LLMGenParams(), 'fixture.log', 'FIXTURE',
                max_retries=1, validate_entries=lambda _entries: next(verdicts))
        self.assertEqual(1, len(entries))
        self.assertEqual(2, len(requests))
        retry = '\n'.join(str(message.get('content')) for message in requests[1])
        self.assertIn(f'source line={json.dumps(SENTENCE)}', retry)
        self.assertNotIn(get_text_fingerprint(SENTENCE), retry)
        # The task log names the same line by fingerprint.
        self.assertIn(f'source line {get_text_fingerprint(SENTENCE)}', out.getvalue())
        self.assertNotIn('Zephyrine', out.getvalue())

    def test_an_overlap_across_adjacent_arrays_is_logged_by_count_and_fingerprint(self):
        answer = (json.dumps([{'type': 'NARRATOR', 'speaker': 'NARRATOR', 'text': 'Then ' + SENTENCE}]) + '\n'
                  + json.dumps([{'type': 'NARRATOR', 'speaker': 'NARRATOR', 'text': SENTENCE + ' at dusk.'}]))
        requests = []

        def create(**kw):
            requests.append(kw['messages'])
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=answer), finish_reason='stop')], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(out), \
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', side_effect=lambda name: str(Path(tmp, name))):
            generate_script.call_llm_for_entries(client, 'fixture', 'system', 'user',
                                                 generate_script.LLMGenParams(), 'fixture.log', 'SEGMENT',
                                                 max_retries=1)
        log = out.getvalue()
        self.assertIn('Warning: SEGMENT repeats text across adjacent arrays (attempt 1): 7 words, '
                      f'{get_text_fingerprint(SENTENCE.casefold())}\n', log)
        self.assertNotIn('zephyrine', log.casefold())
        # The model still hears which words it repeated.
        self.assertIn(SENTENCE.casefold(), json.dumps(requests[1], ensure_ascii=False))

    def test_retry_prompt_keeps_the_line_and_the_log_does_not(self):
        quality = {'passed': False, 'findings': [self.FINDING]}
        prompt = badigadi_llm._build_retry_feedback_message(quality)
        log = badigadi_llm._build_retry_feedback_message(quality, for_log=True)
        self.assertIn(f'source line={json.dumps(SENTENCE)}', prompt)
        self.assertIn(f'source line {get_text_fingerprint(SENTENCE)}', log)
        self.assertNotIn('Zephyrine', log)

    def test_missing_spans_are_named_by_position_in_the_log(self):
        quality = {'passed': False, 'metrics': {'source_token_recall': 0.8},
                   'findings': [{'code': 'low_source_token_recall', 'value': 0.8, 'message': 'low'}],
                   'missing_source_spans': [{'start_token': 9, 'token_count': 7, 'unit': 'words',
                                             'preview': 'zephyrine marmalade drifted'}]}
        prompt = badigadi_llm._build_retry_feedback_message(quality)
        log = badigadi_llm._build_retry_feedback_message(quality, for_log=True)
        self.assertIn('the passage beginning "zephyrine marmalade drifted ..."', prompt)
        self.assertIn('the passage at word 9 (about 7 words)', log)
        self.assertNotIn('zephyrine', log)

    def test_findings_without_messages_are_named_by_code_in_the_log(self):
        quality = {'passed': False, 'findings': [{'code': 'fixture_code', 'source_line': SENTENCE}]}
        self.assertIn(SENTENCE, badigadi_llm._build_retry_feedback_message(quality))
        self.assertEqual('findings: fixture_code',
                         badigadi_llm._build_retry_feedback_message(quality, for_log=True))

    def test_unparseable_answers_are_logged_by_length_and_fingerprint(self):
        cases = {'Response': f'Here is the text: {SENTENCE}',
                 'JSON': f'[{{"n": 1, "text": "{SENTENCE}"'}
        for label, answer in cases.items():
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                create=lambda answer=answer, **_kw: SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=answer), finish_reason='stop')], usage=None))))
            out = io.StringIO()
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp, redirect_stdout(out), \
                    patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', side_effect=lambda name, tmp=tmp: str(Path(tmp, name))):
                generate_script.call_llm_for_entries(
                    client, 'fixture', 'system', 'user', generate_script.LLMGenParams(),
                    'fixture.log', 'FIXTURE', max_retries=0)
            log = out.getvalue()
            self.assertIn(f'{label}: {len(answer)} chars, {get_text_fingerprint(answer)}', log)
            self.assertNotIn('Zephyrine', log)


class HelperTests(unittest.TestCase):
    def test_file_name_keeps_the_name_and_drops_every_directory(self):
        cases = {'/srv/tester/books/out.json': 'out.json',
                 'C:\\Users\\tester\\out.partial.json': 'out.partial.json',
                 'relative/dir/cast.json': 'cast.json',
                 # This machine's own home directory.
                 str(Path.home() / 'My Gull Book.json'): 'My Gull Book.json',
                 '~/Books/My Gull Book.json': 'My Gull Book.json',
                 'C:\\Users\\tester\\Documents\\\u9418\u306e\u97f3 \u7b2c1\u5dfb.json': '\u9418\u306e\u97f3 \u7b2c1\u5dfb.json',
                 str(Path.home() / 'Books' / 'Caf\u00e9 Gull.json'): 'Caf\u00e9 Gull.json',
                 '/srv/tester/sk-fixtureSECRETfixtureSECRET0123.json': '<redacted>',
                 '/srv/tester/forged\nError: fake line.json': '<redacted>',
                 '/srv/tester/books/': '<redacted>'}
        for path, expected in cases.items():
            with self.subTest(path):
                self.assertEqual(expected, get_safe_file_name(path))

    def test_error_keeps_its_type_and_reason_but_not_its_file(self):
        self.assertEqual('PermissionError (denied)',
                         get_safe_error(PermissionError(errno.EACCES, 'denied', '/srv/tester/x.json')))
        self.assertEqual('ValueError (x.json)', get_safe_error(ValueError('/srv/tester/x.json')))

    def test_error_messages_keep_their_details_and_lose_only_paths(self):
        cases = {
            # utils.file_lock's real message: which lock, and how long it waited.
            TimeoutError(f'Could not acquire file lock on {Path.home() / "My Books" / "book.json.lock"} '
                         'within 10 seconds.'):
                'TimeoutError (Could not acquire file lock on book.json.lock within 10 seconds.)',
            TimeoutError('Could not acquire file lock on C:\\Users\\tester\\book.json.lock within 5 seconds.'):
                'TimeoutError (Could not acquire file lock on book.json.lock within 5 seconds.)',
            TypeError('Object of type set is not JSON serializable'):
                'TypeError (Object of type set is not JSON serializable)',
            RuntimeError("[Errno 2] No such file: '/srv/tester/My Books/cast.json' (3 tries)\nsecond line"):
                "RuntimeError ([Errno 2] No such file: 'cast.json' (3 tries))",
            # A quoted relative path whose folder name holds a space.
            OSError("cannot replace 'My Books/cast.json'"): "OSError (cannot replace 'cast.json')",
            ValueError('invalid books/jane/x.json'): 'ValueError (invalid x.json)',
            ValueError('invalid ~jane/books/y.json'): 'ValueError (invalid y.json)',
            ValueError(''): 'ValueError',
        }
        for error, expected in cases.items():
            with self.subTest(expected):
                self.assertEqual(expected, get_safe_error(error))
                self.assertNotIn('tester', get_safe_error(error))
                self.assertNotIn(str(Path.home()), get_safe_error(error))

    def test_load_errors_keep_a_value_error_as_written_minus_paths(self):
        self.assertEqual('cast file cast.json: Expecting value: line 1 column 1 (char 0)',
                         get_safe_load_error(ValueError('cast file /srv/tester/cast.json: '
                                                        'Expecting value: line 1 column 1 (char 0)')))
        self.assertEqual('IsADirectoryError (Is a directory)',
                         get_safe_load_error(IsADirectoryError(errno.EISDIR, 'Is a directory', '/srv/tester/a')))
        import find_nicknames
        # One policy (Rule 15): the nickname step has no copy of its own.
        self.assertFalse(hasattr(find_nicknames, 'get_safe_registry_error'))
        self.assertIs(get_safe_load_error, find_nicknames.get_safe_load_error)
        self.assertIs(get_safe_load_error, tp.get_safe_load_error)

    def test_fingerprint_is_the_documented_sha256_prefix(self):
        # Known answers, so a developer can match a log line by hand.
        self.assertEqual('sha256:ba7816bf8f01', get_text_fingerprint('abc'))
        self.assertEqual('sha256:e3b0c44298fc', get_text_fingerprint(''))
        # Case is kept, not folded: a local copy is hashed as it is written.
        self.assertEqual('sha256:b5d4045c3f46', get_text_fingerprint('ABC'))
        self.assertEqual('sha256:' + __import__('hashlib').sha256('caf\u00e9 "x"'.encode('utf-8')).hexdigest()[:12],
                         get_text_fingerprint('caf\u00e9 "x"'))


class DiffPreviewFilterTests(unittest.TestCase):
    def test_batch_review_prefixed_diff_preview_stays_out_of_the_posted_log(self):
        # Batch review streams each book with a "[i] " prefix (routers/script.py).
        import core
        preview = 'DIFF_PREVIEW_JSON:' + json.dumps([{'before': SENTENCE, 'after': SENTENCE + '!'}])
        child = f'print("Reviewing."); print({preview!r}); print("Done.")'
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp, 'batch_review-latest.log')
            state = {'logs': [], 'cancel': False, 'pid': None, 'process': None}
            rc, own = core._stream_subprocess_to_logs([sys.executable, '-c', child], tmp, state,
                                                      log_prefix='[1] ', log_file=str(log_file))
            posted = log_file.read_text(encoding='utf-8')
        self.assertEqual(0, rc)
        self.assertEqual(['[1] Reviewing.', f'[1] {preview}', '[1] Done.'], own)
        self.assertEqual(['[1] Reviewing.', '[1] Done.'], state['logs'])
        self.assertNotIn('DIFF_PREVIEW_JSON', posted)
        self.assertIn('[1] Done.', posted)


if __name__ == '__main__':
    unittest.main()
