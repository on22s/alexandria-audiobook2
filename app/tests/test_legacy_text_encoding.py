"""Work with accents, curly quotes and Japanese on a system whose default encoding is not UTF-8.

Windows before Python 3.15 reads and writes text in the ANSI code page, unless the code
names an encoding. CI machines have no such locale. The marked classes below therefore
run in one child process that uses the C locale (ASCII), or on Windows the real ANSI code
page. The C code of Python picks that encoding at startup, so a patch cannot show it.

Set ALEXANDRIA_LEGACY_TEXT_CHILD=1 to run the test bodies directly in the locale of your
shell, for example LC_ALL=ja_JP.CP932.

Synthetic sentences only.
"""
import asyncio
import codecs
import contextlib
import copy
import functools
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import zipfile

from fastapi import BackgroundTasks
import numpy as np
import soundfile as sf

from benchmark_execution import BENCHMARK_STATE, run_benchmark_subprocess
import benchmark_fixtures
import benchmark_remote_execution
import benchmark_runner
import core  # Its imports put the repository root on sys.path, which the preparer needs.
import alexandria_preparer_rocm_compatible as preparer
import dedup_benchmark
import export_benchmark
import lmstudio_settings
from routers import lora
import pursena_lora_catalog
import pursena_lora_promotion
import pursena_lora_review
import pursena_lora_serving
from tests.lmstudio_settings_family import LMSTUDIO_SETTINGS_FAMILY
from tests.refactor_patch_helpers import patch_family
import subprocess_ownership as ownership
from tests.test_support import write_test_adapter
from tests.test_voicelab_pipeline_scripts import batch_train, load_script
from tests.test_windows_subprocess_job import JobApiFixture
import voice_dataset_merge
import windows_subprocess_job as jobs
from tests.refactor_patch_helpers import patch_family
import zanoba_preparer_annotation
import zanoba_preparer_runtime
import zanoba_preparer_transcription

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
CHILD_MARK = 'ALEXANDRIA_LEGACY_TEXT_CHILD'
# The closing quote has byte 0x9d in UTF-8, which cp1252 does not have. cp932 cannot
# read the arrow before a space.
SENTENCE = 'He said \u201cgood morning\u201d \u2192 \u7530\u4e2d\u3055\u3093, \u00c1lvaro.'
UNREADABLE = b' \xff'  # No encoding here can read this. It must not hide the rest.
# voice_analysis.py loads these. They are slow, and no test here draws anything.
PLOTS = ('matplotlib', 'matplotlib.pyplot', 'pandas', 'seaborn')
NAMES = ('Plain', 'Jos\u00e9', '\u00c1lvaro', '\u7530\u4e2d')
_legacy_classes = []


def run_legacy_classes(report_path):
    """Entry point of the child process: run the marked classes and write what failed."""
    load = unittest.defaultTestLoader.loadTestsFromTestCase
    suite = unittest.TestSuite(test for cls in _legacy_classes for test in load(cls))
    report = {test.id(): '' for test in suite}
    result = unittest.TestResult()
    suite.run(result)
    for test, details in result.failures + result.errors:
        report[test.id().split(' ')[0]] += details
    Path(report_path).write_text(json.dumps(report), encoding='ascii')


@functools.lru_cache(maxsize=1)
def get_child_report():
    environment = {**os.environ, CHILD_MARK: '1', 'LC_ALL': 'C',
                   'PYTHONUTF8': '0', 'PYTHONCOERCECLOCALE': '0'}
    environment.pop('PYTHONIOENCODING', None)
    # The unit job and the Windows job set no PYTHONPATH, and the preparer is in the repository root.
    environment['PYTHONPATH'] = os.pathsep.join((str(APP), str(ROOT)))
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder, 'report.json')
        code = 'import sys; from tests import test_legacy_text_encoding as t; t.run_legacy_classes(sys.argv[1])'
        child = subprocess.run([sys.executable, '-c', code, str(report)], cwd=APP, env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8',
                               errors='replace', timeout=600)
        if not report.is_file():
            raise AssertionError('The child process stopped early:\n' + child.stdout)
        return json.loads(report.read_text(encoding='ascii'))


def in_legacy_child(cls):
    """Run each test of this class in the child process that all marked classes share."""
    def get_wrapper(method):
        @functools.wraps(method)
        def run(self):
            if os.environ.get(CHILD_MARK):
                return method(self)
            problem = get_child_report()[self.id()]
            if problem:
                self.fail(problem)
        return run
    for name in [name for name in vars(cls) if name.startswith('test_')]:
        setattr(cls, name, get_wrapper(vars(cls)[name]))
    _legacy_classes.append(cls)
    return cls


def answer_commands(get_answer):
    """Start a real program that writes these bytes, in place of lms, ssh or taskkill."""
    real_run = subprocess.run

    def run(command, **options):
        if command[0].endswith('-smi'):  # A computer without a graphics card.
            raise FileNotFoundError(command[0])
        stdout, stderr, code = get_answer(command)
        source = (f'import sys; sys.stdout.buffer.write({stdout!r}); '
                  f'sys.stderr.buffer.write({stderr!r}); sys.exit({code})')
        return real_run([sys.executable, '-I', '-S', '-c', source], **options)
    return patch.object(subprocess, 'run', side_effect=run)


class TextFolderCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def patch(self, target, name, value):
        patcher = patch.object(target, name, value)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def write_script(self, name, source):
        path = self.root / name
        path.write_text(source, encoding='utf-8')
        return path


@in_legacy_child
class DefaultEncodingTests(TextFolderCase):
    def test_a_file_opened_without_an_encoding_does_not_give_the_text_back(self):
        """If this fails, the other classes prove nothing on this system."""
        path = self.root / 'words.txt'
        path.write_text(SENTENCE, encoding='utf-8')
        with open(path, errors='replace') as handle:
            self.assertNotEqual(SENTENCE, handle.read())


TRAINER = '''
import argparse, pathlib, sys
from types import SimpleNamespace
sys.path[:0] = [{app!r}, {root!r}]
import train_lora
from tests.test_support import write_test_adapter

class Model:
    value = 0
    def save_pretrained(self, path):
        Model.value += 1
        write_test_adapter(path, value=Model.value)
        pathlib.Path(path, 'README.md').write_text('Voice', encoding='utf-8')

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir'); parser.add_argument('--output_dir')
known, _ = parser.parse_known_args()
samples = [{{'text': {text!r}, 'audio_path': known.data_dir + '/ref.wav'}}]
args = SimpleNamespace(data_dir=known.data_dir, output_dir=known.output_dir, model_name='base',
    epochs=2, lr=1e-6, lora_r=2, lora_alpha=4, gradient_accumulation_steps=1, batch_size=1, language='English')
def save(epochs, records, **options):
    meta = train_lora.get_training_checkpoint_metadata(
        args, samples, samples[0]['audio_path'], {text!r}, epochs, 4.4, 4.4, 12.0, 0)
    return train_lora.save_training_checkpoint(Model(), known.output_dir, samples[0]['audio_path'],
                                               {text!r}, meta, records, 2, epochs, 4.4, **options)
print('[DATA] Using reference: ' + {text!r}, flush=True)
sys.stdout.buffer.write(b'A library wrote \\xff\\n')
records, _, _ = save(1, [], keep_candidate=True)
save(2, records, finalize=True)
print('[CHECKPOINT] saved \\u2192 done', flush=True)
'''


@in_legacy_child
class TrainingTests(TextFolderCase):
    """#3806: the stand-in trainer uses the real checkpoint code, without a model."""

    def setUp(self):
        super().setUp()
        self.models = self.root / 'models'
        self.manifest = self.models / 'manifest.json'
        self.dataset = self.root / 'datasets' / 'book'
        self.dataset.mkdir(parents=True)
        sf.write(self.dataset / 'ref.wav', np.full(2400, .1, dtype=np.float32), 24000)
        self.trainer = self.write_script(
            'trainer.py', TRAINER.format(app=str(APP), root=str(ROOT), text=SENTENCE))

    def start_training(self, run_process):
        """Send the real request and run the task that the route schedules."""
        for name, value in (('LORA_DATASETS_DIR', str(self.dataset.parent)),
                            ('LORA_MODELS_DIR', str(self.models)),
                            ('LORA_MODELS_MANIFEST', str(self.manifest)),
                            ('project_manager', SimpleNamespace(engine=None)),
                            ('get_unique_id', lambda *_args, **_options: 'new_voice'),
                            ('run_process', run_process),
                            ('schedule_claimed_background_task',
                             lambda tasks, _name, work, *args: tasks.add_task(work, *args)),
                            ('check_global_gpu_lock', lambda *_args, **_options: None)):
            if name in ('LORA_DATASETS_DIR', 'LORA_MODELS_DIR', 'LORA_MODELS_MANIFEST', 'project_manager', 'check_global_gpu_lock'):
                patcher = patch_family(
                    (lora, pursena_lora_catalog, pursena_lora_promotion, pursena_lora_review, pursena_lora_serving),
                    name, value)
                patcher.__enter__()
                self.addCleanup(patcher.__exit__, None, None, None)
            else:
                self.patch(lora, name, value)
        state = copy.deepcopy(core.process_state)
        self.patch(lora, 'process_state', state)
        self.patch(core, 'process_state', state)
        self.patch(core, '_init_task_log', lambda *_args, **_options: str(self.root / 'task.log'))
        tasks = BackgroundTasks()

        async def request():
            await lora.lora_start_training(
                lora.LoraTrainingRequest(name='Voice', dataset_id='book', language='english'), tasks)
            await tasks()
        asyncio.run(request())
        return state['lora_training']

    def train_voice(self):
        real_run_process = core.run_process

        def run_process(command, task_name):
            self.assertEqual('train_lora.py', command[2])
            return real_run_process([*command[:2], str(self.trainer), *command[3:]], task_name)
        return self.start_training(run_process)

    def assert_voice_is_added(self, state):
        self.assertEqual('done', state['status'], state['logs'])
        self.assertEqual(['new_voice'], [row['id'] for row in json.loads(self.manifest.read_bytes())])
        meta = json.loads((self.models / 'new_voice' / 'training_meta.json').read_bytes())
        self.assertEqual(SENTENCE, meta['ref_sample_text'])

    def test_the_app_trains_and_adds_a_voice(self):
        state = self.train_voice()
        self.assert_voice_is_added(state)
        self.assertIn('[DATA] Using reference: ' + SENTENCE, state['logs'])

    def test_the_app_adds_a_voice_whose_metadata_is_plain_utf8(self):
        def run_process(command, _task_name):
            output = Path(command[command.index('--output_dir') + 1])
            write_test_adapter(output)
            (output / 'training_meta.json').write_text(
                json.dumps({'ref_sample_text': SENTENCE}, ensure_ascii=False), encoding='utf-8')
            return 0
        self.assert_voice_is_added(self.start_training(run_process))

    def test_the_app_promotes_a_trained_candidate_and_rolls_it_back(self):
        """The app checks both voices in its own process, which has no UTF-8 mode."""
        self.assert_voice_is_added(self.train_voice())
        rows = json.loads(self.manifest.read_bytes())
        self.assertEqual(['epoch_001'], [row['id'] for row in rows[0]['evaluation_candidates']])
        rows[0]['evaluation'] = {'recommended_candidate': 'epoch_001'}
        self.manifest.write_text(json.dumps(rows), encoding='utf-8')
        meta = self.models / 'new_voice' / 'training_meta.json'
        trained = meta.read_bytes()
        self.patch(pursena_lora_promotion, '_require_current_candidate_evidence', lambda *_args, **_options: None)
        try:
            lora._promote_lora_candidate('new_voice', str(self.models), str(self.manifest))
            self.assertEqual('epoch_001', json.loads(meta.read_bytes())['candidate_id'])
            lora._rollback_lora_promotion('new_voice', str(self.models), str(self.manifest))
        except UnicodeDecodeError as error:
            self.fail(f'The app could not read its own metadata: {error}')
        self.assertEqual(trained, meta.read_bytes())

    def test_a_worker_and_its_own_child_read_files_as_utf8(self):
        words = self.root / 'words.txt'
        words.write_text(SENTENCE, encoding='utf-8')
        read = f'print(open({str(words)!r}).read(), flush=True)'
        worker = self.write_script('worker.py', (
            f'import subprocess, sys\n{read}\nsubprocess.run([sys.executable, "-c", {read!r}], check=True)\n'))
        state = {'running': False, 'logs': [], 'cancel': False, 'status': None}
        with patch.dict(core.process_state, {'_words': state}), \
                patch.object(core, '_init_task_log', return_value=str(self.root / 'task.log')):
            self.assertEqual(0, core.run_process([sys.executable, str(worker)], '_words', str(self.root)),
                             state['logs'])
        self.assertEqual([SENTENCE, SENTENCE], [line for line in state['logs'] if 'He said' in line])

    def test_voice_lab_trains_a_voice_and_shows_its_sentence(self):
        archive = self.root / 'speaker.zip'
        with zipfile.ZipFile(archive, 'w') as output:
            output.writestr('metadata.jsonl', '{"audio":"ref.wav","text":"Words"}\n')
            output.write(self.dataset / 'ref.wav', 'ref.wav')
        self.models.mkdir()
        args = SimpleNamespace(datasets_dir=str(self.root / 'extracted'), models_dir=str(self.models),
                               python=sys.executable, train_script=str(self.trainer), max_epochs=2, lr=1e-6,
                               lora_r=2, lora_alpha=4, grad_accum=1, language='english', target_loss=4.0,
                               keep_datasets=False)
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            row = batch_train.train_one(str(archive), 'speaker', 'new_voice', args)
        self.assertIsNotNone(row, shown.getvalue())
        self.assertIn('[DATA] Using reference: ' + SENTENCE, shown.getvalue())


@in_legacy_child
class CommandLineTests(TextFolderCase):
    def test_a_redirected_tool_can_print_every_character(self):
        """`tool.py > log.txt` has the ANSI code page. Text it lacks must not stop the work."""
        for tool in ('app/train_lora.py', 'tools/voice_lab/batch_train_lora.py',
                     'tools/voice_lab/voice_analysis.py', 'alexandria_batch_processor.py'):
            with self.subTest(tool=tool):
                code = ('import runpy, sys\nfrom unittest.mock import MagicMock\n'
                        f'sys.modules.update((name, MagicMock()) for name in {PLOTS})\n'
                        'sys.path[:0] = sys.argv[1:3]\nsys.argv = [sys.argv[3], "--help"]\n'
                        'try:\n    runpy.run_path(sys.argv[0], run_name="__main__")\n'
                        'except SystemExit:\n    print("shown \\u2192 \\u263a")\n')
                child = subprocess.run([sys.executable, '-c', code, str(APP), str(ROOT), str(ROOT / tool)],
                                       cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertIn(b'\\u263a', child.stdout)
                self.assertEqual(0, child.returncode, child.stdout)


@in_legacy_child
class VoiceLabStateTests(TextFolderCase):
    """#3813: Voice Lab reads its own phase evidence and writes its summary."""

    def test_finished_narrators_stay_finished_and_the_summary_is_utf8(self):
        with patch.dict(sys.modules, {name: MagicMock() for name in PLOTS}):
            analysis = load_script('voice_analysis')
        narrators, dedup, analyze = self.root / 'zips', self.root / 'dedup', self.root / 'analyze'
        (narrators / '_deduped').mkdir(parents=True)
        dedup.mkdir()
        analyze.mkdir()
        # The C locale of Linux cannot make a folder called José, so one folder holds
        # the files and each narrator has its own record.
        source, output = narrators / 'Plain' / 'one.zip', narrators / '_deduped' / 'one.zip'
        source.parent.mkdir()
        for path in (source, output):
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('metadata.jsonl', '{}\n')
        record = analysis.get_dedup_narrator_evidence(
            [source], [output], analysis.get_analysis_file_hashes([source]))
        group = {'inputs': analysis.get_analysis_file_hashes([output]), 'samples': 1}
        analysis.atomic_json_write({'status': 'complete', 'narrators': dict.fromkeys(NAMES, record)},
                                   str(dedup / 'phase_state.json'))
        analysis.atomic_json_write({'status': 'complete', 'groups': dict.fromkeys(('one', *NAMES), group)},
                                   str(analyze / 'phase_state.json'))

        dedup_state = analysis.get_completed_analysis_phase(dedup / 'phase_state.json')
        analyze_state = analysis.get_completed_analysis_phase(analyze / 'phase_state.json')
        self.assertEqual({name: (True, True) for name in NAMES}, {
            name: analysis.get_narrator_pipeline_completion(
                name, [source], narrators / '_deduped', dedup_state, analyze_state) for name in NAMES})
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                analysis.write_pipeline_summary(narrators, dedup, analyze)
            except UnicodeEncodeError as error:
                self.fail(f'The summary was not written: {error}')
        summary = (dedup / 'pipeline_summary.log').read_bytes().decode('utf-8', 'replace')
        self.assertIn('# Alexandria Pipeline Summary \u2014 ', summary)
        self.assertIn('[DONE]    Plain  (1 vols)', summary)


@in_legacy_child
class LmStudioTests(TextFolderCase):
    """#3814: lms and a remote shell write UTF-8."""
    MODELS = ('caf\u00e9', '\u00c1gua', '\u30e2\u30c7\u30eb')
    BANNER = 'Welcome \u201cAna\u201d \u2192 \u7530\u4e2d'.encode('utf-8') + UNREADABLE + b'\n'

    def setUp(self):
        super().setUp()
        found = patch_family(LMSTUDIO_SETTINGS_FAMILY, 'find_lms_binary', lambda: 'lms')
        found.__enter__()
        self.addCleanup(found.__exit__, None, None, None)

    def get_loaded_models(self):
        rows = [{'identifier': name, 'contextLength': 8192, 'parallel': 1} for name in self.MODELS]
        return json.dumps(rows, ensure_ascii=False).encode('utf-8')

    def answer(self, stdout=b'', stderr=b'', code=0):
        return answer_commands(lambda _command: (stdout, stderr, code))

    def test_a_loaded_model_shows_as_loaded(self):
        for model in self.MODELS:
            with self.subTest(model=ascii(model)):
                with self.answer(self.BANNER + self.get_loaded_models()):
                    self.assertTrue(lmstudio_settings.get_lmstudio_status(model)['loaded'])
                    try:
                        status = lmstudio_settings.get_remote_lmstudio_status('box', model)
                    except UnicodeDecodeError as error:
                        self.fail(f'The remote status raised {error}')
                self.assertTrue(status['loaded'])

    def assert_failure_reasons(self, answer, get_expected):
        """Check the message of each action that shows what lms or ssh wrote."""
        actions = {'local': lambda: lmstudio_settings.apply_lmstudio_settings('model', ideal=False),
                   'server': lambda: lmstudio_settings.ensure_remote_server_running('box', 1234),
                   'remote': lambda: lmstudio_settings.apply_remote_lmstudio_settings('box', 'model')}
        for name, action in actions.items():
            with self.subTest(action=name):
                listening = patch_family(LMSTUDIO_SETTINGS_FAMILY, '_remote_server_bound', return_value=name == 'remote')
                with answer(), listening:
                    try:
                        ok, message = action()
                    except (UnicodeDecodeError, AttributeError) as error:
                        self.fail(f'The action raised {error!r}')
                self.assertFalse(ok)
                self.assertTrue(message.startswith(get_expected(name)), ascii(message))

    def test_a_failed_reload_gives_the_reason_of_lms(self):
        reason = f'No model called \u201c{self.MODELS[2]}\u201d was found'
        self.assert_failure_reasons(lambda: self.answer(stderr=reason.encode('utf-8') + UNREADABLE, code=3),
                                    lambda _action: reason)

    def test_a_failed_reload_without_readable_output_still_reports_a_failure(self):
        """On Windows, Python gives None for a stream that it could not read."""
        silent = subprocess.CompletedProcess(['lms'], 3, None, None)
        self.assert_failure_reasons(
            lambda: patch.object(subprocess, 'run', return_value=silent),
            lambda action: 'lms load failed' if action == 'local' else 'ssh exited 3')

    def test_an_unload_message_does_not_stop_the_reload(self):
        answers = {'unload': (self.BANNER, b'', 0), 'load': (b'', b'', 0)}
        with answer_commands(lambda command: answers[command[1]]):
            try:
                ok, message = lmstudio_settings.apply_lmstudio_settings('model', ideal=False)
            except UnicodeDecodeError as error:
                self.fail(f'The reload raised {error}')
        self.assertTrue(ok, message)

    def test_the_server_binding_is_found_behind_other_text(self):
        running = json.dumps({'running': True, 'port': 1234}).encode()
        config = 'hostname box.example\nidentityfile C:\\Users\\\u00c1lvaro \u201chome\u201d\\id_ed25519\n'
        answers = {'server': (self.BANNER + running, b'', 0),
                   '-G': (self.BANNER + config.encode('utf-8'), b'', 0),
                   '-o': (self.BANNER + running, b'', 0)}
        for name, arguments in (('local', ('http://127.0.0.1:1234/v1',)),
                                ('remote', ('http://box.example:1234/v1', 'box'))):
            with self.subTest(binding=name), answer_commands(lambda command: answers[command[1]]):
                try:
                    verified, port, reason = lmstudio_settings.get_lmstudio_management_binding(*arguments)
                except (UnicodeDecodeError, AttributeError, TypeError) as error:
                    self.fail(f'The binding check raised {error!r}')
                self.assertEqual((True, 1234), (verified, port), reason)


@in_legacy_child
class PreparerTests(TextFolderCase):
    """#3815: the status lines of the preparer and of the batch processor."""

    def setUp(self):
        super().setUp()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        self.addCleanup(self.close_preparer_log, preparer.logger.handlers[:])
        preparer.logger.handlers.clear()

    def close_preparer_log(self, kept):
        """Windows does not delete a folder that holds an open log."""
        for handler in preparer.logger.handlers:
            handler.close()
        preparer.logger.handlers[:] = kept

    def run_batch_code(self, code):
        """The batch processor opens its log when Python imports it, so use a new process."""
        return subprocess.run([sys.executable, '-c', 'import alexandria_batch_processor as batch\n' + code],
                              env={**os.environ, 'PYTHONPATH': os.pathsep.join((str(APP), str(ROOT)))},
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def get_log_text(self, name):
        return next((self.root / 'logs').glob(name + '_*.log')).read_bytes().decode('utf-8', 'replace')

    def test_the_preparer_keeps_its_status_lines_in_the_log(self):
        with contextlib.redirect_stderr(io.StringIO()) as problems:
            preparer.ensure_preparer_logging()
            preparer.logger.info('\u2713 ' + SENTENCE)
        self.assertIn('\u2713 ' + SENTENCE, self.get_log_text('alexandria_preparer'))
        self.assertNotIn('Logging error', problems.getvalue())

    def test_the_batch_processor_keeps_its_status_lines_in_the_log(self):
        self.run_batch_code(f'batch.logger.info({ascii("✓ " + SENTENCE)})')
        self.assertIn('\u2713 ' + SENTENCE, self.get_log_text('alexandria_batch'))

    def test_the_batch_processor_reads_what_the_preparer_and_ffmpeg_write(self):
        (self.root / 'book.wav').write_bytes(b'audio')
        (self.root / 'model.gguf').write_bytes(b'model')
        # ffmpeg writes UTF-8 bytes into the stream of the preparer that started it.
        worker = self.write_script('worker.py', (
            f'import sys\nprint({"✓ " + SENTENCE!r}, flush=True)\n'
            f'sys.stdout.buffer.write({("ffmpeg: " + SENTENCE).encode()!r} + b" \\xff\\n")\nsys.exit(3)\n'))
        child = self.run_batch_code(
            'import sys\nreal = batch.start_owned_subprocess\n'
            f'batch.start_owned_subprocess = lambda command, **options: real([*command[:2], {str(worker)!r}], **options)\n'
            'sys.stdout.reconfigure(errors="backslashreplace")\n'
            'work = batch.BatchProcessor("model.gguf", skip_disk_check=True)\n'
            'work.process_file("book.wav", 1, 1)\nprint(work.results["failed"])\n')
        self.assertIn(b"'return_code': 3", child.stdout)
        log = self.get_log_text('alexandria_batch')
        self.assertIn('    \u2713 ' + SENTENCE, log)
        self.assertIn('    ffmpeg: ' + SENTENCE, log)

    def test_a_warning_from_ffprobe_does_not_hide_the_duration(self):
        fake = f'(b"12.5\\n", {SENTENCE.encode() + UNREADABLE!r}, 0)'
        child = self.run_batch_code(
            'from tests.test_legacy_text_encoding import answer_commands\n'
            f'with answer_commands(lambda command: {fake}):\n'
            '    print("duration", batch.get_audio_duration_seconds("book.wav"))\n')
        self.assertIn(b'duration 12.5', child.stdout)

    def test_a_whisper_failure_gives_the_reason_of_whisper(self):
        self.patch(zanoba_preparer_runtime, 'WHISPER_CPP_AVAILABLE', True)
        reason = 'cannot open ' + SENTENCE
        raw_err = reason.encode('utf-8') + UNREADABLE
        source = f'import sys; sys.stderr.buffer.write({raw_err!r}); sys.exit(2)'
        real_start = preparer.start_owned_subprocess
        with patch.object(zanoba_preparer_transcription, 'start_owned_subprocess',
                          side_effect=lambda _cmd, **opts: real_start(
                              [sys.executable, '-I', '-S', '-c', source], **opts)):
            with self.assertRaises((RuntimeError, UnicodeDecodeError)) as raised:
                preparer.transcribe_with_whisper_cpp(np.zeros(1600, dtype=np.float32))
        self.assertEqual('whisper.cpp exited with code 2: ' + reason + ' \ufffd', str(raised.exception))

    def test_the_preparer_reads_its_speaker_file(self):
        (self.root / 'model.gguf').write_bytes(b'model')
        folder = self.root / 'dataset_temp'
        folder.mkdir()
        sf.write(folder / 'audio_24k_scratch.wav', np.full(28800, .1, dtype=np.float32), 24000)
        preparer.write_json_atomic({'detected_lang': 'en', 'word_segments': [
            {'word': 'Hello.', 'start': 0, 'end': 1.2, 'confidence': 1}]}, folder / 'asr_segments.json')
        speakers = [{'start': 0, 'end': 1.2, 'speaker': SENTENCE}]
        preparer.write_json_atomic(speakers, folder / 'diarization.json')
        read = []

        class ReadEnough(Exception):
            pass

        def assign(_words, segments):
            read.append(segments)
            raise ReadEnough
        argv = ['preparer', '--audio', 'book.wav', '--model', 'model.gguf', '--phase', 'annotate',
                '--diarize', '--hf-token', 'none', '--book-title', 'Book']
        with patch.object(zanoba_preparer_runtime, 'LLAMA_CPP_AVAILABLE', True), \
                patch.object(zanoba_preparer_runtime, 'INTERVALTREE_AVAILABLE', True), \
                patch.object(preparer, 'acquire_run_lock', return_value=1), \
                patch.object(preparer, 'get_run_identity', return_value={}), \
                patch_family((zanoba_preparer_annotation, preparer), 'ensure_run_manifest'), \
                patch.object(preparer, 'validate_scratch_path'), \
                patch.object(preparer, 'is_verified_artifact', return_value=True), \
                patch.object(zanoba_preparer_annotation, '_load_llm'), \
                patch.object(zanoba_preparer_runtime, 'log_gpu_stats'), \
                patch.object(preparer, '_assign_speakers_to_words', side_effect=assign), \
                patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()):
            with contextlib.suppress(ReadEnough, UnicodeDecodeError, SystemExit):
                preparer.main()
        self.assertEqual([speakers], read)


@in_legacy_child
class TaskkillTests(TextFolderCase):
    """#3818: taskkill answers in the console code page, which Python calls `oem`."""
    GERMAN = 'Der Prozess mit PID 101 konnte nicht beendet werden. Grund: nur f\u00fcr Admin.'
    JAPANESE = '\u30d7\u30ed\u30bb\u30b9\u3092\u5f37\u5236\u7d42\u4e86\u3067\u304d\u307e\u305b\u3093\u3002'

    def get_refusals(self):
        """Give each reason with a taskkill that writes it in the code page of its country."""
        if sys.platform == 'win32':
            reason = next((text for text in (self.GERMAN, self.JAPANESE)
                           if text.encode('oem', 'ignore').decode('oem') == text), 'Access is denied.')
            yield reason, answer_commands(lambda _command: (b'', reason.encode('oem') + b' \x81', 128))
            return
        # Only Windows has the `oem` codec. The last byte is half a character in cp932.
        for page, reason in (('cp850', self.GERMAN), ('cp932', self.JAPANESE)):
            def find_oem(name, page=page):
                return codecs.lookup(page) if name == 'oem' else None
            codecs.register(find_oem)
            try:
                answer = reason.encode(page) + b' \x81'
                yield reason, answer_commands(lambda _command, answer=answer: (b'', answer, 128))
            finally:
                codecs.unregister(find_oem)

    def test_a_refused_cancel_logs_the_reason_of_windows(self):
        with patch.object(jobs, 'get_windows_job_api', return_value=JobApiFixture()):
            job = jobs.WindowsSubprocessJob()
        self.addCleanup(job.close)
        for reason, refuse in self.get_refusals():
            with self.subTest(reason=ascii(reason)):
                with refuse, self.assertRaises((OSError, UnicodeDecodeError)) as raised:
                    job.request_termination(owner_pid=100, timeout=30)
                with patch.object(ownership, 'sys', SimpleNamespace(platform='win32')), \
                        self.assertLogs(ownership.logger, logging.WARNING) as logged:
                    ownership.log_subprocess_stop_fallback(raised.exception, 'Cancel requested')
                self.assertIn('): ' + reason, logged.records[0].getMessage())

    def test_a_refused_forced_stop_keeps_the_reason_of_windows(self):
        for reason, refuse in self.get_refusals():
            with self.subTest(reason=ascii(reason)):
                with refuse, self.assertLogs(ownership.logger, logging.WARNING):
                    with self.assertRaises((OSError, UnicodeDecodeError)) as raised:
                        ownership.terminate_windows_process_tree(101, force=True)
                kept = getattr(raised.exception.__cause__, 'stderr', None) or ''
                self.assertTrue(kept.startswith(reason), ascii(kept))


@in_legacy_child
class BenchmarkTests(TextFolderCase):
    def test_the_m4b_benchmark_reads_a_chapter_title(self):
        media = {'streams': [{'codec_name': 'aac'}], 'format': {'duration': '1.0'},
                 'chapters': [{'start_time': '0', 'end_time': '1', 'tags': {'title': SENTENCE}}]}
        fixture = {'chunks': [], 'audio_sha256': {}, 'per_chunk_chapters': False}

        def merge(manager, **_options):
            Path(manager.root_dir, 'audiobook.m4b').write_bytes(b'book')
            return True, ''
        self.patch(export_benchmark.ProjectManager, 'merge_m4b', merge)
        answer = json.dumps(media, ensure_ascii=False).encode('utf-8')
        with answer_commands(lambda _command: (answer, UNREADABLE, 0)):
            try:
                result = export_benchmark.execute_payload(
                    {'stage': 'm4b_export', 'fixture': fixture, 'source_root': str(self.root)})
            except UnicodeDecodeError as error:
                self.fail(f'The benchmark stopped: {error}')
        self.assertEqual(('passed', SENTENCE), (result['status'], result['media']['chapters'][0]['tags']['title']))

    def test_a_login_banner_does_not_stop_a_remote_benchmark(self):
        folder = '/tmp/alexandria-dedup.abcdefghij'
        token = BENCHMARK_STATE.set({'cancel': False})  # A benchmark that the app started.
        self.addCleanup(BENCHMARK_STATE.reset, token)
        with answer_commands(lambda _command: (f'\u2554\u2550\u2557\n{folder}\n'.encode('utf-8'), UNREADABLE, 0)):
            try:
                created = benchmark_runner.create_remote_benchmark_dataset_directory('box', 'dedup')
                benchmark_runner.apply_remote_benchmark_asset_cleanup('box', created, 'dedup')
            except UnicodeDecodeError as error:
                self.fail(f'The benchmark stopped: {error}')
        self.assertEqual(folder, created)

    def test_a_login_banner_does_not_hide_that_a_remote_benchmark_stopped(self):
        """The connection ends without the stop line, so the app asks for the receipt and then removes it."""
        state = {'cancel': False}
        token = BENCHMARK_STATE.set(state)
        self.addCleanup(BENCHMARK_STATE.reset, token)

        def start(_command, **options):
            process = subprocess.Popen([sys.executable, '-I', '-S', '-c', 'print("finished")'],
                                       stdout=options['stdout'], stderr=options['stderr'])
            process.wait(timeout=60)
            return process
        self.patch(benchmark_remote_execution, 'start_owned_subprocess', start)
        questions = []

        def answer(command):
            questions.append(command[2])
            receipt = 'BENCHMARK_RECEIPT=' + command[2].split()[-1]
            return f'\u2554\u2550\u2557\n{receipt}\n'.encode('utf-8'), UNREADABLE, 0
        with answer_commands(answer):
            try:
                result = run_benchmark_subprocess(['ssh', 'box', 'python3 /srv/app/dedup_benchmark.py'],
                                                  capture_output=True, text=True, timeout=60)
            except (UnicodeDecodeError, AttributeError) as error:
                self.fail(f'The benchmark stopped: {error}')
        self.assertEqual(('finished', 2, []), (result.stdout.strip(), len(questions), state['processes']))


DEDUP_STAND_IN = '''
import json, pathlib, shutil, sys
zips, output = (pathlib.Path(sys.argv[sys.argv.index(name) + 1]) for name in ('--zips2', '--dedup-out'))
output.mkdir()
(zips / '_deduped').mkdir()
shutil.copy(zips / 'benchmark_narrator' / 'volume_01.zip', zips / '_deduped' / 'voice.zip')
(output / 'dedup_clusters.json').write_text(json.dumps(
    {'narrators': {'benchmark_narrator': {'similarity_matrix': [[1, 0.5]], 'clusters': []}}}))
'''


class LineSeparatorTests(unittest.TestCase):
    """#3816: JSON may hold U+2028, U+2029 and U+0085 inside a sentence, on every system."""
    TEXTS = tuple(f'one{character}two' for character in '\u2028\u2029\u0085')

    def get_lines(self):
        # app/routers/dataset_builder.py writes its records like this.
        return ''.join(json.dumps({'audio_filepath': f'{index}.wav', 'text': text}, ensure_ascii=False) + '\n'
                       for index, text in enumerate(self.TEXTS)).encode('utf-8')

    def write_dataset(self, path):
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('metadata.jsonl', self.get_lines())
            for index in range(len(self.TEXTS)):
                audio = io.BytesIO()
                sf.write(audio, np.full(2400, .1 + index / 10, dtype=np.float32), 24000, format='WAV')
                archive.writestr(f'{index}.wav', audio.getvalue())
        return path

    def get_texts(self, read):
        try:
            return tuple(row['text'] for row in read())
        except ValueError as error:
            self.fail(f'The dataset was refused: {error}')

    def test_a_merge_accepts_the_dataset_and_keeps_every_sentence(self):
        with tempfile.TemporaryDirectory() as folder:
            source, merged = Path(folder, 'source.zip'), Path(folder, 'merged.zip')
            self.write_dataset(source)

            def merge():
                voice_dataset_merge.merge_voice_datasets([source], merged)
                with zipfile.ZipFile(merged) as archive:
                    return [json.loads(line) for line in archive.read('metadata.jsonl').splitlines()]
            self.assertEqual(self.TEXTS, self.get_texts(merge))

    def test_the_benchmark_fixtures_read_every_sentence(self):
        self.assertEqual(self.TEXTS, self.get_texts(
            lambda: benchmark_fixtures._load_jsonl_entries(self.get_lines(), 'dataset')))

    def test_the_dedup_benchmark_reads_its_fixture_and_the_result(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder, 'dataset')
            with zipfile.ZipFile(self.write_dataset(Path(folder, 'source.zip'))) as archive:
                archive.extractall(dataset)
            script = Path(folder, 'analysis.py')
            script.write_text(DEDUP_STAND_IN, encoding='utf-8')
            metadata = dataset / 'metadata.jsonl'
            metadata.write_bytes(self.get_lines() * 2)
            digest = dedup_benchmark.get_file_sha256
            fixture = {'root_dir': folder, 'dataset_path': 'dataset', 'seed': 1,
                       'samples_per_volume': len(self.TEXTS), 'metadata_sha256': digest(metadata),
                       'audio_sha256': {path.name: digest(path) for path in dataset.glob('*.wav')}}
            try:
                result = dedup_benchmark.execute_fixture(fixture, sys.executable, str(script))
            except ValueError as error:
                self.fail(f'The dataset was refused: {error}')
        self.assertEqual([len(self.TEXTS)], [row['sample_count'] for row in result['output_zips']])


if __name__ == '__main__':
    unittest.main()
