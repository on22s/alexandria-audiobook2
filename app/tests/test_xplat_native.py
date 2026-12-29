"""Keep the native job matrix, dispatch rules and minimal environments in sync."""
import contextlib
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from local_unit_shards import get_git_environment
from tests import xplat_native as native


WORKFLOWS = Path(__file__).resolve().parents[2] / '.github/workflows'
QWEN, SOUND, TTS, REPORTS, SOURCE = (
    'qwen-readalong', 'sound-assets', 'external-tts-lifetime', 'reports-checkjs', 'source-upload-publication')


def get_workflow(name):
    return yaml.safe_load((WORKFLOWS / f'{name}.yml').read_text(encoding='utf-8'))


class NativeWorkflowTests(unittest.TestCase):
    def test_one_independent_job_per_os_keeps_both_macos_versions(self):
        workflow = get_workflow('xplat-native')
        self.assertEqual({'contents': 'read'}, workflow['permissions'])
        self.assertEqual({'pull_request', 'merge_group'}, set(workflow[True]))
        self.assertEqual(['native'], list(workflow['jobs']))
        job = workflow['jobs']['native']
        self.assertEqual({'fail-fast': False, 'matrix': {'os': ['ubuntu-latest', 'windows-latest', 'macos-latest']}},
                         job['strategy'])
        self.assertEqual('${{ matrix.os }}', job['runs-on'])
        self.assertEqual("${{ matrix.os == 'ubuntu-latest' && 'xplat-linux' || matrix.os == 'windows-latest' "
                         "&& 'xplat-windows' || 'xplat-macos' }}", job['name'])
        self.assertEqual('macos-15', get_workflow('macos-owner-probe')['jobs']['native-prerequisites']['runs-on'])
        self.assertEqual('app', job['defaults']['run']['working-directory'])
        self.assertNotIn('if', job)
        self.assertNotIn('continue-on-error', job)
        self.assertFalse(any('continue-on-error' in step for step in job['steps']))
        self.assertEqual({QWEN: 20, SOUND: 15, TTS: 10, REPORTS: 10, SOURCE: 5},
                         {name: suite['timeout-minutes'] for name, suite in native.SUITES.items()})
        self.assertGreaterEqual(job['timeout-minutes'], sum(s['timeout-minutes'] for s in native.SUITES.values()))
        paths = workflow[True]['pull_request']['paths']
        self.assertEqual({p for suite in native.SUITES.values() for p in suite['paths']} | {native.SHARED[0]},
                         set(paths))
        for name in native.SUITES:
            self.assertFalse((WORKFLOWS / f'{name}.yml').exists())

    def test_setup_and_run_use_the_selected_suites(self):
        steps = get_workflow('xplat-native')['jobs']['native']['steps']
        actions = [step['uses'].split('@')[0] for step in steps if 'uses' in step]
        self.assertEqual(['actions/checkout', 'actions/setup-python', 'actions/setup-node',
                          'astral-sh/setup-uv', 'actions/cache'], actions)
        self.assertEqual(0, steps[0]['with']['fetch-depth'])
        self.assertEqual('3.14', steps[1]['with']['python-version'])
        self.assertEqual('select', steps[2]['id'])
        self.assertEqual('python -m tests.xplat_native select', steps[2]['run'])
        self.assertEqual("steps.select.outputs.node == 'true'", steps[3]['if'])
        for step in steps[4:-1]:
            self.assertTrue(step['if'].startswith("steps.select.outputs.audio == 'true'"), step)
        self.assertEqual("apt-ffmpeg-${{ steps.codec-deps.outputs.image }}-v1", steps[6]['with']['key'])
        self.assertIn("runner.os == 'macOS'", steps[8]['if'])
        self.assertIn("runner.os == 'Windows'", steps[9]['if'])
        self.assertIn("('ffmpeg', 'ffprobe')", steps[10]['run'])
        self.assertNotIn('if', steps[-1])
        self.assertEqual('${{ steps.select.outputs.suites }}', steps[-1]['env']['XPLAT_SUITES'])
        self.assertEqual('utf-8', steps[-1]['env']['PYTHONIOENCODING'])
        self.assertRegex(steps[-1]['run'], r'^python -m tests\.xplat_native run --workers [1-9]$')

    def test_node_uses_each_tools_own_lockfile(self):
        for workflow, tool in [('xplat-native', 'typecheck'), ('eslint', 'eslint')]:
            job, = get_workflow(workflow)['jobs'].values()
            node, = [step for step in job['steps'] if step.get('uses', '').startswith('actions/setup-node@')]
            self.assertEqual({'node-version': '26', 'cache': 'npm',
                              'cache-dependency-path': f'tools/{tool}/package-lock.json'}, node['with'])
            self.assertTrue((native.ROOT / node['with']['cache-dependency-path']).is_file())

    def test_path_selection_uses_pr_history_even_when_base_moves_and_files_are_renamed(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            environment = get_git_environment()

            def git(*args):
                return subprocess.check_output(['git', '-c', 'commit.gpgSign=false', '-c', 'user.name=GPT-6.3 Astra',
                                                '-c', 'user.email=noreply@openai.com', *args],
                                               cwd=repo, text=True, env=environment).strip()

            def commit(path):
                file = repo / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(path, encoding='utf-8')
                git('add', '-A')
                git('commit', '-qm', 'Fixture')
                return git('rev-parse', 'HEAD')

            git('init', '-q')
            start = commit('tools/typecheck/original name.ts')
            base = commit('app/tts.py')
            git('checkout', '-q', '--detach', start)
            (repo / 'tools/typecheck/original name.ts').rename(repo / 'moved.ts')
            head = commit('docs/readme')
            event = {'pull_request': {'base': {'sha': base}, 'head': {'sha': head}}}
            self.assertEqual([REPORTS], native.select_suites('pull_request', event, repo))
            for path, expected in [
                ('app/routers/script.py', [QWEN, REPORTS, SOURCE]),
                ('app/source_upload_stage.py', [QWEN, SOUND, SOURCE]),
                ('app/project.py', [QWEN, SOUND, TTS]),
                ('tools/ci/install_ffmpeg_windows.ps1', [QWEN, SOUND, TTS]),
                ('app/tests/deep/other.py', [QWEN]),
                ('tools/verify_m4b_cover_output.py', [SOUND]),
                ('epub_html5_helper.py', [QWEN]),
                ('gpu_stats.py', [TTS]),
                ('app/static/js/app-new.js', [QWEN, REPORTS]),
                ('app/static/js/app-nested/file.js', [QWEN]),
                *[(path, list(native.SUITES)) for path in native.SHARED],
            ]:
                with self.subTest(path=path):
                    before = git('rev-parse', 'HEAD')
                    event = {'pull_request': {'base': {'sha': before}, 'head': {'sha': commit(path)}}}
                    self.assertEqual(expected, native.select_suites('pull_request', event, repo))
            with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)):
                self.assertEqual(list(native.SUITES), native.select_suites('pull_request', event, repo))
            with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 128)):
                with self.assertRaisesRegex(RuntimeError, 'git diff failed'):
                    native.select_suites('pull_request', event, repo)

    def test_merge_groups_need_no_pr_and_emit_the_full_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            event, output = Path(folder, 'event'), Path(folder, 'out')
            event.write_text('{}', encoding='utf-8')
            with patch.dict(os.environ, GITHUB_EVENT_NAME='merge_group', GITHUB_EVENT_PATH=str(event),
                            GITHUB_OUTPUT=str(output)), patch.object(sys, 'argv', ['xplat_native', 'select']):
                native.main()
            self.assertEqual(['suites=' + ' '.join(native.SUITES), 'audio=true', 'node=true'],
                             output.read_text(encoding='utf-8').splitlines())

    def test_native_command_groups_keep_platform_gates_and_install_order(self):
        def commands(name, windows=False):
            return [step['run'] for step in native.get_steps(native.SUITES[name], windows)]

        for windows in (True, False):
            qwen = commands(QWEN, windows)
            self.assertEqual(2 if windows else 3, len(qwen))
            self.assertNotRegex(qwen[0], r'\b(torch|transformers|peft)\b')
            self.assertIn('-c constraints-fastapi.txt', qwen[0])
            self.assertEqual(26, qwen[-1].count('tests.test_'))
            self.assertIn('tests.test_audio_take_history.AudioTakeHistoryTests.test_source_hardlinks_refuse_without_symlink_privilege', qwen[-1])
            for command in qwen[1:]:
                self.assertIn('result.testsRun > 0 and result.wasSuccessful() and not result.skipped', command)
            if not windows:
                self.assertIn("['tests.test_qwen_review_v2_native_symlinks', 'tests.test_audio_take_history']", qwen[1])
            source = commands(SOURCE, windows)
            self.assertEqual([5] if windows else [5, 4], [step.count('tests.test_') for step in source])
            for command in source:
                self.assertTrue(command.startswith('python -S -m unittest '))
        install, versions, audio, cover, budget, routes, uploads = commands(SOUND)
        self.assertNotIn('fastapi', install)
        for word in ('ffmpeg -version', 'ffprobe -version', 'soundfile.__libsndfile_version__'):
            self.assertIn(word, versions)
        self.assertEqual(12, audio.count('tests.test_'))
        self.assertEqual('python ../tools/verify_m4b_cover_output.py', cover)
        self.assertEqual('python -m unittest tests.test_m4b_cover_pixel_budget -v', budget)
        self.assertIn('-c constraints-fastapi.txt', routes)
        self.assertIn('fastapi==', routes)
        self.assertEqual(4, uploads.count('tests.test_'))
        install, tests = commands(TTS)
        self.assertEqual({'numpy', 'soundfile', 'pydub', 'audioop-lts', 'gradio_client', 'pydantic'},
                         set(re.findall(r"'([\w-]+)==", install)))
        self.assertNotIn('fastapi', install)
        self.assertEqual(7, tests.count('tests.test_'))
        install, check, tests = commands(REPORTS)
        self.assertEqual('npm ci --ignore-scripts --no-audit --no-fund', install)
        self.assertEqual('npm --prefix tools/typecheck run check', check)
        self.assertEqual(5, tests.count('tests.test_'))

    def test_parallel_workers_really_use_isolated_directories_and_interpreters(self):
        seen = {}
        installs = []
        reports = []

        def capture(command, *, cwd, env, **kwargs):
            key = env['GPU_LOCK']
            seen[key] = env.copy()
            self.assertTrue(Path(env['TMPDIR']).is_dir())
            self.assertEqual(env['TEMP'], env['TMPDIR'])
            self.assertEqual(env['TMP'], env['TMPDIR'])
            self.assertTrue(Path(env['ALEXANDRIA_DATA_DIR']).is_dir())
            if command[:3] == ['uv', 'pip', 'install']:
                self.assertEqual('--python', command[3])
                installs.append(command[4])
                self.assertNotIn('--system', command)
            if command[1:2] == ['-c'] and 'unittest' in command[2]:
                self.assertEqual(('0', '1', 'utf-8'), (env['PYTHONOPTIMIZE'], env['PYTHONUTF8'], env['PYTHONIOENCODING']))
                self.assertIn(command[0], installs)
            if command[1:2] in (['ci'], ['--prefix']):
                reports.append(cwd)
            return subprocess.CompletedProcess(command, 0, b'Ran 1 test in 0.1s\nOK\n')

        with patch.object(native, 'cache_common_directory', return_value='common'), \
                patch.object(subprocess, 'run', side_effect=capture), contextlib.redirect_stdout(io.StringIO()):
            native.run_suites(list(native.SUITES), workers=3)
        self.assertEqual(5, len(seen))
        for key in ('TMPDIR', 'ALEXANDRIA_DATA_DIR', 'NUMBA_CACHE_DIR'):
            self.assertEqual(5, len({env[key] for env in seen.values()}))
        self.assertEqual(4, len(installs))
        self.assertEqual(3, len(set(installs)))
        self.assertNotIn(sys.executable, installs)
        self.assertEqual([native.ROOT / 'tools/typecheck', native.ROOT], reports)

    def test_empty_skipped_and_failed_suites_cannot_pass_or_cancel_siblings(self):
        with self.assertRaises(ValueError):
            native.run_suites([], workers=1)
        for output in (b'Ran 0 tests in 0s\nOK', b'Ran 2 tests in 0s\nOK (skipped=1)'):
            with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, output)), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'without skips'):
                native.run_suite(SOURCE, 'common')
        with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 1, b'failed')), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(subprocess.CalledProcessError):
            native.run_suite(SOURCE, 'common')

        def fail_qwen(name, common):
            if name == QWEN:
                raise RuntimeError('failed')

        for workers in (1, 3):
            with patch.object(native, 'cache_common_directory', return_value='common'), \
                    patch.object(native, 'run_suite', side_effect=fail_qwen) as run, \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, QWEN):
                native.run_suites([QWEN, SOUND], workers)
            self.assertCountEqual([QWEN, SOUND], [call.args[0] for call in run.call_args_list])
