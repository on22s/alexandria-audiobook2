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

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

from local_unit_shards import get_git_environment
import skip_registry
from skip_registry import MATCH_EXACT, get_reason_key
from tests import xplat_native as native


WORKFLOWS = Path(__file__).resolve().parents[2] / '.github/workflows'
QWEN, SOUND, TTS, REPORTS, SOURCE = (
    'qwen-readalong', 'sound-assets', 'external-tts-lifetime', 'reports-checkjs', 'source-upload-publication')


READABLE = st.text(max_size=30).filter(lambda text: ' ... skipped ' not in text)


def get_workflow(name):
    return yaml.safe_load((WORKFLOWS / f'{name}.yml').read_text(encoding='utf-8'))


class NativeWorkflowTests(unittest.TestCase):
    def test_one_independent_job_per_os_keeps_both_macos_versions(self):
        workflow = get_workflow('xplat-native')
        self.assertEqual({'contents': 'read'}, workflow['permissions'])
        self.assertEqual({
            'group': "xplat-native-${{ github.event_name == 'pull_request' && github.ref || github.run_id }}",
            'cancel-in-progress': "${{ github.event_name == 'pull_request' }}",
        }, workflow['concurrency'])
        self.assertEqual({'pull_request', 'merge_group'}, set(workflow[True]))
        self.assertEqual(['native'], list(workflow['jobs']))
        job = workflow['jobs']['native']
        self.assertEqual({'fail-fast': False,
                          'matrix': {'os': ['ubuntu-latest', 'ubuntu-24.04-arm', 'windows-latest', 'macos-latest']}},
                         job['strategy'])
        self.assertEqual('${{ matrix.os }}', job['runs-on'])
        self.assertEqual(
            "${{ case(matrix.os == 'ubuntu-latest', 'xplat-linux', "
            "matrix.os == 'ubuntu-24.04-arm', 'xplat-linux-arm64', "
            "matrix.os == 'windows-latest', 'xplat-windows', 'xplat-macos') }}",
            job['name'],
        )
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
        self.assertIs(False, steps[0]['with']['persist-credentials'])
        self.assertEqual('3.14', steps[1]['with']['python-version'])
        self.assertEqual('select', steps[2]['id'])
        self.assertEqual('python -m tests.xplat_native select', steps[2]['run'])
        self.assertEqual("steps.select.outputs.node == 'true'", steps[3]['if'])
        self.assertIs(False, steps[4]['with']['enable-cache'])
        for step in steps[4:-1]:
            self.assertTrue(step['if'].startswith("steps.select.outputs.audio == 'true'"), step)
        self.assertEqual("apt-ffmpeg-${{ steps.codec-deps.outputs.image }}-${{ runner.arch }}-v1",
                         steps[6]['with']['key'])
        self.assertIn("runner.os == 'macOS'", steps[8]['if'])
        self.assertIn("runner.os == 'Windows'", steps[9]['if'])
        self.assertIn("('ffmpeg', 'ffprobe')", steps[10]['run'])
        self.assertNotIn('if', steps[-1])
        self.assertEqual('${{ steps.select.outputs.suites }}', steps[-1]['env']['XPLAT_SUITES'])
        self.assertEqual('utf-8', steps[-1]['env']['PYTHONIOENCODING'])
        self.assertRegex(steps[-1]['run'], r'^python -m tests\.xplat_native run --workers [1-9]$')

    def test_node_uses_each_tools_own_lockfile(self):
        groups = []
        for workflow, tool in [('xplat-native', 'typecheck'), ('eslint', 'eslint')]:
            parsed = get_workflow(workflow)
            self.assertEqual({
                'group': f"{workflow}-${{{{ github.event_name == 'pull_request' && github.ref || github.run_id }}}}",
                'cancel-in-progress': "${{ github.event_name == 'pull_request' }}",
            }, parsed['concurrency'])
            groups.append(parsed['concurrency']['group'])
            job, = parsed['jobs'].values()
            node, = [step for step in job['steps'] if step.get('uses', '').startswith('actions/setup-node@')]
            self.assertEqual({'node-version': '26', 'cache': 'npm',
                              'cache-dependency-path': f'tools/{tool}/package-lock.json'}, node['with'])
            self.assertTrue((native.ROOT / node['with']['cache-dependency-path']).is_file())
        groups.extend(get_workflow(name)['concurrency']['group'] for name in ('tests', 'oldest-python'))
        self.assertEqual(len(groups), len(set(groups)))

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

    def test_setup_outputs_follow_the_selected_suites(self):
        self.assertEqual(('.github/workflows/xplat-native.yml', 'app/tests/__init__.py',
                          'app/tests/xplat_native.py', 'app/tests/xplat_suites.json',
                          'app/local_unit_shards.py', 'app/skip_registry.py'), native.SHARED)
        # The Windows publication run is the one with registered skips.
        self.assertIn('app/tests/windows_only_skip_baseline.txt', native.SUITES[SOURCE]['paths'])
        for names, audio, node in [([REPORTS], 'false', 'true'), ([SOURCE], 'false', 'false'), ([TTS], 'true', 'false'),
                                   ([QWEN, SOURCE], 'true', 'false'), ([SOUND, REPORTS], 'true', 'true')]:
            with self.subTest(names=names), tempfile.TemporaryDirectory() as folder:
                event, output = Path(folder, 'event'), Path(folder, 'out')
                event.write_text('{}', encoding='utf-8')
                with patch.dict(os.environ, GITHUB_EVENT_NAME='pull_request', GITHUB_EVENT_PATH=str(event),
                                GITHUB_OUTPUT=str(output)), patch.object(sys, 'argv', ['xplat_native', 'select']), \
                        patch.object(native, 'select_suites', return_value=names):
                    native.main()
                self.assertEqual(['suites=' + ' '.join(names), f'audio={audio}', f'node={node}'],
                                 output.read_text(encoding='utf-8').splitlines())

    def test_each_command_gets_only_what_is_left_of_its_suites_time(self):
        ticks, timeouts = [1000.0, 1030.0, 1290.0], []

        def capture(command, *, timeout, **kwargs):
            timeouts.append(timeout)
            return subprocess.CompletedProcess(command, 0, b'Ran 1 test in 0.1s\nOK\n')

        with patch.object(native.time, 'monotonic', side_effect=lambda: ticks.pop(0) if len(ticks) > 1 else ticks[0]), \
                patch.object(subprocess, 'run', side_effect=capture), contextlib.redirect_stdout(io.StringIO()):
            native.run_suite(SOURCE, 'common')
        # Five minutes for the suite: 30 s were gone before the first command and 290 s before the second.
        self.assertEqual(5, native.SUITES[SOURCE]['timeout-minutes'])
        self.assertEqual([270.0, 10.0][:len(timeouts)], timeouts)
        self.assertEqual(len(native.get_steps(native.SUITES[SOURCE], os.name == 'nt')), len(timeouts))

    def test_a_real_unittest_command_is_judged_from_what_it_prints(self):
        suite = {'paths': [], 'timeout-minutes': 5,
                 'steps': [{'name': 'Real run', 'run': 'python -m unittest tests.test_ci_ffmpeg_fallback'}]}
        with patch.dict(native.SUITES, {'real': suite}), contextlib.redirect_stdout(io.StringIO()) as printed:
            native.run_suite('real', 'common')
        # unittest reports on the error stream; the verdict needs that stream too.
        self.assertRegex(printed.getvalue(), r'(?m)^Ran [1-9]\d* tests? in ')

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
        self.assertTrue(tests.endswith(' -v'))
        for suite_name, suite in native.SUITES.items():
            for step in suite['steps']:
                if 'unittest' in step['run']:
                    self.assertTrue(
                        ' -v' in step['run'] or 'verbosity=2' in step['run'],
                        f"{suite_name} step {step['name']!r} must run unittest verbosely",
                    )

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
            self.assertNotIn('PYTHONPATH', env)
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
                patch.dict(os.environ, PYTHONPATH='inherited', PYTHONIOENCODING='latin-1'), \
                patch.object(subprocess, 'run', side_effect=capture), contextlib.redirect_stdout(io.StringIO()):
            native.run_suites(list(native.SUITES), workers=3)
        self.assertEqual(5, len(seen))
        # The separate jobs set no output encoding, except the Qwen job.
        self.assertEqual([None] * 4 + ['utf-8'], sorted((env.get('PYTHONIOENCODING') for env in seen.values()), key=str))
        for key in ('TMPDIR', 'ALEXANDRIA_DATA_DIR', 'NUMBA_CACHE_DIR'):
            self.assertEqual(5, len({env[key] for env in seen.values()}))
        self.assertEqual(4, len(installs))
        self.assertEqual(3, len(set(installs)))
        self.assertNotIn(sys.executable, installs)
        self.assertEqual([native.ROOT / 'tools/typecheck', native.ROOT], reports)

    def test_workers_keep_the_runners_temporary_alias_but_a_canonical_data_folder(self):
        seen = []

        def capture(command, *, env, **kwargs):
            seen.append(env)
            return subprocess.CompletedProcess(command, 0, b'Ran 1 test in 0.1s\nOK\n')

        with tempfile.TemporaryDirectory() as folder:
            real = Path(folder).resolve()
            (real / 'other').mkdir()
            (real / 'xp').mkdir()
            # A second spelling of the same folder stands in for macOS /var and Windows short names.
            alias = os.path.join(str(real), 'other', os.pardir, 'xp')
            with patch.object(native, 'RUNNER_TEMP_DIR', os.path.dirname(alias)), \
                    patch.object(tempfile, 'TemporaryDirectory', return_value=contextlib.nullcontext(alias)) as create, \
                    patch.object(subprocess, 'run', side_effect=capture), contextlib.redirect_stdout(io.StringIO()):
                native.run_suite(SOURCE, 'common')
            self.assertEqual(os.path.dirname(alias), create.call_args.kwargs['dir'])
            self.assertTrue(seen)
            for env in seen:
                self.assertEqual(os.path.join(alias, 'tmp'), env['TMPDIR'])
                self.assertEqual((env['TMPDIR'],) * 2, (env['TEMP'], env['TMP']))
                self.assertNotEqual(os.path.realpath(env['TMPDIR']), env['TMPDIR'])
                self.assertEqual(str(real / 'xp' / 'tmp'), os.path.realpath(env['TMPDIR']))
                self.assertEqual(str(real / 'xp' / 'data'), env['ALEXANDRIA_DATA_DIR'])

    def test_a_fresh_dispatcher_keeps_the_spelling_of_the_runners_temporary_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            real = Path(folder).resolve() / 'real'
            real.mkdir()
            alias = real
            if os.name != 'nt':
                # A link stands in for macOS /var. Windows resolves nothing, so both names stay equal there.
                alias = real.with_name('alias')
                alias.symlink_to(real, target_is_directory=True)
            environment = {**get_git_environment(), 'TMPDIR': str(alias), 'TEMP': str(alias), 'TMP': str(alias)}
            printed = subprocess.check_output(
                [sys.executable, '-c', 'import tempfile, tests; print(tests.RUNNER_TEMP_DIR); print(tempfile.gettempdir())'],
                cwd=native.APP, env=environment, text=True).splitlines()
        # The tests resolve their own folder. The dispatcher must still hand the runner's spelling to its workers.
        self.assertEqual([str(alias), str(real)], printed)

    def test_only_a_registered_native_windows_skip_may_skip(self):
        output = (
            'test_directory_anchored_move_refuses_overwrite_and_path_traversal (tests.test_source_upload_publication.'
            'SourceUploadPublicationTests.test_directory_anchored_move_refuses_overwrite_and_path_traversal) ... '
            "skipped 'Directory descriptor moves are not available on Windows'\n"
            'test_probe_propagates_resource_errors (tests.test_book_exchange_primitive.NativeExchangeTests.'
            "test_probe_propagates_resource_errors)\nA line from a docstring ... skipped 'native name exchange'\n"
            'test_other (tests.test_source_upload_stage.Case.test_other) ... ok\n\n'
            '----------------------------------------------------------------------\n'
            'Ran 73 tests in 0.871s\n\nOK (skipped=2)\n')
        self.assertEqual([], native.get_unittest_problems(output, 'win32'))
        self.assertEqual([], native.get_unittest_problems(output.replace('\n', '\r\n'), 'win32'))
        # The dispatcher must use the host platform when it checks a successful command.
        completed = subprocess.CompletedProcess([], 0, output.encode())
        with patch.object(native, 'prepare_worker_environment', return_value={}), \
                patch.object(subprocess, 'run', return_value=completed), contextlib.redirect_stdout(io.StringIO()):
            with patch.object(sys, 'platform', 'win32'):
                native.run_suite(SOURCE, 'common')
            with patch.object(sys, 'platform', 'linux'), self.assertRaisesRegex(RuntimeError, 'native Windows'):
                native.run_suite(SOURCE, 'common')
        for platform in ('linux', 'darwin'):
            self.assertIn('only a native Windows shard may skip', ' '.join(native.get_unittest_problems(output, platform)))
        unregistered = output.replace('NativeExchangeTests', 'ExchangeMarshallingTests')
        self.assertEqual(['unregistered skip: tests.test_book_exchange_primitive.ExchangeMarshallingTests.'
                          'test_probe_propagates_resource_errors'], native.get_unittest_problems(unregistered, 'win32'))
        for changed in (output.replace('skipped=2', 'skipped=3'), output + 'OK (skipped=2)\n',
                        output.replace(' (skipped=2)', ''), output.replace('skipped=2', 'skipped=0'),
                        output.replace('skipped=2', 'skipped=bad'), output + 'Ran 0 tests in 0s\nOK\n',
                        output.replace('Ran 73 tests', 'Ran 0 tests'), output.replace('Ran 73 tests in', 'Ran')):
            with self.subTest(changed=changed[-60:]):
                self.assertTrue(native.get_unittest_problems(changed, 'win32'))
        for platform in ('win32', 'linux', 'darwin'):
            self.assertEqual([], native.get_unittest_problems('Ran 3 tests in 0.1s\n\nOK\n', platform))

    # A reason or a docstring that repeats the status text is refused. That errs on the safe side.
    @given(reason=READABLE, other=st.text(max_size=30), docstring=st.none() | READABLE, key=st.none() | st.text(max_size=10))
    @example(reason="Host cannot create symlink: [WinError 1314] 'C:\\Temp\\a' -> b", other="quoted ... skipped 'x'",
             docstring='A docstring ... ok', key='symlink')
    @example(reason='native name exchange', other='native name exchange', docstring=None, key=None)
    def test_a_real_report_passes_only_the_skip_and_reason_that_the_registry_names(self, reason, other, docstring, key):
        class Case(unittest.TestCase):
            def __str__(self):
                # Python 3.11 and later print the method here. The workflow runs Python 3.14.
                return f'{self._testMethodName} (tests.test_generated.Case.{self._testMethodName})'

            def test_registered(self):
                if key is None:
                    self.skipTest(reason)
                with self.subTest(key=key):
                    self.skipTest(reason)

            def test_other(self):
                self.skipTest(other)

            def test_passes(self):
                pass

        Case.test_registered.__doc__ = docstring

        def get_report(*names):
            stream = io.StringIO()
            with patch.dict(os.environ, PYTHON_COLORS='0'):
                result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.TestSuite(map(Case, names)))
            self.assertTrue(result.wasSuccessful())
            return stream.getvalue()

        site = ('test_generated.py', 'Case.test_registered', MATCH_EXACT)
        registered = get_report('test_registered', 'test_passes')
        unregistered = get_report('test_registered', 'test_other', 'test_passes')
        with patch.object(skip_registry, 'get_registered_skip_sites', return_value=((*site, get_reason_key(reason)),)):
            self.assertEqual([], native.get_unittest_problems(registered, 'win32'), registered)
            self.assertEqual([], native.get_unittest_problems(registered.replace('\n', '\r\n'), 'win32'), registered)
            for report in (registered, unregistered):
                for platform in ('linux', 'darwin'):
                    self.assertTrue(native.get_unittest_problems(report, platform), report)
            # The same reason on another test is not registered.
            self.assertTrue(native.get_unittest_problems(unregistered, 'win32'), unregistered)
        # Another reason on the registered test is not registered either.
        with patch.object(skip_registry, 'get_registered_skip_sites', return_value=((*site, get_reason_key(reason + '!')),)):
            self.assertTrue(native.get_unittest_problems(registered, 'win32'), registered)

    def test_a_runtime_subtest_skip_needs_its_registered_reason(self):
        method = 'test_unsafe_inputs_refuse_before_loudness_or_worker'
        label = f'{method} (tests.test_audio_m4b_pcm.M4BPCMTests.{method})'
        output = (f"{label} ... \n  {label} (fault='symlink') ... skipped 'Host cannot create symlink: denied'\n"
                  'Ran 1 test in 0.1s\n\nOK (skipped=1)\n')
        self.assertEqual([], native.get_unittest_problems(output, 'win32'))
        self.assertTrue(native.get_unittest_problems(output, 'linux'))
        second = f"  {label} (fault='other') ... skipped 'Host cannot create symlink: unavailable'\n"
        both = output.replace('Ran 1', second + 'Ran 1').replace('skipped=1', 'skipped=2')
        self.assertEqual([], native.get_unittest_problems(both, 'win32'))
        for reason in ("'different failure'", 'unquoted'):
            changed = both.replace("'Host cannot create symlink: denied'", reason)
            self.assertTrue(native.get_unittest_problems(changed, 'win32'))

    def test_a_command_that_stops_responding_still_shows_its_last_output(self):
        stuck = subprocess.TimeoutExpired(['python'], 1, output=b'test_last_started ... ')
        printed = io.StringIO()
        with patch.object(subprocess, 'run', side_effect=stuck), contextlib.redirect_stdout(printed), \
                self.assertRaises(subprocess.TimeoutExpired):
            native.run_suite(SOURCE, 'common')
        self.assertIn('test_last_started ... ', printed.getvalue())
        # A command that printed nothing still ends its suite with the time limit, not with a decode error.
        silent = subprocess.TimeoutExpired(['python'], 1)
        with patch.object(subprocess, 'run', side_effect=silent), contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaises(subprocess.TimeoutExpired):
            native.run_suite(SOURCE, 'common')

    def test_empty_skipped_and_failed_suites_cannot_pass_or_cancel_siblings(self):
        with self.assertRaises(ValueError):
            native.run_suites([], workers=1)
        for output in (b'Ran 0 tests in 0s\nOK', b'Ran 2 tests in 0s\nOK (skipped=1)'):
            with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, output)), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'unittest run refused'):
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
