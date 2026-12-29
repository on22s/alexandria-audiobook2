"""The native jobs must run every selected check once, even after another group fails."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - register bounded CI profile
from tests import native_windows_readiness_checks as gate
from tests import native_windows_workers as workers
from tests.test_workflow_permissions import load_workflow_yaml
from unit_test_sharding import get_leaf_tests

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / '.github/workflows/tests.yml'
ONE = 'tests.test_compare_terminal_text.CompareTerminalTextTests.test_colored_diff_escapes_payload_before_adding_generated_colors'
TWO = 'tests.test_compare_terminal_text.CompareTerminalTextTests.test_normal_unicode_diff_and_generated_styles_are_unchanged'


class NativeSelectionTests(unittest.TestCase):
    def test_per_method_selection_covers_both_promotion_classes_and_the_original_portable_set(self):
        inventory = json.loads((ROOT / 'app/tests/unit_test_inventory.json').read_text(encoding='utf-8'))
        promotion = 'tests.test_promotion_publication_transaction'
        entries = [name for name in gate.SUITES if name.startswith(promotion)]
        discovered = unittest.defaultTestLoader.loadTestsFromName(promotion)
        self.assertCountEqual([test.id() for test in get_leaf_tests(discovered)], entries)
        self.assertCountEqual(inventory[promotion.split('.')[1]], entries)
        self.assertGreaterEqual(len(entries), 14)
        portable = workers.get_expected_ids(gate.SUITES, inventory)
        symlinks = workers.get_expected_ids(gate.SYMLINK_SUITES, inventory)
        self.assertGreaterEqual(len(portable), 162)
        self.assertEqual(len(portable), len(set(portable)))
        self.assertEqual(3, len(symlinks))
        self.assertTrue(set(symlinks).isdisjoint(portable))
        for name in (ONE, 'tests.test_compare_terminal_text'):
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                workers.get_expected_ids((name, ONE), inventory)
        with self.assertRaisesRegex(ValueError, 'No tests'):
            workers.get_expected_ids((ONE + '_missing',), inventory)

    @given(st.lists(st.integers(), min_size=1, max_size=60, unique=True), st.integers(1, 4))
    @example(list(range(len(gate.SUITES))), 4)
    @example([1, 2, 3], 1)
    def test_partition_never_drops_or_repeats_a_selector(self, items, count):
        with patch.dict(os.environ, AA2_WINDOWS_WORKERS=str(count)), patch.object(workers, 'run_checks') as run:
            workers.run_readiness(items)
        groups, limit = run.call_args.args
        self.assertEqual(count, limit)
        self.assertEqual(min(len(items), count), len(groups))
        self.assertTrue(all(groups))
        self.assertCountEqual(items, [name for group in groups for name in group])

    def test_default_splits_the_crash_loops_and_one_switch_serializes_both_jobs(self):
        with patch.dict(os.environ), patch.object(workers, 'run_checks', return_value={'success': True}) as run:
            os.environ.pop('AA2_WINDOWS_WORKERS', None)
            for count in (4, 1):
                workers.run_readiness(gate.SUITES)
                groups, limit = run.call_args.args
                self.assertEqual((count, count), (len(groups), limit))
                if count == 4:
                    self.assertEqual(4, len({i for i, group in enumerate(groups)
                                             if any(name in group for name in gate.SUITES[:4])}))
                else:
                    self.assertEqual([gate.SUITES], groups)
                with patch.object(sys, 'platform', 'win32'):
                    self.assertEqual(0, workers.main(['--owner']))
                run.assert_called_with(workers.OWNER_SUITES, count, workers.OWNER_SCRIPTS)
                os.environ['AA2_WINDOWS_WORKERS'] = '1'
            for bad in ('0', '-1', '5', 'many'):
                os.environ['AA2_WINDOWS_WORKERS'] = bad
                with self.assertRaises(ValueError):
                    workers.run_readiness(gate.SUITES)

    def test_owner_mode_refuses_another_platform_before_it_starts_a_worker(self):
        with patch.object(sys, 'platform', 'linux'), patch.object(workers, 'run_checks') as run, \
             contextlib.redirect_stderr(io.StringIO()) as output:
            self.assertEqual(2, workers.main(['--owner']))
        run.assert_not_called()
        self.assertIn('nothing was verified', output.getvalue())


class NativeWorkerTests(unittest.TestCase):
    def setUp(self):
        # AFTER-PY310: use self.enterContext directly (3.11)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(workers, 'run_git', return_value=b'/git\n'))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def test_four_parallel_workers_do_not_share_data_temp_locks_or_numba(self):
        barrier = threading.Barrier(4, timeout=10)
        before = dict(os.environ)
        seen = []

        def observe(command, *, env, cwd, timeout, **kwargs):
            self.assertEqual(workers.APP, cwd)
            self.assertEqual(900, timeout)
            self.assertEqual('1', env['AA2_TEST_GPU_LOCK_SET'])
            self.assertNotIn(workers.lock_watch.RECORD, set(env))
            self.assertEqual(env['TMPDIR'], env['TEMP'])
            self.assertEqual(env['TEMP'], env['TMP'])
            self.assertEqual('/git', env['AA2_LOCAL_UNIT_COMMON_DIR'])
            self.assertTrue(Path(env['GPU_LOCK']).parent.is_dir())
            self.assertTrue(Path(env['ALEXANDRIA_DATA_DIR']).is_dir())
            seen.append(env)
            barrier.wait()
            if command not in workers.OWNER_SCRIPTS:
                self.assertEqual([str(workers.APP), str(ROOT)], env['PYTHONPATH'].split(os.pathsep))
                self.write_result(command)
            return subprocess.CompletedProcess(command, 0, '', '')

        with patch.object(workers, '_run_logged', side_effect=observe):
            report = workers.run_checks([(ONE,)], 4, workers.OWNER_SCRIPTS)
        self.assertTrue(report['success'], report)
        self.assertEqual(4, len(seen))
        for key in ('TMPDIR', 'ALEXANDRIA_DATA_DIR', 'GPU_LOCK', 'NUMBA_CACHE_DIR'):
            paths = {Path(env[key]) for env in seen}
            self.assertEqual(4, len(paths), key)
            self.assertFalse(any(path.exists() for path in paths))
        self.assertEqual([], [key for key in before.keys() | os.environ.keys()
                              if before.get(key) != os.environ.get(key)])

    @staticmethod
    def write_result(command, **overrides):
        ids = command[4:]
        report = dict(expected_tests=len(ids), tests_run=len(ids), failures=0, errors=0,
                      skips=0, test_ids=ids, success=True)
        Path(command[3]).write_text(json.dumps({**report, **overrides}), encoding='utf-8')

    def test_nonzero_exit_failure_skip_timeout_and_wrong_ids_cannot_certify_a_partial_run(self):
        for fault in ('crash', 'failure', 'skip', 'timeout', 'duplicate', 'missing', 'invalid', 'count'):
            def finish(command, fault=fault, **kwargs):
                if ONE not in command:
                    self.write_result(command)
                    return subprocess.CompletedProcess(command, 0, '', '')
                if fault == 'timeout':
                    raise subprocess.TimeoutExpired(command, 900)
                if fault == 'invalid':
                    Path(command[3]).write_text('{', encoding='utf-8')
                elif fault != 'missing':
                    self.write_result(command, **{
                        'crash': {}, 'failure': dict(failures=1, success=False),
                        'skip': dict(skips=1, success=False), 'duplicate': dict(test_ids=[TWO]),
                        'count': dict(tests_run=0),
                    }[fault])
                return subprocess.CompletedProcess(command, int(fault in ('failure', 'skip', 'crash')), '', '')

            with self.subTest(fault=fault), patch.object(workers, '_run_logged', side_effect=finish) as call:
                report = workers.run_checks([(ONE,), (TWO,)], 1)
                self.assertEqual(2, call.call_count)
                self.assertFalse(report['success'])
                self.assertIn(TWO, report['test_ids'])
                self.assertEqual(2, report['expected_tests'])
                self.assertIn(ONE, report['setup_error'])
                if fault in ('failure', 'skip'):
                    self.assertEqual(1, report[fault + 's'])
                if fault == 'timeout':
                    self.assertIn('TimeoutExpired', report['setup_error'])

    def test_hung_worker_reports_partial_stdout_and_stderr_before_failing(self):
        # Build the markers in the child so printing the command cannot pass the test.
        hung = (sys.executable, '-c', "import sys, time; print('partial', 'stdout', flush=True); "
                "print('partial', 'stderr', file=sys.stderr, flush=True); time.sleep(30)")
        with patch.object(workers, 'WORKER_TIMEOUT', 2), contextlib.redirect_stdout(io.StringIO()) as output:
            report = workers.run_checks([], 1, [hung])
        self.assertFalse(report['success'])
        self.assertEqual(1, report['errors'])
        self.assertIn('TimeoutExpired', report['setup_error'])
        self.assertIn('partial stdout', output.getvalue())
        self.assertIn('partial stderr', output.getvalue())
        # The exit status exists only after the owner has stopped and reaped the tree.
        self.assertRegex(output.getvalue(), r' exited -?\d+\n')
        self.assertNotIn(' exited None', output.getvalue())

    def test_worker_limit_bounds_the_launches_that_run_at_once(self):
        def finish(command, **kwargs):
            if command not in workers.OWNER_SCRIPTS:
                self.write_result(command)
            return subprocess.CompletedProcess(command, 0, '', '')

        for limit in (1, 2, 3, 4):
            with self.subTest(limit=limit), patch.object(workers, '_run_logged', side_effect=finish) as call, \
                 patch.object(workers, 'ThreadPoolExecutor', wraps=workers.ThreadPoolExecutor) as pool:
                report = workers.run_checks([(ONE,), (TWO,)], limit, workers.OWNER_SCRIPTS)
                self.assertTrue(report['success'], report)
                self.assertEqual(5, call.call_count)
                pool.assert_called_once_with(max_workers=limit)

    def test_workers_that_ran_in_the_windows_code_page_do_not_get_utf8_mode(self):
        inventory = json.loads((ROOT / 'app/tests/unit_test_inventory.json').read_text(encoding='utf-8'))
        seen = {}

        def observe(command, *, env, **kwargs):
            script = command in workers.OWNER_SCRIPTS
            # A failed assertion should show only the two encoding settings.
            seen[command if script else tuple(command[4:])] = {
                name: env[name] for name in ('PYTHONUTF8', 'PYTHONIOENCODING') if name in env}
            if not script:
                ids = workers.get_expected_ids(command[4:], inventory)
                self.write_result(command, test_ids=ids, expected_tests=len(ids), tests_run=len(ids))
            return subprocess.CompletedProcess(command, 0, '', '')

        with patch.dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8'), \
             patch.object(workers, '_run_logged', side_effect=observe):
            report = workers.run_checks(workers.OWNER_SUITES, 1, workers.OWNER_SCRIPTS)
            portable = workers.run_checks([gate.SUITES], 1)
        self.assertTrue(report['success'], report.get('setup_error'))
        self.assertTrue(portable['success'], portable.get('setup_error'))
        legacy = (*workers.OWNER_SCRIPTS,
                  ('tests.test_sound_design_publication', 'tests.test_sound_design_delivery',
                   'tests.test_sound_design_delivery_export'),
                  ('tests.test_export_download_sharing', 'tests.test_sound_design_download'))
        self.assertEqual(5, len(legacy))
        self.assertEqual(10, len(seen))
        for worker, env in seen.items():
            with self.subTest(worker=worker):
                expected = {} if worker in legacy else {'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'}
                self.assertEqual(expected, env)

    def test_owner_script_failure_is_fatal_even_when_every_unit_passes(self):
        def finish(command, **kwargs):
            if command in workers.OWNER_SCRIPTS:
                return subprocess.CompletedProcess(command, 2, '', '')
            self.write_result(command)
            return subprocess.CompletedProcess(command, 0, '', '')
        with patch.object(workers, '_run_logged', side_effect=finish) as call:
            result = workers.run_checks([(ONE,)], 1, workers.OWNER_SCRIPTS)
        self.assertFalse(result['success'])
        self.assertEqual(3, result['errors'])
        self.assertEqual(4, call.call_count)
        self.assertEqual(1, result['tests_run'])

    def test_real_child_reports_both_executed_test_ids(self):
        with patch.dict(os.environ, AA2_WINDOWS_WORKERS='1'):
            report = workers.run_readiness((ONE, TWO))
        self.assertTrue(report['success'], report)
        self.assertEqual([ONE, TWO], report['test_ids'])
        self.assertEqual((2, 2, 0), (report['expected_tests'], report['tests_run'], report['skips']))


class NativeWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.jobs = load_workflow_yaml(WORKFLOW.read_text(encoding='utf-8'))['jobs']

    def test_windows_cache_inputs_and_checkout_depths_are_job_specific(self):
        for name, depth in (('owner', '0'), ('portability', '1')):
            with self.subTest(job=name):
                job = self.jobs['windows-' + name]
                self.assertEqual('windows-latest', job['runs-on'])
                steps = job['steps']
                checkout, = [step for step in steps if step.get('uses', '').startswith('actions/checkout@')]
                self.assertEqual(depth, checkout['with']['fetch-depth'])
                setup, = [step for step in steps if step.get('uses', '').startswith('actions/setup-python@')]
                caches = [step for step in steps if step.get('uses', '').startswith('actions/cache@')]
                for step in caches:
                    self.assertEqual('actions/cache@caa296126883cff596d87d8935842f9db880ef25', step['uses'])
                    self.assertNotIn('restore-keys', step['with'])
                    self.assertNotIn('if', step)
                archive = caches[-1]
                self.assertEqual({'path': '${{ runner.temp }}/ffmpeg-9.1-essentials_build.zip',
                                  'key': 'win-ffmpeg-9.1-b9bbbb3a'}, archive['with'])
                install, = [step for step in steps if 'install_ffmpeg_windows.ps1' in step.get('run', '')]
                self.assertEqual('1', install['env']['AA2_FFMPEG_CACHE'])
                self.assertLess(steps.index(archive), steps.index(install))
                installs = [step for step in steps if 'uv pip install' in step.get('run', '')]
                for step in steps:
                    self.assertNotIn('continue-on-error', step)
                if name == 'owner':
                    self.assertEqual([archive], caches)
                    self.assertNotIn('pythonLocation', str(steps))
                    minimal, router, audio = installs
                    for step in installs:
                        self.assertNotIn('if', step)
                    startup, = [step for step in steps if 'windows_import_checks.py' in step.get('run', '')]
                    self.assertNotIn('if', startup)
                    self.assertLess(steps.index(setup), steps.index(minimal))
                    self.assertLess(steps.index(minimal), steps.index(startup))
                    self.assertLess(steps.index(startup), steps.index(router))
                    self.assertLess(steps.index(router), steps.index(archive))
                    self.assertLess(steps.index(install), steps.index(audio))
                else:
                    cache, _ = caches
                    self.assertEqual('setup-python', setup['id'])
                    self.assertLess(steps.index(setup), steps.index(cache))
                    key_step, = [step for step in steps if step.get('id') == 'env-key']
                    self.assertNotIn('if', key_step)
                    self.assertEqual('bash', key_step['shell'])
                    self.assertEqual('echo "image-week=${ImageOS}-$(date -u +%G-W%V)" >> "$GITHUB_OUTPUT"', key_step['run'])
                    self.assertLess(steps.index(key_step), steps.index(cache))
                    self.assertEqual('env-cache', cache['id'])
                    self.assertEqual('${{ env.pythonLocation }}', cache['with']['path'])
                    self.assertEqual(
                        'win-portability-v1-${{ runner.arch }}-${{ steps.env-key.outputs.image-week }}-'
                        "py${{ steps.setup-python.outputs.python-version }}-${{ hashFiles('app/requirements.txt', "
                        "'app/constraints-fastapi.txt', '.github/workflows/tests.yml') }}", cache['with']['key'])
                    dependencies, = installs
                    self.assertLess(steps.index(cache), steps.index(dependencies))
                    self.assertEqual("steps.env-cache.outputs.cache-hit != 'true'", dependencies['if'])
                    cpu, = [step for step in steps if 'torch.version.cuda' in step.get('run', '')]
                    self.assertNotIn('if', cpu)
                    self.assertIn('torch.version.cuda is None', cpu['run'])
                    self.assertIn('torch.version.hip is None', cpu['run'])
                    self.assertIn("torchaudio.__version__.endswith('+cpu')", cpu['run'])
                    self.assertLess(steps.index(dependencies), steps.index(cpu))

    def test_owner_keeps_the_six_unit_groups_and_all_three_native_invocations(self):
        steps = self.jobs['windows-owner']['steps']
        owner, = [step for step in steps if step.get('run') == 'python -m tests.native_windows_workers --owner']
        self.assertNotIn('if', owner)
        self.assertEqual('1', owner['env']['PYTHONUTF8'])
        self.assertEqual('utf-8', owner['env']['PYTHONIOENCODING'])
        before = '\n'.join(step.get('run', '') for step in steps[:steps.index(owner)])
        self.assertIn("subprocess.run(['ffprobe', '-version'], check=True)", before)
        self.assertIn('assert sys.prefix != sys.base_prefix', before)
        venv, = [step for step in steps if 'python -m venv' in step.get('run', '')]
        self.assertEqual(['python -m venv --system-site-packages .native-owner-venv',
                          'if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }'], venv['run'].splitlines()[:2])
        self.assertLess(steps.index(venv), steps.index(owner))
        self.assertEqual(3, len(workers.OWNER_SCRIPTS))
        expected = [
            'sound_design_publication sound_design_delivery sound_design_delivery_export',
            'export_download_sharing sound_design_download',
            'take_capture_admission automatic_take_history project_scope_history',
            'project_uid_cache literal_pipeline_policy.LiteralPipelinePolicyTests.test_same_stat_script_rewrite_invalidates_cached_literal_policy '
            'preparer_dual_decode lmstudio_endpoint lmstudio_native_reload preparer_admission_cancel',
            'deepseek_text_helpers evaluation_directory_containment preparer_run_manifest '
            'project_scope_assets speech_verification_faults tts_asset_paths',
            'windows_owner_close_deadline',
        ]
        self.assertCountEqual([tuple('tests.test_' + name for name in names.split()) for names in expected],
                              workers.OWNER_SUITES)
