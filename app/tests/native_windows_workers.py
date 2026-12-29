"""Run native Windows checks in bounded, isolated Python processes."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from local_unit_shards import prepare_worker_environment, run_git
from subprocess_ownership import release_owned_subprocess, start_owned_subprocess
from tests import lock_watch

APP = Path(__file__).resolve().parents[1]
WORKER_TIMEOUT = 900
OWNER_SCRIPTS = (
    (sys.executable, 'tests/native_windows_owner_checks.py'),
    ('.native-owner-venv/Scripts/python.exe', 'tests/native_windows_owner_checks.py'),
    (sys.executable, 'tests/native_windows_transaction_checks.py'),
)
# The three scripts and these two groups use the default Windows code page.
LEGACY_ENCODING_SUITES = (
    ('tests.test_sound_design_publication', 'tests.test_sound_design_delivery',
     'tests.test_sound_design_delivery_export'),
    ('tests.test_export_download_sharing', 'tests.test_sound_design_download'),
)
OWNER_SUITES = (
    *LEGACY_ENCODING_SUITES,
    ('tests.test_take_capture_admission', 'tests.test_automatic_take_history', 'tests.test_project_scope_history'),
    ('tests.test_project_uid_cache',
     'tests.test_literal_pipeline_policy.LiteralPipelinePolicyTests.test_same_stat_script_rewrite_invalidates_cached_literal_policy',
     'tests.test_preparer_dual_decode', 'tests.test_lmstudio_endpoint',
     'tests.test_lmstudio_native_reload', 'tests.test_preparer_admission_cancel'),
    ('tests.test_deepseek_text_helpers', 'tests.test_evaluation_directory_containment',
     'tests.test_preparer_run_manifest', 'tests.test_project_scope_assets',
     'tests.test_speech_verification_faults', 'tests.test_tts_asset_paths'),
    ('tests.test_windows_owner_close_deadline',),
)


def get_worker_count():
    # Set AA2_WINDOWS_WORKERS=1 to serialize both Windows gates.
    count = int(os.environ.get('AA2_WINDOWS_WORKERS', '4'))
    if not 1 <= count <= 4:
        raise ValueError('AA2_WINDOWS_WORKERS must be between 1 and 4')
    return count


class _Result(unittest.TextTestResult):
    def startTestRun(self):
        self.test_ids = []

    def startTest(self, test):
        self.test_ids.append(test.id())
        super().startTest(test)


def run_suite(suites):
    suite = unittest.defaultTestLoader.loadTestsFromNames(suites)
    expected = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2, resultclass=_Result).run(suite)
    return dict(expected_tests=expected, tests_run=result.testsRun, failures=len(result.failures),
                errors=len(result.errors), skips=len(result.skipped), test_ids=result.test_ids,
                success=bool(expected > 0 and result.testsRun == expected
                             and result.wasSuccessful() and not result.skipped))


def get_expected_ids(suites, inventory):
    identifiers = []
    for name in suites:
        matches = [test for test in inventory[name.split('.')[1]]
                   if test == name or test.startswith(name + '.')]
        if not matches:
            raise ValueError(f'No tests registered for {name}')
        identifiers.extend(matches)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Duplicate native test selection')
    return identifiers


def _run_logged(command, *, cwd, env, timeout):
    # On Windows a pipe timeout can leave TimeoutExpired.output empty.
    # Read the worker's file after its owner has stopped the whole tree.
    with tempfile.TemporaryFile(dir=env['TMPDIR']) as log:
        process = start_owned_subprocess(
            command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=os.name == 'posix', termination_grace=1,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0)
        try:
            return subprocess.CompletedProcess(command, process.wait(timeout=timeout))
        finally:
            try:
                release_owned_subprocess(process)
            finally:
                log.seek(0)
                encoding = 'mbcs' if os.name == 'nt' and 'PYTHONUTF8' not in env else 'utf-8'
                print(f'{command} exited {process.returncode}\n{log.read().decode(encoding, errors="replace")}', flush=True)


def _run_worker(common, group, script):
    with tempfile.TemporaryDirectory(prefix='nw-') as folder:
        root = Path(folder)
        env = prepare_worker_environment(APP, root, common, root)
        # tests.__init__ creates one lock record per worker and its descendants.
        env.pop(lock_watch.RECORD, None)
        if script or group in LEGACY_ENCODING_SUITES:
            for name in ('PYTHONUTF8', 'PYTHONIOENCODING'):
                env.pop(name, None)
        if not script:
            env['PYTHONPATH'] += os.pathsep + str(APP.parent)
        receipt = root / 'result.json'
        command = script or (sys.executable, '-m', 'tests.native_windows_workers', str(receipt), *group)
        print(f'Starting {script or group}', flush=True)
        done = _run_logged(command, cwd=APP, env=env, timeout=WORKER_TIMEOUT)
        if script:
            # Both native scripts check exact counts and refuse skips themselves.
            done.check_returncode()
            return None
        result = json.loads(receipt.read_text(encoding='utf-8'))
        if done.returncode != (0 if result['success'] else 1):
            raise RuntimeError(f'Worker exit {done.returncode} disagrees with its report')
        return result


def run_checks(groups, workers, scripts=()):
    """Keep all failures and partial counts, even when another worker crashes."""
    inventory = json.loads((APP / 'tests/unit_test_inventory.json').read_text(encoding='utf-8'))
    expected = get_expected_ids([name for group in groups for name in group], inventory)
    common = os.fsdecode(run_git(APP, 'rev-parse', '--path-format=absolute', '--git-common-dir')).strip()
    report = dict(expected_tests=len(expected), tests_run=0, failures=0, errors=0, skips=0, test_ids=[])
    problems = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [(pool.submit(_run_worker, common, (), script), (), script) for script in scripts]
        jobs.extend((pool.submit(_run_worker, common, group, ()), group, ()) for group in groups)
        for job, group, script in jobs:
            try:
                result = job.result()
                if script:
                    continue
                for key in ('tests_run', 'failures', 'errors', 'skips'):
                    report[key] += result[key]
                report['test_ids'].extend(result['test_ids'])
                assigned = get_expected_ids(group, inventory)
                if (result['success'] is not True or result['expected_tests'] != len(assigned)
                        or result['tests_run'] != len(assigned)
                        or sorted(result['test_ids']) != sorted(assigned)):
                    problems.append(f'Failed or incomplete worker: {group}')
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
                report['errors'] += 1
                problems.append(f'{script or group}: {type(error).__name__}: {error}')
    if problems:
        report['setup_error'] = '\n'.join(problems)
        print(report['setup_error'], file=sys.stderr)
    report['success'] = bool(expected and not problems and report['tests_run'] == len(expected)
                             and not report['failures'] and not report['errors'] and not report['skips'])
    return report


def run_readiness(suites):
    workers = get_worker_count()
    groups = [suites[i::workers] for i in range(min(workers, len(suites)))]
    return run_checks(groups, workers)


def main(argv):
    if argv == ['--owner']:
        if sys.platform != 'win32':
            print('Native Windows ownership requires Windows; nothing was verified.', file=sys.stderr)
            return 2
        report = run_checks(OWNER_SUITES, get_worker_count(), OWNER_SCRIPTS)
    else:
        report = run_suite(argv[1:])
        Path(argv[0]).write_text(json.dumps(report), encoding='utf-8')
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
