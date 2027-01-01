"""Local readiness keeps dirty-source fidelity, ownership and exact coverage."""
from tests.test_support import get_isolated_git_environment, isolate_git_environment
import ast
import contextlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from unit_test_sharding import CI_SHARDS, SHARD_HEAD_START_SECONDS


APP = Path(__file__).resolve().parent.parent
# Each fixture module outweighs shard 1's head start, so a 2-way split puts one on each shard.
FIXTURE_WEIGHT = SHARD_HEAD_START_SECONDS.get(1, 0.0) + 60


def receipt(shard, identifiers, **changes):
    report = dict(schema_version=1, shard=shard, status='passed', exit_code=0, complete=True,
                  tests_ran=len(identifiers), tests_completed=len(identifiers),
                  failures=0, errors=0, skips=0, expected_failures=0,
                  unexpected_successes=0, test_ids=identifiers)
    report.update(changes)
    return report


class LocalAggregationTests(unittest.TestCase):
    def setUp(self):
        self.local = importlib.import_module('local_unit_shards')
        self.identifiers = ['tests.test_first.Example.test_value',
                            'tests.test_second.Example.test_value']

    def aggregate(self, reports):
        return self.local.aggregate_unit_reports(reports, self.identifiers, 2)

    def test_ci_requires_the_exact_union_and_one_finite_timing_per_module(self):
        first, second = self.identifiers
        one = receipt('1/2', [first], module_duration_seconds={'test_first': 1.234})
        two = receipt('2/2', [second], module_duration_seconds={'test_second': 0.0})

        def merge(*reports):
            return self.local.aggregate_unit_reports(reports, self.identifiers, 2, ci=True)

        result = merge(two, one)
        self.assertEqual('passed', result['status'], result['problems'])
        self.assertEqual({'test_first': 1.234, 'test_second': 0.0}, result['module_duration_seconds'])
        self.assertEqual(2, result['tests_ran'])
        self.assertCountEqual(self.identifiers, result['test_ids'])
        # A local run splits the suite the way CI does, so its timings predict a CI shard.
        self.assertEqual((8, 8), (CI_SHARDS, self.local.LOCAL_SHARDS))
        for change, expected in (
                ({'test_ids': [first]}, 'more than once'),
                ({'test_ids': ['tests.test_second.Example.test_other']}, 'not executed'),
                ({'tests_completed': 0}, 'counts are incomplete'),
                ({'skips': 1, 'skip_ids': [second]}, 'zero skips'),
                ({'module_duration_seconds': {}}, 'Missing module timings'),
                ({'module_duration_seconds': {'test_first': 2}}, 'duplicate module timing'),
                ({'module_duration_seconds': {'test_other': 2}}, 'do not match'),
                ({'module_duration_seconds': {'test_second': float('inf')}}, 'Invalid'),
                ({'module_duration_seconds': {'test_second': True}}, 'Invalid')):
            with self.subTest(change=change):
                bad = merge(one, {**two, **change})
                self.assertEqual('failed', bad['status'])
                self.assertIn(expected, ' '.join(bad['problems']))
        self.assertEqual('failed', merge(one)['status'])

    def test_missing_test_dependencies_are_named_before_shards_start(self):
        with patch.object(self.local.metadata, 'version',
                          side_effect=self.local.metadata.PackageNotFoundError), \
             patch.object(self.local, 'start_owned_subprocess') as start:
            errors = self.local.get_unit_test_dependency_errors()
            self.assertIn('EbookLib==0.21 (installed: missing)', errors)
            self.assertTrue(any('beautifulsoup4==' in error for error in errors))
            self.assertTrue(any('uv==' in error for error in errors))
            self.assertTrue(any(error.startswith('gradio==') for error in errors))
            with self.assertRaisesRegex(RuntimeError, 'Unit test dependencies unavailable:.*EbookLib'):
                self.local.run_local_unit_tests(APP.parent, workers=2)
        start.assert_not_called()

    def patch_installed(self, versions):
        def get_version(name):
            if name not in versions:
                raise self.local.metadata.PackageNotFoundError(name)
            return versions[name]
        return patch.object(self.local.metadata, 'version', side_effect=get_version)

    def get_refusal(self, installed, has_pip):
        """-> the message of a run on a Python with these packages, with or without pip."""
        with self.patch_installed(installed), \
             patch('importlib.util.find_spec', side_effect=lambda name: name == 'pip' and has_pip or None), \
             patch.object(self.local, 'start_owned_subprocess') as start, \
             self.assertRaises(RuntimeError) as caught:
            self.local.run_local_unit_tests(APP.parent, workers=2)
        start.assert_not_called()
        return str(caught.exception)

    def test_the_install_commands_fit_an_environment_with_and_without_pip(self):
        # #3750: `uv venv` leaves pip out, and `python -m pip` then fails.
        python = sys.executable
        tests, gradio = (Path(self.local.__file__).with_name(name)
                         for name in ('requirements-test.txt', 'requirements-test-gradio.txt'))
        for has_pip, expected in (
                (True, [f'"{python}" -m pip install -r "{tests}"',
                        f'"{python}" -m pip install --no-deps -r "{gradio}"']),
                (False, [f'uv pip install -r "{tests}" --python "{python}"',
                         f'uv pip install --no-deps -r "{gradio}" --python "{python}"'])):
            with self.subTest(has_pip=has_pip):
                message, *commands = self.get_refusal({}, has_pip).splitlines()
                self.assertRegex(message, '^Unit test dependencies unavailable: EbookLib==.*Install with:$')
                self.assertEqual(expected, [command.strip() for command in commands])

    def test_the_old_openjtalk_is_refused_and_removed_first(self):
        # #3750: both packages write to one folder. Removing only the old one later deletes
        # files of the new one, and its version still looks right.
        old, new = {'pyopenjtalk': '0.4.1'}, {'pyopenjtalk-plus': '0.4.1.post11'}
        conflict = 'pyopenjtalk (installed: 0.4.1) shares a folder with pyopenjtalk-plus'
        for has_pip, remove in (
                (True, f'"{sys.executable}" -m pip uninstall -y pyopenjtalk pyopenjtalk-plus'),
                (False, f'uv pip uninstall pyopenjtalk pyopenjtalk-plus --python "{sys.executable}"')):
            for installed in ({**old, **new}, old):
                with self.subTest(has_pip=has_pip, installed=installed):
                    message, *commands = self.get_refusal(installed, has_pip).splitlines()
                    self.assertIn(conflict, message)
                    self.assertEqual(remove, commands[0].strip())
                    self.assertEqual(['requirements-test.txt', 'requirements-test-gradio.txt'],
                                     [Path(command.split('-r "')[1].split('"')[0]).name for command in commands[1:]])
        # Nothing is missing here, and the run must not start all the same. The conflict is
        # named once, not once for each package that the files ask for.
        others = {'aaa': '1', 'zzz': '1'}
        for installed, expected in (({**old, **new}, [conflict]), (new, [])):
            with self.subTest(installed=installed), \
                 patch.object(Path, 'read_text',
                              side_effect=['aaa==1\npyopenjtalk-plus==0.4.1.post11\nzzz==1\n', '']), \
                 self.patch_installed({**installed, **others}):
                self.assertEqual(expected, self.local.get_unit_test_dependency_errors())

    def test_a_test_dependency_for_another_python_is_not_missed(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'reqs.txt').write_text(
                'packaging==0; python_version < "3"  # Old.\n'
                f'uv==0; python_version >= "{sys.version_info[0]}"\n', encoding='utf-8')
            with patch.object(self.local, 'UNIT_TEST_REQUIREMENTS', (('reqs.txt', ()),)), \
                 patch.object(self.local, '__file__', str(Path(tmp, 'local_unit_shards.py'))), \
                 patch.object(self.local.metadata, 'version', return_value='1'):
                self.assertEqual(['uv==0 (installed: 1)'], self.local.get_unit_test_dependency_errors())

    def test_wrong_test_dependency_version_is_refused(self):
        with patch.object(self.local.metadata, 'version', return_value='0.0.0'):
            errors = self.local.get_unit_test_dependency_errors()
        self.assertTrue(errors)
        self.assertTrue(all('installed: 0.0.0' in error for error in errors))

    def test_python_version_markers_in_test_requirements_select_active_pin_only(self):
        manifest = 'soupsieve==2.10; python_version < "3.11"\nsoupsieve==4.1.6; python_version >= "3.11"\n'
        for version_info, expected in (((3, 10, 20), '2.10'), ((3, 11, 15), '4.1.6'), ((3, 14, 8), '4.1.6')):
            with self.subTest(python=version_info):
                with patch.object(Path, 'read_text', side_effect=[manifest, '']), \
                     patch.object(self.local, 'sys', SimpleNamespace(version_info=version_info)), \
                     patch.object(self.local.metadata, 'version', return_value=expected):
                    self.assertEqual([], self.local.get_unit_test_dependency_errors())
                with patch.object(Path, 'read_text', side_effect=[manifest, '']), \
                     patch.object(self.local, 'sys', SimpleNamespace(version_info=version_info)), \
                     patch.object(self.local.metadata, 'version', return_value='0.0.0'):
                    errors = self.local.get_unit_test_dependency_errors()
                    self.assertEqual([f'soupsieve=={expected} (installed: 0.0.0)'], errors)
        # PEP 508 compound markers evaluate via packaging.markers.Marker, and invalid syntax fails loud.
        compound = 'soupsieve==4.1.6; python_version >= "3.11" and python_version < "3.14"\n'
        for version_info, active in (((3, 10, 20), False), ((3, 12, 0), True), ((3, 14, 8), False)):
            with self.subTest(compound=version_info), \
                 patch.object(Path, 'read_text', side_effect=[compound, '']), \
                 patch.object(self.local, 'sys', SimpleNamespace(version_info=version_info)), \
                 patch.object(self.local.metadata, 'version', return_value='0.0.0'):
                expected_errors = ['soupsieve==4.1.6 (installed: 0.0.0)'] if active else []
                self.assertEqual(expected_errors, self.local.get_unit_test_dependency_errors())
        for marker in ('python_version ??? "3.11"', 'not a valid marker'):
            with self.subTest(marker=marker), \
                 patch.object(Path, 'read_text', side_effect=[f'soupsieve==2.10; {marker}\n', '']), \
                 self.assertRaises(ValueError):
                self.local.get_unit_test_dependency_errors()

    def test_windows_environment_keeps_hidden_drive_state_and_clears_git_routing(self):
        import windows_subprocess_owner
        environment = {'=C:': r'C:\original', 'Path': 'native-path',
                       'gIt_iNdEx_fIlE': 'foreign-index', 'PythonPath': 'previous-source'}
        with patch.object(self.local, 'sys', SimpleNamespace(platform='win32')), \
             patch.object(windows_subprocess_owner, '_inherited_windows_environment', return_value=environment):
            result = self.local.get_git_environment()
        self.assertEqual(r'C:\original', result['=C:'])
        self.assertEqual('native-path', result['PATH'])
        self.assertEqual('previous-source', result['PYTHONPATH'])
        self.assertNotIn('GIT_INDEX_FILE', result)
        self.assertEqual('foreign-index', environment['gIt_iNdEx_fIlE'])
        with patch.object(self.local.os, 'cpu_count', return_value=128):
            self.assertEqual(2, self.local.get_default_workers())

    def test_exact_identities_and_counts_sum(self):
        reports = [receipt(f'{number}/2', [identifier])
                   for number, identifier in enumerate(self.identifiers, 1)]
        result = self.aggregate(reports)
        self.assertEqual('passed', result['status'])
        self.assertEqual((2, 0, 0, 0), tuple(result[key] for key in
                         ('tests_ran', 'failures', 'errors', 'skips')))
        self.assertTrue(result['counts_complete'])
        self.assertEqual(self.identifiers, result['test_ids'])

    def test_failed_shard_fails_readiness_but_retains_its_counts(self):
        result = self.aggregate([
            receipt('1/2', self.identifiers[:1], status='failed', exit_code=1,
                    failures=2, errors=1, skips=1),
            receipt('2/2', self.identifiers[1:])])
        self.assertEqual('failed', result['status'])
        self.assertEqual((2, 2, 1, 1), tuple(result[key] for key in
                         ('tests_ran', 'failures', 'errors', 'skips')))
        self.assertTrue(result['counts_complete'])
        self.assertTrue(result['problems'])
        self.assertFalse(any('shards ran' in problem for problem in result['problems']))

    def test_missing_shard_is_not_a_successful_partial_run(self):
        result = self.aggregate([receipt('1/2', self.identifiers[:1])])
        self.assertEqual('failed', result['status'])
        self.assertEqual(1, result['tests_ran'])
        self.assertFalse(result['counts_complete'])
        self.assertTrue(any('expected 2 shard reports' in item for item in result['problems']))

    def test_equal_count_duplicate_omission_cannot_pass(self):
        result = self.aggregate([receipt('1/2', self.identifiers[:1]),
                                 receipt('2/2', self.identifiers[:1])])
        self.assertEqual('failed', result['status'])
        self.assertTrue(any('more than once' in item for item in result['problems']))
        self.assertTrue(any('not executed' in item for item in result['problems']))

    def test_crash_timeout_skip_and_forged_exit_fail_closed(self):
        for changes in (dict(status='crashed', exit_code=7, complete=False),
                        dict(status='timed_out', exit_code=-1, complete=False),
                        dict(exit_code=7), dict(skips=1), dict(unexpected_successes=1),
                        dict(errors=True), dict(tests_completed=0), dict(test_ids='invalid'),
                        dict(schema_version=2), dict(schema_version=True)):
            with self.subTest(changes=changes):
                result = self.aggregate([receipt('1/2', self.identifiers[:1], **changes),
                                         receipt('2/2', self.identifiers[1:])])
                self.assertEqual('failed', result['status'])
                self.assertTrue(result['problems'])

    def test_missing_receipt_counter_is_unknown_not_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = receipt('1/1', self.identifiers[:1])
            del payload['errors']
            path = directory / 'tests.json'
            path.write_text(json.dumps(payload), encoding='utf-8')
            report = self.local.publish_worker_report(dict(
                receipt=path, directory=directory, spec='1/1', worktree=directory / 'worktree',
                log_path=directory / 'output.log', process=SimpleNamespace(returncode=0)))
            self.assertIsNone(report['errors'])
            result = self.local.aggregate_unit_reports([report], self.identifiers[:1], 1)
            self.assertEqual('failed', result['status'])
            self.assertFalse(result['counts_complete'])


class NumbaWorkerTests(unittest.TestCase):
    def setUp(self):
        self.local = importlib.import_module('local_unit_shards')
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.template = self.root / 'image template'
        self.index = Path('librosa_123/core/pitch.nbi')
        self.code = self.index.with_suffix('.1.nbc')
        (self.template / self.index).parent.mkdir(parents=True)
        (self.template / self.index).write_bytes(b'index')
        (self.template / self.code).write_bytes(b'code')

    def worker(self, name, template):
        directory = self.root / name
        temporary = directory / 'temp'
        temporary.mkdir(parents=True)
        with patch.dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=template, NUMBA_CACHE_DIR='shared'):
            env = self.local.prepare_worker_environment(APP, directory, 'common', str(temporary))
            self.assertEqual('shared', os.environ['NUMBA_CACHE_DIR'])
        cache = Path(env['NUMBA_CACHE_DIR'])
        self.assertEqual(temporary / 'numba', cache)
        return cache

    def test_workers_can_update_private_copies_of_a_read_only_template(self):
        for path in [*self.template.rglob('*'), self.template]:
            path.chmod(0o555 if path.is_dir() else 0o444)
            self.addCleanup(path.chmod, 0o700)
        first, second = (self.worker(name, str(self.template)) for name in ('a', 'b'))
        for cache in (first, second):
            for path in [cache, cache / self.index.parent, cache / self.index, cache / self.code]:
                self.assertTrue(path.stat().st_mode & 0o200, str(path))
            self.assertEqual(b'index', (cache / self.index).read_bytes())
            self.assertEqual(b'code', (cache / self.code).read_bytes())
        (first / self.index).write_bytes(b'changed')
        (first / self.code).write_bytes(b'changed')
        (first / 'extra').touch()
        for cache in (self.template, second):
            self.assertEqual(b'index', (cache / self.index).read_bytes())
            self.assertEqual(b'code', (cache / self.code).read_bytes())
            self.assertFalse((cache / 'extra').exists())
        self.assertFalse((self.template / self.index).stat().st_mode & 0o200)

    def test_without_a_template_workers_keep_their_private_cold_cache(self):
        for name, template in [('empty', ''), ('missing', str(self.root / 'absent')),
                               ('file', str(self.template / self.index))]:
            with self.subTest(name=name):
                cache = self.worker(name, template)
                self.assertFalse(cache.exists())

    def test_direct_unittest_process_seeds_its_cache_and_respects_an_inherited_one(self):
        # The HF module runner launches unittest directly, outside prepare_worker_environment.
        env = dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=str(self.template))
        env.pop('NUMBA_CACHE_DIR', None)
        command = [sys.executable, '-c',
                   "import os, tests; from pathlib import Path; "
                   "cache = Path(os.environ['NUMBA_CACHE_DIR']); "
                   "print(cache); print((cache / 'librosa_123/core/pitch.nbi').read_text(encoding='ascii'))"]

        def run():
            return subprocess.check_output(command, cwd=APP, env=env, text=True, timeout=30).splitlines()

        first, second = run(), run()
        self.assertNotEqual(first[0], second[0])
        for folder, content in (first, second):
            self.assertEqual('index', content)
            self.assertFalse(Path(folder).exists())
        inherited = self.worker('parent', str(self.template))
        (inherited / self.index).write_bytes(b'parent')
        env['NUMBA_CACHE_DIR'] = str(inherited)
        self.assertEqual([str(inherited), 'parent'], run())
        env.pop('AA2_NUMBA_CACHE_TEMPLATE')
        env.pop('NUMBA_CACHE_DIR')
        env.pop('NUMBA_CPU_NAME', None)
        # With a warm prepared librosa cache beside site-packages, direct runs reuse it.
        warm_site = self.root / 'warm_site'
        for subdir in ('core', 'util'):
            cache_dir = warm_site / 'librosa' / subdir / '__pycache__'
            cache_dir.mkdir(parents=True)
            (warm_site / 'librosa' / '__init__.py').touch()
            (cache_dir / 'fn.nbi').write_bytes(b'i')
            (cache_dir / 'fn.nbc').write_bytes(b'c')
        warm_env = dict(env, PYTHONPATH=f'{warm_site}{os.pathsep}{APP}')
        output = subprocess.check_output(
            [sys.executable, '-c',
             "import os, sys, tests; print('NUMBA_CACHE_DIR' in os.environ, 'librosa' in sys.modules)"],
            cwd=APP, env=warm_env, text=True, timeout=30)
        self.assertEqual('False False', output.strip())

        # With a cold unprepared librosa package (including normal pip-installed
        # __pycache__/*.pyc files without .nbi/.nbc, as in HF fallback tarballs),
        # each direct worker gets its own private cache so concurrent runs cannot
        # corrupt shared site-packages .nbi/.nbc files (#4706).
        cold_site = self.root / 'cold_site'
        for subdir in ('core', 'util'):
            pycache = cold_site / 'librosa' / subdir / '__pycache__'
            pycache.mkdir(parents=True)
            (cold_site / 'librosa' / '__init__.py').touch()
            (pycache / 'module.cpython-310.pyc').write_bytes(b'pyc')
        cold_env = dict(env, PYTHONPATH=f'{cold_site}{os.pathsep}{APP}')
        cold_cmd = [sys.executable, '-c',
                    "import os, sys, tests; print(os.environ.get('NUMBA_CACHE_DIR', '')); "
                    "print('librosa' in sys.modules, 'numba' in sys.modules)"]
        cold_first = subprocess.check_output(cold_cmd, cwd=APP, env=cold_env, text=True, timeout=30).splitlines()
        cold_second = subprocess.check_output(cold_cmd, cwd=APP, env=cold_env, text=True, timeout=30).splitlines()
        self.assertTrue(cold_first[0] and cold_second[0])
        self.assertNotEqual(cold_first[0], cold_second[0])
        for cache_path, imported in (cold_first, cold_second):
            self.assertEqual('False False', imported)
            self.assertFalse(Path(cache_path).exists())
        # An index without its compiled .nbc code is also treated as unprepared.
        (cold_site / 'librosa' / 'core' / '__pycache__' / 'pitch.nbi').write_bytes(b'i')
        (cold_site / 'librosa' / 'util' / '__pycache__' / 'utils.nbi').write_bytes(b'i')
        self.assertFalse(self.local.has_prepared_librosa_cache(cold_site / 'librosa'))

    def test_template_defaults_numba_cpu_name_to_generic_without_overriding_caller(self):
        env = dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=str(self.template))
        env.pop('NUMBA_CACHE_DIR', None)
        env.pop('NUMBA_CPU_NAME', None)
        cmd = [sys.executable, '-c', "import os, tests; print(os.environ.get('NUMBA_CPU_NAME', ''))"]
        self.assertEqual('generic', subprocess.check_output(cmd, cwd=APP, env=env, text=True, timeout=30).strip())
        env['NUMBA_CPU_NAME'] = 'x86-64-v2'
        self.assertEqual('x86-64-v2', subprocess.check_output(cmd, cwd=APP, env=env, text=True, timeout=30).strip())
        worker_dir = self.root / 'cpu-default'
        temporary = worker_dir / 'temp'
        temporary.mkdir(parents=True)
        with patch.dict(os.environ, {'AA2_NUMBA_CACHE_TEMPLATE': str(self.template)}, clear=False):
            os.environ.pop('NUMBA_CPU_NAME', None)
            worker_env = self.local.prepare_worker_environment(APP, worker_dir, 'common', str(temporary))
        self.assertEqual('generic', worker_env.get('NUMBA_CPU_NAME'))

    def test_a_template_that_cannot_be_copied_leaves_a_cold_private_cache(self):
        for path in [*self.template.rglob('*'), self.template]:
            path.chmod(0o555 if path.is_dir() else 0o444)
            self.addCleanup(path.chmod, 0o700)
        copy_file = shutil.copyfile

        def refuse_code(source, target):
            if str(source).endswith('.nbc'):
                raise PermissionError(13, 'Permission denied', str(source))
            return copy_file(source, target)

        def refuse_folder(source, target, **_):
            raise PermissionError(13, 'Permission denied', str(source))

        # The first case leaves an index without its code in read-only folders.
        for name, function, stand_in in [('code', 'copyfile', refuse_code), ('folder', 'copytree', refuse_folder)]:
            with self.subTest(name=name):
                errors = io.StringIO()
                with patch.object(shutil, function, stand_in), contextlib.redirect_stderr(errors):
                    cache = self.worker(name, str(self.template))
                self.assertFalse(cache.exists())
                self.assertIn('was not copied (', errors.getvalue())
        self.assertEqual(b'code', (self.template / self.code).read_bytes())
        # A folder that already holds a cache is a caller error, and its cache stays.
        cache = self.worker('twice', str(self.template))
        with patch.dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=str(self.template)):
            with self.assertRaises(FileExistsError):
                self.local.prepare_numba_cache(cache.parent)
        self.assertEqual(b'code', (cache / self.code).read_bytes())

    def test_direct_unittest_process_keeps_the_lock_watch_on_the_shard_runner(self):
        # Importing tests must stay self-contained (never pulling local_unit_shards
        # or unit_test_sharding into sys.modules), and importing local_unit_shards
        # afterward must still see the watched utils.file_lock (#4706).
        for label, extra in (('template', {'AA2_NUMBA_CACHE_TEMPLATE': str(self.template)}),
                             ('unset', {})):
            with self.subTest(case=label):
                env = dict(os.environ, **extra)
                env.pop('NUMBA_CACHE_DIR', None)
                if label == 'unset':
                    env.pop('AA2_NUMBA_CACHE_TEMPLATE', None)
                output = subprocess.check_output(
                    [sys.executable, '-B', '-c',
                     "import sys, tests, utils; "
                     "pre = ('local_unit_shards' in sys.modules, 'unit_test_sharding' in sys.modules, "
                     "'numba' in sys.modules, 'librosa' in sys.modules); "
                     "import local_unit_shards as shards; "
                     "print(pre, shards.file_lock is utils.file_lock, "
                     "hasattr(shards.file_lock, 'is_watched'), 'numba' in sys.modules)"],
                    cwd=APP, env=env, text=True, timeout=30)
                self.assertEqual('(False, False, False, False) True True False', output.strip())

    def test_tests_package_self_contained_numba_helpers_match_shard_helpers(self):
        import tests as tests_pkg

        # Warm vs cold vs index-only checks agree between tests/__init__.py and local_unit_shards.
        warm = self.root / 'pkg_warm'
        for subdir in ('core', 'util'):
            cache_dir = warm / subdir / '__pycache__'
            cache_dir.mkdir(parents=True)
            (cache_dir / 'fn.nbi').write_bytes(b'i')
            (cache_dir / 'fn.nbc').write_bytes(b'c')
        cold = self.root / 'pkg_cold'
        for subdir in ('core', 'util'):
            cache_dir = cold / subdir / '__pycache__'
            cache_dir.mkdir(parents=True)
            (cache_dir / 'fn.cpython-310.pyc').write_bytes(b'pyc')
        index_only = self.root / 'pkg_index_only'
        for subdir in ('core', 'util'):
            cache_dir = index_only / subdir / '__pycache__'
            cache_dir.mkdir(parents=True)
            (cache_dir / 'fn.nbi').write_bytes(b'i')

        for path, expected in ((warm, True), (cold, False), (index_only, False), (self.root / 'missing', False)):
            with self.subTest(path=path.name):
                self.assertIs(expected, tests_pkg._has_prepared_librosa_cache(path))
                self.assertIs(expected, self.local.has_prepared_librosa_cache(path))

        # Read-only template copy restores write permissions and handles copy failure or reuse.
        for path in [*self.template.rglob('*'), self.template]:
            path.chmod(0o555 if path.is_dir() else 0o444)
            self.addCleanup(path.chmod, 0o700)
        ok_tmp = self.root / 'direct_ok'
        ok_tmp.mkdir()
        with patch.dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=str(self.template)):
            copied = Path(tests_pkg._prepare_numba_cache(ok_tmp))
        self.assertEqual(b'index', (copied / self.index).read_bytes())
        self.assertTrue((copied / self.index.parent).stat().st_mode & 0o200)
        with patch.dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=str(self.template)):
            with self.assertRaises(FileExistsError):
                tests_pkg._prepare_numba_cache(ok_tmp)
        fail_tmp = self.root / 'direct_fail'
        fail_tmp.mkdir()
        errors = io.StringIO()
        with (patch.dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=str(self.template)),
              patch.object(shutil, 'copytree', side_effect=PermissionError(13, 'denied')),
              contextlib.redirect_stderr(errors)):
            fallback = Path(tests_pkg._prepare_numba_cache(fail_tmp))
        self.assertFalse(fallback.exists())
        self.assertIn('was not copied (', errors.getvalue())

    def test_tests_package_prepare_numba_cache_cleans_up_mid_copy_failure(self):
        import tests as tests_pkg

        for path in [*self.template.rglob('*'), self.template]:
            path.chmod(0o555 if path.is_dir() else 0o444)
            self.addCleanup(path.chmod, 0o700)

        copy_file = shutil.copyfile
        copied = []
        partial_existed_before_raise = []

        def fail_mid_copy(source, target):
            if not copied:
                result = copy_file(source, target)
                copied.append(Path(target))
                return result
            partial_existed_before_raise.append(copied[0].is_file())
            raise PermissionError(13, 'Permission denied', str(source))

        mid_fail_tmp = self.root / 'direct_mid_fail'
        mid_fail_tmp.mkdir()
        errors = io.StringIO()
        with (patch.dict(os.environ, AA2_NUMBA_CACHE_TEMPLATE=str(self.template)),
              patch.object(shutil, 'copyfile', side_effect=fail_mid_copy),
              contextlib.redirect_stderr(errors)):
            fallback = Path(tests_pkg._prepare_numba_cache(mid_fail_tmp))
        self.assertEqual(mid_fail_tmp / 'numba', fallback)
        self.assertTrue(copied, 'mid-copy test must copy at least one file before failing')
        self.assertEqual([True], partial_existed_before_raise)
        self.assertFalse(fallback.exists())
        self.assertIn('was not copied (Error)', errors.getvalue())
        self.assertEqual(b'index', (self.template / self.index).read_bytes())
        self.assertEqual(b'code', (self.template / self.code).read_bytes())

        for label, template_value in (('unset', None), ('empty', ''),
                                      ('missing', str(self.root / 'absent_template')),
                                      ('file', str(self.template / self.index))):
            with self.subTest(template=label):
                cold_tmp = self.root / f'direct_no_template_{label}'
                cold_tmp.mkdir()
                with patch.dict(os.environ, {}, clear=False):
                    if template_value is None:
                        os.environ.pop('AA2_NUMBA_CACHE_TEMPLATE', None)
                    else:
                        os.environ['AA2_NUMBA_CACHE_TEMPLATE'] = template_value
                    cold_cache = Path(tests_pkg._prepare_numba_cache(cold_tmp))
                self.assertEqual(cold_tmp / 'numba', cold_cache)
                self.assertFalse(cold_cache.exists())

    def test_has_prepared_librosa_cache_handles_absent_non_package_asymmetric_and_code_only_caches(self):
        import tests as tests_pkg

        def make_pkg(name, layout):
            pkg = self.root / name
            pkg.mkdir()
            for subdir, filenames in layout.items():
                if filenames is None:
                    (pkg / subdir).mkdir()
                    continue
                cache_dir = pkg / subdir / '__pycache__'
                cache_dir.mkdir(parents=True)
                for filename in filenames:
                    (cache_dir / filename).write_bytes(b'x')
            return pkg

        warm = make_pkg('branch_warm', {'core': ('fn.nbi', 'fn.nbc'), 'util': ('fn.nbi', 'fn.nbc')})
        cold = make_pkg('branch_cold', {'core': ('fn.pyc',), 'util': ('fn.pyc',)})
        core_warm_util_cold = make_pkg('core_warm_util_cold', {'core': ('fn.nbi', 'fn.nbc'), 'util': ('fn.pyc',)})
        util_warm_core_cold = make_pkg('util_warm_core_cold', {'core': ('fn.pyc',), 'util': ('fn.nbi', 'fn.nbc')})
        core_warm_util_no_pycache = make_pkg('core_warm_util_no_pycache', {'core': ('fn.nbi', 'fn.nbc'), 'util': None})
        util_warm_core_no_pycache = make_pkg('util_warm_core_no_pycache', {'core': None, 'util': ('fn.nbi', 'fn.nbc')})
        code_only_both = make_pkg('code_only_both', {'core': ('fn.nbc',), 'util': ('fn.nbc',)})
        core_warm_util_code_only = make_pkg('core_warm_util_code_only', {'core': ('fn.nbi', 'fn.nbc'), 'util': ('fn.nbc',)})
        util_warm_core_code_only = make_pkg('util_warm_core_code_only', {'core': ('fn.nbc',), 'util': ('fn.nbi', 'fn.nbc')})

        for label, spec, expected in (
            ('librosa_absent', None, True),
            ('non_package_none_locations', SimpleNamespace(submodule_search_locations=None), True),
            ('non_package_empty_locations', SimpleNamespace(submodule_search_locations=[]), True),
            ('spec_warm_package', SimpleNamespace(submodule_search_locations=[str(warm)]), True),
            ('spec_cold_package', SimpleNamespace(submodule_search_locations=[str(cold)]), False),
        ):
            with self.subTest(find_spec=label), patch.object(importlib.util, 'find_spec', return_value=spec):
                self.assertIs(expected, tests_pkg._has_prepared_librosa_cache())
                self.assertIs(expected, self.local.has_prepared_librosa_cache())

        for path, expected in (
            (warm, True),
            (core_warm_util_cold, False),
            (util_warm_core_cold, False),
            (core_warm_util_no_pycache, False),
            (util_warm_core_no_pycache, False),
            (code_only_both, False),
            (core_warm_util_code_only, False),
            (util_warm_core_code_only, False),
        ):
            with self.subTest(layout=path.name):
                self.assertIs(expected, tests_pkg._has_prepared_librosa_cache(path))
                self.assertIs(expected, self.local.has_prepared_librosa_cache(path))

    def test_missing_or_invalid_numba_cache_template_leaves_numba_cpu_name_unset(self):
        cold_site = self.root / 'cpu_cold_site'
        for subdir in ('core', 'util'):
            pycache = cold_site / 'librosa' / subdir / '__pycache__'
            pycache.mkdir(parents=True)
            (cold_site / 'librosa' / '__init__.py').touch()
            (pycache / 'module.cpython-310.pyc').write_bytes(b'pyc')

        cases = (
            ('unset', None),
            ('empty', ''),
            ('missing_dir', str(self.root / 'does_not_exist')),
            ('regular_file', str(self.template / self.index)),
        )
        cmd = [sys.executable, '-B', '-c',
               "import os, tests; "
               "print(bool(os.environ.get('NUMBA_CACHE_DIR')), 'NUMBA_CPU_NAME' in os.environ)"]
        for label, template_value in cases:
            with self.subTest(direct=label):
                env = dict(os.environ, PYTHONPATH=f'{cold_site}{os.pathsep}{APP}')
                env.pop('NUMBA_CACHE_DIR', None)
                env.pop('NUMBA_CPU_NAME', None)
                if template_value is None:
                    env.pop('AA2_NUMBA_CACHE_TEMPLATE', None)
                else:
                    env['AA2_NUMBA_CACHE_TEMPLATE'] = template_value
                output = subprocess.check_output(cmd, cwd=APP, env=env, text=True, timeout=30)
                self.assertEqual('True False', output.strip())

            with self.subTest(worker=label):
                worker_dir = self.root / f'cpu_unset_{label}'
                temporary = worker_dir / 'temp'
                temporary.mkdir(parents=True)
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop('NUMBA_CPU_NAME', None)
                    if template_value is None:
                        os.environ.pop('AA2_NUMBA_CACHE_TEMPLATE', None)
                    else:
                        os.environ['AA2_NUMBA_CACHE_TEMPLATE'] = template_value
                    worker_env = self.local.prepare_worker_environment(APP, worker_dir, 'common', str(temporary))
                self.assertNotIn('NUMBA_CPU_NAME', worker_env)

    def test_tests_init_reuses_top_level_importlib_util_for_inherited_gpu_lock(self):
        import tests as tests_pkg

        init_path = APP / 'tests' / '__init__.py'
        tree = ast.parse(init_path.read_text(encoding='utf-8'), filename=str(init_path))
        top_imports = [
            alias.name
            for node in tree.body
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        self.assertIn('importlib.util', top_imports)
        helper = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == '_is_inherited_test_gpu_lock'
        )
        local_imports = [
            alias.name
            for node in ast.walk(helper)
            if isinstance(node, ast.Import)
            for alias in node.names
        ]
        self.assertNotIn('importlib.util', local_imports)

        saved_lock_mod = sys.modules.pop('alexandria_file_lock', None)
        try:
            temp_lock = str(self.root / 'inherited.lock')
            with patch.dict(os.environ, {'GPU_LOCK': temp_lock, 'AA2_TEST_GPU_LOCK_SET': '1'}):
                self.assertTrue(tests_pkg._is_inherited_test_gpu_lock())
            lock_mod = sys.modules.get('alexandria_file_lock')
            if lock_mod is None:
                spec = importlib.util.spec_from_file_location(
                    'alexandria_file_lock', str(APP.parent / 'alexandria_file_lock.py'))
                lock_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(lock_mod)
            queue_lock = lock_mod.get_default_gpu_lock_path(str(APP.parent))
            with patch.dict(os.environ, {'GPU_LOCK': queue_lock, 'AA2_TEST_GPU_LOCK_SET': '1'}):
                self.assertFalse(tests_pkg._is_inherited_test_gpu_lock())
        finally:
            if saved_lock_mod is not None:
                sys.modules['alexandria_file_lock'] = saved_lock_mod


class RegisteredWindowsSkipTests(unittest.TestCase):
    """A native Windows shard passes on skips only when the registry names them.

    Measured 2026-11-17 on a clean native Windows run of this tree: 14,498
    tests, 2 failures, 0 errors, 1,064 skips, and all six shards reported
    'failed' - five of them with 0 failures, 0 errors and exit code 0. These
    controls pin the rule both shard layers now share.
    """

    def setUp(self):
        self.local = importlib.import_module('local_unit_shards')
        self.registry = importlib.import_module('skip_registry')
        self.identifiers = ['tests.test_first.Example.test_value',
                            'tests.test_second.Example.test_value']

    def sites(self, locations=()):
        """The verdict's view of these rows, through the registry's own reader.

        A decorator row authorizes its location; a `...:runtime:<digest>` row
        pins the exact message it may skip with; a `...:runtime-prefix:<digest>`
        row pins only the stable prefix that message must start with.
        """
        parsed = []
        for entry in locations:
            location, declaration = entry if isinstance(entry, tuple) else (entry, None)
            parsed.append(self.registry.get_verdict_site(location, declaration))
        return frozenset(parsed)

    def runtime_row(self, module_file, qualname, message):
        return (f'{module_file}:{qualname}:runtime:'
                + self.registry.get_reason_key(message))

    def runtime_prefix_row(self, module_file, qualname, prefix):
        return (f'{module_file}:{qualname}:runtime-prefix:'
                + self.registry.get_reason_key(prefix))

    def aggregate(self, reports, platform='win32', locations=()):
        return self.local.aggregate_unit_reports(
            reports, self.identifiers, 2, platform=platform,
            registered_sites=self.sites(locations))

    def test_registry_rows_cover_a_whole_class_or_one_whole_name(self):
        """A class row covers its methods; a name matches only at a dot boundary."""
        sites = self.sites({'test_first.py:Example:0', 'test_second.py:Example.test_value:0'})
        self.assertTrue(self.registry.is_registered_skip(self.identifiers[0], sites))
        self.assertTrue(self.registry.is_registered_skip(self.identifiers[1], sites))
        method_only = self.sites({'test_second.py:Example.test_value:0'})
        self.assertFalse(self.registry.is_registered_skip(
            'tests.test_second.Example.test_value_other', method_only))
        self.assertFalse(self.registry.is_registered_skip(
            'tests.test_second.ExampleOther.test_value', method_only))
        self.assertFalse(self.registry.is_registered_skip(
            'tests.test_third.Example.test_value', sites))

    def test_subtest_parameters_keep_the_test_id_registered(self):
        """A subTest id is still its test, whatever the parameters look like."""
        sites = self.sites({'test_first.py:Example.test_value:0'})
        for identifier in ("tests.test_first.Example.test_value (kind='link')",
                           'tests.test_first.Example.test_value [symlink escape]',
                           "tests.test_first.Example.test_value (name='../adapter/linked')"):
            self.assertTrue(self.registry.is_registered_skip(identifier, sites), identifier)
        self.assertFalse(self.registry.is_registered_skip(
            'tests.test_first.Example.test_value_other (kind=1)', sites))
        self.assertFalse(self.registry.is_registered_skip('synthetic id', sites))

    def test_runtime_rows_authorize_only_their_exact_message(self):
        """A runtime row covers one reviewed message, not whatever a host reports."""
        message = 'symlink creation not permitted (synthetic WinError 1314)'
        row = self.runtime_row('test_first.py', 'Example', message)
        skipped = receipt('1/2', self.identifiers[:1], skips=1,
                          skip_ids=self.identifiers[:1],
                          skip_reasons={self.identifiers[0]: message})
        result = self.aggregate([skipped, receipt('2/2', self.identifiers[1:])], locations={row})
        self.assertEqual('passed', result['status'], result['problems'])
        self.assertEqual((1, 0), (result['registered_skips'], result['unregistered_skips']))
        other = receipt('1/2', self.identifiers[:1], skips=1, skip_ids=self.identifiers[:1],
                        skip_reasons={self.identifiers[0]: message + ' (another host)'},
                        status='failed')
        result = self.aggregate([other, receipt('2/2', self.identifiers[1:])], locations={row})
        self.assertEqual('failed', result['status'])
        self.assertEqual((0, 1), (result['registered_skips'], result['unregistered_skips']))
        unrecorded = receipt('1/2', self.identifiers[:1], skips=1,
                             skip_ids=self.identifiers[:1], status='failed')
        result = self.aggregate([unrecorded, receipt('2/2', self.identifiers[1:])],
                                locations={row})
        self.assertEqual('failed', result['status'])
        self.assertEqual(1, result['unregistered_skips'],
                         'a receipt with no recorded message cannot authorize a runtime row')

    def test_runtime_prefix_rows_authorize_only_the_pinned_prefix(self):
        """A measured WinError reason with a temp path matches on its stable prefix."""
        prefix = 'native symlink unavailable here: '
        measured = prefix + '[WinError 1314] privilege: '
        measured += "'C:\\Temp\\tmpXXXX\\real.json' -> 'C:\\Temp\\tmpXXXX\\timing.json'"
        row = self.runtime_prefix_row('test_first.py', 'Example', prefix)
        declaration = f"reason={prefix!r}; runtime skip; synthetic prefix row"
        locations = {(row, declaration)}
        skipped = receipt('1/2', self.identifiers[:1], skips=1,
                          skip_ids=self.identifiers[:1],
                          skip_reasons={self.identifiers[0]: measured})
        result = self.aggregate([skipped, receipt('2/2', self.identifiers[1:])], locations=locations)
        self.assertEqual('passed', result['status'], result['problems'])
        self.assertEqual((1, 0), (result['registered_skips'], result['unregistered_skips']))
        # A message with a different prefix is still unregistered even though
        # the row does not pin the varying temp-path suffix.
        wrong = receipt('1/2', self.identifiers[:1], skips=1, skip_ids=self.identifiers[:1],
                        skip_reasons={self.identifiers[0]: 'a different message ' + measured},
                        status='failed')
        result = self.aggregate([wrong, receipt('2/2', self.identifiers[1:])], locations=locations)
        self.assertEqual('failed', result['status'])
        self.assertEqual((0, 1), (result['registered_skips'], result['unregistered_skips']))
        # A receipt that records no message cannot authorize a prefix row either.
        unrecorded = receipt('1/2', self.identifiers[:1], skips=1,
                             skip_ids=self.identifiers[:1], status='failed')
        result = self.aggregate([unrecorded, receipt('2/2', self.identifiers[1:])],
                                locations=locations)
        self.assertEqual('failed', result['status'])
        self.assertEqual(1, result['unregistered_skips'])

    def test_empty_or_missing_prefix_never_authorizes_a_skip(self):
        """An empty prefix would match every message, so it is refused at parse and at verdict."""
        row = self.runtime_prefix_row('test_first.py', 'Example', '')
        with self.assertRaisesRegex(ValueError, 'empty prefix'):
            self.registry.parse_skip_registry_row(f"{row} = {'0' * 64}  # reason=''; synthetic")
        self.assertIsNone(self.registry.get_declared_reason(None))
        test_id = self.identifiers[0]
        for value in ('', None):
            site = ('test_first.py', 'Example', self.registry.MATCH_PREFIX, value)
            self.assertFalse(self.registry.is_registered_skip(test_id, (site,), 'any message'))
        # A prefix row with no declaration recovers no prefix and fails closed.
        site = self.registry.get_verdict_site(row)
        self.assertFalse(self.registry.is_registered_skip(test_id, (site,), 'any message'))

    def test_worker_report_carries_skip_reasons_to_the_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            payload = receipt('1/2', self.identifiers[:1], skips=1,
                              skip_ids=self.identifiers[:1],
                              skip_reasons={self.identifiers[0]: 'synthetic message'})
            path = directory / 'tests.json'
            path.write_text(json.dumps(payload), encoding='utf-8')
            report = self.local.publish_worker_report(dict(
                receipt=path, directory=directory, spec='1/2', worktree=directory / 'worktree',
                log_path=directory / 'output.log', process=SimpleNamespace(returncode=0)))
        self.assertEqual({self.identifiers[0]: 'synthetic message'}, report['skip_reasons'])

    def test_native_windows_passes_when_every_skip_is_registered(self):
        """A class row and a method row both authorize a skip; counts stay intact."""
        reports = [receipt('1/2', self.identifiers[:1], skips=1, skip_ids=self.identifiers[:1]),
                   receipt('2/2', self.identifiers[1:], skips=1, skip_ids=self.identifiers[1:])]
        result = self.aggregate(reports, locations={'test_first.py:Example:0',
                                                    'test_second.py:Example.test_value:0'})
        self.assertEqual('passed', result['status'], result['problems'])
        self.assertEqual((2, 2, 0), (result['skips'], result['registered_skips'],
                                     result['unregistered_skips']))
        self.assertTrue(result['counts_complete'])
        self.assertEqual(self.identifiers, result['test_ids'])

    def test_native_windows_fails_and_names_an_unregistered_skip(self):
        """One unregistered skip fails the shard and the problem carries its id."""
        reports = [receipt('1/2', self.identifiers[:1], skips=1, skip_ids=self.identifiers[:1]),
                   receipt('2/2', self.identifiers[1:], skips=1, skip_ids=self.identifiers[1:],
                           status='failed')]
        result = self.aggregate(reports, locations={'test_first.py:Example:0'})
        self.assertEqual('failed', result['status'])
        self.assertEqual((1, 1), (result['registered_skips'], result['unregistered_skips']))
        self.assertTrue(any(f'unregistered skip: {self.identifiers[1]}' in problem
                            for problem in result['problems']))

    def test_other_platforms_still_fail_on_a_registered_skip(self):
        """Linux keeps the original rule: any skip fails, registered or not."""
        reports = [receipt('1/2', self.identifiers[:1], skips=1, skip_ids=self.identifiers[:1],
                           status='failed'),
                   receipt('2/2', self.identifiers[1:])]
        result = self.aggregate(reports, platform='linux',
                                locations={'test_first.py:Example:0'})
        self.assertEqual('failed', result['status'])
        self.assertEqual((1, 0, 1), (result['skips'], result['registered_skips'],
                                     result['unregistered_skips']))

    def test_native_windows_failure_error_or_unexpected_success_still_fails(self):
        """Registered skips excuse skips only, never a failure, error or surprise pass."""
        for changes in (dict(status='failed', exit_code=1, failures=1),
                        dict(status='failed', exit_code=1, errors=1),
                        dict(status='failed', unexpected_successes=1)):
            with self.subTest(changes=changes):
                reports = [receipt('1/2', self.identifiers[:1], skips=1,
                                   skip_ids=self.identifiers[:1], **changes),
                           receipt('2/2', self.identifiers[1:])]
                result = self.aggregate(reports, locations={'test_first.py:Example:0'})
                self.assertEqual('failed', result['status'])
                self.assertTrue(result['problems'])

    def test_worker_receipt_records_each_skipped_test_id(self):
        """A real ci_env run writes skip_ids and reasons for a skipped test.

        The suite is synthetic and lives in a temporary package, so no skip
        site enters this repository's census; the id it produces is
        deliberately unregistered, which also shows the worker refuses an
        unregistered skip on either platform while unittest itself exits 0.
        """
        app = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / 'tests'
            package.mkdir()
            (package / '__init__.py').write_text('', encoding='utf-8')
            (package / 'test_ci_env_skip_receipt.py').write_text(
                "import unittest\n\n\n"
                "class Example(unittest.TestCase):\n"
                "    @unittest.skip('synthetic registered-skip receipt probe')\n"
                "    def test_skipped(self):\n"
                "        pass\n\n"
                "    def test_runs(self):\n"
                "        self.assertTrue(True)\n", encoding='utf-8')
            receipt_path = root / 'tests.json'
            environment = get_isolated_git_environment()
            environment.update(PYTHONPATH=str(app), PYTHONUTF8='1')
            result = subprocess.run(
                [sys.executable, '-m', 'ci_env', 'discover', '-s', '.', '-p', 'test_*.py',
                 '-v', '--test-report', str(receipt_path)],
                cwd=str(root), env=environment, capture_output=True, text=True, timeout=300)
            payload = json.loads(receipt_path.read_text(encoding='utf-8'))
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        skipped_id = 'tests.test_ci_env_skip_receipt.Example.test_skipped'
        self.assertEqual(1, payload['skips'])
        self.assertEqual([skipped_id], payload['skip_ids'])
        self.assertIn('synthetic registered-skip receipt probe', payload['skip_reasons'][skipped_id])
        self.assertEqual('failed', payload['status'],
                         'an unregistered skip must not pass a shard')


class RuntimeGuardHookTests(unittest.TestCase):
    """The hook with the arguments CPython passes for each event, and the search path of a child."""

    def setUp(self):
        import ci_sparse
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()
        self.sentinel = self.root / 'hits.txt'
        self.sentinel.write_bytes(b'')
        # An audit hook cannot be removed again, so these tests never install one here.
        with patch.object(ci_sparse.sys, 'addaudithook') as install:
            ci_sparse.install_guard(str(self.root), str(self.sentinel))
        self.hook = install.call_args.args[0]

    def test_direct_spawn_is_checked_by_its_executable_and_its_arguments(self):
        # Python 3.14 raises this event for multiprocessing children, which have no Popen event.
        tool = self.root / 'ab_test_runtime' / 'tool'
        for arguments in (([os.fsencode(tool)], ['tool'], None),
                          ([b'/usr/bin/tool'], ['tool', str(tool)], [b'A=B'])):
            with self.subTest(arguments=arguments), self.assertRaises(AssertionError):
                self.hook('_posixsubprocess.fork_exec', arguments)
        self.hook('_posixsubprocess.fork_exec', ([b'/usr/bin/tool'], ['tool'], [b'A=B']))
        self.hook('_posixsubprocess.fork_exec', ((), ['tool'], None))
        self.assertEqual(['_posixsubprocess.fork_exec'] * 2, self.sentinel.read_text(encoding='ascii').splitlines())

    def test_only_the_runtime_folder_and_its_content_are_hits(self):
        for quiet in ('aa/ab_test_runtime/file', 'ab_test_runtime_old/file', 'app/ab_test_runtime.txt'):
            self.hook('open', (str(self.root / quiet), 'r', 0))
        self.assertEqual(b'', self.sentinel.read_bytes())
        for path in ('ab_test_runtime', 'ab_test_runtime/deep/file'):
            with self.subTest(path=path), self.assertRaises(AssertionError):
                self.hook('open', (str(self.root / path), 'r', 0))
        self.assertEqual(b'open\nopen\n', self.sentinel.read_bytes())

    def test_worker_guard_puts_the_child_hook_before_the_search_path_it_found(self):
        code = ("import os, sys\nfrom pathlib import Path\nimport ci_sparse\n"
                "sentinel = Path(sys.argv[1])\nsentinel.write_bytes(b'')\n"
                "ci_sparse.guard_worker(sentinel)\nprint(os.environ['PYTHONPATH'])\n")
        inherited = {name: value for name, value in os.environ.items() if name != 'PYTHONPATH'}
        # Without a search path the child still has to find ci_sparse in app/.
        for found, search in (('first' + os.pathsep + 'second', 'first' + os.pathsep + 'second'), (None, str(APP))):
            environment = dict(inherited) if found is None else {**inherited, 'PYTHONPATH': found}
            with self.subTest(found=found), tempfile.TemporaryDirectory(dir=self.root) as directory:
                result = subprocess.run([sys.executable, '-c', code, str(Path(directory) / 'hits.txt')],
                                        cwd=APP, env=environment, capture_output=True, text=True, timeout=60)
                self.assertEqual(os.pathsep.join([str(Path(directory) / 'child-audit'), search]) + '\n',
                                 result.stdout, result.stderr)


class LocalWorktreeTests(unittest.TestCase):
    def setUp(self):
        isolate_git_environment(self)
        self.local = importlib.import_module('local_unit_shards')
        fixture_root = Path(tempfile.gettempdir()).resolve() / 'alexandria-local-units'
        fixture_root.mkdir(exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(prefix='fixture-', dir=fixture_root)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.repo = self.root / 'repository with spaces'
        self.repo.mkdir()
        self.git('init', '-q')
        self.git('config', 'user.name', 'Synthetic Fixture')
        self.git('config', 'user.email', 'fixture@example.invalid')
        self.git('config', 'core.autocrlf', 'false')
        self.git('config', 'core.hooksPath', str(self.root / 'no-hooks'))
        app = self.repo / 'app'
        tests = app / 'tests'
        tests.mkdir(parents=True)
        for name in ('ci_env.py', 'ci_sparse.py', 'skip_registry.py', 'unit_test_sharding.py', 'utils.py',
                     'json_depth.py', 'loaded_module_code.py', 'windows_file_identity.py'):
            shutil.copyfile(APP / name, app / name)
        shutil.copyfile(APP.parent / 'gpu_stats.py', self.repo / 'gpu_stats.py')
        (tests / '__init__.py').write_text('', encoding='utf-8')
        (self.repo / '.gitattributes').write_text('*.txt text eol=lf\n', encoding='utf-8')
        (self.repo / '.gitignore').write_text('private.txt\n__pycache__/\n', encoding='utf-8')
        self.identifiers = []
        for name in ('first', 'second'):
            self.write_test(name, "self.assertEqual(b'base\\n', Path('payload.txt').read_bytes())")
            self.identifiers.append(f'tests.test_{name}.Example.test_value')
        (tests / 'unit_test_inventory.json').write_text(json.dumps({
            f'test_{name}': [identifier] for name, identifier in
            zip(('first', 'second'), self.identifiers)}), encoding='utf-8')
        (tests / 'module_durations.json').write_text(json.dumps({
            'test_first': FIXTURE_WEIGHT, 'test_second': FIXTURE_WEIGHT}), encoding='utf-8')
        (app / 'payload.txt').write_bytes(b'base\n')
        self.git('add', '-A')
        self.git('commit', '-qm', 'Synthetic baseline')
        self.head = self.git('rev-parse', 'HEAD').strip()
        self.checkout_ownership = {}

    def git(self, *arguments):
        return subprocess.run(['git', *arguments], cwd=self.repo, check=True,
                              capture_output=True, text=True, timeout=30, env=get_isolated_git_environment()).stdout

    def write_test(self, name, body):
        (self.repo / 'app/tests' / f'test_{name}.py').write_text(
            'import os,subprocess,sys,time,unittest\nfrom pathlib import Path\n'
            'class Example(unittest.TestCase):\n    def test_value(self):\n'
            '        ' + body + '\n', encoding='utf-8')

    def registered(self):
        return self.git('worktree', 'list', '--porcelain')

    def add_checkout(self, snapshot, path):
        ownership = dict(path=str(path), admin_name=None, snapshot_commit=snapshot['commit'],
                         token=self.local.uuid.uuid4().hex + ':' + self.local.secrets.token_hex(32))
        self.checkout_ownership[str(path)] = ownership
        return self.local.add_snapshot_worktree(self.repo, snapshot, path, ownership=ownership)

    def remove_checkout(self, path):
        self.local.remove_snapshot_worktree(self.repo, path, self.root,
                                           ownership=self.checkout_ownership.get(str(path)))

    def git_integrity(self):
        common = Path(self.git('rev-parse', '--path-format=absolute', '--git-common-dir').strip())
        index = Path(self.git('rev-parse', '--path-format=absolute', '--git-path', 'index').strip())
        return (common.joinpath('config').read_bytes(), index.read_bytes(),
                self.git('rev-parse', 'HEAD'), self.git('show-ref'))

    def test_common_directory_cache_never_answers_for_a_replaced_repository(self):
        caching = sys.platform != 'win32'
        checkout = self.root / 'replaced'
        subprocess.run(['git', 'init', '-q', str(checkout)], check=True, env=get_isolated_git_environment())
        own = (checkout / '.git').resolve()
        with patch.object(self.local, 'run_git', wraps=self.local.run_git) as run_git:
            self.assertEqual(own, self.local.cache_common_directory(checkout))
            self.assertEqual(own, self.local.cache_common_directory(checkout))
            self.assertEqual(1 if caching else 2, run_git.call_count)
            # The same path now holds a linked worktree of the fixture repository.
            linked = self.root / 'linked'
            self.git('worktree', 'add', '--detach', str(linked), self.head)
            shutil.rmtree(checkout / '.git')
            shutil.copyfile(linked / '.git', checkout / '.git')
            common = (self.repo / '.git').resolve()
            self.assertEqual(common, self.local.cache_common_directory(checkout))
            # A different git environment asks git again.
            with patch.dict(os.environ, {'GIT_CEILING_DIRECTORIES': str(self.root)}):
                self.assertEqual(common, self.local.cache_common_directory(checkout))
            self.assertEqual(3 if caching else 4, run_git.call_count)

    def test_rapid_same_size_edit_is_captured_without_trusting_copied_index_stats(self):
        self.git('config', 'core.checkStat', 'minimal')
        self.git('config', 'core.trustctime', 'false')
        payload = self.repo / 'app/payload.txt'
        for attempt in range(5):
            payload.write_bytes(b'base\n')
            self.git('add', 'app/payload.txt')
            indexed_second = int(payload.stat().st_mtime)
            payload.write_bytes(b'next\n')
            if int(payload.stat().st_mtime) == indexed_second:
                break
        else:
            self.fail('Could not exercise a same-second edit')
        self.assertIn('app/payload.txt', self.git('diff', '--name-only'))
        before = self.git_integrity()
        checkout = self.root / 'checkout'
        try:
            snapshot = self.local.create_working_tree_snapshot(self.repo, self.root / 'snapshot')
            self.add_checkout(snapshot, checkout)
            self.assertEqual(b'next\n', (checkout / 'app/payload.txt').read_bytes())
            captured = subprocess.check_output(
                ['git', 'show', snapshot['commit'] + ':app/payload.txt'], cwd=self.repo, env=get_isolated_git_environment())
            self.assertEqual(b'next\n', captured)
        finally:
            self.remove_checkout(checkout)
        self.assertEqual(before, self.git_integrity())

    def create_stale_run(self, *, created=True):
        artifacts = self.root / 'reports'
        artifacts.mkdir()
        manifest = self.local.register_run(self.repo, artifacts, self.identifiers, 1)
        record = json.loads(manifest.read_text(encoding='utf-8'))
        path = artifacts / 'worktrees/shard-1'
        if created:
            snapshot = self.local.create_working_tree_snapshot(self.repo, self.root / 'snapshot')
            options = {}
            if record.get('ownership'):
                record['snapshot_commit'] = snapshot['commit']
                record['ownership'][0]['snapshot_commit'] = snapshot['commit']
                manifest.write_text(json.dumps(record), encoding='utf-8')
                options = dict(ownership=record['ownership'][0], manifest=manifest)
            self.local.add_snapshot_worktree(self.repo, snapshot, path, **options)
            record = json.loads(manifest.read_text(encoding='utf-8'))
        child = subprocess.Popen([sys.executable, '-c', 'pass'], env=get_isolated_git_environment())
        child.wait(timeout=10)
        record['owner_pid'] = child.pid
        manifest.write_text(json.dumps(record), encoding='utf-8')
        return manifest, path, record

    def assert_recovery_preserves(self, marker, before, manifest):
        integrity = self.git_integrity()
        try:
            self.local.cleanup_stale_runs(self.repo)
        except (ValueError, RuntimeError):
            pass
        self.assertTrue(marker.is_file(), 'recovery deleted foreign worktree data')
        self.assertEqual(b'foreign uncommitted data', marker.read_bytes())
        self.assertEqual(before, self.registered())
        self.assertEqual(integrity, self.git_integrity())
        self.assertTrue(manifest.exists(), 'refused recovery must retain ownership evidence')

    def test_stale_recovery_preserves_replacement_branch_at_unchanged_recorded_path(self):
        manifest, path, record = self.create_stale_run()
        self.git('worktree', 'remove', '--force', str(path))
        self.git('worktree', 'add', '-b', 'foreign-branch', str(path), self.head)
        marker = path / 'uncommitted'
        marker.write_bytes(b'foreign uncommitted data')
        self.assert_recovery_preserves(marker, self.registered(), manifest)

    def test_stale_recovery_preserves_recreated_detached_worktree_with_copied_token(self):
        manifest, path, record = self.create_stale_run()
        ownership = record['ownership'][0]
        admin = self.local.get_worktree_admin(self.repo, path, record['snapshot_commit'])
        token = (admin / self.local.OWNER_TOKEN_FILE).read_bytes()
        self.git('worktree', 'remove', '--force', str(path))
        self.git('worktree', 'add', '--detach', str(path), record['snapshot_commit'])
        replacement = self.local.get_worktree_admin(self.repo, path, record['snapshot_commit'])
        self.assertEqual(ownership['admin_name'], replacement.name)
        (replacement / self.local.OWNER_TOKEN_FILE).write_bytes(token)
        marker = path / 'uncommitted'
        marker.write_bytes(b'foreign uncommitted data')
        self.assert_recovery_preserves(marker, self.registered(), manifest)

    def test_stale_recovery_never_overwrites_retargeted_foreign_reports(self):
        manifest, path, record = self.create_stale_run(created=False)
        foreign = self.root / 'foreign-reports'
        (foreign / 'shard-1').mkdir(parents=True)
        expected = {'aggregate.json': b'foreign aggregate\n',
                    'shard-1/shard.json': b'foreign shard\n',
                    'shard-1/output.log': b'foreign log\n'}
        for name, content in expected.items():
            (foreign / name).write_bytes(content)
        record['artifact_dir'] = str(foreign)
        record['worktrees'] = [str(foreign / 'worktrees/shard-1')]
        record['ownership'][0]['path'] = record['worktrees'][0]
        manifest.write_text(json.dumps(record), encoding='utf-8')
        before = self.git_integrity()
        recovered = self.local.cleanup_stale_runs(self.repo)
        self.assertEqual(expected, {name: (foreign / name).read_bytes() for name in expected})
        self.assertEqual(set(expected), {str(name.relative_to(foreign)).replace(chr(92), '/')
                                        for name in foreign.rglob('*') if name.is_file()})
        self.assertEqual(before, self.git_integrity())
        self.assertEqual(1, len(recovered))
        recovered_path = Path(recovered[0])
        self.assertNotEqual(foreign, recovered_path)
        self.addCleanup(shutil.rmtree, recovered_path)
        self.assertEqual('failed', json.loads((recovered_path / 'aggregate.json').read_text())['status'])

    def test_stale_recovery_preserves_recreated_artifacts_with_copied_marker(self):
        manifest, path, record = self.create_stale_run(created=False)
        artifacts = Path(record['artifact_dir'])
        expected = b'foreign aggregate must remain byte-identical'
        (artifacts / 'aggregate.json').write_bytes(expected)
        saved = self.root / 'original-reports'
        artifacts.rename(saved)
        shutil.copytree(saved, artifacts)
        recovered = self.local.cleanup_stale_runs(self.repo)
        self.assertEqual(1, len(recovered))
        recovered_path = Path(recovered[0])
        if recovered_path != artifacts:
            self.addCleanup(shutil.rmtree, recovered_path)
        self.assertEqual(expected, (artifacts / 'aggregate.json').read_bytes())
        self.assertNotEqual(artifacts, recovered_path)
        self.assertEqual('failed', json.loads((recovered_path / 'aggregate.json').read_text())['status'])

    def test_stale_recovery_preserves_foreign_worktree_after_consistent_path_edit(self):
        manifest, path, record = self.create_stale_run()
        artifacts = self.root / 'another-tool'
        foreign = artifacts / 'worktrees/shard-1'
        self.git('worktree', 'add', '--detach', str(foreign), self.head)
        marker = foreign / 'uncommitted'
        marker.write_bytes(b'foreign uncommitted data')
        record.update(artifact_dir=str(artifacts), worktrees=[str(foreign)])
        manifest.write_text(json.dumps(record), encoding='utf-8')
        self.assert_recovery_preserves(marker, self.registered(), manifest)
        self.assertTrue((path / '.git').is_file())

    def test_stale_recovery_preserves_independent_repository_at_never_created_path(self):
        manifest, path, record = self.create_stale_run(created=False)
        path.mkdir(parents=True)
        subprocess.run(['git', 'init', '-q', str(path)], check=True, env=get_isolated_git_environment())
        config = (path / '.git/config').read_bytes()
        marker = path / 'uncommitted'
        marker.write_bytes(b'foreign uncommitted data')
        self.assert_recovery_preserves(marker, self.registered(), manifest)
        self.assertEqual(config, (path / '.git/config').read_bytes())

    def test_stale_recovery_preserves_foreign_admin_index_when_artifacts_point_at_common(self):
        manifest, path, record = self.create_stale_run(created=False)
        foreign = self.root / 'foreign/shard-1'
        self.git('worktree', 'add', '--detach', str(foreign), self.head)
        common = Path(self.git('rev-parse', '--path-format=absolute', '--git-common-dir').strip())
        admin = common / 'worktrees/shard-1'
        index = (admin / 'index').read_bytes()
        marker = admin / 'uncommitted'
        marker.write_bytes(b'foreign uncommitted data')
        record.update(artifact_dir=str(common), worktrees=[str(admin)])
        manifest.write_text(json.dumps(record), encoding='utf-8')
        self.assert_recovery_preserves(marker, self.registered(), manifest)
        self.assertEqual(index, (admin / 'index').read_bytes())

    def test_force_added_ignored_file_is_included_in_snapshot(self):
        ignored = self.repo / 'private.txt'
        ignored.write_bytes(b'force-added source')
        self.git('add', '-f', 'private.txt')
        before = self.git_integrity()
        snapshot = self.local.create_working_tree_snapshot(self.repo, self.root / 'snapshot')
        captured = subprocess.check_output(['git', 'show', snapshot['commit'] + ':private.txt'], cwd=self.repo, env=get_isolated_git_environment())
        self.assertEqual(b'force-added source', captured)
        checkout = self.root / 'checkout'
        try:
            self.add_checkout(snapshot, checkout)
            self.assertEqual(b'force-added source', (checkout / 'private.txt').read_bytes())
        finally:
            self.remove_checkout(checkout)
        self.assertEqual(before, self.git_integrity())

    def test_staged_executable_mode_survives_filemode_false_snapshot(self):
        self.git('config', 'core.filemode', 'false')
        self.git('update-index', '--chmod=+x', 'app/payload.txt')
        before = self.git_integrity()
        snapshot = self.local.create_working_tree_snapshot(self.repo, self.root / 'snapshot')
        entry = self.git('ls-tree', snapshot['commit'], 'app/payload.txt')
        self.assertTrue(entry.startswith('100755 '), entry)
        checkout = self.root / 'checkout'
        try:
            self.add_checkout(snapshot, checkout)
            materialized = subprocess.check_output(['git', 'ls-files', '--stage', 'app/payload.txt'], cwd=checkout, env=get_isolated_git_environment())
            self.assertTrue(materialized.startswith(b'100755 '), materialized)
        finally:
            self.remove_checkout(checkout)
        self.assertEqual(before, self.git_integrity())

    def test_reused_live_pid_with_different_birth_recovers_only_verified_worktree(self):
        manifest, path, record = self.create_stale_run()
        record.update(owner_pid=os.getpid(), owner_start_time='previous-process-start')
        manifest.write_text(json.dumps(record), encoding='utf-8')
        self.local.cleanup_stale_runs(self.repo)
        self.assertFalse(path.exists(), 'a reused PID must not preserve the dead run')
        self.assertFalse(manifest.exists())
        self.assertTrue(self.repo.is_dir())

    def test_recovery_requires_detached_commit_admin_name_and_secret_token(self):
        manifest, path, original = self.create_stale_run()
        admin = self.local.get_worktree_admin(self.repo, path, original['snapshot_commit'])
        marker = path / 'uncommitted'
        marker.write_bytes(b'foreign uncommitted data')
        for kind in ('token', 'admin-name', 'commit'):
            with self.subTest(identity=kind):
                record = json.loads(json.dumps(original))
                if kind == 'token':
                    (admin / self.local.OWNER_TOKEN_FILE).write_text('foreign-token', encoding='ascii')
                elif kind == 'admin-name':
                    record['ownership'][0]['admin_name'] = 'another-admin'
                else:
                    record['snapshot_commit'] = self.head
                    record['ownership'][0]['snapshot_commit'] = self.head
                manifest.write_text(json.dumps(record), encoding='utf-8')
                self.assert_recovery_preserves(marker, self.registered(), manifest)
                (admin / self.local.OWNER_TOKEN_FILE).write_text(original['token'], encoding='ascii')

    def test_recovery_refuses_junction_or_symlink_artifact_directory(self):
        manifest, path, record = self.create_stale_run(created=False)
        artifacts = Path(record['artifact_dir'])
        (artifacts / self.local.OWNER_TOKEN_FILE).unlink()
        artifacts.rmdir()
        target = self.root / 'other-tool'
        target.mkdir()
        marker = target / 'uncommitted'
        marker.write_bytes(b'foreign uncommitted data')
        if sys.platform == 'win32':
            subprocess.run(['cmd', '/c', 'mklink', '/J', str(artifacts), str(target)],
                           check=True, capture_output=True, env=get_isolated_git_environment())
            self.addCleanup(artifacts.rmdir)
        else:
            artifacts.symlink_to(target, target_is_directory=True)
            self.addCleanup(artifacts.unlink)
        self.assert_recovery_preserves(marker, self.registered(), manifest)

    def test_owner_creation_time_matches_live_process_and_preserves_unknown_access(self):
        started = self.local.get_process_start_time(os.getpid())
        self.assertTrue(started)
        self.assertTrue(self.local.is_owner_alive(os.getpid(), started))
        self.assertFalse(self.local.is_owner_alive(os.getpid(), started + '-previous'))
        with patch.object(self.local, 'get_process_start_time', side_effect=PermissionError('synthetic')):
            self.assertTrue(self.local.is_owner_alive(os.getpid(), started))

    def test_recovery_refuses_artifacts_outside_fixed_tool_root(self):
        manifest, path, record = self.create_stale_run(created=False)
        with tempfile.TemporaryDirectory(prefix='foreign-tool-') as temporary:
            artifacts = Path(temporary).resolve()
            foreign = artifacts / 'worktrees/shard-1'
            self.git('worktree', 'add', '--detach', str(foreign), self.head)
            try:
                marker = foreign / 'uncommitted'
                marker.write_bytes(b'foreign uncommitted data')
                record.update(artifact_dir=str(artifacts), worktrees=[str(foreign)])
                record['ownership'][0]['path'] = str(foreign)
                manifest.write_text(json.dumps(record), encoding='utf-8')
                self.assert_recovery_preserves(marker, self.registered(), manifest)
            finally:
                self.git('worktree', 'remove', '--force', str(foreign))

    def test_recovery_validates_all_shards_before_removing_any_owned_worktree(self):
        manifest, owned, record = self.create_stale_run()
        foreign = owned.parent / 'shard-2'
        foreign.mkdir()
        marker = foreign / 'uncommitted'
        marker.write_bytes(b'foreign uncommitted data')
        record['shard_count'] = 2
        record['worktrees'].append(str(foreign))
        record['ownership'].append(dict(path=str(foreign), admin_name=None,
            token=record['token'], snapshot_commit=record['snapshot_commit']))
        manifest.write_text(json.dumps(record), encoding='utf-8')
        self.assert_recovery_preserves(marker, self.registered(), manifest)
        self.assertTrue((owned / '.git').is_file(), 'a later refusal must preserve earlier valid shards')

    def test_killed_coordinator_worktrees_are_recovered_without_touching_live_or_unowned_trees(self):
        self.run_killed_coordinator_recovery(automatic=False)

    def test_next_run_recovers_killed_coordinator_worktrees(self):
        self.run_killed_coordinator_recovery(automatic=True)

    def run_killed_coordinator_recovery(self, *, automatic):
        markers = [self.root / ('active-' + name) for name in ('first', 'second')]
        for name, marker in zip(('first', 'second'), markers):
            self.write_test(name, f"Path({str(marker)!r}).touch(); time.sleep(120)")
        unrelated = self.root / 'unrecorded-checkout'
        self.git('worktree', 'add', '--detach', str(unrelated), self.head)
        self.addCleanup(self.git, 'worktree', 'remove', '--force', str(unrelated))
        before, integrity = self.registered(), self.git_integrity()
        reports = self.root / 'killed-reports'
        code = ('from pathlib import Path; import sys; import local_unit_shards as local; '
                'local.run_local_unit_tests(Path(sys.argv[1]), workers=2, shard_count=2, '
                'report_dir=Path(sys.argv[2]), timeout=180)')
        def cleanup_command():
            return subprocess.run(
                [sys.executable, '-m', 'local_unit_shards', '--cleanup-stale', '--repo', str(self.repo)],
                cwd=APP, env={**self.local.get_git_environment(), 'PYTHONPATH': str(APP)},
                capture_output=True, text=True, timeout=60)
        log = (self.root / 'coordinator.log').open('wb')
        process = subprocess.Popen([sys.executable, '-c', code, str(self.repo), str(reports)],
                                   cwd=APP, env={**self.local.get_git_environment(),
                                                 'PYTHONPATH': str(APP), **self.local.CPU_DEVICE_MASK},
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 60
            while not all(marker.exists() for marker in markers) and time.monotonic() < deadline:
                if process.poll() is not None:
                    break
                time.sleep(.05)
            self.assertTrue(all(marker.exists() for marker in markers),
                            (self.root / 'coordinator.log').read_text(encoding='utf-8'))
            live = self.registered()
            self.assertNotEqual(before, live)
            live_cleanup = cleanup_command()
            self.assertEqual(0, live_cleanup.returncode, live_cleanup.stderr)
            self.assertEqual(live, self.registered(), 'a live coordinator must never be cleaned')
            process.kill()
            process.wait(timeout=20)
            if automatic:
                for name in ('first', 'second'):
                    self.write_test(name, 'self.assertTrue(True)')
                result = self.run_units()
                self.assertEqual('passed', result['status'], result['problems'])
            else:
                cleanup = cleanup_command()
                self.assertEqual(0, cleanup.returncode, cleanup.stderr)
            self.assertEqual(before, self.registered())
            if not automatic:
                self.assertIn('Recovered stale local unit run:', cleanup.stdout)
            self.assertTrue((unrelated / 'app/payload.txt').is_file())
            self.assertFalse(any((reports / 'worktrees').iterdir()))
            self.assertEqual(integrity, self.git_integrity())
            saved = json.loads((reports / 'aggregate.json').read_text(encoding='utf-8'))
            self.assertEqual('failed', saved['status'])
            self.assertFalse(saved['counts_complete'])
            self.assertEqual(2, saved['tests_ran'])
            self.assertEqual(set(self.identifiers), set(saved['test_ids']))
            self.assertEqual([], self.local.cleanup_stale_runs(self.repo))
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=20)
            log.close()
            if hasattr(self.local, 'cleanup_stale_runs'):
                self.local.cleanup_stale_runs(self.repo)
            else:
                for number in (1, 2):
                    self.local.remove_snapshot_worktree(
                        self.repo, reports / 'worktrees' / f'shard-{number}', reports / 'worktrees')

    def test_stale_recovery_rejects_unrecorded_paths_before_removing_anything(self):
        artifacts = self.root / 'reports'
        artifacts.mkdir()
        unrelated = self.root / 'unrecorded'
        unrelated.mkdir()
        marker = unrelated / 'keep'
        marker.touch()
        child = subprocess.Popen([sys.executable, '-c', 'pass'], env=get_isolated_git_environment())
        child.wait(timeout=10)
        manifest = self.local.register_run(self.repo, artifacts, self.identifiers, 1)
        record = json.loads(manifest.read_text(encoding='utf-8'))
        record.update(owner_pid=child.pid, worktrees=[str(unrelated)])
        manifest.write_text(json.dumps(record), encoding='utf-8')
        integrity = self.git_integrity()
        with self.assertRaisesRegex(ValueError, 'Unsafe local unit recovery paths'):
            self.local.cleanup_stale_runs(self.repo)
        self.assertTrue(marker.exists())
        self.assertTrue(manifest.exists(), 'failed recovery must retain its manifest')
        self.assertEqual(integrity, self.git_integrity())

    def test_stale_manifest_before_first_checkout_keeps_unknown_counts_and_log_paths(self):
        artifacts = self.root / 'reports'
        artifacts.mkdir()
        child = subprocess.Popen([sys.executable, '-c', 'pass'], env=get_isolated_git_environment())
        child.wait(timeout=10)
        manifest = self.local.register_run(self.repo, artifacts, self.identifiers, 2)
        record = json.loads(manifest.read_text(encoding='utf-8'))
        record['owner_pid'] = child.pid
        manifest.write_text(json.dumps(record), encoding='utf-8')
        integrity = self.git_integrity()
        self.assertEqual([str(artifacts)], self.local.cleanup_stale_runs(self.repo))
        result = json.loads((artifacts / 'aggregate.json').read_text(encoding='utf-8'))
        self.assertEqual('failed', result['status'])
        self.assertFalse(result['counts_complete'])
        self.assertEqual(0, result['tests_ran'])
        for shard in result['shards']:
            self.assertIsNone(shard['tests_ran'])
            self.assertFalse(shard['complete'])
            self.assertTrue(Path(shard['log_path']).is_file())
        self.assertFalse(manifest.exists())
        self.assertEqual(integrity, self.git_integrity())

    def test_stale_recovery_preserves_unrecorded_prunable_registration(self):
        self.git('config', 'gc.worktreePruneExpire', 'now')
        unrelated = self.root / 'unrecorded-prunable'
        self.git('worktree', 'add', '--detach', str(unrelated), self.head)
        self.addCleanup(self.git, 'worktree', 'remove', '--force', str(unrelated))
        self.assertTrue(unrelated.resolve().is_relative_to(self.root.resolve()))
        shutil.rmtree(unrelated)
        before, integrity = self.registered(), self.git_integrity()
        artifacts = self.root / 'reports'
        artifacts.mkdir()
        child = subprocess.Popen([sys.executable, '-c', 'pass'], env=get_isolated_git_environment())
        child.wait(timeout=10)
        manifest = self.local.register_run(self.repo, artifacts, self.identifiers, 1)
        record = json.loads(manifest.read_text(encoding='utf-8'))
        record['owner_pid'] = child.pid
        manifest.write_text(json.dumps(record), encoding='utf-8')
        self.local.cleanup_stale_runs(self.repo)
        self.assertEqual(before, self.registered(), 'prune diagnostics on stderr must not be ignored')
        self.assertEqual(integrity, self.git_integrity())

    def run_units(self, **options):
        return self.local.run_local_unit_tests(
            self.repo, workers=options.pop('workers', 2), shard_count=2,
            report_dir=self.root / 'reports', timeout=options.pop('timeout', 60), **options)

    def make_census_pair(self, body):
        runtime = self.repo / 'ab_test_runtime'
        runtime.mkdir()
        (runtime / 'example').write_bytes(b'committed')
        self.write_test('first', body)
        # A pinned import must never run in an audited worker.
        tests = self.repo / 'app/tests'
        (tests / 'test_runtime_ab_tools.py').write_text(
            "from pathlib import Path\nPath('../ab_test_runtime/example').read_bytes()\n", encoding='utf-8')
        self.git('add', '-A')
        self.git('commit', '-qm', 'Add the runtime fixture')
        sparse = self.root / 'sparse'
        self.git('clone', '-q', '--depth=1', '--no-checkout', self.repo.as_uri(), str(sparse))
        self.git('-C', str(sparse), 'sparse-checkout', 'set', '--no-cone', '/*', '!/ab_test_runtime/')
        self.git('-C', str(sparse), 'reset', '--hard', 'HEAD')
        return sparse

    def test_clean_ci_requires_the_exact_omissions_and_refuses_dirty_inputs(self):
        sparse = self.make_census_pair('pass')
        for folder, partial in ((self.repo, False), (sparse, True)):
            with self.subTest(folder=folder):
                self.assertEqual(self.local.get_clean_ci_snapshot(folder, sparse=partial)['commit'],
                                 self.git('rev-parse', 'HEAD').strip())
                with self.assertRaisesRegex(ValueError, 'full history'):
                    self.local.get_clean_ci_snapshot(folder, sparse=not partial)
        self.git('-C', str(sparse), 'sparse-checkout', 'set', '--no-cone',
                 '/*', '!/ab_test_runtime/', '!/app/payload.txt')
        with self.assertRaisesRegex(ValueError, 'Unexpected path'):
            self.local.get_clean_ci_snapshot(sparse, sparse=True)
        (self.repo / 'app/payload.txt').write_bytes(b'dirty')
        with self.assertRaisesRegex(ValueError, 'clean checkout'):
            self.local.get_clean_ci_snapshot(self.repo, sparse=False)

    def test_runtime_guard_fails_after_swallowed_reads_in_worker_and_child(self):
        sparse = self.make_census_pair(
            "self.assertFalse(Path('../ab_test_runtime').exists())\n"
            "        self.assertTrue(__import__('inspect').isbuiltin(os.stat))\n"
            "        with self.assertRaises(AssertionError): Path('../ab_test_runtime/example').read_bytes()\n"
            "        with self.assertRaises(AssertionError): os.listdir('../ab_test_runtime')\n"
            "        code = \"import os; os.scandir(os.path.join('..','ab_test_runtime'))\"\n"
            "        result = subprocess.run([sys.executable, '-c', code], capture_output=True)\n"
            "        self.assertIn(b'AssertionError', result.stderr)")
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                sparse, workers=1, shard_count=1, ci_shard=(2, 2), clean_ci=True, timeout=60)
        self.assertEqual('failed', result['status'])
        directory = Path(result['artifact_dir']) / 'shard-1'
        self.assertEqual(['open', 'os.listdir', 'os.scandir'],
                         (directory / 'runtime-hits.txt').read_text(encoding='ascii').splitlines())
        output = (directory / 'output.log').read_text(encoding='utf-8')
        self.assertIn('Runtime access outside', output)
        self.assertIn('3 runtime accesses', str(result['problems']))
        # The test itself passed. The worker's receipt must still say failed, in the result and on disk.
        self.assertEqual('failed', result['shards'][0]['status'])
        self.assertEqual('failed', json.loads((directory / 'shard.json').read_text(encoding='utf-8'))['status'])
        self.assertEqual([], result['remaining_worktrees'])

    def test_clean_ci_refuses_a_stray_file_a_runtime_folder_and_deeper_history(self):
        sparse = self.make_census_pair('pass')
        check = self.local.get_clean_ci_snapshot
        # git status and the index both ignore an empty folder.
        (sparse / 'ab_test_runtime').mkdir()
        with self.assertRaisesRegex(ValueError, 'Runtime tree'):
            check(sparse, sparse=True)
        (sparse / 'ab_test_runtime').rmdir()
        check(sparse, sparse=True)
        # Only the runner probe's four files in app/ may be untracked.
        probe_files = [self.repo / 'app' / name for name in (
            'runner-identity.txt', 'timeout-default.jsonl', 'timeout-selected.jsonl', 'timeout-provisioning.txt')]
        for path in probe_files:
            path.write_bytes(b'probe')
        check(self.repo, sparse=False)
        for path in probe_files:
            path.unlink()
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            for name in ('stray.txt', 'app/stray.txt', 'runner-identity.txt'):
                with self.subTest(name=name):
                    (self.repo / name).write_bytes(b'new')
                    with self.assertRaisesRegex(ValueError, 'clean checkout'):
                        check(self.repo, sparse=False)
                    result = self.local.run_local_unit_tests(
                        self.repo, workers=1, shard_count=1, ci_shard=(1, 2), clean_ci=True, timeout=60)
                    self.assertEqual(('failed', 0), (result['status'], result['tests_ran']))
                    self.assertIn('ValueError: Clean CI workers require a clean checkout', result['problems'])
                    (self.repo / name).unlink()
            with self.assertRaisesRegex(ValueError, 'matrix shard'):
                self.local.run_local_unit_tests(self.repo, workers=1, shard_count=1, clean_ci=True, timeout=60)
        self.git('commit', '-q', '--allow-empty', '-m', 'Third commit')
        deeper = self.root / 'deeper'
        self.git('clone', '-q', '--depth=2', '--no-checkout', self.repo.as_uri(), str(deeper))
        self.git('-C', str(deeper), 'sparse-checkout', 'set', '--no-cone', '/*', '!/ab_test_runtime/')
        self.git('-C', str(deeper), 'reset', '--hard', 'HEAD')
        self.assertEqual(['true', '2'], [self.git('-C', str(deeper), *command).strip() for command in (
            ('rev-parse', '--is-shallow-repository'), ('rev-list', '--count', 'HEAD'))])
        with self.assertRaisesRegex(ValueError, 'depth one'):
            check(deeper, sparse=True)
        # A full-history checkout is never a sparse CI checkout, even when it holds one commit.
        single = self.root / 'single'
        single.mkdir()
        self.git('-C', str(single), 'init', '-q')
        self.git('-C', str(single), '-c', 'user.name=Synthetic Fixture', '-c', 'user.email=fixture@example.invalid',
                 'commit', '-q', '--allow-empty', '-m', 'Only commit')
        with self.assertRaisesRegex(ValueError, 'depth one'):
            check(single, sparse=True)

    def test_clean_worker_applies_sparse_patterns_and_rechecks_its_own_checkout(self):
        sparse = self.make_census_pair('pass')
        snapshot = self.local.get_clean_ci_snapshot(sparse, sparse=True)
        # Simulate Git adding a worktree without inheriting sparse patterns.
        self.git('-C', str(sparse), 'sparse-checkout', 'disable')
        worker = self.root / 'worker'
        ownership = self.local.add_snapshot_worktree(sparse, snapshot, worker)
        try:
            self.assertFalse((worker / 'ab_test_runtime').exists())
            self.assertEqual(snapshot, self.local.get_clean_ci_snapshot(worker, sparse=True))
        finally:
            self.local.remove_snapshot_worktree(sparse, worker, self.root, ownership=ownership)

        # Leave the parent clean but introduce an unexpected file after the worker reset.
        self.git('-C', str(sparse), 'sparse-checkout', 'set', '--no-cone', '/*', '!/ab_test_runtime/')
        run_git = self.local.run_git

        def dirty_worker(repo, *args, **kwargs):
            output = run_git(repo, *args, **kwargs)
            if repo != sparse and 'reset' in args:
                (repo / 'unexpected.txt').write_bytes(b'extra')
            return output

        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'), \
                patch.object(self.local, 'run_git', side_effect=dirty_worker):
            result = self.local.run_local_unit_tests(
                sparse, workers=1, shard_count=1, ci_shard=(2, 2), clean_ci=True, timeout=60)
        self.assertEqual(('failed', 0), (result['status'], result['tests_ran']))
        self.assertIn('Clean CI workers require a clean checkout', result['shards'][0]['setup_error'])
        self.assertEqual([], result['remaining_worktrees'])
        self.assertEqual(snapshot, self.local.get_clean_ci_snapshot(sparse, sparse=True))

    def test_clean_worker_refuses_a_checkout_that_moved_off_the_snapshot_commit(self):
        self.make_census_pair('pass')
        run_git = self.local.run_git

        def moved_worker(repo, *args, **kwargs):
            output = run_git(repo, *args, **kwargs)
            if repo != self.repo and 'reset' in args:
                self.git('-C', str(repo), 'commit', '-q', '--allow-empty', '-m', 'Move the worker')
            return output

        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'), \
                patch.object(self.local, 'run_git', side_effect=moved_worker):
            result = self.local.run_local_unit_tests(
                self.repo, workers=1, shard_count=1, ci_shard=(1, 2), clean_ci=True, timeout=60)
        self.assertEqual(('failed', 0), (result['status'], result['tests_ran']))
        self.assertIn('Clean CI worker changed commit during checkout', result['shards'][0]['setup_error'])

    def test_full_census_allows_a_read_then_stops_before_the_next_module(self):
        self.make_census_pair(
            "self.assertEqual(b'committed', Path('../ab_test_runtime/example').read_bytes())\n"
            "        print('read completed', flush=True)")
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                self.repo, workers=1, shard_count=1, ci_shard=(1, 1), clean_ci=True, census='full', timeout=60)
        directory = Path(result['artifact_dir']) / 'shard-1'
        output = (directory / 'output.log').read_text(encoding='utf-8')
        self.assertIn('read completed', output)
        self.assertIn('pin set in test_first:', output)
        self.assertEqual([self.identifiers[0]], result['shards'][0]['test_ids'])
        self.assertEqual(b'open\n', (directory / 'runtime-hits.txt').read_bytes())
        self.assertEqual('failed', result['status'])
        self.assertEqual([], result['remaining_worktrees'])

    def test_runtime_guard_records_every_kind_of_access(self):
        sparse = self.make_census_pair(
            "runtime, glob = os.path.join('..', 'ab_test_runtime'), __import__('glob')\n"
            "        for read in (lambda: os.mkdir(os.path.join(runtime, 'new')),\n"
            "                     lambda: os.remove(os.path.join(runtime, 'example')),\n"
            "                     lambda: os.rename('payload.txt', os.path.join(runtime, 'moved')),\n"
            "                     lambda: glob.glob(os.path.join(runtime, '*')),\n"
            "                     lambda: glob.glob('*', root_dir=runtime),\n"
            "                     lambda: list(os.walk(runtime)),\n"
            "                     lambda: list(Path(runtime).glob('*')),\n"
            "                     lambda: list(Path(runtime).rglob('*')),\n"
            "                     lambda: subprocess.run([sys.executable, '-c', 'pass'], cwd=runtime),\n"
            "                     lambda: subprocess.run([sys.executable, os.path.join(runtime, 'tool.py')])):\n"
            "            with self.assertRaises(AssertionError): read()")
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                sparse, workers=1, shard_count=1, ci_shard=(2, 2), clean_ci=True, timeout=60)
        directory = Path(result['artifact_dir']) / 'shard-1'
        self.assertEqual(['os.mkdir', 'os.remove', 'os.rename', 'glob.glob', 'glob.glob/2', 'os.walk',
                          'pathlib.Path.glob', 'pathlib.Path.rglob', 'subprocess.Popen', 'subprocess.Popen'],
                         (directory / 'runtime-hits.txt').read_text(encoding='ascii').splitlines())
        self.assertIn('10 runtime accesses (os.mkdir)', str(result['problems']))
        self.assertEqual([], result['remaining_worktrees'])

    def test_runtime_guard_resolves_a_pattern_and_a_child_folder_against_their_base(self):
        # Neither path names the runtime tree by itself. The pattern joins the folder that
        # is searched, and the child starts in the runtime tree with absolute arguments.
        sparse = self.make_census_pair(
            "runtime = os.path.join('..', 'ab_test_runtime')\n"
            "        for read in (lambda: list(Path('..').glob('ab_test_runtime/*')),\n"
            "                     lambda: subprocess.run([sys.executable, os.path.abspath(__file__)], cwd=runtime)):\n"
            "            with self.assertRaises(AssertionError): read()")
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                sparse, workers=1, shard_count=1, ci_shard=(2, 2), clean_ci=True, timeout=60)
        directory = Path(result['artifact_dir']) / 'shard-1'
        self.assertEqual(['pathlib.Path.glob', 'subprocess.Popen'],
                         (directory / 'runtime-hits.txt').read_text(encoding='ascii').splitlines())
        self.assertIn('2 runtime accesses (pathlib.Path.glob)', str(result['problems']))
        self.assertEqual([], result['remaining_worktrees'])

    def test_full_census_sees_a_relative_read_from_inside_the_runtime_tree(self):
        self.make_census_pair(
            "self.addCleanup(os.chdir, os.getcwd())\n"
            "        os.chdir(os.path.join('..', 'ab_test_runtime'))\n"
            "        self.assertEqual(b'committed', Path('example').read_bytes())")
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                self.repo, workers=1, shard_count=1, ci_shard=(1, 1), clean_ci=True, census='full', timeout=60)
        directory = Path(result['artifact_dir']) / 'shard-1'
        self.assertEqual(b'open\n', (directory / 'runtime-hits.txt').read_bytes())
        self.assertIn('pin set in test_first:', (directory / 'output.log').read_text(encoding='utf-8'))
        self.assertEqual('failed', result['status'])
        self.assertEqual([], result['remaining_worktrees'])

    def test_full_census_leaves_a_pinned_module_out_of_the_shard_that_holds_it(self):
        # Shard 1 of the hosted matrix holds every pinned module. The census compares the
        # rest of that shard, so the pinned module must not run or count as missing.
        tests = self.repo / 'app/tests'
        self.write_test('third', 'pass')
        names = ('first', 'second', 'third', 'runtime_ab_tools')
        (tests / 'unit_test_inventory.json').write_text(json.dumps({
            f'test_{name}': [f'tests.test_{name}.Example.test_value'] for name in names}), encoding='utf-8')
        (tests / 'module_durations.json').write_text(json.dumps({
            f'test_{name}': FIXTURE_WEIGHT for name in names}), encoding='utf-8')
        self.make_census_pair('pass')
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                self.repo, workers=1, shard_count=1, ci_shard=(1, 1), clean_ci=True, census='full', timeout=60)
        self.assertEqual(('passed', 3), (result['status'], result['tests_ran']), result['problems'])
        self.assertEqual([f'tests.test_{name}.Example.test_value' for name in names[:3]], sorted(result['test_ids']))
        self.assertEqual(b'', (Path(result['artifact_dir']) / 'shard-1' / 'runtime-hits.txt').read_bytes())
        self.assertEqual([], result['remaining_worktrees'])

    def test_census_needs_clean_workers_and_a_known_checkout_kind(self):
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            for options in (dict(census='full'), dict(clean_ci=True, census='both')):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'census requires'):
                    self.local.run_local_unit_tests(
                        self.repo, workers=1, shard_count=1, ci_shard=(1, 2), timeout=60, **options)

    def test_empty_audited_assignment_is_refused(self):
        # With no module names, unittest would discover and run every test in the worker.
        # The fixture's two modules go to shards 2 and 3, so shard 4 of 4 is empty.
        sparse = self.make_census_pair('pass')
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                sparse, workers=1, shard_count=1, ci_shard=(4, 4), clean_ci=True, timeout=60)
        self.assertEqual('failed', result['status'])
        self.assertIn('ValueError: Empty audited worker assignment', result['problems'])
        self.assertEqual([], result['remaining_worktrees'])

    def test_census_refuses_two_commits_and_two_inventories(self):
        import ci_sparse_census
        sparse = self.make_census_pair('pass')
        reports = iter(({'test_ids': ['tests.test_first.Example.test_value']},
                        {'test_ids': ['tests.test_second.Example.test_value']}))
        with patch.object(ci_sparse_census, 'run_ci_workers', side_effect=lambda *_, **__: next(reports)) as run:
            with self.assertRaisesRegex(ValueError, 'inventories differ'):
                ci_sparse_census.run_census(self.repo, sparse, (1, 2))
            self.assertEqual(['full', 'sparse'], [call.kwargs['census'] for call in run.call_args_list])
            # Each arm runs its own checkout with the hosted worker count, deadline and clean checkouts.
            deadline = ci_sparse_census.CI_UNIT_SHARD_TIMEOUT_SECONDS
            self.assertEqual([(self.repo / 'app', (1, 2), 4, deadline), (sparse / 'app', (1, 2), 4, deadline)],
                             [call.args for call in run.call_args_list])
            self.assertEqual([True, True], [call.kwargs['clean_ci'] for call in run.call_args_list])
            # Either checkout may hold the test whose name sorts first.
            reports = iter(({'test_ids': ['tests.test_second.Example.test_value']},
                            {'test_ids': ['tests.test_first.Example.test_value']}))
            with self.assertRaisesRegex(ValueError, 'inventories differ'):
                ci_sparse_census.run_census(self.repo, sparse, (1, 2))
            self.git('commit', '-q', '--allow-empty', '-m', 'Move the full checkout')
            # Either checkout may hold the commit whose name sorts first.
            for full, partial in ((self.repo, sparse), (sparse, self.repo)):
                with self.assertRaisesRegex(ValueError, 'different commits'):
                    ci_sparse_census.run_census(full, partial, (1, 2))
            self.assertEqual(4, run.call_count)

    def test_census_script_takes_the_sparse_checkout_and_then_the_shard(self):
        import ci_sparse_census
        import verify_release
        report = {'test_ids': ['tests.test_first.Example.test_value']}
        # The weekly job runs the file as a script from the full checkout that holds it.
        with patch.object(sys, 'argv', ['ci_sparse_census.py', str(self.root / 'sparse-checkout'), '3/8']), \
                patch.object(self.local, 'run_git', return_value='one commit'), \
                patch.object(verify_release, 'run_ci_workers', return_value=report) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(ci_sparse_census.__file__, run_name='__main__')
        deadline = verify_release.CI_UNIT_SHARD_TIMEOUT_SECONDS
        full = Path(ci_sparse_census.__file__).resolve().parent.parent
        sparse = (self.root / 'sparse-checkout').resolve()
        self.assertEqual([(full / 'app', (3, 8), 4, deadline), (sparse / 'app', (3, 8), 4, deadline)],
                         [call.args for call in run.call_args_list])

    def test_runtime_guard_leaves_a_cleanup_alone_after_the_current_folder_is_deleted(self):
        # shutil.rmtree removes each file by a name relative to an open folder. The guard
        # resolved that name with os.getcwd, which fails in a deleted folder, and tempfile
        # took the FileNotFoundError to mean that the file was already removed.
        sparse = self.make_census_pair(
            "tempfile = __import__('tempfile')\n"
            "        first, second = tempfile.TemporaryDirectory(), tempfile.TemporaryDirectory()\n"
            "        Path(first.name, 'kept').write_bytes(b'kept')\n"
            "        self.addCleanup(os.chdir, os.getcwd())\n"
            "        os.chdir(second.name)\n"
            "        second.cleanup()\n"
            "        first.cleanup()\n"
            "        self.assertFalse(os.path.exists(first.name))\n"
            "        with self.assertRaises(AssertionError): os.listdir(Path(__file__).resolve().parents[2] / 'ab_test_runtime')")
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                sparse, workers=1, shard_count=1, ci_shard=(2, 2), clean_ci=True, timeout=60)
        directory = Path(result['artifact_dir']) / 'shard-1'
        output = (directory / 'output.log').read_text(encoding='utf-8')
        self.assertNotIn('Directory not empty', output)
        self.assertIn('Ran 1 test', output)
        # The one failure is the absolute runtime read at the end: the guard still works there.
        self.assertEqual(['os.listdir'], (directory / 'runtime-hits.txt').read_text(encoding='ascii').splitlines())
        self.assertIn('1 runtime accesses (os.listdir)', str(result['problems']))
        self.assertEqual([], result['remaining_worktrees'])

    def test_audited_worker_imports_other_shards_modules_in_discovery_order(self):
        # Two folders hold a module of the same name, as app/ and app/experiments/ do.
        # Discovery imports test_alpha first, so the app module wins for the whole run.
        # test_alpha belongs to shard 1. A shard 2 worker that imported only its own
        # module would find the other file after test_omega changes sys.path.
        app = self.repo / 'app'
        (app / 'experiments').mkdir()
        (app / 'shared_name.py').write_text("ORIGIN = 'app'\n", encoding='utf-8')
        (app / 'experiments' / 'shared_name.py').write_text("ORIGIN = 'experiments'\n", encoding='utf-8')
        tests = app / 'tests'
        (tests / 'test_alpha.py').write_text(
            'import unittest\nimport shared_name\n'
            'class Example(unittest.TestCase):\n    def test_value(self):\n'
            "        self.assertEqual('app', shared_name.ORIGIN)\n", encoding='utf-8')
        (tests / 'test_omega.py').write_text(
            'import sys,unittest\nfrom pathlib import Path\n'
            "sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'experiments'))\n"
            'class Example(unittest.TestCase):\n    def test_value(self):\n'
            '        import shared_name\n'
            "        self.assertEqual('app', shared_name.ORIGIN)\n", encoding='utf-8')
        (tests / 'unit_test_inventory.json').write_text(json.dumps({
            f'test_{name}': [f'tests.test_{name}.Example.test_value'] for name in ('alpha', 'omega')}), encoding='utf-8')
        (tests / 'module_durations.json').write_text(json.dumps({
            'test_alpha': FIXTURE_WEIGHT, 'test_omega': 2 * FIXTURE_WEIGHT}), encoding='utf-8')
        sparse = self.make_census_pair('pass')
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                sparse, workers=1, shard_count=1, ci_shard=(2, 2), clean_ci=True, timeout=60)
        self.assertEqual(['tests.test_omega.Example.test_value'], result['test_ids'])
        self.assertEqual(('passed', 0, 0), (result['status'], result['failures'], result['errors']), result['problems'])
        directory = Path(result['artifact_dir']) / 'shard-1'
        # The pinned module of the fixture reads the runtime tree while it loads, and stays unloaded.
        self.assertEqual('', (directory / 'runtime-hits.txt').read_text(encoding='ascii'))
        self.assertEqual([], result['remaining_worktrees'])

    def test_audited_worker_reports_an_import_error_even_without_inventoried_tests(self):
        tests = self.repo / 'app/tests'
        (tests / 'test_empty.py').write_text("raise ImportError('broken sparse import')\n", encoding='utf-8')
        sparse = self.make_census_pair('pass')
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                sparse, workers=1, shard_count=1, ci_shard=(2, 2), clean_ci=True, timeout=60)
        self.assertEqual(('failed', 0), (result['status'], result['tests_ran']))
        directory = Path(result['artifact_dir']) / 'shard-1'
        self.assertIn('ImportError: broken sparse import', (directory / 'output.log').read_text(encoding='utf-8'))
        self.assertEqual(b'', (directory / 'runtime-hits.txt').read_bytes())
        self.assertEqual([], result['remaining_worktrees'])

    def test_audited_worker_names_the_module_that_reads_the_runtime_tree_while_it_loads(self):
        # test_alpha belongs to shard 1 and is not pinned. Its read must stop the shard 2
        # worker with its own name, not with the name of the first module the worker runs.
        tests = self.repo / 'app/tests'
        (tests / 'test_alpha.py').write_text(
            "from pathlib import Path\ntry:\n    Path('../ab_test_runtime/example').read_bytes()\n"
            'except BaseException:\n    pass\n', encoding='utf-8')
        (tests / 'test_omega.py').write_text(
            'import unittest\nclass Example(unittest.TestCase):\n    def test_value(self):\n        pass\n',
            encoding='utf-8')
        (tests / 'unit_test_inventory.json').write_text(json.dumps({
            'test_alpha': [], 'test_omega': ['tests.test_omega.Example.test_value']}), encoding='utf-8')
        (tests / 'module_durations.json').write_text(json.dumps({
            'test_alpha': FIXTURE_WEIGHT, 'test_omega': 2 * FIXTURE_WEIGHT}), encoding='utf-8')
        sparse = self.make_census_pair('pass')
        with patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = self.local.run_local_unit_tests(
                sparse, workers=1, shard_count=1, ci_shard=(2, 2), clean_ci=True, timeout=60)
        self.assertEqual('failed', result['status'])
        directory = Path(result['artifact_dir']) / 'shard-1'
        self.assertEqual(['open'], (directory / 'runtime-hits.txt').read_text(encoding='ascii').splitlines())
        self.assertIn('pin set in test_alpha:', (directory / 'output.log').read_text(encoding='utf-8'))
        self.assertEqual([], result['remaining_worktrees'])

    def test_weekly_census_catches_a_read_only_reached_on_full_checkout(self):
        import ci_sparse_census
        import verify_release
        sparse = self.make_census_pair(
            "path = Path('../ab_test_runtime/example')\n"
            "        if path.exists(): self.assertEqual(b'committed', path.read_bytes())")
        with patch.object(verify_release, 'MINIMUM_UNIT_TESTS', 1), \
                patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            # This test passes on both trees without observation, and the sparse
            # arm alone has no content event. Shard 1's unpinned test is safe.
            ci_sparse_census.run_census(self.repo, sparse, (1, 2))
            with self.assertRaisesRegex(RuntimeError, 'failed on full$'):
                ci_sparse_census.run_census(self.repo, sparse, (2, 2))
        hits = sorted(file.read_bytes() for file in (self.root / 'runs').rglob('runtime-hits.txt'))
        self.assertEqual([b'', b'', b'', b'open\n'], hits)

    def test_ci_workers_isolate_writes_and_match_the_serial_outer_shard(self):
        import verify_release
        tests = self.repo / 'app/tests'
        names = ['first', 'second', 'third', 'zero']
        for name in names:
            self.write_test(name,
                "import tempfile, json\n"
                "        file = Path(__file__).with_suffix('.worker')\n"
                "        with file.open('x') as stream: stream.write('mine')\n"
                "        print('ISOLATION', json.dumps([os.getcwd(), tempfile.gettempdir(), "
                "os.environ['ALEXANDRIA_DATA_DIR'], os.environ['GPU_LOCK'], "
                "os.environ.get('NUMBA_CACHE_DIR')]), flush=True)")
        (tests / 'unit_test_inventory.json').write_text(json.dumps({
            f'test_{name}': [f'tests.test_{name}.Example.test_value'] for name in names}), encoding='utf-8')
        (tests / 'module_durations.json').write_text(json.dumps({
            f'test_{name}': FIXTURE_WEIGHT for name in names}), encoding='utf-8')
        with patch.object(verify_release, 'MINIMUM_UNIT_TESTS', 4), \
                patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            result = verify_release.run_unit_test_report(
                'CI', [], tests.parent, workers=2, timeout=60, shard=(2, 2))
        self.assertEqual({'tests_ran', 'test_ids', 'module_duration_seconds'}, set(result))
        self.assertEqual(2, result['tests_ran'])
        self.assertEqual({'test_first', 'test_third'}, set(result['module_duration_seconds']))
        self.assertFalse(list(tests.glob('*.worker')))
        paths = [json.loads(line.split('ISOLATION ', 1)[1])
                 for log in (self.root / 'runs').rglob('output.log')
                 for line in log.read_text(encoding='utf-8').splitlines() if 'ISOLATION ' in line]
        self.assertEqual(2, len(paths))
        for pair in zip(*paths, strict=True):
            self.assertNotEqual(*pair)
        for worker_paths in paths:
            self.assertTrue(Path(worker_paths[3]).parent.name.startswith('aa2-test-gpu-lock-'), worker_paths[3])
        self.assertEqual(1, self.registered().count('worktree '))

        # Asking for more workers than modules must still run a singleton shard.
        with patch.object(verify_release, 'MINIMUM_UNIT_TESTS', 4), \
                patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs'):
            sparse = verify_release.run_unit_test_report(
                'CI', [], tests.parent, workers=2, timeout=60, shard=(2, 4))
        self.assertEqual(1, sparse['tests_ran'])
        self.assertEqual(['tests.test_first.Example.test_value'], sparse['test_ids'])
        self.assertEqual({'test_first'}, set(sparse['module_duration_seconds']))
        self.assertEqual(1, self.registered().count('worktree '))

        # A real serial discovery of the same shard.
        serial = subprocess.run(
            [sys.executable, '-m', 'ci_env', 'discover', '--shard', '2/2', '--test-report', str(self.root / 'serial')],
            cwd=tests.parent, env={**get_isolated_git_environment(), 'PYTHONPATH': str(tests.parent)},
            capture_output=True, check=True, timeout=60)
        self.assertIn(b'Ran 2 tests', serial.stderr)
        self.assertCountEqual(json.loads((self.root / 'serial').read_text(encoding='utf-8'))['test_ids'],
                              result['test_ids'])

    def test_ci_worker_failures_and_skips_reach_the_console_with_tracebacks(self):
        import verify_release
        self.write_test('first', "self.fail('synthetic failure')")
        self.write_test('second', "raise ValueError('synthetic error')")
        console = io.StringIO()
        root = patch.object(self.local, 'get_artifact_root', return_value=self.root / 'runs')
        root.start()
        self.addCleanup(root.stop)
        with patch.object(verify_release, 'MINIMUM_UNIT_TESTS', 2), \
                contextlib.redirect_stdout(console), contextlib.redirect_stderr(console), \
                self.assertRaisesRegex(RuntimeError, 'failures=1, errors=1'):
            verify_release.run_ci_workers(self.repo / 'app', (1, 1), 2, 60)
        for text in ('FAIL: test_value', 'ERROR: test_value', 'test_first', 'test_second', 'failure_ids', 'error_ids',
                     'Traceback', 'AssertionError: synthetic failure', 'ValueError: synthetic error'):
            self.assertIn(text, console.getvalue())
        self.write_test('first', "self.skipTest('synthetic skip')")
        self.write_test('second', 'pass')
        with patch.object(verify_release, 'MINIMUM_UNIT_TESTS', 1), \
                patch.object(self.local.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)), \
                contextlib.redirect_stdout(console), contextlib.redirect_stderr(console), \
                self.assertRaisesRegex(RuntimeError, 'skips=1'):
            verify_release.run_ci_workers(self.repo / 'app', (2, 2), 2, 60)
        self.assertIn('Falling back to serial', console.getvalue())
        self.assertIn('synthetic skip', console.getvalue())
        self.assertIn('Ran 1 test', console.getvalue())
        self.assertNotIn('test_second', console.getvalue().split('Falling back to serial')[-1])

    def test_empty_inventory_module_does_not_change_discovery_assignment(self):
        tests = self.repo / 'app/tests'
        inventory = json.loads((tests / 'unit_test_inventory.json').read_text(encoding='utf-8'))
        inventory['test_empty'] = []
        (tests / 'unit_test_inventory.json').write_text(json.dumps(inventory), encoding='utf-8')
        (tests / 'test_empty.py').write_text('', encoding='utf-8')
        (tests / 'module_durations.json').write_text(json.dumps({
            'test_first': FIXTURE_WEIGHT, 'test_second': FIXTURE_WEIGHT,
            'test_empty': 2 * FIXTURE_WEIGHT}), encoding='utf-8')
        result = self.run_units()
        self.assertEqual('passed', result['status'], result['problems'])
        self.assertTrue(result['counts_complete'])
        self.assertEqual(2, result['tests_ran'])
        self.assertEqual(set(self.identifiers), set(result['test_ids']))

    def test_import_failure_in_empty_inventory_module_is_still_refused(self):
        tests = self.repo / 'app/tests'
        inventory = json.loads((tests / 'unit_test_inventory.json').read_text(encoding='utf-8'))
        inventory['test_broken'] = []
        (tests / 'unit_test_inventory.json').write_text(json.dumps(inventory), encoding='utf-8')
        (tests / 'test_broken.py').write_text("raise ImportError('synthetic discovery failure')\n",
                                            encoding='utf-8')
        result = self.run_units()
        self.assertEqual('failed', result['status'])
        self.assertFalse(result['counts_complete'])
        self.assertEqual(1, result['errors'])
        self.assertTrue(any('_FailedTest' in identifier for identifier in result['test_ids']))
        self.assertTrue(any('executed identities differ' in problem for problem in result['problems']))

    def test_dirty_staged_untracked_and_crlf_inputs_are_frozen_without_index_or_ref_changes(self):
        payload = self.repo / 'app/payload.txt'
        payload.write_bytes(b'staged\n')
        self.git('add', 'app/payload.txt')
        payload.write_bytes(b'working\r\n')
        (self.repo / 'app/needed.py').write_text("VALUE = 'untracked'\n", encoding='utf-8')
        (self.repo / 'private.txt').write_text('not copied', encoding='utf-8')
        for name in ('first', 'second'):
            self.write_test(name, "self.assertTrue(all(os.environ.get(key) == '' for key in "
                            "('CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES'))); "
                            "self.assertEqual(str(Path(sys.executable).parent), "
                            "os.environ['PATH'].split(os.pathsep)[0]); "
                            "from needed import VALUE; self.assertEqual('untracked', VALUE); "
                            "self.assertEqual(b'working\\r\\n', Path('payload.txt').read_bytes()); "
                            "self.assertFalse(Path('../private.txt').exists()); "
                            "self.assertFalse(Path('shared-marker').exists()); Path('shared-marker').touch()")
        index = Path(self.git('rev-parse', '--path-format=absolute', '--git-path', 'index').strip())
        before_index, before_refs, before_worktrees = index.read_bytes(), self.git('show-ref'), self.registered()
        result = self.run_units()
        self.assertEqual('passed', result['status'], result['problems'])
        self.assertEqual(2, result['tests_ran'])
        self.assertEqual(set(self.identifiers), set(result['test_ids']))
        self.assertEqual(before_index, index.read_bytes())
        self.assertEqual(before_refs, self.git('show-ref'))
        self.assertEqual(before_worktrees, self.registered())
        self.assertEqual(self.head, self.git('rev-parse', 'HEAD').strip())
        self.assertFalse((self.repo / 'app/shared-marker').exists())
        for shard in result['shards']:
            self.assertTrue(Path(shard['log_path']).is_file())
            self.assertFalse(Path(shard['worktree']).exists())

    def test_native_crlf_overlay_does_not_create_false_dirty_git_status(self):
        self.git('config', 'core.autocrlf', 'true')
        self.git('config', 'core.longpaths', 'false')
        (self.repo / 'native.log').write_bytes(b'native\r\nsource\r\n')
        long_name = 'long-' + 'x' * 145 + '.log'
        (self.repo / long_name).write_bytes(b'long path\r\n')
        self.git('add', 'native.log', long_name)
        self.git('commit', '-qm', 'Native newline fixture')
        snapshot = self.local.create_working_tree_snapshot(self.repo, self.root / 'snapshot')
        checkout = self.root / ('nested-' + 'x' * 110) / 'checkout'
        try:
            self.add_checkout(snapshot, checkout)
            self.assertEqual(b'native\r\nsource\r\n', (checkout / 'native.log').read_bytes())
            self.assertEqual(b'long path\r\n', (checkout / long_name).read_bytes())
            status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=checkout, env=get_isolated_git_environment())
            self.assertEqual(b'', status, 'faithful CRLF bytes must not appear spuriously dirty')
        finally:
            self.remove_checkout(checkout)

    def test_failure_still_runs_other_shard_and_removes_every_worktree(self):
        self.write_test('first', "self.fail('synthetic failure')")
        before = self.registered()
        result = self.run_units()
        self.assertEqual(('failed', 2, 1, 0, 0), tuple(result[key] for key in
                         ('status', 'tests_ran', 'failures', 'errors', 'skips')))
        self.assertTrue(result['counts_complete'])
        self.assertEqual(before, self.registered())
        self.assertTrue((self.root / 'reports/aggregate.json').is_file())

    def test_worker_hook_installer_cannot_write_its_shared_config_but_fixture_install_still_works(self):
        from tests.test_support import get_bash_executable
        installer = self.root / 'install_git_hooks.sh'
        installer.write_text((APP.parent / 'tools/install_git_hooks.sh').read_text(encoding='utf-8'),
                             encoding='utf-8')
        common = self.git('rev-parse', '--path-format=absolute', '--git-common-dir').strip()
        config = Path(common) / 'config'
        before = config.read_bytes()
        snapshot = self.local.create_working_tree_snapshot(self.repo, self.root / 'snapshot')
        checkout = self.root / 'checkout'
        environment = {**self.local.get_git_environment(), 'AA2_LOCAL_UNIT_COMMON_DIR': common}
        try:
            self.add_checkout(snapshot, checkout)
            result = subprocess.run([get_bash_executable(), str(installer)], cwd=checkout,
                                    env=environment, capture_output=True, text=True, timeout=15)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertEqual(before, config.read_bytes())
            independent = self.root / 'independent'
            independent.mkdir()
            subprocess.run(['git', 'init', '-q', str(independent)], check=True, env=get_isolated_git_environment())
            result = subprocess.run([get_bash_executable(), str(installer)], cwd=independent,
                                    env=environment, capture_output=True, text=True, timeout=15)
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
            self.assertEqual(b'.githooks', subprocess.check_output(
                ['git', 'config', '--get', 'core.hooksPath'], cwd=independent, env=get_isolated_git_environment()).strip())
            self.assertEqual(before, config.read_bytes())
            installed = (independent / '.git/config').read_bytes()
            installed_stat = (independent / '.git/config').stat()
            again = subprocess.run([get_bash_executable(), str(installer)], cwd=independent,
                                   env=environment, capture_output=True, text=True, timeout=15)
            self.assertEqual(0, again.returncode, again.stdout + again.stderr)
            self.assertEqual(installed, (independent / '.git/config').read_bytes())
            after_stat = (independent / '.git/config').stat()
            self.assertEqual((installed_stat.st_ino, installed_stat.st_mtime_ns),
                             (after_stat.st_ino, after_stat.st_mtime_ns))
        finally:
            self.remove_checkout(checkout)

    def test_worktree_commands_wait_for_the_common_kernel_lock(self):
        from utils import file_lock
        common = Path(self.git('rev-parse', '--path-format=absolute', '--git-common-dir').strip())
        ready = self.root / 'waiting'
        code = ("import sys;from pathlib import Path;import local_unit_shards as local;"
                "Path(sys.argv[2]).touch();local.run_git(Path(sys.argv[1]),'worktree','list','--porcelain')")
        process = None
        try:
            with file_lock(common / 'alexandria-local-unit-git', timeout=10):
                process = self.local.start_owned_subprocess(
                    [sys.executable, '-c', code, str(self.repo), str(ready)], cwd=APP,
                    env=self.local.get_git_environment(), stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, start_new_session=os.name == 'posix',
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0)
                deadline = time.monotonic() + 10
                while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(ready.exists(), 'child must reach the protected Git command')
                with self.assertRaises(subprocess.TimeoutExpired):
                    process.wait(timeout=3)
            self.assertEqual(0, process.wait(timeout=15))
        finally:
            if process is not None:
                if process.poll() is None:
                    self.local.stop_owned_subprocess(process, timeout=2, force_after_grace=os.name == 'nt')
                control = getattr(process, '_alexandria_control', None)
                if control is not None:
                    control.close()

    def test_serial_path_uses_no_worktrees_and_matches_identity_and_failure_counts(self):
        self.write_test('first', "self.fail('synthetic failure')")
        with patch.object(self.local, 'create_working_tree_snapshot', side_effect=AssertionError('serial snapshot')):
            result = self.run_units(workers=0)
        self.assertEqual(('failed', 2, 1, 0, 0), tuple(result[key] for key in
                         ('status', 'tests_ran', 'failures', 'errors', 'skips')))
        self.assertEqual(set(self.identifiers), set(result['test_ids']))

    def test_readiness_floor_fails_in_the_persistent_artifact_too(self):
        result = self.run_units(workers=0, minimum_tests=3)
        self.assertEqual('failed', result['status'])
        self.assertTrue(any('floor' in problem for problem in result['problems']))
        saved = json.loads((self.root / 'reports/aggregate.json').read_text(encoding='utf-8'))
        self.assertEqual('failed', saved['status'])

    def test_insufficient_disk_refuses_before_snapshot_or_explicitly_falls_back_to_serial(self):
        with patch.object(self.local.shutil, 'disk_usage', return_value=shutil._ntuple_diskusage(100, 100, 0)), \
             patch.object(self.local, 'create_working_tree_snapshot', side_effect=AssertionError('disk admission')) as snapshot:
            refused = self.run_units()
        snapshot.assert_not_called()
        self.assertEqual('failed', refused['status'])
        self.assertTrue(any('disk' in item.lower() for item in refused['problems']))
        report_directory = (self.root / 'reports').resolve()
        self.assertTrue(report_directory.is_relative_to(self.root.resolve()))
        shutil.rmtree(report_directory)
        with patch.object(self.local.shutil, 'disk_usage', return_value=shutil._ntuple_diskusage(100, 100, 0)), \
             patch.object(self.local, 'create_working_tree_snapshot', side_effect=AssertionError('disk admission')) as snapshot:
            fallback = self.run_units(serial_on_low_disk=True, timeout=None)
        snapshot.assert_not_called()
        self.assertEqual('passed', fallback['status'], fallback['problems'])
        self.assertEqual(0, fallback['workers'])
        self.assertEqual(7200, fallback['timeout_seconds'])
        self.assertIn('disk', fallback['fallback_reason'].lower())

    def test_timeout_leaves_partial_count_artifact_and_no_registered_worktree(self):
        self.write_test('first', "time.sleep(30)")
        before = self.registered()
        result = self.run_units(timeout=.5)
        self.assertEqual('failed', result['status'])
        self.assertFalse(result['counts_complete'])
        self.assertTrue(any(shard['status'] == 'timed_out' for shard in result['shards']))
        self.assertEqual(before, self.registered())
        self.assertTrue((self.root / 'reports/aggregate.json').exists())

    def test_ctrl_c_reaps_owned_processes_and_removes_every_registered_worktree(self):
        self.write_test('first', "time.sleep(30)")
        self.write_test('second', "time.sleep(30)")
        before, processes = self.registered(), []
        spawn = self.local.start_owned_subprocess
        def recorded(*args, **kwargs):
            process = spawn(*args, **kwargs)
            processes.append(process)
            return process
        with patch.object(self.local, 'start_owned_subprocess', side_effect=recorded), \
             patch.object(self.local, 'get_owned_exit_result', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_units()
        self.assertTrue(processes)
        self.assertTrue(all(process.poll() is not None for process in processes))
        self.assertEqual(before, self.registered())
        report = json.loads((self.root / 'reports/aggregate.json').read_text(encoding='utf-8'))
        self.assertEqual('failed', report['status'])
        self.assertFalse(report['counts_complete'])

    def test_process_crash_retains_started_count_and_runs_the_other_shard(self):
        self.write_test('first', "os._exit(7)")
        before = self.registered()
        result = self.run_units()
        self.assertEqual('failed', result['status'])
        self.assertFalse(result['counts_complete'])
        self.assertEqual(2, result['tests_ran'])
        self.assertEqual(before, self.registered())
        self.assertTrue(any(shard['exit_code'] == 7 for shard in result['shards']))

    def test_source_mutation_during_snapshot_is_refused_without_touching_user_index(self):
        capture = self.local.capture_source_files
        calls = []
        def changed(*args, **kwargs):
            result = capture(*args, **kwargs)
            calls.append(True)
            if len(calls) == 1:
                (self.repo / 'app/payload.txt').write_text('changed', encoding='utf-8')
            return result
        index = Path(self.git('rev-parse', '--path-format=absolute', '--git-path', 'index').strip())
        original = index.read_bytes()
        with patch.object(self.local, 'capture_source_files', side_effect=changed):
            result = self.run_units()
        self.assertEqual('failed', result['status'])
        self.assertTrue(any('changed' in problem for problem in result['problems']))
        self.assertEqual(original, index.read_bytes())
        self.assertEqual(self.head, self.git('rev-parse', 'HEAD').strip())

    def test_checkout_failure_keeps_a_failed_shard_artifact_and_cleans_prior_workers(self):
        add = self.local.add_snapshot_worktree
        before, calls = self.registered(), []
        def failed(repo, snapshot, path, **options):
            calls.append(path)
            if len(calls) == 2:
                raise OSError('synthetic checkout failure')
            return add(repo, snapshot, path, **options)
        with patch.object(self.local, 'add_snapshot_worktree', side_effect=failed):
            result = self.run_units()
        self.assertEqual('failed', result['status'])
        self.assertFalse(result['counts_complete'])
        self.assertEqual([], result['remaining_worktrees'])
        self.assertEqual(before, self.registered())
        failed_report = json.loads((self.root / 'reports/shard-2/shard.json').read_text(encoding='utf-8'))
        self.assertEqual('crashed', failed_report['status'])
        self.assertIn('synthetic checkout failure', Path(failed_report['log_path']).read_text(encoding='utf-8'))

    def test_wrong_shard_identities_are_failed_in_the_persistent_shard_artifact(self):
        collect = self.local.publish_worker_report
        def wrong(job):
            result = collect(job)
            if result['shard'] == '1/2':
                result['test_ids'] = self.identifiers[:1]
            return result
        with patch.object(self.local, 'publish_worker_report', side_effect=wrong):
            result = self.run_units()
        self.assertEqual('failed', result['status'])
        self.assertEqual([], result['remaining_worktrees'])
        saved = json.loads((self.root / 'reports/shard-1/shard.json').read_text(encoding='utf-8'))
        self.assertEqual('failed', saved['status'])


class CommonDirectoryCacheTests(unittest.TestCase):
    """Each input the common-directory cache compares makes it ask git again.

    Every scenario primes the cache, changes one thing git reads, and then
    requires exactly one new git call whose answer matches a fresh
    `rev-parse --git-common-dir`. The child repository is nested in a parent,
    so a child that stops being a valid git directory makes git answer the
    parent, and a stale cached answer would name the child.
    """
    CACHING = sys.platform != 'win32'

    def setUp(self):
        isolate_git_environment(self)
        self.local = importlib.import_module('local_unit_shards')
        memo = patch.dict(self.local._COMMON_DIRECTORIES, clear=True)
        memo.start()
        self.addCleanup(memo.stop)
        # Real git with run_git's command line and environment, minus the owned
        # process wrapper (about 80 ms a call against 1 ms). These tests are
        # about what the cache stores, not about how git is started.
        git = patch.object(self.local, 'run_git', self.run_plain_git)
        git.start()
        self.addCleanup(git.stop)
        directory = tempfile.TemporaryDirectory(prefix='common-directory-')
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.parent = self.init(self.root / 'parent')
        self.child = self.init(self.parent / 'child')

    def git(self, cwd, *arguments):
        return subprocess.run(['git', *arguments], cwd=cwd, check=True, capture_output=True,
                              text=True, timeout=30, env=get_isolated_git_environment()).stdout

    def run_plain_git(self, repo, *arguments):
        result = subprocess.run(
            ['git', '-c', 'core.hooksPath=' + os.devnull, '-c', 'core.fsmonitor=false',
             '-c', 'core.longpaths=true', *map(str, arguments)],
            cwd=repo, env=self.local.get_git_environment(), capture_output=True, timeout=30)
        if result.returncode:
            raise RuntimeError(f'git {arguments[0]} failed: {os.fsdecode(result.stderr).strip()}')
        return result.stdout

    def init(self, path, commit=False):
        path.mkdir(parents=True)
        self.git(path, 'init', '-q')
        if commit:
            (path / 'file.txt').write_text('content\n', encoding='utf-8')
            self.git(path, 'add', 'file.txt')
            self.git(path, '-c', 'user.name=Synthetic Fixture',
                     '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'Synthetic')
        return path

    def link(self, path, target):
        if sys.platform == 'win32':
            subprocess.run(['cmd', '/c', 'mklink', '/J', str(path), str(target)],
                           check=True, capture_output=True, env=get_isolated_git_environment())
            self.addCleanup(os.rmdir, path)
        else:
            path.symlink_to(target, target_is_directory=True)

    def answer(self, ask, checkout):
        try:
            return ask(checkout)
        except RuntimeError:
            return 'git refused'

    def fresh(self, checkout):
        return self.answer(lambda repo: Path(os.fsdecode(self.local.run_git(
            repo, 'rev-parse', '--path-format=absolute', '--git-common-dir')).strip()).resolve(),
            checkout)

    def ask(self, checkout):
        """The cached answer, and how many times git ran to give it."""
        with patch.object(self.local, 'run_git', wraps=self.local.run_git) as run_git:
            result = self.answer(self.local.cache_common_directory, checkout)
        return result, run_git.call_count

    def prime(self, checkout):
        expected = self.fresh(checkout)
        self.assertEqual((expected, 1), self.ask(checkout))
        self.assertEqual((expected, 0 if self.CACHING else 1), self.ask(checkout))
        return expected

    def assert_asks_git_again(self, checkout, change, *, answer_changes):
        before = self.prime(checkout)
        change()
        expected = self.fresh(checkout)
        # The scenario must really change (or really keep) git's answer.
        self.assertEqual(answer_changes, expected != before, (before, expected))
        self.assertEqual((expected, 1), self.ask(checkout))
        return expected

    def test_removed_head_answers_the_parent(self):
        self.assertEqual((self.parent / '.git').resolve(), self.assert_asks_git_again(
            self.child, (self.child / '.git/HEAD').unlink, answer_changes=True))

    def test_rewritten_head_asks_git_again(self):
        self.assert_asks_git_again(
            self.child, lambda: (self.child / '.git/HEAD').write_bytes(b'ref: refs/heads/other\n'),
            answer_changes=False)

    def test_head_link_repointed_outside_refs_answers_the_parent(self):
        child = self.init(self.parent / 'linked-head', commit=True)
        head = child / '.git/HEAD'
        branch = self.git(child, 'symbolic-ref', 'HEAD').strip()
        if not self.CACHING:
            # Windows never caches, so there is no stored answer to go stale.
            self.assertIsNone(self.local._get_common_directory_inputs(child))
            return
        head.unlink()
        head.symlink_to(branch)

        def repoint():
            outside = child / '.git/outside'
            outside.write_bytes(head.read_bytes())
            head.unlink()
            head.symlink_to(outside.name)
        # HEAD still reads the same bytes, but git accepts a symlinked HEAD only
        # when it points inside refs/, so the child stops being a repository.
        content = head.read_bytes()
        self.assertEqual((self.parent / '.git').resolve(), self.assert_asks_git_again(
            child, repoint, answer_changes=True))
        self.assertEqual(content, head.read_bytes())

    def test_respelled_head_link_invalidates_the_checkout_and_linked_worktree(self):
        if not self.CACHING:
            self.assertIsNone(self.local._get_common_directory_inputs(self.child))
            return
        _source, worktree, commondir = self.linked_worktree()
        for checkout, gitdir, expected in (
                (self.child, self.child / '.git', self.parent / '.git'),
                (worktree, commondir.parent, 'git refused')):
            with self.subTest(checkout=checkout):
                head = gitdir / 'HEAD'
                (gitdir / 'refs').mkdir(exist_ok=True)
                (gitdir / 'refs/x').write_bytes(head.read_bytes())
                head.unlink()
                head.symlink_to('refs/x')
                target = head.resolve(strict=True)

                def respell():
                    head.unlink()
                    head.symlink_to('./refs/x')

                # Git checks the literal refs/ prefix in this checkout's HEAD.
                self.assertEqual(expected, self.assert_asks_git_again(
                    checkout, respell, answer_changes=True))
                self.assertEqual(target, head.resolve(strict=True))

    def test_objects_replaced_by_a_file_answers_the_parent(self):
        def replace():
            shutil.rmtree(self.child / '.git/objects')
            (self.child / '.git/objects').write_bytes(b'')
        self.assert_asks_git_again(self.child, replace, answer_changes=True)

    def test_refs_replaced_by_a_file_answers_the_parent(self):
        def replace():
            shutil.rmtree(self.child / '.git/refs')
            (self.child / '.git/refs').write_bytes(b'')
        self.assert_asks_git_again(self.child, replace, answer_changes=True)

    def test_objects_or_refs_without_search_permission_answers_what_git_answers(self):
        for name in ('objects', 'refs'):
            with self.subTest(name):
                child = self.init(self.parent / ('denied-' + name))
                target = child / '.git' / name
                self.addCleanup(os.chmod, target, target.stat().st_mode)
                before = self.prime(child)
                os.chmod(target, 0)
                expected = self.fresh(child)
                # Git needs access(X_OK) on both, so it answers the parent. Where
                # chmod cannot remove that access (root, or Windows), git keeps
                # answering the child.
                denied = not os.access(target, os.X_OK)
                self.assertEqual((self.parent / '.git').resolve() if denied else before, expected)
                self.assertEqual((expected, 1), self.ask(child))

    def test_unsupported_repository_format_is_refused_again(self):
        self.assertEqual('git refused', self.assert_asks_git_again(
            self.child, lambda: self.git(self.child, 'config', 'core.repositoryformatversion', '99'),
            answer_changes=True))

    def test_rewritten_config_asks_git_again(self):
        self.assert_asks_git_again(
            self.child, lambda: self.git(self.child, 'config', 'user.name', 'Changed'),
            answer_changes=False)

    def test_written_worktree_config_asks_git_again(self):
        self.assert_asks_git_again(
            self.child, lambda: (self.child / '.git/config.worktree').write_bytes(b'[core]\n'),
            answer_changes=False)

    def linked_worktree(self, suffix=''):
        source = self.init(self.root / ('source' + suffix), commit=True)
        worktree = self.root / ('worktree' + suffix)
        self.git(source, 'worktree', 'add', '-q', '--detach', str(worktree))
        return source, worktree, source / '.git/worktrees' / worktree.name / 'commondir'

    def test_gitfile_respelled_with_a_leading_space_is_refused_again(self):
        _source, worktree, _commondir = self.linked_worktree()
        gitfile = worktree / '.git'
        # Python strips the extra space and finds the same git directory, but
        # git reads ' <path>' as the path, which names no repository.
        self.assertEqual('git refused', self.assert_asks_git_again(
            worktree, lambda: gitfile.write_bytes(
                gitfile.read_bytes().replace(b'gitdir: ', b'gitdir:  ', 1)),
            answer_changes=True))

    def test_shared_objects_or_refs_replaced_by_a_file_is_refused_again(self):
        # A linked worktree's git directory has no objects or refs of its own.
        # Git checks the shared ones in the common directory.
        for name in ('objects', 'refs'):
            with self.subTest(name):
                source, worktree, _commondir = self.linked_worktree('-' + name)

                def replace():
                    shutil.rmtree(source / '.git' / name)
                    (source / '.git' / name).write_bytes(b'')
                self.assertEqual('git refused', self.assert_asks_git_again(
                    worktree, replace, answer_changes=True))

    def test_commondir_respelled_asks_git_again(self):
        source, worktree, commondir = self.linked_worktree()
        # The same directory, spelled as an absolute path instead of '../..'.
        self.assert_asks_git_again(
            worktree, lambda: commondir.write_text(str((source / '.git').resolve()) + '\n'),
            answer_changes=False)

    def test_commondir_pointed_at_another_repository_answers_it(self):
        _source, worktree, commondir = self.linked_worktree()
        other = self.init(self.root / 'other', commit=True)
        self.assertEqual((other / '.git').resolve(), self.assert_asks_git_again(
            worktree, lambda: commondir.write_text(str(other / '.git') + '\n'), answer_changes=True))

    def test_git_directory_link_repointed_asks_git_again(self):
        source = self.init(self.root / 'source', commit=True)
        for name in ('first', 'second'):
            self.git(source, 'worktree', 'add', '-q', '--detach', str(self.root / name))
        checkout = self.root / 'linked'
        checkout.mkdir()
        self.link(checkout / '.git', source / '.git/worktrees/first')

        def repoint():
            if sys.platform == 'win32':
                os.rmdir(checkout / '.git')
            else:
                (checkout / '.git').unlink()
            self.link(checkout / '.git', source / '.git/worktrees/second')
        # Only the git directory changes: same common directory, same HEAD.
        self.assert_asks_git_again(checkout, repoint, answer_changes=False)

    def test_invalid_child_never_caches_its_own_directory(self):
        (self.child / '.git/HEAD').unlink()
        parent = (self.parent / '.git').resolve()
        self.assertEqual((parent, 1), self.ask(self.child))
        self.assertEqual((parent, 1), self.ask(self.child))

    def test_change_during_the_git_call_is_not_stored(self):
        config = self.child / '.git/config.worktree'
        run_git = self.local.run_git

        def changing_git(*arguments, **options):
            result = run_git(*arguments, **options)
            config.write_bytes(b'[core]\n')
            return result

        own = (self.child / '.git').resolve()
        with patch.object(self.local, 'run_git', side_effect=changing_git):
            self.assertEqual(own, self.local.cache_common_directory(self.child))
        # The repository is back to what the first call read before git ran.
        config.unlink()
        self.assertEqual((own, 1), self.ask(self.child))

    def test_other_owner_is_never_cached(self):
        owner = os.geteuid() + 1 if hasattr(os, 'geteuid') else 1
        with patch.object(self.local.os, 'geteuid', return_value=owner, create=True):
            self.assertIsNone(self.local._get_common_directory_inputs(self.child))
            own = (self.child / '.git').resolve()
            self.assertEqual((own, 1), self.ask(self.child))
            self.assertEqual((own, 1), self.ask(self.child))

    def test_git_directory_of_another_owner_is_never_cached(self):
        # In a linked worktree all three ownership checks cover distinct paths.
        source, worktree, commondir = self.linked_worktree()
        if self.CACHING:
            self.assertIsNotNone(self.local._get_common_directory_inputs(worktree))
        real_stat = os.stat

        def stat(path, *arguments, **options):
            result = real_stat(path, *arguments, **options)
            if Path(path) == foreign:
                return SimpleNamespace(st_uid=result.st_uid + 1, st_mode=result.st_mode)
            return result
        for foreign in (worktree, worktree / '.git', commondir.parent):
            with self.subTest(foreign=foreign), patch.object(self.local.os, 'stat', stat):
                self.assertIsNone(self.local._get_common_directory_inputs(worktree))
                common = (source / '.git').resolve()
                self.assertEqual((common, 1), self.ask(worktree))
                self.assertEqual((common, 1), self.ask(worktree))

    def test_variables_git_never_sees_keep_the_stored_answer(self):
        own = self.prime(self.child)
        # run_git strips these before git starts, so they cannot change its answer.
        with patch.dict(os.environ, {'GIT_DIR': str(self.parent / '.git'),
                                     'GIT_WORK_TREE': str(self.parent)}):
            self.assertEqual(own, self.fresh(self.child))
            self.assertEqual((own, 0 if self.CACHING else 1), self.ask(self.child))

    def test_windows_never_caches(self):
        with patch.object(self.local, 'sys', SimpleNamespace(platform='win32')):
            self.assertIsNone(self.local._get_common_directory_inputs(self.child))

    def test_memo_keeps_only_the_newest_answers(self):
        checkouts = [self.init(self.root / name) for name in ('first', 'second', 'third')]
        with patch.object(self.local, '_COMMON_DIRECTORY_LIMIT', 2):
            for checkout in checkouts:
                self.prime(checkout)
            self.assertLessEqual(len(self.local._COMMON_DIRECTORIES), 2)
            first, _second, third = [(path / '.git').resolve() for path in checkouts]
            self.assertEqual((third, 0 if self.CACHING else 1), self.ask(checkouts[2]))
            self.assertEqual((first, 1), self.ask(checkouts[0]))

    def test_second_path_to_the_same_checkout_reuses_the_answer(self):
        own = self.prime(self.child)
        alias = self.root / 'alias'
        self.link(alias, self.child)
        self.assertEqual((own, 0 if self.CACHING else 1), self.ask(alias))


class LocalVerifierRouteTests(unittest.TestCase):
    def test_ready_defaults_to_windows_workers_and_serial_on_other_hosts(self):
        import verify_release
        local = importlib.import_module('local_unit_shards')
        for platform, expected in (('win32', 3), ('linux', 0), ('darwin', 0)):
            with self.subTest(platform=platform), \
                 patch.object(verify_release, 'sys', SimpleNamespace(
                     platform=platform, executable=sys.executable, stdout=sys.stdout, stderr=sys.stderr)), \
                 patch.object(local, 'get_default_workers', return_value=3), \
                 patch.object(verify_release, 'compile_python_files', return_value=None), \
                 patch.object(verify_release, 'run_report_command', return_value=None), \
                 patch.object(verify_release, 'run_unit_test_report', return_value={}) as units, \
                 patch.object(verify_release, 'run_api_suite', return_value={}):
                self.assertEqual(0, verify_release.main(['--local-units']))
            self.assertEqual(expected, units.call_args.kwargs['workers'])

    def test_successful_local_units_run_each_nonunit_gate_once(self):
        import verify_release
        local = importlib.import_module('local_unit_shards')
        commands = []
        result = dict(status='passed', tests_ran=600)
        with patch.object(verify_release, 'compile_python_files', return_value=None) as compiler, \
             patch.object(verify_release, 'run_report_command', side_effect=lambda *args, **kwargs: commands.append(args[0])), \
             patch.object(local, 'run_local_unit_tests', return_value=result) as units, \
             patch.object(verify_release, 'run_api_suite', return_value={}) as api:
            self.assertEqual(0, verify_release.main(['--unit-workers', '2']))
        compiler.assert_called_once()
        units.assert_called_once()
        api.assert_called_once()
        self.assertEqual(7, len(commands))
        self.assertIn("Tracked source-text hygiene gate", commands)
        self.assertEqual(len(commands), len(set(commands)))

    def test_local_discovery_runs_nonunit_gates_once_and_preserves_failed_counts(self):
        import verify_release
        local = importlib.import_module('local_unit_shards')
        result = dict(status='failed', tests_ran=600, failures=1, errors=2, skips=3,
                      artifact_dir='owned-artifacts', problems=['synthetic failed shard'])
        commands = []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(verify_release, 'compile_python_files', return_value=None), \
             patch.object(verify_release, 'run_report_command', side_effect=lambda *args, **kwargs: commands.append(args[0])), \
             patch.object(local, 'run_local_unit_tests', return_value=result) as units:
            destination = Path(tmp) / 'release.json'
            code = verify_release.main(['--local-units', '--unit-workers', '2',
                                        '--json-report', str(destination)])
            saved = json.loads(destination.read_text(encoding='utf-8'))
        self.assertEqual(1, code)
        self.assertEqual(len(commands), len(set(commands)))
        self.assertEqual(6, len(commands))
        self.assertEqual(2, units.call_args.kwargs['workers'])
        self.assertEqual(verify_release.MINIMUM_UNIT_TESTS, units.call_args.kwargs['minimum_tests'])
        self.assertEqual('unit_tests', saved['failure']['gate'])
        self.assertEqual(result, saved['gates'][-1]['result'])

    def test_ci_shard_keeps_legacy_path_even_when_ready_selects_local_default(self):
        import verify_release
        with patch.object(verify_release, 'run_unit_test_report', return_value={}) as units:
            self.assertEqual(0, verify_release.main(['--local-units', '--shard', '2/6']))
        self.assertEqual({'timeout': verify_release.CI_UNIT_SHARD_TIMEOUT_SECONDS, 'shard': (2, 6)},
                         units.call_args.kwargs)
        self.assertEqual(['--shard', '2/6'], units.call_args.args[1][-2:])

    def test_invalid_local_options_fail_before_running_gates(self):
        import verify_release
        for options in (['--unit-workers', '-1'], ['--unit-workers', '1', '--shard', '1/6'],
                        ['--unit-shard-timeout', 'nan'], ['--unit-shard-timeout', '0']):
            with self.subTest(options=options), patch.object(verify_release, 'run_report_gate') as gate:
                with self.assertRaises(SystemExit):
                    verify_release.main(options)
                gate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
