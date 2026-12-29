"""Fault injection for retained, fail-closed native qualification evidence."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from tests import native_windows_readiness_checks as gate
from tests import native_windows_workers as workers


class NativeReadinessEvidenceTests(unittest.TestCase):
    def invoke(self, *, group='portable', suite=None, setup_error=None, git_error=None, platform='win32'):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / 'report.json'
            with patch.object(gate.sys, 'platform', platform), \
                 patch.object(gate.subprocess, 'check_output', return_value='a'*40,
                              side_effect=git_error) as git, \
                 patch.object(workers, 'run_readiness', workers.run_suite), \
                 patch.object(unittest.defaultTestLoader, 'loadTestsFromNames',
                              return_value=suite, side_effect=setup_error) as loader, \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                status = gate.main(['--suite-group', group, '--json-report', str(report)])
            return status, json.loads(report.read_text()), git.call_count, loader.call_args

    def test_success_retains_checkout_group_and_exact_execution_count(self):
        suite = unittest.TestSuite([unittest.FunctionTestCase(lambda: None)])
        status, report, _, names = self.invoke(suite=suite)
        self.assertEqual(0, status)
        self.assertTrue(report['success'])
        self.assertEqual('a'*40, report['checkout_sha'])
        self.assertEqual((1, 1, 0, 0, 0), tuple(report[k] for k in
                         ('expected_tests', 'tests_run', 'failures', 'errors', 'skips')))
        self.assertEqual((gate.SUITES,), names.args)

    def test_import_exceptions_retain_failed_setup_evidence(self):
        for error in (ImportError('missing fixture dependency'), RuntimeError('module import failed')):
            with self.subTest(error=type(error).__name__):
                status, report, _, _ = self.invoke(setup_error=error)
                self.assertEqual(1, status)
                self.assertFalse(report['success'])
                self.assertEqual(1, report['errors'])
                self.assertIn(type(error).__name__, report['setup_error'])

    def test_git_failure_retains_unbound_failed_evidence(self):
        status, report, _, _ = self.invoke(git_error=subprocess.CalledProcessError(1, ['git']))
        self.assertEqual(1, status)
        self.assertIsNone(report['checkout_sha'])
        self.assertFalse(report['success'])
        self.assertIn('CalledProcessError', report['setup_error'])

    def test_neither_portable_nor_symlink_group_can_pass_with_a_skip(self):
        def skipped_probe():
            raise unittest.SkipTest('synthetic evidence protocol probe')
        for group, expected_names in (('portable', gate.SUITES), ('symlink', gate.SYMLINK_SUITES)):
            with self.subTest(group=group):
                suite = unittest.TestSuite([unittest.FunctionTestCase(skipped_probe)])
                status, report, _, names = self.invoke(group=group, suite=suite)
                self.assertEqual(1, status)
                self.assertFalse(report['success'])
                self.assertEqual((1, 1), (report['tests_run'], report['skips']))
                self.assertEqual((expected_names,), names.args)

    def test_empty_suite_cannot_certify_execution(self):
        status, report, _, _ = self.invoke(suite=unittest.TestSuite())
        self.assertEqual(1, status)
        self.assertEqual(0, report['tests_run'])
        self.assertFalse(report['success'])

    def test_wrong_host_retains_refusal_without_git_or_suite_loading(self):
        status, report, git_calls, loaded = self.invoke(platform='linux')
        self.assertEqual(2, status)
        self.assertEqual(0, git_calls)
        self.assertIsNone(loaded)
        self.assertFalse(report['success'])
        self.assertIn('nothing was verified', report['setup_error'])


# Set only in the test process while a fixture child starts; a child that
# inherited the test process's memory would report it.
_PARENT_ONLY_STATE = None


def _report_fixture_state(path, descriptor, identity):
    try:
        status = os.fstat(descriptor)
        inherited = [status.st_dev, status.st_ino] == identity
    except OSError:
        inherited = False
    Path(path).write_text(json.dumps({
        'module_state': _PARENT_ONLY_STATE,
        'parent_module': 'aa2_parent_only_module' in sys.modules,
        'environment': os.environ.get('AA2_FIXTURE_CALLER_ENV'),
        'removed': os.environ.get('AA2_FIXTURE_SERVER_ONLY'),
        'tempdir': os.path.normcase(tempfile.gettempdir()),
        'descriptor': inherited,
        'pid': os.getpid()}), encoding='utf-8')


def _wait_to_be_killed():
    time.sleep(60)


def _report_hub_offline(path, started):
    import huggingface_hub.constants
    started.set()
    Path(path).write_text(json.dumps(huggingface_hub.constants.HF_HUB_OFFLINE), encoding='utf-8')


def _report_hub_home(path):
    from huggingface_hub.constants import HF_HOME
    Path(path).write_text(HF_HOME, encoding='utf-8')


def _report_parent(path):
    Path(path).write_text(str(os.getppid()), encoding='ascii')


class AdapterFixtureStartupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Present when this class starts the forkserver, so the server's
        # environment holds a variable that a later caller can remove.
        patcher = patch.dict(os.environ, {'AA2_FIXTURE_SERVER_ONLY': 'server'})
        patcher.start()
        cls.addClassCleanup(patcher.stop)

    def test_start_method_is_forkserver_on_linux_only(self):
        from tests import test_support
        for platform, expected in (('linux', 'forkserver'), ('darwin', 'spawn'), ('win32', 'spawn')):
            with self.subTest(platform=platform), patch.object(test_support, '_ADAPTER_PLATFORM', platform), \
                 patch('multiprocessing.get_all_start_methods', return_value=['fork', 'spawn', 'forkserver']), \
                 patch.object(test_support, '_get_adapter_forkserver_context', return_value='forkserver'), \
                 patch('multiprocessing.get_context', side_effect=lambda method: method):
                self.assertEqual(expected, test_support.ensure_adapter_fixture_context())

    def test_ordinary_child_uses_private_forkserver_on_linux(self):
        import multiprocessing
        from tests.test_support import start_adapter_fixture_process
        linux_server = sys.platform.startswith('linux') and 'forkserver' in multiprocessing.get_all_start_methods()
        if linux_server:
            from multiprocessing import forkserver
            preload = list(forkserver._forkserver._preload_modules)
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / 'parent'
            child = start_adapter_fixture_process(_report_parent, report)
            child.join(60)
            self.assertEqual(0, child.exitcode)
            parent = int(report.read_text(encoding='ascii'))
            if linux_server:
                from tests import adapter_forkserver
                self.assertEqual(adapter_forkserver._server._forkserver_pid, parent)
                self.assertNotEqual(os.getpid(), parent)
                self.assertEqual(['peft', 'safetensors'], adapter_forkserver._server._preload_modules)
                self.assertEqual(preload, forkserver._forkserver._preload_modules)
                other = multiprocessing.get_context('forkserver').Process(target=_report_parent, args=(report,))
                other.start()
                other.join(60)
                self.assertEqual(0, other.exitcode)
                self.assertNotEqual(parent, int(report.read_text(encoding='ascii')))
            else:
                self.assertEqual(os.getpid(), parent)

    def test_import_settings_detect_changes_additions_and_removals(self):
        from tests.test_support import get_stale_preload_variables
        names = ('HOME', 'XDG_CACHE_HOME', 'DO_NOT_TRACK', 'DISABLE_TELEMETRY',
                 'USE_TORCH', 'USE_TF', 'USE_FLAX', 'ACCELERATE_USE_CPU')
        settings = dict.fromkeys(names, '1')
        for before, after in (({}, settings), (settings, {}), (settings, dict.fromkeys(names, '0'))):
            self.assertEqual(sorted(names), get_stale_preload_variables(before, after))
        self.assertEqual([], get_stale_preload_variables(settings, dict(settings, HOMETOWN='here')))

    def test_changed_home_recomputes_hub_cache_in_child(self):
        from tests.test_support import get_stale_preload_variables, start_adapter_fixture_process
        # The real child below proves the outcome only when the developer
        # shell has no XDG_CACHE_HOME or HF_HOME, as in CI: clearing either
        # alone forces the spawn fallback. Pin the HOME check directly too.
        self.assertEqual(['HOME'], get_stale_preload_variables({'HOME': '/a'}, {'HOME': '/b'}))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            report = Path(tmp) / 'hub-home'
            warm = start_adapter_fixture_process(_report_hub_home, report)
            warm.join(60)
            self.assertEqual(0, warm.exitcode)
            # Start the server with the ordinary environment. Only the second
            # caller needs HOME to take precedence over explicit cache paths.
            os.environ.pop('HF_HOME', None)
            os.environ.pop('XDG_CACHE_HOME', None)
            home = Path(tmp) / 'home'
            os.environ['HOME'] = os.environ['USERPROFILE'] = str(home)
            child = start_adapter_fixture_process(_report_hub_home, report)
            child.join(60)
            self.assertEqual(0, child.exitcode)
            self.assertEqual(home / '.cache/huggingface', Path(report.read_text(encoding='utf-8')))

    def test_spawn_exit_75_before_ready_is_a_failure(self):
        from tests.test_support import start_adapter_fixture_process
        context = Mock()
        context.get_start_method.return_value = 'spawn'
        context.Event.return_value.wait.return_value = False
        process = context.Process.return_value
        process.is_alive.return_value = False
        process.exitcode = 75
        with patch('tests.test_support.ensure_adapter_fixture_context', return_value=context), \
             patch('multiprocessing.get_context', return_value=context):
            with self.assertRaisesRegex(AssertionError, 'spawn exited before initialization.*exitcode=75'):
                start_adapter_fixture_process(_wait_to_be_killed)
        process.start.assert_called_once_with()
        process.join.assert_called_once_with(5)

    def test_spawn_fallback_shares_forkserver_startup_deadline(self):
        from tests import test_support
        for elapsed in (59.95, 60):
            server, spawn = Mock(), Mock()
            server.get_start_method.return_value = 'forkserver'
            spawn.get_start_method.return_value = 'spawn'
            first = server.Process.return_value
            first.is_alive.return_value = False
            first.exitcode = 75
            second = spawn.Process.return_value
            second.is_alive.return_value = True
            with self.subTest(elapsed=elapsed), patch.object(test_support, 'time') as clock, \
                 patch.object(test_support, 'ensure_adapter_fixture_context', return_value=server), \
                 patch('multiprocessing.get_context', return_value=spawn):
                clock.monotonic.return_value = 0

                def advance(seconds):
                    clock.monotonic.return_value += seconds
                    return False

                server.Event.return_value.wait.side_effect = lambda timeout: advance(elapsed)
                spawn.Event.return_value.wait.side_effect = advance
                with self.assertRaisesRegex(AssertionError, 'forkserver.*spawn|spawn.*forkserver'):
                    test_support.start_adapter_fixture_process(_wait_to_be_killed, startup_timeout=60)
                first.join.assert_called_once_with(5)
                if elapsed == 60:
                    second.start.assert_not_called()
                else:
                    second.kill.assert_called_once_with()
                    second.join.assert_called_once_with(5)
                    self.assertAlmostEqual(60, clock.monotonic())

    def test_stale_preload_environment_falls_back_to_a_spawned_child(self):
        # The server's huggingface_hub read HF_HUB_OFFLINE when it started. A
        # caller with the other value must get its own value, never the server's.
        from tests.test_support import ensure_adapter_fixture_context, start_adapter_fixture_process
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            warm_started = ensure_adapter_fixture_context().Event()
            warm = start_adapter_fixture_process(_report_hub_offline, str(root / 'warm.json'), warm_started)
            warm.join(60)
            self.assertEqual(0, warm.exitcode)
            server_offline = json.loads((root / 'warm.json').read_text(encoding='utf-8'))
            started = ensure_adapter_fixture_context().Event()
            with patch.dict(os.environ, {'HF_HUB_OFFLINE': '0' if server_offline else '1'}):
                child = start_adapter_fixture_process(_report_hub_offline, str(root / 'child.json'), started)
                child.join(60)
            self.assertEqual(0, child.exitcode)
            self.assertTrue(started.is_set())
            self.assertEqual(not server_offline, json.loads((root / 'child.json').read_text(encoding='utf-8')))

    def test_environment_and_dependencies_load_before_ready_and_transaction(self):
        from tests import test_support
        sequence = []
        def imported(name, *args, **kwargs):
            sequence.append((name, os.environ.get('AA2_FIXTURE_CALLER_ENV')))
        def loaded(payload):
            sequence.append(('target', payload, os.environ.get('AA2_FIXTURE_CALLER_ENV'),
                             os.environ.get('AA2_FIXTURE_SERVER_ONLY')))
            return lambda value: sequence.append(value)
        ready = Mock()
        ready.set.side_effect = lambda: sequence.append('ready')
        environment = {**os.environ, 'AA2_FIXTURE_CALLER_ENV': 'caller'}
        environment.pop('AA2_FIXTURE_SERVER_ONLY', None)
        with patch.dict(os.environ, {'AA2_FIXTURE_CALLER_ENV': 'server', 'AA2_FIXTURE_SERVER_ONLY': 'server'}), \
             patch.object(test_support.tempfile, 'tempdir', 'server-tempdir'), \
             patch.object(test_support.pickle, 'loads', side_effect=loaded), \
             patch('builtins.__import__', side_effect=imported):
            test_support._run_adapter_fixture_process(ready, environment, b'target', ('transaction',))
            self.assertIsNone(test_support.tempfile.tempdir)
        self.assertEqual([('peft', 'caller'), ('safetensors', 'caller'), ('target', b'target', 'caller', None),
                          'ready', 'transaction'], sequence)

    def test_dependency_failure_never_signals_ready_or_runs_transaction(self):
        from tests import test_support
        ready = Mock()
        with patch.dict(os.environ), patch.object(test_support.tempfile, 'tempdir', None), \
             patch.object(test_support.pickle, 'loads') as loads, \
             patch('builtins.__import__', side_effect=ImportError('missing dependency')):
            with self.assertRaises(ImportError):
                test_support._run_adapter_fixture_process(ready, dict(os.environ), b'target', ())
        ready.set.assert_not_called()
        loads.assert_not_called()

    def test_real_child_takes_caller_environment_but_no_test_process_state(self):
        # Spawn and forkserver must both pass. A plain fork, or a forkserver
        # child that kept the server's start-time environment, must fail. The
        # check on a removed variable needs the server to have started under
        # setUpClass, which holds when this class starts it.
        import types
        from tests.test_support import start_adapter_fixture_process
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Start the shared server, if any, before the parent changes state.
            warm = start_adapter_fixture_process(_report_fixture_state, str(root / 'warm.json'), -1, [0, 0])
            warm.join(60)
            self.assertEqual(0, warm.exitcode)
            child_tmp = root / 'child-tmp'
            child_tmp.mkdir()
            report = root / 'report.json'
            with open(root / 'held', 'wb') as held, \
                 patch(f'{__name__}._PARENT_ONLY_STATE', 'parent'), \
                 patch.dict(sys.modules, {'aa2_parent_only_module': types.ModuleType('aa2_parent_only_module')}), \
                 patch.dict(os.environ, {'AA2_FIXTURE_CALLER_ENV': 'caller', 'TMPDIR': str(child_tmp)}):
                del os.environ['AA2_FIXTURE_SERVER_ONLY']
                status = os.fstat(held.fileno())
                child = start_adapter_fixture_process(
                    _report_fixture_state, str(report), held.fileno(), [status.st_dev, status.st_ino])
                child.join(60)
            self.assertEqual(0, child.exitcode)
            state = json.loads(report.read_text(encoding='utf-8'))
            self.assertNotEqual(os.getpid(), state.pop('pid'))
            self.assertEqual({'module_state': None, 'parent_module': False, 'environment': 'caller', 'removed': None,
                              'tempdir': os.path.normcase(os.path.abspath(child_tmp)), 'descriptor': False},
                             state)

    def test_kill_reaches_the_child_and_the_next_child_still_starts(self):
        from tests.test_support import start_adapter_fixture_process
        child = start_adapter_fixture_process(_wait_to_be_killed)
        try:
            self.assertTrue(child.is_alive())
            child.kill()
            child.join(10)
            self.assertFalse(child.is_alive())
            self.assertEqual(-signal.SIGKILL if os.name != 'nt' else -signal.SIGTERM, child.exitcode)
        finally:
            if child.is_alive():
                child.kill()
            child.join(5)
        with tempfile.TemporaryDirectory() as tmp:
            after = start_adapter_fixture_process(_report_fixture_state, str(Path(tmp) / 'after.json'), -1, [0, 0])
            after.join(60)
            self.assertEqual(0, after.exitcode)

    def test_startup_timeout_kills_and_joins_worker_instead_of_certifying_it(self):
        from tests.test_support import start_adapter_fixture_process
        context = Mock()
        context.Event.return_value.wait.return_value = False
        process = context.Process.return_value
        process.exitcode = -1
        with patch('tests.test_support.ensure_adapter_fixture_context', return_value=context), \
             patch('time.monotonic', side_effect=[0, 60, 60]):
            with self.assertRaisesRegex(AssertionError, 'timed out initializing'):
                start_adapter_fixture_process(_wait_to_be_killed, startup_timeout=60)
        process.start.assert_called_once_with()
        process.kill.assert_called_once_with()
        process.join.assert_called_once_with(5)

    def test_startup_handshake_returns_worker_for_callers_operation_deadline(self):
        from tests.test_support import start_adapter_fixture_process
        context = Mock()
        context.Event.return_value.wait.return_value = True
        with patch('tests.test_support.ensure_adapter_fixture_context', return_value=context):
            process = start_adapter_fixture_process(_wait_to_be_killed)
        self.assertIs(process, context.Process.return_value)
        process.join.assert_not_called()
        process.kill.assert_not_called()


class EvidenceWriteFailureTests(unittest.TestCase):
    def test_unwritable_report_preserves_primary_refusal_and_cannot_pass(self):
        for platform, expected_status in (('win32', 1), ('linux', 2)):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                suite = unittest.TestSuite([unittest.FunctionTestCase(lambda: None)])
                with patch.object(gate.sys, 'platform', platform), \
                     patch.object(gate.subprocess, 'check_output', return_value='a'*40), \
                     patch.object(workers, 'run_readiness', workers.run_suite), \
                     patch.object(unittest.defaultTestLoader, 'loadTestsFromNames', return_value=suite), \
                     contextlib.redirect_stdout(io.StringIO()) as output, \
                     contextlib.redirect_stderr(io.StringIO()):
                    status = gate.main(['--json-report', tmp])
                self.assertEqual(expected_status, status)
                report = json.loads(output.getvalue().split('NATIVE_WINDOWS_READINESS=')[-1])
                self.assertFalse(report['success'])
                self.assertIn('report_error', report)
                if platform == 'linux':
                    self.assertIn('nothing was verified', report['setup_error'])

    def test_exited_worker_reports_exit_instead_of_a_timeout(self):
        from tests.test_support import start_adapter_fixture_process
        context = Mock()
        context.Event.return_value.wait.return_value = False
        process = context.Process.return_value
        process.is_alive.return_value = False
        process.exitcode = 1
        with patch('tests.test_support.ensure_adapter_fixture_context', return_value=context):
            with self.assertRaisesRegex(AssertionError, 'exited before initialization.*exitcode=1'):
                start_adapter_fixture_process(_wait_to_be_killed)
        process.kill.assert_not_called()
        process.join.assert_called_once_with(5)


class PortabilityDependencyEncodingTests(unittest.TestCase):
    def test_actual_workflow_reads_utf8_requirements_under_ansi_default(self):
        import textwrap
        root = Path(__file__).resolve().parents[2]
        workflow = (root / '.github/workflows/tests.yml').read_text(encoding='utf-8')
        step = workflow.split('        name: Install CPU-only portability test dependencies', 1)[1]
        script = textwrap.dedent(step.split("@'", 1)[1].split("'@ | python -", 1)[0])
        # Match the hosted Windows ANSI default, including an invalid CP1252 byte.
        payload = (root / 'app/requirements.txt').read_bytes() + b'\n# UTF-8: \xe3\x81\x82\n'
        def read_text(path, encoding=None, **kwargs):
            self.assertEqual('requirements.txt', str(path))
            return payload.decode(encoding or 'cp1252')
        with patch.object(Path, 'read_text', autospec=True, side_effect=read_text), \
             patch.object(Path, 'write_text', autospec=True) as write:
            exec(compile(script, '<workflow dependency selection>', 'exec'), {})
        output = write.call_args.args[1].splitlines()
        self.assertTrue(any(line.startswith('numpy==2.2.6') for line in output))
        self.assertTrue(any(line.startswith('peft==') for line in output))
        self.assertFalse(any(line.startswith('torch') for line in output))


def get_native_directory_spelling(case, root):
    import os
    if os.name != 'nt':
        return root / '..' / root.name
    import ctypes
    api = ctypes.WinDLL('kernel32', use_last_error=True).GetShortPathNameW
    api.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    api.restype = ctypes.c_uint32
    buffer = ctypes.create_unicode_buffer(32768)
    size = api(str(root), buffer, len(buffer))
    case.assertTrue(0 < size < len(buffer), 'Native short path lookup failed')
    alias = Path(buffer.value)
    case.assertNotEqual(alias, root, 'Native qualification requires distinct DOS short names')
    case.assertTrue(os.path.samefile(alias, root))
    return alias


class NativePathSpellingTests(unittest.TestCase):
    def test_zip_publication_accepts_native_short_directory_spelling(self):
        import alexandria_zip_publication as publication
        with tempfile.TemporaryDirectory(prefix='aa2 portability long directory ') as tmp:
            alias = get_native_directory_spelling(self, Path(tmp).resolve())
            output = alias / 'dataset.zip'
            output.write_bytes(b'original archive')
            with publication.ensure_zip_sources_readable([output]):
                self.assertEqual(b'original archive', output.read_bytes())

    def test_checkpoint_crash_fixture_matches_native_short_directory_spelling(self):
        from tests.test_adapter_checkpoint_transaction import (
            AdapterCheckpointTransactionTests, _crash_save, _files)
        with tempfile.TemporaryDirectory(prefix='aa2 checkpoint long directory ') as tmp:
            alias = get_native_directory_spelling(self, Path(tmp).resolve())
            helper = AdapterCheckpointTransactionTests()
            adapter = helper.fixture(alias)
            before = _files(adapter)
            self.assertEqual(79, helper.child(_crash_save, adapter, 'replacement'))
            helper.recover(adapter)
            self.assertEqual(before, _files(adapter))

    def test_zip_publication_refuses_links_in_each_directory_component(self):
        import stat
        from types import SimpleNamespace
        import alexandria_zip_publication as publication
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            parent = root / 'nested'
            parent.mkdir()
            output = parent / 'dataset.zip'
            output.write_bytes(b'original archive')
            original = Path.lstat
            for target in (root, parent, output):
                for mode, attributes in ((stat.S_IFLNK, 0), (stat.S_IFDIR, 0x400)):
                    with self.subTest(component=target.name, mode=mode, attributes=attributes):
                        def lstat(path):
                            if path == target:
                                return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
                            return original(path)
                        with patch.object(Path, 'lstat', autospec=True, side_effect=lstat), \
                             patch.object(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400, create=True):
                            with self.assertRaisesRegex(publication.ZipPublicationError, 'symlink'):
                                with publication.ensure_zip_sources_readable([output]):
                                    self.fail('Linked directory was admitted')

    def test_zip_publication_refuses_native_directory_links(self):
        import os
        import stat
        import alexandria_zip_publication as publication
        with tempfile.TemporaryDirectory(prefix='aa2 native linked directory ') as tmp:
            root = Path(tmp).resolve()
            target = root / 'real'
            target.mkdir()
            (target / 'nested').mkdir()
            source = root / 'source.zip'
            source.write_bytes(b'original archive')
            link = root / 'linked.zip'
            if os.name == 'nt':
                made = subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(link), str(target)],
                                      capture_output=True, text=True)
                self.assertEqual(0, made.returncode, made.stdout + made.stderr)
                self.assertTrue(link.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            else:
                link.symlink_to(target, target_is_directory=True)
                self.assertTrue(link.is_symlink())
            try:
                for output in (link, link / 'dataset.zip', link / 'nested' / 'dataset.zip'):
                    with self.subTest(output=str(output)):
                        with self.assertRaisesRegex(publication.ZipPublicationError, 'symlink'):
                            with publication.ensure_zip_sources_readable([output]):
                                self.fail('Native linked source was admitted')
                        with self.assertRaisesRegex(publication.ZipPublicationError, 'symlink'):
                            with publication.ensure_zip_sources_readable([source], destination=output):
                                self.fail('Native linked destination was admitted')
                self.assertEqual(b'original archive', source.read_bytes())
                self.assertEqual(['nested'], [path.name for path in target.iterdir()])
            finally:
                if os.name == 'nt':
                    link.rmdir()
                else:
                    link.unlink()

    def test_zip_source_aliases_share_admission_and_refuse_self_merge(self):
        import alexandria_zip_publication as publication
        with tempfile.TemporaryDirectory(prefix='aa2 zip alias collision ') as tmp:
            root = Path(tmp).resolve()
            alias = get_native_directory_spelling(self, root)
            output = root / 'dataset.zip'
            output.write_bytes(b'original archive')
            spelled = alias / output.name
            for source, destination in ((spelled, output), (output, spelled)):
                with self.subTest(source=str(source)):
                    with self.assertRaisesRegex(publication.ZipPublicationError, 'source ZIP family'):
                        with publication.ensure_zip_sources_readable([source], destination=destination):
                            self.fail('Source alias was admitted as a merge destination')
            with patch.object(publication, 'ensure_zip_family_readable',
                              wraps=publication.ensure_zip_family_readable) as admit:
                with publication.ensure_zip_sources_readable([output, spelled]):
                    self.assertEqual(1, admit.call_count)
            self.assertEqual(b'original archive', output.read_bytes())
