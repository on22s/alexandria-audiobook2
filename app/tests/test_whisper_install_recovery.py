"""Whisper installer status must reflect the current build, not a stale file."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_pinokio_menu_default import PinokioMenuFixture
from tests.test_support import run_bash_fixture, write_bash_fixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
spec = importlib.util.spec_from_file_location('build_whisper_under_test', ROOT / 'tools/build_whisper.py')
build_whisper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_whisper)


class BuildWhisperTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.marker = self.root / '.marker'
        self.bin_dir = self.root / 'venv' / 'bin'
        self.bin_dir.mkdir(parents=True)
        (self.bin_dir / ('cmake.exe' if os.name == 'nt' else 'cmake')).write_text('placeholder')
        self.exe = self.bin_dir / 'python'
        self.verify = patch.object(build_whisper, 'verify_whisper_assets').start()
        self.addCleanup(patch.stopall)
        patch.object(build_whisper.importlib.metadata, 'version', return_value=build_whisper.CMAKE_VERSION).start()
        patch.object(build_whisper.sys, 'executable', str(self.exe)).start()

    def test_success_needs_verified_assets_configure_build_and_executable(self):
        binary = self.root / ('whisper.cpp/build/bin/Release/whisper-cli.exe' if os.name == 'nt' else 'whisper.cpp/build/bin/whisper-cli')
        binary.parent.mkdir(parents=True)
        binary.write_text('stub')
        binary.chmod(0o700)
        with patch.object(build_whisper, 'run_build_command') as run, patch.object(build_whisper.subprocess, 'run') as probe:
            build_whisper.build('metal', self.root, self.marker)
        self.verify.assert_called_once_with(self.root)
        self.assertEqual(2, run.call_count)
        self.assertIn('-DGGML_METAL=ON', run.call_args_list[0].args[0])
        self.assertIn('-DGGML_CUDA=OFF', run.call_args_list[0].args[0])
        self.assertIn('-DGGML_HIP=OFF', run.call_args_list[0].args[0])
        self.assertEqual([str(binary), '--help'], probe.call_args.args[0])
        self.assertTrue(self.marker.exists())

    def get_configure_flags(self, backend, ldflags=None):
        """Return what the configure command gets after the two folders."""
        rocminfo = subprocess.CompletedProcess(['rocminfo'], 0, '  Name:                    gfx1201\n', '')
        with patch.object(build_whisper, 'run_build_command') as run, patch.dict(os.environ), \
                patch.object(build_whisper, 'run_owned_capture', return_value=rocminfo):
            os.environ.pop('LDFLAGS', None)
            if ldflags is not None:
                os.environ['LDFLAGS'] = ldflags
            with self.assertRaisesRegex(RuntimeError, 'without an executable'):
                build_whisper.build(backend, self.root, self.marker)
        return run.call_args_list[0].args[0][5:]

    def test_amd_build_appends_the_linker_flag_for_every_kind_of_target(self):
        flag = '-Wl,--allow-shlib-undefined'
        for ldflags, expected in ((None, flag), ('', flag), ('-Wl,-O2 -L/conda/lib', '-Wl,-O2 -L/conda/lib ' + flag)):
            with self.subTest(ldflags=ldflags):
                # -D also replaces what a failed try stored in the build folder; LDFLAGS does not.
                self.assertEqual(['-DGGML_HIP=OFF', '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF', '-DGGML_HIP=ON',
                                  '-DAMDGPU_TARGETS=gfx1201', '-DCMAKE_EXE_LINKER_FLAGS=' + expected,
                                  '-DCMAKE_SHARED_LINKER_FLAGS=' + expected, '-DCMAKE_MODULE_LINKER_FLAGS=' + expected],
                                 self.get_configure_flags('hip', ldflags))

    def test_other_backends_keep_their_exact_configure_command(self):
        off = ['-DGGML_HIP=OFF', '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF']
        for backend, own in (('cpu', []), ('metal', ['-DGGML_METAL=ON']), ('cuda', ['-DGGML_CUDA=ON'])):
            with self.subTest(backend=backend):
                self.assertEqual(off + own, self.get_configure_flags(backend, '-L/conda/lib'))

    def test_only_the_amd_program_must_find_every_function_at_its_start(self):
        binary = self.root / ('whisper.cpp/build/bin/Release/whisper-cli.exe' if os.name == 'nt' else 'whisper.cpp/build/bin/whisper-cli')
        binary.parent.mkdir(parents=True)
        binary.write_text('stub')
        binary.chmod(0o700)
        rocminfo = subprocess.CompletedProcess(['rocminfo'], 0, 'Name: gfx1201\n', '')
        for backend in ('hip', 'cpu', 'metal', 'cuda'):
            with self.subTest(backend=backend), patch.object(build_whisper, 'run_build_command'), \
                    patch.object(build_whisper, 'run_owned_capture', return_value=rocminfo), \
                    patch.object(build_whisper.subprocess, 'run') as probe:
                build_whisper.build(backend, self.root, self.marker)
                options = {'cwd': str(self.root), 'check': True, 'stdout': subprocess.DEVNULL,
                           'stderr': subprocess.DEVNULL, 'timeout': 15}
                if backend == 'hip':
                    options['env'] = {**os.environ, 'LD_BIND_NOW': '1'}
                    del options['stderr']  # the log must name a missing function
                probe.assert_called_once_with([str(binary), '--help'], **options)

    def test_corrupt_executable_does_not_clear_pending_state(self):
        binary = self.root / ('whisper.cpp/build/bin/Release/whisper-cli.exe' if os.name == 'nt' else 'whisper.cpp/build/bin/whisper-cli')
        binary.parent.mkdir(parents=True)
        binary.write_text('not an executable')
        binary.chmod(0o700)
        pending = self.marker.parent / '.whisper-install-pending'
        pending.write_text('pending')
        with patch.object(build_whisper, 'run_build_command'):
            with self.assertRaises(OSError):
                build_whisper.build('cpu', self.root, self.marker)
        self.assertTrue(pending.exists())
        self.assertFalse(self.marker.exists())

    def test_help_timeout_preserves_pending_and_rejects_old_success(self):
        binary = self.root / ('whisper.cpp/build/bin/Release/whisper-cli.exe' if os.name == 'nt' else 'whisper.cpp/build/bin/whisper-cli')
        binary.parent.mkdir(parents=True)
        binary.write_text('fixture')
        binary.chmod(0o700)
        pending = self.marker.parent / '.whisper-install-pending'
        pending.write_text('pending')
        self.marker.write_text('stale success')
        timeout = subprocess.TimeoutExpired([str(binary), '--help'], 15)
        with patch.object(build_whisper, 'run_build_command'), patch.object(build_whisper.subprocess, 'run', side_effect=timeout):
            with self.assertRaises(subprocess.TimeoutExpired):
                build_whisper.build('cpu', self.root, self.marker)
        self.assertTrue(pending.exists())
        self.assertFalse(self.marker.exists())

    def test_failure_clears_stale_marker_and_does_not_claim_success(self):
        for where in ('assets', 'configure', 'build', 'missing_binary'):
            with self.subTest(where=where):
                self.marker.write_text('old success')
                self.verify.reset_mock(side_effect=True)
                self.verify.side_effect = ValueError('bad assets') if where == 'assets' else None
                fail_at = 0 if where == 'configure' else 1 if where == 'build' else None
                def run(*args, **kwargs):
                    run.calls += 1
                    if run.calls - 1 == fail_at:
                        raise subprocess.CalledProcessError(1, args[0])
                run.calls = 0
                with patch.object(build_whisper, 'run_build_command', side_effect=run):
                    with self.assertRaises((ValueError, subprocess.CalledProcessError, RuntimeError)):
                        build_whisper.build('cpu', self.root, self.marker)
                self.assertFalse(self.marker.exists())

    def test_missing_cmake_package_and_unknown_backend_do_not_claim_success(self):
        for version, backend in [('wrong', 'cpu'), (build_whisper.CMAKE_VERSION, 'invalid')]:
            self.marker.write_text('old')
            with patch.object(build_whisper.importlib.metadata, 'version', return_value=version):
                with self.assertRaises((RuntimeError, ValueError)):
                    build_whisper.build(backend, self.root, self.marker)
            self.assertFalse(self.marker.exists())


class LauncherRepairMenuTests(PinokioMenuFixture):
    def menu(self, paths, non_executable=None, empty=None, *, working_app=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy2(ROOT / 'pinokio.js', root / 'pinokio.js')
            for name in paths:
                target = root / name
                if name == 'app/env':
                    target.mkdir(parents=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text('' if name == empty else 'fixture')
                    target.chmod(0o600 if name == non_executable else 0o700)
            if working_app:
                self._write_file(root / 'app' / 'app.py', "print('placeholder app')\n")
                self._make_venv(root=root)
            return self._run_menu(root=root)

    def test_partial_install_offers_repair_and_retains_start(self):
        menu = self.menu(['app/env'])
        self.assertEqual('install.js', menu[0]['href'])
        self.assertFalse(any(item.get('default') for item in menu))
        self.assertTrue(any(item['href'] == 'start.js' for item in menu))

    def test_existing_complete_install_keeps_start_default(self):
        for binary in ('whisper.cpp/build/bin/whisper-cli', 'whisper.cpp/build/bin/Release/whisper-cli.exe', 'whisper.cpp/build/Release/whisper-cli.exe'):
            menu = self.menu(['app/env', 'models/whisper.cpp/ggml-small.en.bin', binary], working_app=True)
            self.assertEqual('start.js', next(item['href'] for item in menu if item.get('default')))

    def test_failed_retry_offers_repair_even_when_old_files_exist(self):
        menu = self.menu(['app/env', 'app/.whisper-install-pending', 'app/.whisper-install-ok',
                          'models/whisper.cpp/ggml-small.en.bin', 'whisper.cpp/build/bin/whisper-cli'])
        self.assertEqual('install.js', menu[0]['href'])
        self.assertFalse(any(item.get('default') for item in menu))

    def test_unfinished_python_move_starts_as_usual_and_offers_to_finish(self):
        paths = ['app/env', 'app/.env-next/pyvenv.cfg', 'app/.whisper-install-pending']
        menu = self.menu(paths, working_app=True)
        self.assertEqual(['start.js', 'install.js'], [item['href'] for item in menu[:2]])
        self.assertTrue(menu[0]['default'])
        self.assertIn('Python', menu[1]['text'])
        broken = self.menu(paths)
        self.assertEqual('Finish the Python update', broken[0]['text'])
        self.assertTrue(broken[0]['default'])
        pending = ['app/env', 'app/.whisper-install-pending']
        self.assertEqual('Repair app Python environment', self.menu(pending)[0]['text'])
        self.assertIn('Whisper', self.menu(pending, working_app=True)[1]['text'])

    def test_unfinished_preparer_offers_to_finish_and_hides_no_whisper_repair(self):
        whisper = ['models/whisper.cpp/ggml-small.en.bin', 'whisper.cpp/build/bin/whisper-cli']
        menu = self.menu(['app/env', '.preparer_env-next/pyvenv.cfg', *whisper], working_app=True)
        self.assertEqual(['start.js', 'install.js'], [item['href'] for item in menu[:2]])
        self.assertEqual('Finish installing the Preparer', menu[1]['text'])
        both = self.menu(['app/env', 'app/.env-next/pyvenv.cfg', '.preparer_env-next/pyvenv.cfg', *whisper], working_app=True)
        self.assertEqual('Finish the Python update', both[1]['text'])
        paths = ['app/env', '.preparer_env-next/pyvenv.cfg']
        broken = self.menu(paths)
        self.assertEqual('install.js', broken[0]['href'])
        self.assertEqual('Repair app Python environment', broken[0]['text'])
        self.assertIn('Whisper', self.menu(paths, working_app=True)[1]['text'])

    @unittest.skipIf(os.name == 'nt', 'POSIX executable permissions')
    def test_non_executable_legacy_binary_offers_repair(self):
        binary = 'whisper.cpp/build/bin/whisper-cli'
        menu = self.menu(['app/env', 'models/whisper.cpp/ggml-small.en.bin', binary], non_executable=binary)
        self.assertEqual('install.js', menu[0]['href'])
        self.assertFalse(any(item.get('default') for item in menu))

    def test_empty_legacy_files_offer_repair(self):
        binary = 'whisper.cpp/build/bin/whisper-cli'
        model = 'models/whisper.cpp/ggml-small.en.bin'
        for empty in (binary, model):
            with self.subTest(empty=empty):
                menu = self.menu(['app/env', model, binary], empty=empty)
                self.assertEqual('install.js', menu[0]['href'])
                self.assertFalse(any(item.get('default') for item in menu))

    def test_no_environment_offers_install(self):
        menu = self.menu([])
        self.assertEqual('install.js', next(item['href'] for item in menu if item.get('default')))

    def test_one_backend_is_selected_on_supported_platforms(self):
        script = """const d=require(process.argv[1]),platform=process.argv[2],gpu=process.argv[3];console.log(JSON.stringify(d.run.filter(s=>s.params && String(s.params.message||'').includes('tools/build_whisper.py') && eval(s.when.slice(2,-2))).map(s=>s.params.message)))"""
        for platform, gpu, backend in [('darwin', 'nvidia', 'metal'), ('darwin', 'apple', 'metal'),
                                       ('linux', 'amd', 'hip'), ('linux', 'nvidia', 'cuda'),
                                       ('linux', 'cpu', 'cpu'), ('win32', 'nvidia', 'cuda'), ('win32', 'amd', 'cpu')]:
            with self.subTest(platform=platform, gpu=gpu):
                selected = json.loads(subprocess.check_output(['node', '-e', script, str(ROOT/'install.js'), platform, gpu], text=True))
                self.assertEqual([f'python tools/build_whisper.py {backend}'], selected)

    RUN_WHISPER_TO_NOTICE = r"""
const d = require(process.argv[1]);
const [,, platform, gpu, arch, printed, succeededFlag] = process.argv;
const succeeded = succeededFlag === '1';
const regex = e => {
  const m = /^\/(.+)\/([a-z]*)$/s.exec(e);
  return new RegExp(m[1], m[2] + 'g');
};
const files = new Set(['app/.whisper-install-pending']);
const exists = p => files.has(p);
const local = { venv: '../preparer_env', python: '3.14', torch: 'rocm', fallback: false, again: false };
const start = d.run.findIndex(s => String(s.params?.message || '').includes('tools/build_whisper.py'));
const ran = [], notices = [];
let input = null, stopped = false;
for (let i = start; i < d.run.length; i++) {
  const s = d.run[i];
  if ('when' in s && !eval(s.when.slice(2, -2))) {
    input = null;
    continue;
  }
  if (s.method === 'shell.run') {
    const isWhisperBuild = String(s.params?.message || '').includes('tools/build_whisper.py');
    ran.push(s.params);
    const out = isWhisperBuild ? printed : '';
    const on = (s.params.on || []).concat([
      { event: '/error:/i', break: true },
      { event: '/errno /i', break: true },
    ]);
    let text = out;
    for (const h of on) {
      if (h.break === false) {
        text = text.replaceAll(regex(h.event), '');
      }
    }
    if (on.some(h => h.break === true && regex(h.event).test(text))) {
      stopped = true;
      break;
    }
    if (isWhisperBuild && succeeded) {
      files.add('app/.whisper-install-ok');
      files.delete('app/.whisper-install-pending');
    }
    input = null;
  } else if (s.method === 'notify') {
    notices.push(s.params.html);
  } else if (s.uri === 'python_environment.js') {
    input = { ...local, again: false };
  } else if (s.method === 'local.set') {
    for (const [k, v] of Object.entries(s.params || {})) {
      local[k] = typeof v === 'string' && v.startsWith('{{') && v.endsWith('}}') ? eval(v.slice(2, -2)) : v;
    }
  }
}
process.stdout.write(JSON.stringify({ ran, notices, stopped }));
"""

    def test_all_whisper_builds_go_on_to_the_failure_notice(self):
        steps = json.loads(subprocess.check_output(
            ['node', '-p', 'JSON.stringify(require(process.argv[1]).run)', str(ROOT / 'install.js')], text=True))
        builds = {step['params']['message'].split()[-1]: step['params'] for step in steps
                  if 'tools/build_whisper.py' in str(step.get('params', {}).get('message', ''))}
        expected_on = [{'event': '/error:/i', 'break': False}, {'event': '/errno /i', 'break': False}]
        self.assertEqual(
            {name: {'venv': 'app/env', 'message': 'python tools/build_whisper.py ' + name, 'on': expected_on}
             for name in ('hip', 'cuda', 'metal', 'cpu')},
            builds,
        )
        cases = (
            ('linux', 'amd', 'x64', 'hip'),
            ('linux', 'nvidia', 'x64', 'cuda'),
            ('win32', 'nvidia', 'x64', 'cuda'),
            ('darwin', 'apple', 'arm64', 'metal'),
            ('darwin', 'intel', 'x64', 'metal'),
            ('linux', 'cpu', 'x64', 'cpu'),
            ('win32', 'amd', 'x64', 'cpu'),
        )
        for platform, gpu, arch, backend in cases:
            for printed in ('CMake Error: build failed\n', '[Errno 2] No such file or directory\n'):
                with self.subTest(platform=platform, gpu=gpu, arch=arch, backend=backend, printed=printed):
                    result = json.loads(subprocess.check_output(
                        ['node', '-e', self.RUN_WHISPER_TO_NOTICE, str(ROOT / 'install.js'),
                         platform, gpu, arch, printed, '0'],
                        text=True,
                    ))
                    self.assertFalse(result['stopped'])
                    self.assertIn(f'python tools/build_whisper.py {backend}',
                                  [step['message'] for step in result['ran']])
                    self.assertEqual(
                        ['Whisper installation did not complete. Check the installer log and retry Install.'],
                        result['notices'],
                    )
            with self.subTest(platform=platform, gpu=gpu, arch=arch, backend=backend, succeeded=True):
                result = json.loads(subprocess.check_output(
                    ['node', '-e', self.RUN_WHISPER_TO_NOTICE, str(ROOT / 'install.js'),
                     platform, gpu, arch, '', '1'],
                    text=True,
                ))
                self.assertFalse(result['stopped'])
                self.assertEqual(
                    ['Whisper build completed. Check the installer log for any earlier errors, then click Start.'],
                    result['notices'],
                )

    def test_install_js_has_no_multi_entry_shell_message_arrays_and_mlx_env_fails_fast(self):
        steps = json.loads(subprocess.check_output(
            ['node', '-p', 'JSON.stringify(require(process.argv[1]).run)', str(ROOT / 'install.js')], text=True))
        array_messages = [
            (index, step.get('params', {}).get('venv'), step['params']['message'])
            for index, step in enumerate(steps)
            if step.get('method') == 'shell.run' and isinstance(step.get('params', {}).get('message'), list)
        ]
        self.assertEqual([], array_messages, 'shell.run steps must chain commands with && instead of a message array')

        mlx_steps = [step for step in steps if step.get('params', {}).get('venv') == 'mlx_env']
        self.assertEqual(1, len(mlx_steps))
        message = mlx_steps[0]['params']['message']
        self.assertIsInstance(message, str)
        parts = message.split(' && ')
        self.assertEqual(2, len(parts))
        self.assertEqual('uv pip install -r requirements-mlx.txt', parts[0])
        self.assertIn('download_model_snapshot', parts[1])

        syntax = run_bash_fixture(['-n', '-c', message], capture_output=True, text=True)
        self.assertEqual(0, syntax.returncode, syntax.stderr)

        for uv_exit, expect_download in ((1, False), (0, True)):
            with self.subTest(uv_exit=uv_exit), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                bin_dir = root / 'bin'
                bin_dir.mkdir()
                log = root / 'calls.log'
                write_bash_fixture(
                    bin_dir / 'uv',
                    f'#!/bin/bash\nprintf "uv %s\\n" "$*" >> "$CALLS_LOG"\nexit {uv_exit}\n',
                )
                write_bash_fixture(
                    bin_dir / 'python',
                    '#!/bin/bash\nprintf "python %s\\n" "$*" >> "$CALLS_LOG"\nexit 0\n',
                )
                env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ['PATH'], CALLS_LOG=str(log))
                result = run_bash_fixture(['-c', message], cwd=root, env=env, capture_output=True, text=True)
                calls = log.read_text(encoding='utf-8').splitlines() if log.exists() else []
                self.assertEqual(uv_exit, result.returncode, result.stderr)
                self.assertEqual('uv pip install -r requirements-mlx.txt', calls[0])
                if expect_download:
                    self.assertEqual(2, len(calls))
                    self.assertTrue(calls[1].startswith('python -c '), calls)
                else:
                    self.assertEqual(1, len(calls), 'model download must not run when uv pip install fails')


if __name__ == '__main__':
    unittest.main()
