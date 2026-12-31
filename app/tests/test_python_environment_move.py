"""app/env and preparer_env move to a newer Python without ever leaving the user without a working one."""
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile

ROOT = Path(__file__).resolve().parents[2]
STUBS = dict.fromkeys(('torchaudio', 'transformers', 'qwen_tts', 'peft', 'llama_cpp', 'fastapi', 'librosa',
                       'soundfile', 'pydub', 'speechbrain'), '')
PREPARER_STUBS = dict.fromkeys(('torchaudio', 'transformers', 'llama_cpp', 'librosa', 'soundfile', 'mutagen',
                                'intervaltree', 'ebooklib', 'bs4', 'selectolax.lexbor', 'pyannote.audio'), '')
STUBS['torch'] = PREPARER_STUBS['torch'] = '''class cuda:
    is_available = staticmethod(lambda: True)
class backends:
    class mps:
        is_available = staticmethod(lambda: False)
class ones:
    def __init__(self, count, device): self.total = count
    def __mul__(self, factor): self.total *= factor; return self
    def sum(self): return self
    def item(self): return self.total
'''
# PyTorch reports a card that is too old for it, and then cannot calculate on it.
OLD_CARD = STUBS['torch'].replace('self.total = count', 'raise RuntimeError("no kernel image is available")')
NO_CARD = STUBS['torch'].replace('True', 'False')
WORKING = dict.fromkeys((*STUBS, 'the app', 'the GPU'), True)
NO_GPU = dict(WORKING, **{'the GPU': False})
AMD = "platform === 'linux' && gpu === 'amd'"
RESTART = "global.setTimeout = run => setImmediate(run);"
COMPUTERS = {
    'Linux with an AMD card': [('linux', 'amd', 'x64', 'gfx1201')],
    'NVIDIA RTX 50 card': [('win32', 'nvidia', 'x64', 'sm_120'), ('linux', 'nvidia', 'x64', 'sm_120')],
    # An older Pinokio does not name the card.
    'NVIDIA card': [('win32', 'nvidia', 'x64', 'sm_61'), ('linux', 'nvidia', 'x64', None)],
    'Mac with an Intel chip': [('darwin', 'amd', 'x64', None), ('darwin', 'none', 'x64', None)],
    'any other computer': [('darwin', 'apple', 'arm64', None), ('win32', 'amd', 'x64', None), ('win32', 'none', 'x64', None),
                           ('linux', 'none', 'x64', None), ('linux', 'none', 'arm64', None)]}
# torch: the torchvision, torchaudio and triton-rocm that belong to it, and the
# newest Python that it has builds for. From the files on download.pytorch.org.
PYTORCH = {'2.2.2': ('0.17.2', '2.2.2', None, 12), '2.7.0': ('0.22.0', '2.7.0', None, 13),
           '2.10.0': ('0.25.0', '2.10.0', '3.6.0', 14), '2.14.1': ('0.29.1', '2.11.0', '3.8.0', 15)}


def run_node(script, *arguments):
    return json.loads(subprocess.check_output(['node', '-e', script, *arguments], text=True))


def get_install_steps():
    return run_node('console.log(JSON.stringify(require(process.argv[1]).run))', str(ROOT / 'install.js'))


def get_computer(platform, gpu, arch, gpu_target):
    return run_node("""const [file, platform, gpu, arch, gpu_target] = process.argv.slice(1);
console.log(JSON.stringify(require(file).get_computer({platform, gpu, arch, gpu_target})))""",
                    str(ROOT / 'python_environment.js'), platform, gpu, arch, gpu_target or '')


class StartupProbeTests(unittest.TestCase):
    def test_inherited_output_does_not_hold_the_check_or_leave_a_helper(self):
        """A helper can start its own session and keep both output handles after the app exits."""
        import psutil

        probe = run_node("""
const root = process.argv[1];
const source = require('fs').readFileSync(root + '/python_environment.js', 'utf8');
const build = new Function('require', 'module', '__dirname', source + ';return get_capability_probe');
console.log(JSON.stringify(build(require, {exports: {}}, root)({packages: [], user: 'app', ready: 'ready!'})));
""", str(ROOT))
        probe = probe.split('check("the GPU"')[0]
        program = """
import os, subprocess, sys, time
from pathlib import Path
helper_code = '''
import signal, sys, time
from pathlib import Path
def on_term(*_):
    print('ready!', file=sys.stderr, flush=True)
    sys.exit(0)
if sys.argv[1].endswith('cleanup_output'):
    signal.signal(signal.SIGTERM, on_term)
Path('helper_ready').touch()
time.sleep(8)
'''
helper = subprocess.Popen([sys.executable, '-S', '-c', helper_code, sys.argv[1]],
                          start_new_session=os.name != 'nt')
with open('pids', 'w') as stream:
    print(os.getpid(), helper.pid, file=stream)
while not Path('helper_ready').exists():
    time.sleep(.01)
if sys.argv[1].startswith('failure'):
    sys.exit('startup failed')
if sys.argv[1].startswith('success'):
    print('ready!', file=sys.stderr, flush=True)
if sys.argv[1] == 'success_then_exit':
    sys.exit(0)
time.sleep(8)
"""
        modes = ['timeout', 'failure', 'success', 'success_then_exit']
        if sys.platform == 'linux':
            modes.extend(('failure_cleanup_output', 'timeout_cleanup_output'))
        for mode in modes:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                script = probe.replace('time.monotonic() + 180', 'time.monotonic() + 1') if mode.startswith('timeout') else probe
                started = time.monotonic()
                result = subprocess.run([sys.executable, '-S', '-c', script, folder, '-S', '-c', program, mode],
                                        text=True, capture_output=True, check=True, timeout=15)
                elapsed = time.monotonic() - started
                pids = (Path(folder) / 'pids').read_text().split()
                alive = [int(pid) for pid in pids if psutil.pid_exists(int(pid))]
                for pid in alive:
                    try:
                        psutil.Process(pid).kill()
                    except psutil.NoSuchProcess:
                        pass
                self.assertEqual([], alive)
                self.assertLess(elapsed, 5)
                self.assertEqual(mode.startswith('success'), json.loads(result.stdout.splitlines()[-1])['works']['app'])
                if mode.startswith('failure'):
                    self.assertIn('startup failed', result.stdout)
                if mode.endswith('cleanup_output'):
                    self.assertIn('ready!', result.stdout)


@unittest.skipIf(os.name == 'nt', 'the stand-in interpreters are POSIX scripts')
class EnvironmentCase(unittest.TestCase):
    environment_name = 'app'
    working = WORKING

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        shutil.copyfile(ROOT / 'python_environment.js', self.root / 'python_environment.js')
        self.app = self.root / 'app'
        self.app.mkdir()
        (self.app / 'app.py').write_text('print("INFO: Uvicorn running on http://127.0.0.1:1")')
        # Its new PyTorch differs from the older one.
        self.computer = get_computer(*COMPUTERS['NVIDIA card'][0])

    def plan(self, venv, python='3.14', fallback=False, again=False):
        return {'venv': venv, 'python': python, 'torch': self.computer['torch' if python == '3.14' else 'older'],
                'fallback': fallback, 'again': again}

    def move_to_another_python(self):
        """For probes that report the Python of this test run."""
        script = self.root / 'python_environment.js'
        script.write_text(script.read_text().replace('python: "3.14"', 'python: "9.9"'))

    def environment(self, name, version, capabilities='all', size=10, free=100):
        """Makes an environment whose Python answers both probes. None as capabilities: it does not run."""
        capabilities = self.working if capabilities == 'all' else capabilities
        python = self.app / name / 'bin' / 'python'
        python.parent.mkdir(parents=True)
        (self.app / name / 'version').write_text(version)
        state = json.dumps({'version': version, 'torch': bool(capabilities and capabilities.get('torch')),
                            'size': size * 10**9, 'free': free * 10**9})
        answer = json.dumps({'version': version, 'works': capabilities})
        python.write_text("#!/bin/sh\necho 'a package printed this'\n" + (
            'exit 1\n' if capabilities is None else
            f"case \"$2\" in *disk_usage*) echo '{state}';; *) echo '{answer}';; esac\n"))
        python.chmod(0o755)

    def real_environment(self, name, stubs):
        """Makes an environment that runs the real probes on stand-in packages."""
        site = self.app / name / 'site'
        site.mkdir(parents=True)
        for package, source in stubs.items():
            module = site / f"{package.replace('.', '/')}.py"
            module.parent.mkdir(exist_ok=True)
            module.write_text(source)
        python = self.app / name / 'bin' / 'python'
        python.parent.mkdir()
        # The stand-in app uses the same process owner as the installer.
        search = os.pathsep.join((str(site), str(ROOT / 'app')))
        python.write_text(f'#!/bin/sh\nPROBE_PID=$$ PYTHONPATH={shlex.quote(search)} exec {shlex.quote(sys.executable)} -S "$@"\n')
        python.chmod(0o755)

    def call(self, method, params=None, before='', gpu='nvidia'):
        script = '''
const Environment = require(process.argv[1] + '/python_environment.js');
const fs = require('fs');
let log = '', shown = '';
const running = {}, stopped = [], api = {running, stop: async ({params}) => { stopped.push(require('path').relative(process.argv[1], params.uri)) }};
const local = {}, installer = process.argv[1] + '/install.js';
%s
new Environment()[process.argv[2]]({params: JSON.parse(process.argv[3])}, (part, type) => {
  if (type === 'notify') { shown += part.html } else { log += part.raw }
}, {platform: 'linux', gpu: process.argv[4], arch: 'x64', api, memory: {local}}).then(value => console.log(JSON.stringify({value, log, shown, stopped})),
        error => console.log(JSON.stringify({error: error.message, log, shown, stopped})));
''' % before
        params = {'environment': self.environment_name, **(params or {})}
        done = subprocess.run(['node', '-e', script, str(self.root), method, json.dumps(params), gpu],
                              capture_output=True, text=True, timeout=30, check=True)
        # Node ends without an answer if the method never gives one.
        answer = json.loads(done.stdout or '{"stopped": [], "value": "no answer"}')
        self.stopped = answer.pop('stopped')
        return answer

    def select(self, before=''):
        return self.call('select', before=before)

    def activate(self, before='', venv='.env-next', python='3.14', fallback=True, gpu='nvidia'):
        return self.call('activate', {'venv': venv, 'python': python, 'fallback': fallback}, before, gpu)

    def confirm(self, venv='.env-next', python='3.14', fallback=True):
        return self.call('confirm', {'venv': venv, 'python': python, 'fallback': fallback})

    def call_race(self, method, params=None, setup='', gpu='nvidia', direct=False):
        """Runs a method with hooks installed before python_environment.js loads, capturing side effects on exit."""
        report = self.root / 'race-report.json'
        if report.exists():
            report.unlink()
        invoke = (
            "let settled = false, value, error;\n"
            "const target = new Environment();\n"
            + (
                "Promise.resolve(runDirect(target, kernel, ondata)).then(\n"
                if direct else
                "target[process.argv[2]]({params: JSON.parse(process.argv[3])}, ondata, kernel).then(\n"
            )
            + "  v => { settled = true; value = v; },\n"
            "  e => { settled = true; error = e.message; }\n"
            ");\n"
            "process.on('exit', () => {\n"
            "  fs.writeFileSync(process.argv[5], JSON.stringify({\n"
            "    settled, value: settled ? value : 'no answer', error, log, shown, stopped, extra\n"
            "  }));\n"
            "});\n"
        )
        script = f'''
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const util = require('util');
const root = process.argv[1];
const appDir = path.join(root, 'app');
const installer = path.join(root, 'install.js');
const local = {{}}, running = {{}};
let log = '', shown = '';
const stopped = [], extra = {{}};
const api = {{running, stop: async ({{params}}) => {{ stopped.push(path.relative(root, params.uri)); }}}};
const ondata = (part, type) => {{ if (type === 'notify') {{ shown += part.html; }} else {{ log += part.raw; }} }};
const kernel = {{platform: 'linux', gpu: process.argv[4], arch: 'x64', api, memory: {{local}}}};
const origExecCustom = cp.execFile[util.promisify.custom];
let onProbe = null;
const wrappedExec = function(...args) {{ return origExecCustom(...args); }};
wrappedExec[util.promisify.custom] = async (...args) => {{
  extra.probeCalls = (extra.probeCalls || 0) + 1;
  const callIndex = extra.probeCalls;
  const result = await origExecCustom(...args);
  if (onProbe) {{ await onProbe(callIndex, args, result); }}
  return result;
}};
cp.execFile = wrappedExec;
const Environment = require(path.join(root, 'python_environment.js'));
{setup}
{invoke}
'''
        params = {'environment': self.environment_name, **(params or {})}
        subprocess.run(['node', '-e', script, str(self.root), method, json.dumps(params), gpu, str(report)],
                       capture_output=True, text=True, timeout=30, check=True)
        answer = json.loads(report.read_text(encoding='utf-8'))
        self.stopped = answer.pop('stopped')
        return answer

    def assert_stopped(self, done, why):
        """After Stop, update.js needs an answer to end (#3894). Beside a new run, Pinokio would go on with it."""
        if why == 'Stop':
            self.assertEqual((True, None, None), (done['settled'], done.get('value'), done.get('error')))
        else:
            self.assertEqual('no answer', done['value'])

    def versions(self):
        return {folder.name: (folder / 'version').read_text() for folder in self.app.iterdir() if folder.is_dir()}


class PythonEnvironmentMoveTests(EnvironmentCase):
    def test_missing_or_malformed_probe_results_retry_the_install(self):
        for answer in ('', 'a package message', '{"version":oops}', '{"version":"3.14"}',
                       '{"version":null,"works":{"torch":true}}', '{"version":"3.14","works":null}',
                       '{"version":"3.14","works":{"torch":"false"}}'):
            for check, message in ((self.confirm, 'could not be downloaded'), (self.activate, 'not complete')):
                with self.subTest(answer=answer, check=check.__name__):
                    self._reset_app_envs()
                    self.environment('.env-next', '3.14')
                    python = self.app / '.env-next' / 'bin' / 'python'
                    python.write_text(f"#!/bin/sh\nprintf '%s' {shlex.quote(answer)}\n")
                    done = check()
                    self.assertEqual(self.plan('.env-next', '3.12', again=True), done.get('value'), done)
                    self.assertIn(message, done['shown'])
                    self.assertEqual({}, self.versions())

    @hypothesis_profile.ACTIVE_SETTINGS
    @given(st.text(max_size=40), st.one_of(st.none(), st.integers(min_value=1, max_value=10)),
           st.sampled_from(('', '\n', '\r\n', '\npackage exited\n')))
    @example('3.1', None, '')
    @example('', 6, '')
    @example('', 6, '\r\n')
    @example('', 6, '\npackage exited\n')
    def test_truncated_final_answer_cannot_activate_an_environment(self, suffix, cut, ending):
        self._reset_app_envs()
        self.environment('.env-next', '3.14')
        python = self.app / '.env-next' / 'bin' / 'python'
        broken = '{"version": ' + json.dumps(suffix)[:-1]
        if cut is not None:
            broken = broken[:cut]
        python.write_text(python.read_text() + f"printf '%s' {shlex.quote(broken + ending)}\n")
        done = self.activate()
        self.assertEqual(self.plan('.env-next', '3.12', again=True), done.get('value'), done)
        self.assertIn('not complete', done['shown'])
        self.assertEqual({}, self.versions())

    def test_output_limit_invalidates_an_earlier_answer(self):
        script = self.root / 'python_environment.js'
        script.write_text(script.read_text().replace('maxBuffer: 16 * 1024 * 1024', 'maxBuffer: 1024'))
        self.environment('.env-next', '3.14')
        python = self.app / '.env-next' / 'bin' / 'python'
        python.write_text(python.read_text() + "printf '%2048s' x\n")
        done = self.activate()
        self.assertEqual(self.plan('.env-next', '3.12', again=True), done.get('value'), done)
        self.assertEqual({}, self.versions())

    def test_first_install_builds_aside_and_becomes_the_environment(self):
        self.assertEqual(self.plan('.env-next', fallback=True), self.select()['value'])
        self.environment('.env-next', '3.14')
        done = self.activate()
        self.assertEqual((self.plan('env'), ''), (done['value'], done['shown']))
        self.assertEqual({'env': '3.14'}, self.versions())

    def test_first_install_that_cannot_use_the_gpu_gets_the_older_pytorch(self):
        """An RTX 50 card is one case, if an older Pinokio does not name it."""
        self.environment('.env-next', '3.14', NO_GPU)
        chosen = self.activate()
        self.assertEqual(self.plan('.env-next', '3.12', again=True), chosen['value'])
        self.assertNotEqual(self.plan('env')['torch'], chosen['value']['torch'])
        for fact in ('could not use the GPU', 'tries once more, with Python 3.12'):
            self.assertIn(fact, chosen['shown'])
        self.assertEqual({}, self.versions())
        self.environment('.env-next', '3.12')
        self.assertEqual(self.plan('env', '3.12'), self.activate(python='3.12', fallback=False)['value'])
        self.assertEqual({'env': '3.12'}, self.versions())
        self.assertEqual(self.plan('env', '3.12'), self.select()['value'], 'the same download would fail again')

    def test_last_try_of_a_first_install_needs_only_pytorch(self):
        """The app shows what is missing better than an installation that stops."""
        self.environment('.env-next', '3.12', NO_GPU)
        self.assertEqual(self.plan('env', '3.12'), self.activate(python='3.12', fallback=False).get('value'))
        self.assertEqual({'env': '3.12'}, self.versions())

    def test_first_install_goes_on_without_llama_cpp(self):
        """It does not build on every computer, and the app works without it."""
        self.environment('.env-next', '3.14', dict(WORKING, llama_cpp=False))
        done = self.activate()
        self.assertEqual((self.plan('env'), ''), (done['value'], done['shown']))

    def test_first_install_without_the_new_python_tries_the_older_one_once(self):
        chosen = self.confirm()
        self.assertEqual(self.plan('.env-next', '3.12', again=True), chosen['value'])
        self.assertIn('Python 3.14 could not be downloaded', chosen['shown'])
        self.assertIn('run Install again', self.confirm(python='3.12', fallback=False)['error'])

    def test_test_version_of_python_is_not_the_real_one(self):
        """uv 0.8 offers a release candidate when it is asked for Python 3.14."""
        self.real_environment('.env-next', {'shutil': (
            'import sys, types\ndisk_usage = lambda path: types.SimpleNamespace(free=0)\n'
            "class Version(tuple): releaselevel = 'candidate'\nsys.version_info = Version((3, 14, 0))\n")})
        self.assertIn('Python 3.14 could not be downloaded', self.confirm()['shown'])
        self.assertFalse((self.app / '.env-next').exists())

    def test_older_environment_stays_in_use_until_the_new_one_is_complete(self):
        self.environment('env', '3.10')
        chosen = self.select()
        self.assertEqual(self.plan('.env-next', fallback=True), chosen['value'])
        self.assertEqual({'env': '3.10'}, self.versions())
        self.environment('.env-next', '3.14')
        done = self.activate()
        self.assertEqual({'env': '3.14', '.env-previous': '3.10'}, self.versions())
        for text in (done['log'], done['shown']):
            self.assertIn('now uses Python 3.14', text)
            self.assertIn('app/.env-previous', text)

    def test_the_user_reads_what_the_move_does_before_it_starts(self):
        self.environment('env', '3.10', size=10, free=100)
        chosen = self.select()
        for text in (chosen['log'], chosen['shown']):
            self.assertIn('from Python 3.10 to Python 3.14', text)
            self.assertIn('30 minutes', text)
            self.assertIn('stand still', text)
            self.assertIn('books', text)
        for fact in ('5 GB', '12 GB of free disk space', '100 GB are free', 'If the update stops'):
            self.assertIn(fact, chosen['log'])

    def test_preparer_environment_counts_because_the_same_update_renews_it(self):
        self.move_to_another_python()
        self.environment('env', '3.10')
        (self.app / 'env/bin/python').write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
        for folder, needed in ((self.app / 'env', 3), (self.root / 'preparer_env/lib', 5)):
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / 'weights', 'wb') as sparse:
                sparse.truncate(2 * 10**9)
            self.assertIn(f'needs {needed} GB of free disk space', self.select()['log'])

    def test_unfinished_environment_is_never_used_again(self):
        self.environment('env', '3.10')
        self.environment('.env-next', '3.14')
        self.assertEqual('.env-next', self.select()['value']['venv'])
        self.assertEqual({'env': '3.10'}, self.versions(), 'a package can be half copied')

    def test_new_environment_that_lost_something_is_refused(self):
        self.environment('env', '3.12')
        incomplete = 'is not complete. A download that stopped is the usual cause'
        for why, broken in (('could not use the GPU', NO_GPU),
                            ('could not use fastapi, the GPU', dict(WORKING, fastapi=False, **{'the GPU': False})),
                            (incomplete, {name: False for name in WORKING}), (incomplete, None)):
            with self.subTest(why=why, broken=broken):
                self.environment('.env-next', '3.14', broken)
                kept = self.activate()
                for text in (kept['log'], kept['shown']):
                    for fact in (why, 'keeps Python 3.12', 'Update again'):
                        self.assertIn(fact, text)
                self.assertEqual({'env': '3.12'}, self.versions())

    def test_each_main_package_the_app_and_the_gpu_count(self):
        self.real_environment('env', STUBS)
        app = self.app / 'app.py'
        works = app.read_text()
        for missing in (*STUBS, 'the app', 'the GPU'):
            with self.subTest(missing=missing):
                stubs = {name: source for name, source in STUBS.items() if name != missing}
                if missing == 'the GPU':
                    stubs['torch'] = OLD_CARD
                self.real_environment('.env-next', stubs)
                # The old environment starts the app, and the new one does not.
                app.write_text(works if missing != 'the app' else
                               "import sys\nif '.env-next' in str(sys.path): raise SystemExit('cannot import name')\n" + works)
                kept = self.activate()
                self.assertIn('is not complete' if missing == 'torch' else f'could not use {missing}. ', kept['shown'])
                self.assertFalse((self.app / '.env-next').exists())
                if missing == 'the app':
                    self.assertIn('cannot import name', kept['log'])
        self.real_environment('.env-next', STUBS)
        self.assertIn('now uses Python', self.activate()['shown'])

    def test_app_that_never_answers_is_stopped(self):
        script = self.root / 'python_environment.js'
        script.write_text(script.read_text().replace('time.monotonic() + 180', 'time.monotonic() + 1'))
        self.real_environment('env', STUBS)
        self.real_environment('.env-next', STUBS)
        (self.app / 'app.py').write_text(
            "import sys, time\nif '.env-next' in str(sys.path): time.sleep(20)\nprint('Uvicorn running on', flush=True)")
        self.assertIn('could not use the app. ', self.activate()['shown'])

    def test_check_of_the_app_touches_no_book_and_no_running_app(self):
        """The check starts the app of this folder, and the user's own can run at the same time."""
        self.real_environment('.env-next', STUBS)
        (self.app / 'app.py').write_text(
            "import os\nprint('data', os.listdir(os.environ['ALEXANDRIA_DATA_DIR']), 'at',"
            " os.environ['ALEXANDRIA_HOST'], os.environ['ALEXANDRIA_PORT'])")
        self.assertIn('data [] at 127.0.0.1 0', self.activate()['log'])

    def test_computer_without_a_gpu_has_none_to_lose(self):
        self.real_environment('.env-next', dict(STUBS, torch=NO_CARD))
        self.assertEqual('', self.activate(gpu='none')['shown'])
        self.real_environment('.env-next', dict(STUBS, torch=NO_CARD))
        self.assertIn('now uses Python', self.activate(gpu='none')['shown'])
        self.assertFalse((self.app / '.env-wait').exists())

    def test_first_install_with_a_driver_too_old_for_the_new_pytorch_gets_the_older_one(self):
        """PyTorch then reports no card at all, and Pinokio reports the card."""
        self.real_environment('.env-next', dict(STUBS, torch=NO_CARD))
        chosen = self.activate()
        self.assertEqual(self.plan('.env-next', '3.12', again=True), chosen['value'])
        self.assertIn('could not use the GPU', chosen['shown'])

    def test_stop_also_ends_the_scripts_that_the_installer_started(self):
        """Pinokio stops only the shells of install.js. A download that goes on writes into the next environment."""
        stop = run_node('console.log(JSON.stringify(require(process.argv[1]).on?.stop ?? {}))', str(ROOT / 'install.js'))
        children = {str(ROOT / step['params']['uri']) for step in get_install_steps() if step.get('method') == 'script.start'}
        self.assertEqual(('script.stop', children), (stop.get('method'), set(stop.get('params', {}).get('uri', []))))

    def test_card_that_calculates_wrong_does_not_count(self):
        self.real_environment('env', STUBS)
        self.real_environment('.env-next', dict(STUBS, torch=STUBS['torch'].replace('self.total *= factor', 'pass')))
        self.assertIn('could not use the GPU', self.activate()['shown'])

    def test_link_to_a_disk_that_is_gone_makes_way(self):
        (self.app / 'env').symlink_to(self.root / 'gone')
        self.environment('.env-next', '3.14')
        self.assertEqual(self.plan('env'), self.activate().get('value'))
        self.assertEqual({'env': '3.14'}, self.versions())

    def test_stopped_run_changes_nothing_and_never_goes_on(self):
        """Stop cannot end a method. Its answer would go on beside the next run, and a swap would hit a running app."""
        for why, stop, value in (
                ('Stop', 'delete local[installer]', None),
                ('Stop, then a new run', 'local[installer] = {}', 'no answer'),
                ('Stop, then a new run before its select()', 'delete local[installer]; running[installer] = true', 'no answer')):
            for method, new in (('select', ()), ('confirm', ('.env-next',)), ('activate', ('.env-next',))):
                with self.subTest(why=why, method=method):
                    self._reset_app_envs()
                    self.environment('env', '3.10')
                    for name in new:
                        self.environment(name, '3.14')
                    there = self.versions()
                    done = self.call(method, {'venv': '.env-next', 'python': '3.14', 'fallback': True},
                                     f'setImmediate(() => {{ {stop} }});')
                    self.assertEqual((value, None, there), (done.get('value'), done.get('error'), self.versions()))

    def test_error_of_a_stopped_run_does_not_end_the_next_one(self):
        """Pinokio shows an error on the page of the new run, and the page then stops that run."""
        for stop, value in (('local[installer] = {}', 'no answer'), ('delete local[installer]', None)):
            with self.subTest(stop=stop):
                self._reset_app_envs()
                self.environment('.env-next', '3.10')
                done = self.call('confirm', {'venv': '.env-next', 'python': '3.14', 'fallback': False},
                                 f'setImmediate(() => {{ {stop} }});')
                self.assertEqual(value, done.get('value', done.get('error')))
                # A step can also fail because of the Stop itself.
                done = self.call('select', before=f"api.stop = async () => {{ {stop}; throw new Error('in use'); }};")
                self.assertEqual(value, done.get('value', done.get('error')))

    def test_stop_in_a_check_ends_the_update_and_nothing_else(self):
        """The same three scripts as in Pinokio: update.js waits for install.js, and install.js for the check (#3894)."""
        model = """
const update = path.join(root, 'update.js'), waits = {};
const stop = async uri => { delete running[uri]; delete local[uri]; };
// Pinokio goes on after a step only if it counts the script as running. It does not see which run that is.
const start = async (script, steps) => {
  running[script] = true;
  for (const step of steps) {
    await step();
    if (!running[script]) { return; }
  }
  await stop(script);
};
const pause = name => new Promise(resolve => { waits[name] = resolve; });
let probed;
const inCheck = new Promise(resolve => { probed = resolve; });
onProbe = async callIndex => { if (callIndex === 1) { probed(); await pause('check'); } };
const steps = extra.steps = [];
const check = (name, caller) => async () => {
  await target[process.argv[2]]({params: JSON.parse(process.argv[3]), parent: {path: installer, caller}}, ondata, kernel);
  steps.push(name);
};
const settle = () => new Promise(resolve => setTimeout(resolve, 20));
const runDirect = async () => {
  start(update, [() => start(installer, [check('old check', update), async () => { steps.push('old install goes on'); }])]);
  await inCheck;
  %s
  extra.menu = Object.keys(running).map(uri => path.basename(uri));
};
"""
        cases = {
            'Stop on the page of the installer': (
                "await stop(installer); waits.check(); await settle();", ['old check'], []),
            'Stop on the page of the update': (
                "await stop(update); await stop(installer); waits.check(); await settle();", ['old check'], []),
            # The new run is at "uv cache clean" when the old check ends.
            'Stop, then Install again': (
                "await stop(installer); start(installer, [() => pause('new'), async () => { steps.push('new install'); }]);"
                "waits.check(); await settle(); extra.during = [...steps]; waits.new(); await settle();",
                ['new install'], ['update.js']),
            # The new run is at "git pull" when the old check ends.
            'Stop, then Update again': (
                "await stop(update); await stop(installer);"
                "start(update, [() => pause('new'), async () => { steps.push('new update'); }]);"
                "waits.check(); await settle(); extra.during = [...steps]; waits.new(); await settle();",
                ['new update'], []),
        }
        for why, (story, steps, menu) in cases.items():
            for method in ('select', 'confirm', 'activate'):
                with self.subTest(why=why, method=method):
                    self._reset_app_envs()
                    self.environment('env', '3.10')
                    self.environment('.env-next', '3.14')
                    done = self.call_race(method, {'venv': '.env-next', 'python': '3.14', 'fallback': True},
                                          setup=model % story, direct=True)
                    self.assertIsNone(done.get('error'))
                    self.assertEqual([], done['extra'].get('during', []))
                    self.assertEqual((steps, menu), (done['extra']['steps'], done['extra']['menu']))
                    self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())

    def test_stop_in_a_long_check_is_answered_at_once(self):
        """The menu shows only "Updating" until the answer, and a check can take ten minutes."""
        for method in ('select', 'confirm', 'activate'):
            with self.subTest(method=method):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                for name in ('env', '.env-next'):
                    (self.app / name / 'bin' / 'python').write_text('#!/bin/sh\nexec sleep 60\n')
                # call_race() waits 30 seconds for the end.
                done = self.call_race(method, {'venv': '.env-next', 'python': '3.14', 'fallback': True},
                                      setup='setTimeout(() => { delete local[installer]; }, 100);')
                self.assert_stopped(done, 'Stop')
                self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())

    # What Pinokio 8.4.1 does with a name of a script, and with a Stop on a page.
    PINOKIO = """
const home = path.dirname(root), app = path.basename(root), {resolve, isAbsolute} = PLATFORM;
api.filePath = (uri, cwd) => {
  if (uri.startsWith('http')) { return uri.includes('/known.git/') ? path.join(root, path.basename(uri)) : resolve(undefined); }
  return uri.startsWith('~/') ? resolve(home, uri.slice(2)) : isAbsolute(uri) ? uri : resolve(cwd, uri);
};
const start = key => { running[key] = true; };
const stop = key => {
  for (const name of [key, api.filePath(key.split('?')[0], root)]) { delete running[name]; delete local[name]; }
};
"""

    def pinokio(self, windows=False):
        return self.PINOKIO.replace('PLATFORM', 'path.win32' if windows else 'path') + (
            "kernel.platform = 'win32';" if windows else '')

    def test_stop_finds_the_caller_under_each_of_its_names(self):
        """A name that is not found lets the stopped update.js go on, and it then ends the new one (#3893)."""
        update = "path.join(root, 'update.js')"
        names = (
            # caller, the key that Pinokio uses
            ('its path', update, update),
            ('a session of terminal.ejs', "`~/${app}/update.js&session=abc`", None),
            ('a session of d.ejs', "`~/${app}/update.js?session=abc`", None),
            ('a path with a session', update + " + '?session=abc'", None),
            ('a path with a folder and a session', update + " + '?cwd=/home/abc&session=abc'", None),
            ('a folder of the user', "`~/${app}/update.js`", update),
            ('a web address', "'https://example.org/known.git/update.js'", update),
            ('an unknown web address', "'https://example.org/other.git/update.js'", None),
            ('a relative name', "'update.js'", update),
            ('a path of Windows', "'C:/pinokio/api/aa2/update.js'", "'C:\\\\pinokio\\\\api\\\\aa2\\\\update.js'"),
            ('a path of Windows in other letters', "'c:/Pinokio/API/aa2/Update.js'", "'C:\\\\pinokio\\\\api\\\\aa2\\\\update.js'"),
            ('a path of Windows that Pinokio keeps so', "'C:/pinokio/api/aa2/update.js'", None),
        )
        stories = (
            ('only the installer stops', '', 'Stop'),
            ('both stop', 'delete running[key]; delete local[key];', 'Stop'),
            # status() of Pinokio reads this entry as a script that does not run.
            ('both stop, and an entry stays', 'running[key] = false; delete local[key];', 'Stop'),
            ('both stop, then Update again', 'delete running[key]; delete local[key]; start(key);', 'a new run'),
            ('Update again beside it', "start(key.split(/[?&]/)[0] + '&session=other');", 'a new run'),
        )
        for name, caller, key in names:
            for why, story, expected in stories:
                with self.subTest(name=name, why=why):
                    self._reset_app_envs()
                    setup = self.pinokio('Windows' in name) + f"""
const caller = {caller}, key = {key or 'caller'};
start(key); start(installer);
api.stop = async () => {{ stop(installer); {story} }};
const runDirect = target => target.select({{params: {{environment: 'app'}}, parent: {{path: installer, caller}}}}, ondata, kernel);
"""
                    self.assert_stopped(self.call_race('select', setup=setup, direct=True), expected)

    def test_stop_on_a_page_with_a_session_ends_the_run(self):
        """Pinokio keeps the run under an id then, and Stop may not drop the object of install.js."""
        for name in ('&session=abc', '?session=abc'):
            for why, story in (('Stop', 'stop(id);'), ('Stop, then the same page again', 'stop(id); start(id);'),
                               ('Stop, then Install', 'stop(id); start(installer);'),
                               # Pinokio still counts the run of the page, and would go on with it.
                               ('Stop of install.js without the session', 'stop(installer);')):
                for method in ('select', 'confirm', 'activate'):
                    with self.subTest(name=name, why=why, method=method):
                        self._reset_app_envs()
                        self.environment('env', '3.10')
                        self.environment('.env-next', '3.14')
                        for folder in ('env', '.env-next'):
                            (self.app / folder / 'bin' / 'python').write_text('#!/bin/sh\nexec sleep 60\n')
                        setup = self.pinokio() + f"""
const id = `~/${{app}}/install.js{name}`;
start(id);
setTimeout(() => {{ {story} }}, 100);
const runDirect = target => target[process.argv[2]](
  {{params: JSON.parse(process.argv[3]), parent: {{id, path: installer}}}}, ondata, kernel);
"""
                        done = self.call_race(method, {'venv': '.env-next', 'python': '3.14', 'fallback': True},
                                              setup=setup, direct=True)
                        self.assert_stopped(done, why)
                        self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())

    def test_stop_of_a_session_between_the_two_renames_brings_the_old_environment_back(self):
        self.environment('env', '3.10')
        self.environment('.env-next', '3.14')
        setup = self.pinokio() + """
const id = `~/${app}/install.js&session=abc`, rename = fs.promises.rename;
start(id);
fs.promises.rename = async (from, to) => {
  if (from.endsWith('/env')) { stop(id); }
  return rename(from, to);
};
const runDirect = target => target.activate(
  {params: JSON.parse(process.argv[3]), parent: {id, path: installer}}, ondata, kernel);
"""
        done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup, direct=True)
        self.assert_stopped(done, 'Stop')
        self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())

    def test_install_after_a_stopped_session_gets_its_plan(self):
        """The object that the Stop left must not stop the next run."""
        self.environment('env', '3.10')
        setup = self.pinokio() + """
const id = `~/${app}/install.js&session=abc`;
const runDirect = async target => {
  const select = parent => target.select({params: {environment: 'app'}, parent}, ondata, kernel);
  start(id);
  extra.first = await select({id, path: installer});
  stop(id);
  extra.left = Boolean(local[installer]);
  start(installer);
  return select({path: installer});
};
"""
        done = self.call_race('select', setup=setup, direct=True)
        self.assertTrue(done['extra']['left'])
        self.assertEqual([self.plan('.env-next', fallback=True)] * 2, [done['extra']['first'], done.get('value')])

    def test_update_that_ends_beside_a_session_does_not_hold_it(self):
        """The object of the path then belongs to the other run."""
        setup = self.pinokio() + """
const caller = `~/${app}/update.js&session=abc`, update = path.join(root, 'update.js');
start(update); local[update] = {}; start(caller); start(installer);
api.stop = async () => { stop(installer); stop(update); };
const runDirect = target => target.select({params: {environment: 'app'}, parent: {path: installer, caller}}, ondata, kernel);
"""
        self.assert_stopped(self.call_race('select', setup=setup, direct=True), 'Stop')

    def test_update_that_stopped_before_a_method_is_not_the_caller_any_more(self):
        """install.js can go on after a Stop of update.js. Its answer must not reach the next Update (#3893)."""
        for name in ('', '&session=abc', '?session=abc'):
            for method in ('select', 'activate'):
                for why, before, during, expected in (
                    ('Update still runs', '', '', 'Stop'),
                    ('Update stops', 'stop(caller);', '', 'Stop'),
                    ('Update stops, and starts again in the method', 'stop(caller);', 'start(caller);', 'a new run'),
                    ('Update stops and starts again', 'stop(caller); start(caller);', '', 'a new run'),
                    ('the same, and the Stop of install.js came between two steps',
                     'stop(caller); stop(installer); start(caller); stop(other); start(other);', '', 'a new run'),
                ):
                    with self.subTest(name=name, method=method, why=why):
                        self._reset_app_envs()
                        self.environment('env', '3.10')
                        self.environment('.env-next', '3.14')
                        # As in Pinokio, install.js starts after the script that starts it. "other" is another app.
                        setup = self.pinokio() + f"""
const caller = {f"`~/${{app}}/update.js{name}`" if name else "path.join(root, 'update.js')"};
const parent = {{path: installer, caller}}, other = path.join(root.toUpperCase(), 'update.js');
start(other); start(caller); start(installer);
const runDirect = async target => {{
  if (process.argv[2] === 'activate') {{ await target.select({{params: {{environment: 'app'}}, parent}}, ondata, kernel); }}
  {before}
  api.stop = async () => {{ stop(installer); {during} }};
  return target[process.argv[2]]({{params: JSON.parse(process.argv[3]), parent}}, ondata, kernel);
}};
"""
                        done = self.call_race(method, {'venv': '.env-next', 'python': '3.14', 'fallback': True},
                                              setup=setup, direct=True)
                        self.assert_stopped(done, expected)

    def _reset_app_envs(self):
        for entry in list(self.app.iterdir()):
            if entry.name == 'app.py':
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()

    def test_stopped_select_does_not_delete_or_alter_next_runs_folders(self):
        """Stop during any await in select() never deletes, renames, or notifies over a newer run (#4034)."""
        create_run2_next = (
            "fs.mkdirSync(path.join(appDir, '.env-next'), {recursive: true});"
            "fs.writeFileSync(path.join(appDir, '.env-next', 'version'), '3.14');"
            "fs.writeFileSync(path.join(appDir, '.env-next', 'marker.txt'), 'run2');"
        )
        for why, stop in (('Stop', 'delete local[installer];'), ('Stop, then a new run', 'local[installer] = {};')):
            # (a) Stop during stop_children() after torch.js.
            with self.subTest(case='stop_children', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = f'''
const origStop = api.stop;
api.stop = async arg => {{
  await origStop(arg);
  if (arg.params.uri.endsWith('torch.js')) {{ {stop} }}
}};
'''
                done = self.call_race('select', setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual(['torch.js'], self.stopped)
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                self.assertEqual('', done['shown'])

            # (b) Stop during initial get_current() while a newer run creates app/.env-next.
            with self.subTest(case='get_current', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-previous', '3.9')
                setup = f'''
onProbe = async () => {{
  {stop}
  {create_run2_next}
}};
'''
                done = self.call_race('select', setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual({'env': '3.10', '.env-next': '3.14', '.env-previous': '3.9'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                self.assertEqual('', done['shown'])
                self.assertEqual('', done['log'])

            # (c) Stop during initial get_current() on the previous->live recovery path.
            with self.subTest(case='recovery_get_current', why=why):
                self._reset_app_envs()
                self.environment('env', '3.14', dict(WORKING, torch=False))
                self.environment('.env-previous', '3.10')
                setup = f'''
onProbe = async () => {{
  {stop}
  {create_run2_next}
}};
'''
                done = self.call_race('select', setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual({'env': '3.14', '.env-previous': '3.10', '.env-next': '3.14'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                self.assertEqual('', done['shown'])

            # (d) Stop during remove_folder(live) on the recovery path (both success and failure).
            for rm_fails in (False, True):
                with self.subTest(case='recovery_remove_live', rm_fails=rm_fails, why=why):
                    self._reset_app_envs()
                    self.environment('env', '3.14', dict(WORKING, torch=False))
                    self.environment('.env-previous', '3.10')
                    setup = f'''
const origRm = fs.promises.rm;
fs.promises.rm = async (target, opts) => {{
  if (target.endsWith('/env')) {{
    {stop}
    {create_run2_next}
    {'throw new Error("locked");' if rm_fails else 'return origRm(target, opts);'}
  }}
  return origRm(target, opts);
}};
'''
                    done = self.call_race('select', setup=setup)
                    self.assert_stopped(done, why)
                    self.assertEqual('3.10', (self.app / '.env-previous' / 'version').read_text())
                    self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                    self.assertEqual('', done['shown'])
                    self.assertNotIn('Could not remove', done['log'])

            # (e) Stop during rename_folder(previous, live) retry sleep on the recovery path.
            with self.subTest(case='recovery_rename_retry', why=why):
                self._reset_app_envs()
                self.environment('env', '3.14', dict(WORKING, torch=False))
                self.environment('.env-previous', '3.10')
                setup = RESTART + f'''
const origRename = fs.promises.rename;
let tries = 0;
fs.promises.rename = async (from, to) => {{
  tries += 1;
  extra.renameTries = tries;
  if (tries === 1) {{
    {stop}
    {create_run2_next}
    throw new Error('in use');
  }}
  return origRename(from, to);
}};
'''
                done = self.call_race('select', setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual(1, done['extra'].get('renameTries'))
                self.assertEqual('3.10', (self.app / '.env-previous' / 'version').read_text())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())

            # (f) Stop during the second get_current() after previous->live recovery.
            with self.subTest(case='recovery_second_get_current', why=why):
                self._reset_app_envs()
                self.environment('env', '3.14', dict(WORKING, torch=False))
                self.environment('.env-previous', '3.10')
                setup = f'''
onProbe = async callIndex => {{
  if (callIndex === 2) {{
    {stop}
    {create_run2_next}
  }}
}};
'''
                done = self.call_race('select', setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                self.assertEqual('', done['shown'])

            # (g) Stop during remove_folder(next) must not remove .env-previous or notify.
            for live_version in ('3.10', '3.14'):
                with self.subTest(case='remove_next', live_version=live_version, why=why):
                    self._reset_app_envs()
                    self.environment('env', live_version)
                    self.environment('.env-next', '3.14')
                    self.environment('.env-previous', '3.9')
                    setup = f'''
const origRm = fs.promises.rm;
fs.promises.rm = async (target, opts) => {{
  if (target.endsWith('/.env-next')) {{
    {stop}
  }}
  return origRm(target, opts);
}};
'''
                    done = self.call_race('select', setup=setup)
                    self.assert_stopped(done, why)
                    self.assertEqual({'env': live_version, '.env-previous': '3.9'}, self.versions())
                    self.assertEqual('', done['shown'])

            # (h) Stop during remove_folder(previous) must not notify.
            with self.subTest(case='remove_previous', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-previous', '3.9')
                setup = f'''
const origRm = fs.promises.rm;
fs.promises.rm = async (target, opts) => {{
  if (target.endsWith('/.env-previous')) {{
    {stop}
  }}
  return origRm(target, opts);
}};
'''
                done = self.call_race('select', setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual('', done['shown'])

            # (i) Synchronous Stop inside ondata before fs.promises.rm leaves .env-next intact.
            with self.subTest(case='sync_stop_in_ondata_before_rm', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = f'''
const runDirect = (target, k, cb) => target.select({{params: {{environment: 'app'}}}}, (part, type) => {{
  if (part && part.raw && part.raw.includes('Removing app/.env-next')) {{
    {stop}
  }}
  return cb(part, type);
}}, k);
'''
                done = self.call_race('select', setup=setup, direct=True)
                self.assert_stopped(done, why)
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())

            # (j) Dropping kernel.memory.local during await stops cleanly without throwing.
            if why == 'Stop':
                with self.subTest(case='memory_local_dropped'):
                    self._reset_app_envs()
                    self.environment('env', '3.10')
                    self.environment('.env-next', '3.14')
                    (self.app / '.env-next' / 'marker.txt').write_text('run2')
                    setup = '''
const origStop = api.stop;
api.stop = async arg => {
  await origStop(arg);
  delete kernel.memory.local;
};
'''
                    done = self.call_race('select', setup=setup)
                    self.assert_stopped(done, why)
                    self.assertIsNone(done.get('error'))
                    self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())

    def test_stopped_confirm_and_give_up_do_not_delete_next_runs_folder(self):
        """Stop during confirm() or give_up() never deletes a newer run's .env-next or notifies (#4034)."""
        for why, stop in (('Stop', 'delete local[installer];'), ('Stop, then a new run', 'local[installer] = {};')):
            # (a) Stop during confirm()'s get_state() when .env-next fails confirmation and would call give_up().
            with self.subTest(case='confirm_get_state', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.10')
                setup = f'''
onProbe = async () => {{
  {stop}
  fs.writeFileSync(path.join(appDir, '.env-next', 'marker.txt'), 'run2');
}};
'''
                done = self.call_race('confirm', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual({'env': '3.10', '.env-next': '3.10'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                self.assertEqual('', done['shown'])
                self.assertEqual('', done['log'])

            # (b) Direct give_up() called with a run that is already over never removes .env-next.
            with self.subTest(case='give_up_already_over', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = f'''
const run1 = {{}};
local[installer] = run1;
{stop}
const place = {{
  folder: appDir, live: path.join(appDir, 'env'), next: path.join(appDir, '.env-next'),
  previous: path.join(appDir, '.env-previous'), wait: path.join(appDir, '.env-wait'),
  renewed: [], user: 'the app', button: 'Install', failed: ''
}};
const plan = {{venv: '.env-next', python: '3.14', torch: 'x', fallback: true, again: false}};
const runDirect = (target, k, cb) => target.give_up(place, plan, 'Bad. ', 'Retry.', cb, k, false, run1);
'''
                done = self.call_race('give_up', setup=setup, direct=True)
                self.assertTrue(done['settled'])
                self.assertIsNone(done.get('value'))
                self.assertEqual(0, done['extra'].get('probeCalls', 0))
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                self.assertEqual('', done['shown'])
                self.assertEqual('', done['log'])

            # (c) Direct give_up() stopped during remove_folder(next) skips get_current() and notify.
            with self.subTest(case='give_up_remove_next', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                setup = f'''
const origRm = fs.promises.rm;
fs.promises.rm = async (target, opts) => {{
  {stop}
  return origRm(target, opts);
}};
const place = {{
  folder: appDir, live: path.join(appDir, 'env'), next: path.join(appDir, '.env-next'),
  previous: path.join(appDir, '.env-previous'), wait: path.join(appDir, '.env-wait'),
  renewed: [], user: 'the app', button: 'Install', failed: ''
}};
const plan = {{venv: '.env-next', python: '3.14', torch: 'x', fallback: true, again: false}};
const runDirect = (target, k, cb) => target.give_up(place, plan, 'Bad. ', 'Retry.', cb, k, false);
'''
                done = self.call_race('give_up', setup=setup, direct=True)
                self.assertTrue(done['settled'])
                self.assertIsNone(done.get('value'))
                self.assertEqual(0, done['extra'].get('probeCalls', 0))
                self.assertEqual('', done['shown'])

            # (d) Direct give_up() stopped during get_current() emits no notify and returns nothing.
            with self.subTest(case='give_up_get_current', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                setup = f'''
onProbe = async () => {{
  {stop}
}};
const place = {{
  folder: appDir, live: path.join(appDir, 'env'), next: path.join(appDir, '.env-next'),
  previous: path.join(appDir, '.env-previous'), wait: path.join(appDir, '.env-wait'),
  renewed: [], user: 'the app', button: 'Install', failed: ''
}};
const plan = {{venv: '.env-next', python: '3.14', torch: 'x', fallback: false, again: false}};
const runDirect = (target, k, cb) => target.give_up(place, plan, 'Bad. ', 'Retry.', cb, k, false);
'''
                done = self.call_race('give_up', setup=setup, direct=True)
                self.assertTrue(done['settled'])
                self.assertIsNone(done.get('value'))
                self.assertIsNone(done.get('error'))
                self.assertEqual('', done['shown'])

    def test_stopped_activate_and_replace_live_do_not_alter_next_runs_folders(self):
        """Stop during any await in activate() or replace_live() never alters a newer run's folders."""
        for why, stop in (('Stop', 'delete local[installer];'), ('Stop, then a new run', 'local[installer] = {};')):
            # (a) Stop during stop_children() in activate().
            with self.subTest(case='stop_children', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                setup = f'''
const origStop = api.stop;
api.stop = async arg => {{
  await origStop(arg);
  if (arg.params.uri.endsWith('torch.js')) {{ {stop} }}
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual(['torch.js'], self.stopped)
                self.assertEqual(0, done['extra'].get('probeCalls', 0))
                self.assertEqual('', done['log'])
                self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())

            # (b) Stop during get_capabilities(live) must not probe next.
            with self.subTest(case='capabilities_live', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                setup = f'''
onProbe = async callIndex => {{
  if (callIndex === 1) {{ {stop} }}
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual(1, done['extra'].get('probeCalls'))
                self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())

            # (b2) Stop during get_capabilities(next) suppresses trailing probe log output.
            with self.subTest(case='capabilities_next_no_trailing_log', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                setup = f'''
onProbe = async callIndex => {{
  if (callIndex === 2) {{ {stop} }}
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertNotIn('a package printed this', done['log'])
                self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())

            # (c) Stop during replace_live() when live is missing (during fs.promises.rm(live)).
            with self.subTest(case='replace_live_no_live_rm', why=why):
                self._reset_app_envs()
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = f'''
const origRm = fs.promises.rm;
fs.promises.rm = async (target, opts) => {{
  if (target.endsWith('/env')) {{ {stop} }}
  return origRm(target, opts);
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual({'.env-next': '3.14'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())

            # (c2) Stop during rename_folder(next, live) retry sleep when live is missing must not retry attempt 2.
            with self.subTest(case='replace_live_no_live_rename_sleep', why=why):
                self._reset_app_envs()
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = f'''
global.setTimeout = fn => {{ {stop} setImmediate(fn); }};
const origRename = fs.promises.rename;
fs.promises.rename = async (from, to) => {{
  extra.renameTries = (extra.renameTries || 0) + 1;
  if (extra.renameTries === 1) {{ throw new Error('in use'); }}
  return origRename(from, to);
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual(1, done['extra'].get('renameTries'))
                self.assertEqual({'.env-next': '3.14'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())

            # (d) Stop during replace_live() remove_folder(previous) (both success and failure).
            for rm_fails in (False, True):
                with self.subTest(case='replace_live_remove_previous', rm_fails=rm_fails, why=why):
                    self._reset_app_envs()
                    self.environment('env', '3.10')
                    self.environment('.env-previous', '3.9')
                    self.environment('.env-next', '3.14')
                    (self.app / '.env-next' / 'marker.txt').write_text('run2')
                    setup = f'''
const origRm = fs.promises.rm;
fs.promises.rm = async (target, opts) => {{
  if (target.endsWith('/.env-previous')) {{
    {stop}
    {'throw new Error("locked");' if rm_fails else 'return origRm(target, opts);'}
  }}
  return origRm(target, opts);
}};
'''
                    done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                    self.assert_stopped(done, why)
                    self.assertEqual('3.10', (self.app / 'env' / 'version').read_text())
                    self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                    self.assertEqual('', done['shown'])
                    self.assertNotIn('Could not remove', done['log'])

            # (e) Stop during replace_live() rename_folder(live, previous) fails immediately without sleeping or retrying.
            with self.subTest(case='replace_live_rename_live_retry', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = f'''
global.setTimeout = fn => {{ extra.sleepCalls = (extra.sleepCalls || 0) + 1; setImmediate(fn); }};
const origRename = fs.promises.rename;
let tries = 0;
fs.promises.rename = async (from, to) => {{
  tries += 1;
  extra.renameTries = tries;
  if (tries === 1) {{
    {stop}
    throw new Error('in use');
  }}
  return origRename(from, to);
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual(1, done['extra'].get('renameTries'))
                self.assertEqual(0, done['extra'].get('sleepCalls', 0))
                self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())

            # (e2) Stop during replace_live() rename_folder(live, previous) 500ms sleep must not retry attempt 2.
            with self.subTest(case='replace_live_rename_live_sleep', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = f'''
global.setTimeout = fn => {{ {stop} setImmediate(fn); }};
const origRename = fs.promises.rename;
fs.promises.rename = async (from, to) => {{
  extra.renameTries = (extra.renameTries || 0) + 1;
  if (extra.renameTries === 1) {{ throw new Error('in use'); }}
  return origRename(from, to);
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual(1, done['extra'].get('renameTries'))
                self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())

            # Stop alone puts the old environment back, or the app does not start. A newer run does that itself.
            old = 'env' if why == 'Stop' else '.env-previous'
            # (f) Stop during replace_live() rename_folder(live, previous) syscall must not rename next->live.
            with self.subTest(case='replace_live_between_renames', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = f'''
const origRename = fs.promises.rename;
fs.promises.rename = async (from, to) => {{
  if (from.endsWith('/env')) {{ {stop} }}
  return origRename(from, to);
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual({old: '3.10', '.env-next': '3.14'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                self.assertEqual('', done['shown'])

            # (g) Stop during replace_live() rename_folder(next, live) retry must not call give_up().
            with self.subTest(case='replace_live_rename_next_retry', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = RESTART + f'''
const origRename = fs.promises.rename;
fs.promises.rename = async (from, to) => {{
  if (from.endsWith('/.env-next')) {{
    extra.nextRenameTries = (extra.nextRenameTries || 0) + 1;
    {stop}
    throw new Error('in use');
  }}
  return origRename(from, to);
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual(1, done['extra'].get('nextRenameTries'))
                self.assertEqual({old: '3.10', '.env-next': '3.14'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                self.assertEqual('', done['shown'])

            # (h) Stop during replace_live() rename_folder(next, live) success must not clear .env-wait or notify.
            with self.subTest(case='replace_live_after_swap', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.12')
                (self.app / '.env-wait').write_text('3.14 12345')
                setup = f'''
const origRename = fs.promises.rename;
fs.promises.rename = async (from, to) => {{
  if (from.endsWith('/.env-next')) {{ {stop} }}
  return origRename(from, to);
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.12', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual('3.14 12345', (self.app / '.env-wait').read_text())
                self.assertEqual('', done['shown'])

            # (i) Stop during replace_live() rollback rename_folder(previous, live) retry: only a newer run ends the retries.
            with self.subTest(case='replace_live_rollback_retry', why=why):
                self._reset_app_envs()
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = RESTART + f'''
const origRename = fs.promises.rename;
fs.promises.rename = async (from, to) => {{
  if (from.endsWith('/.env-next')) {{ throw new Error('in use'); }}
  if (from.endsWith('/.env-previous')) {{
    extra.rollbackTries = (extra.rollbackTries || 0) + 1;
    if (extra.rollbackTries === 1) {{ {stop} }}
    if (extra.rollbackTries < 3) {{ throw new Error('in use'); }}
  }}
  return origRename(from, to);
}};
'''
                done = self.call_race('activate', {'venv': '.env-next', 'python': '3.14', 'fallback': True}, setup=setup)
                self.assert_stopped(done, why)
                self.assertEqual(3 if why == 'Stop' else 1, done['extra'].get('rollbackTries'))
                self.assertEqual({old: '3.10', '.env-next': '3.14'}, self.versions())
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())
                self.assertEqual('', done['shown'])

            # (j) Direct replace_live() with missing live suppresses rm errors after Stop.
            with self.subTest(case='direct_replace_live_missing_live_rm_error', why=why):
                self._reset_app_envs()
                self.environment('.env-next', '3.14')
                (self.app / '.env-next' / 'marker.txt').write_text('run2')
                setup = f'''
const run1 = {{}};
local[installer] = run1;
fs.promises.rm = async () => {{ {stop} throw new Error('EACCES'); }};
const place = {{
  folder: appDir, live: path.join(appDir, 'env'), next: path.join(appDir, '.env-next'),
  previous: path.join(appDir, '.env-previous'), wait: path.join(appDir, '.env-wait'),
  renewed: [], user: 'the app', button: 'Install', failed: ''
}};
const runDirect = (target, k, cb) => target.replace_live(place, cb, run1, k);
'''
                done = self.call_race('replace_live', setup=setup, direct=True)
                self.assertTrue(done['settled'])
                self.assertIsNone(done.get('value'))
                self.assertIsNone(done.get('error'))
                self.assertEqual('run2', (self.app / '.env-next' / 'marker.txt').read_text())

        # (k) Live probe and program_starts() server terminate when Stop occurs mid-probe.
        with self.subTest(case='live_probe_and_program_starts_killed_on_stop'):
            self._reset_app_envs()
            self.real_environment('.env-next', dict(STUBS, torch=NO_CARD))
            pid_file = self.root / 'app.pid'
            tmp_pid = self.root / 'app.pid.tmp'
            (self.app / 'app.py').write_text(
                f'import os, subprocess, time\nhelper = subprocess.Popen(["sleep", "20"])\nwith open({str(tmp_pid)!r}, "w") as f:\n'
                '    print(os.getpid(), os.environ["PROBE_PID"], helper.pid, os.getppid(), file=f)\n'
                f'os.replace({str(tmp_pid)!r}, {str(pid_file)!r})\n'
                'time.sleep(20)\n'
                'print("Uvicorn running on", flush=True)\n'
            )
            script = '''
const fs = require('fs');
const path = require('path');
const root = process.argv[1];
const pidFile = process.argv[2];
const installer = path.join(root, 'install.js');
const local = {};
const PE = require(path.join(root, 'python_environment.js'));
const kernel = {platform: 'linux', gpu: 'none', arch: 'x64', api: {stop: async () => {}}, memory: {local}};
let settled = false;
new PE().activate({params: {environment: 'app', venv: '.env-next', python: '3.14', fallback: true}}, () => {}, kernel)
  .then(() => { settled = true; }, () => { settled = true; });
const alive = pid => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; } };
const deadline = Date.now() + 10000;
const timer = setInterval(() => {
  if (fs.existsSync(pidFile)) {
    clearInterval(timer);
    const [appPid, probePid, helperPid, ownerPid] = fs.readFileSync(pidFile, 'utf8').trim().split(/\\s+/).map(Number);
    local[installer] = {};
    const checkDeadline = Date.now() + 3000;
    const check = setInterval(() => {
      const appAlive = alive(appPid) || alive(helperPid) || alive(ownerPid);
      const probeAlive = alive(probePid);
      if ((!appAlive && !probeAlive) || Date.now() > checkDeadline) {
        clearInterval(check);
        if (appAlive) { for (const pid of [appPid, helperPid, ownerPid]) { try { process.kill(pid, 'SIGKILL'); } catch (_) {} } }
        if (probeAlive) { try { process.kill(probePid, 'SIGKILL'); } catch (_) {} }
        console.log(JSON.stringify({settled, appAliveAfterStop: appAlive, probeAliveAfterStop: probeAlive}));
        process.exit(0);
      }
    }, 50);
  } else if (Date.now() > deadline) {
    clearInterval(timer);
    console.log(JSON.stringify({error: 'app.py did not start'}));
    process.exit(1);
  }
}, 25);
'''
            proc = subprocess.run(['node', '-e', script, str(self.root), str(pid_file)],
                                  capture_output=True, text=True, timeout=20, check=True)
            out = json.loads(proc.stdout.strip())
            self.assertFalse(out['settled'])
            self.assertFalse(out['appAliveAfterStop'])
            self.assertFalse(out['probeAliveAfterStop'])

    def test_finished_check_is_no_longer_watched(self):
        """A watcher that stays would end another program later, if that program got the same process number."""
        self.environment('env', '3.10')
        done = self.call_race('select', setup='''
const open = new Set(), start = global.setInterval, end = global.clearInterval;
global.setInterval = (...args) => { const timer = start(...args); open.add(timer); extra.started = true; return timer; };
global.clearInterval = timer => { open.delete(timer); extra.open = open.size; end(timer); };
''')
        self.assertEqual(self.plan('.env-next', fallback=True), done['value'])
        self.assertEqual((True, 0), (done['extra']['started'], done['extra'].get('open')))

    def test_stop_on_windows_ends_the_app_that_the_check_started(self):
        """Windows ends only the process itself. An app that stays keeps the folder in use, and the next update fails."""
        self.real_environment('.env-next', dict(STUBS, torch=NO_CARD))
        folder = self.app / '.env-next'
        (folder / 'Scripts').mkdir()
        (folder / 'Scripts' / 'python.exe').symlink_to(folder / 'bin' / 'python')
        started, ended = self.root / 'started', self.root / 'ended'
        (self.app / 'app.py').write_text(
            f'import os, time\nopen({str(started)!r} + ".part", "w").write(os.environ["PROBE_PID"])\n'
            f'os.replace({str(started)!r} + ".part", {str(started)!r})\ntime.sleep(20)')
        tools = self.root / 'tools'
        tools.mkdir()
        (tools / 'taskkill').write_text(
            '#!/bin/sh\nfor child in $(pgrep -P "$2"); do\n'
            '  kill -9 $(pgrep -P "$child") "$child" 2>/dev/null || true\ndone\nkill -9 "$2"\n'
            f'echo "$@" > {shlex.quote(str(ended) + ".part")}\n'
            f'mv {shlex.quote(str(ended) + ".part")} {shlex.quote(str(ended))}\n')
        (tools / 'taskkill').chmod(0o755)
        script = '''
const [root, started, ended] = process.argv.slice(1), fs = require('fs'), local = {};
Object.defineProperty(process, 'platform', {value: 'win32'});
const kill = require('child_process').ChildProcess.prototype.kill, killed = [];
require('child_process').ChildProcess.prototype.kill = function (signal) { killed.push(signal); return kill.call(this, 'SIGKILL'); };
const kernel = {platform: 'win32', gpu: 'none', arch: 'x64', api: {stop: async () => {}}, memory: {local}};
new (require(root + '/python_environment.js'))().activate(
  {params: {environment: 'app', venv: '.env-next', python: '3.14', fallback: true}}, () => {}, kernel);
const end = Date.now() + 10000;
const timer = setInterval(() => {
  if (fs.existsSync(started)) { delete local[root + '/install.js']; }
  if (fs.existsSync(ended) || Date.now() > end) { clearInterval(timer); console.log(JSON.stringify(killed)); }
}, 25);
'''
        done = subprocess.run(['node', '-e', script, str(self.root), str(started), str(ended)], capture_output=True, text=True,
                              timeout=20, check=True, env=dict(os.environ, PATH=f"{tools}{os.pathsep}{os.environ['PATH']}"))
        self.assertEqual([], json.loads(done.stdout))
        self.assertEqual(f'/pid {started.read_text()} /T /F', ended.read_text().strip())

    def test_two_overlapping_select_runs_leave_second_runs_next_folder_intact(self):
        """End-to-end two-run interleaving: stopped run 1 resumes after run 2 creates .env-next and leaves it intact."""
        self.environment('env', '3.10')
        report = self.root / 'two-run-report.json'
        script = '''
const fs = require('fs');
const path = require('path');
const cp = require('child_process');
const util = require('util');
const root = process.argv[1];
const appDir = path.join(root, 'app');
const installer = path.join(root, 'install.js');
const origExecCustom = cp.execFile[util.promisify.custom];
let probeCalls = 0;
let releaseRun1;
const run1Gate = new Promise(resolve => { releaseRun1 = resolve; });
const wrappedExec = function(...args) { return origExecCustom(...args); };
wrappedExec[util.promisify.custom] = async (...args) => {
  probeCalls += 1;
  const callIndex = probeCalls;
  const result = await origExecCustom(...args);
  if (callIndex === 1) { await run1Gate; }
  return result;
};
cp.execFile = wrappedExec;
const Environment = require(path.join(root, 'python_environment.js'));
const local = {};
const api = {stop: async () => {}};
const kernel = {platform: 'linux', gpu: 'nvidia', arch: 'x64', api, memory: {local}};
const run1Logs = [], run2Logs = [];
let run1Settled = false;
const env = new Environment();
const p1 = env.select({params: {environment: 'app'}}, (d, t) => run1Logs.push({t, d}), kernel)
  .then(() => { run1Settled = true; }, () => { run1Settled = true; });
(async () => {
  while (probeCalls < 1) { await new Promise(r => setImmediate(r)); }
  // User clicks Stop, then starts Run 2.
  delete local[installer];
  local[installer] = {};
  const plan2 = await env.select({params: {environment: 'app'}}, (d, t) => run2Logs.push({t, d}), kernel);
  // Run 2 creates app/.env-next (Python 3.14).
  fs.mkdirSync(path.join(appDir, '.env-next', 'bin'), {recursive: true});
  fs.writeFileSync(path.join(appDir, '.env-next', 'version'), '3.14');
  fs.writeFileSync(path.join(appDir, '.env-next', 'marker.txt'), 'run2');
  const stub = fs.readFileSync(path.join(appDir, 'env', 'bin', 'python'), 'utf8').replaceAll('3.10', '3.14');
  fs.writeFileSync(path.join(appDir, '.env-next', 'bin', 'python'), stub, {mode: 0o755});
  // Now Run 1's blocked get_current() finishes.
  releaseRun1();
  await new Promise(r => setTimeout(r, 50));
  const markerBeforeActivate = fs.existsSync(path.join(appDir, '.env-next', 'marker.txt'))
    ? fs.readFileSync(path.join(appDir, '.env-next', 'marker.txt'), 'utf8') : null;
  const confirmed2 = await env.confirm({params: {environment: 'app', venv: plan2.venv, python: plan2.python, fallback: plan2.fallback}},
    (d, t) => run2Logs.push({t, d}), kernel);
  const activated2 = await env.activate({params: {environment: 'app', venv: confirmed2.venv, python: confirmed2.python, fallback: confirmed2.fallback}},
    (d, t) => run2Logs.push({t, d}), kernel);
  fs.writeFileSync(process.argv[2], JSON.stringify({
    run1Settled,
    run1Logs,
    plan2,
    confirmed2,
    activated2,
    markerBeforeActivate,
    liveMarker: fs.existsSync(path.join(appDir, 'env', 'marker.txt'))
      ? fs.readFileSync(path.join(appDir, 'env', 'marker.txt'), 'utf8') : null
  }));
})();
'''
        subprocess.run(['node', '-e', script, str(self.root), str(report)],
                       capture_output=True, text=True, timeout=30, check=True)
        out = json.loads(report.read_text(encoding='utf-8'))
        self.assertFalse(out['run1Settled'])
        self.assertEqual([], out['run1Logs'])
        self.assertEqual(self.plan('.env-next', fallback=True), out['plan2'])
        self.assertEqual('run2', out['markerBeforeActivate'])
        self.assertEqual(self.plan('env'), out['activated2'])
        self.assertEqual('run2', out['liveMarker'])
        self.assertEqual({'env': '3.14', '.env-previous': '3.10'}, self.versions())

    def test_failed_child_script_can_run_again(self):
        """Pinokio 8.4 counts a script as running after an error in it, and then skips it."""
        for why, run in (('left by an earlier install', self.select), ('left by this one', self.activate),
                         ('preparer_env needs torch.js too', lambda: self.activate(venv='env'))):
            with self.subTest(why=why):
                run()
                self.assertEqual(['torch.js', 'llama_cpp.js'], self.stopped)

    def test_package_that_crashes_the_old_python_does_not_let_an_empty_environment_in(self):
        """A crash must not read as an environment that could do nothing."""
        for why, package, source in (
                ('crash while loading', 'llama_cpp', 'import os; os._exit(132)'),
                ('crash at exit', 'torch', STUBS['torch'] + 'import atexit, os; atexit.register(os._exit, 139)\n'),
                ('text at exit', 'speechbrain', 'import atexit; atexit.register(print, "goodbye")')):
            with self.subTest(why=why):
                self.real_environment('env', dict(STUBS, **{package: source}))
                self.real_environment('.env-next', {})
                self.assertIn('is not complete', self.activate()['shown'])
                self.assertEqual({'app.py', 'env'}, {folder.name for folder in self.app.iterdir()})
                shutil.rmtree(self.app / 'env')

    def test_crash_of_one_package_does_not_hide_what_the_old_environment_could_not_do(self):
        """The new environment has the same limit, so the move goes on."""
        for why, package, source in (('crash while loading', 'llama_cpp', 'import os; os._exit(132)'),
                                     ('text at exit', 'speechbrain', 'import atexit; atexit.register(print, "goodbye")')):
            with self.subTest(why=why):
                self.real_environment('env', dict(STUBS, torch=OLD_CARD, **{package: source}))
                self.real_environment('.env-next', dict(STUBS, torch=OLD_CARD))
                self.assertIn('now uses Python', self.activate()['shown'])
                shutil.rmtree(self.app / 'env')

    def test_move_that_lost_something_waits_before_it_downloads_again(self):
        self.environment('env', '3.12')
        for stopped in (None, dict(WORKING, fastapi=False), dict(WORKING, fastapi=False, **{'the GPU': False})):
            self.environment('.env-next', '3.14', stopped)
            self.assertNotIn('30 days', self.activate()['shown'], 'a stopped download can work the next time')
            self.assertEqual('.env-next', self.select()['value']['venv'])
        self.environment('.env-next', '3.14', NO_GPU)
        shown = self.activate()['shown']
        wait = self.app / '.env-wait'
        for fact in ('could not use the GPU', '30 days', 'app/.env-wait'):
            self.assertIn(fact, shown)
        chosen = self.select()
        self.assertEqual(self.plan('env', '3.12'), chosen['value'])
        for fact in ('keeps Python 3.12', '30 days', 'app/.env-wait'):
            self.assertIn(fact, chosen['shown'])
        os.utime(wait, (time.time() - 31 * 86400,) * 2)
        self.assertEqual('.env-next', self.select()['value']['venv'])
        self.environment('.env-next', '3.14', None)
        self.assertNotIn('30 days', self.activate()['shown'], 'the wait is over, and a stopped download starts no other one')

    def test_unsupported_python_gets_the_older_set_if_the_newer_one_cannot_use_the_card(self):
        """Without it, a card that PyTorch 2.14 does not support keeps its owner on Python 3.10."""
        for version, lacking in (('3.10', NO_GPU), ('3.11', dict(WORKING, llama_cpp=False)), ('3.9', NO_GPU),
                                 ('3.12 candidate', NO_GPU)):
            with self.subTest(version=version):
                self.environment('env', version)
                self.environment('.env-next', '3.14', lacking)
                chosen = self.activate()
                self.assertEqual(self.plan('.env-next', '3.12', fallback=True, again=True), chosen['value'])
                for text in (chosen['log'], chosen['shown']):
                    self.assertIn('The update tries once more, with Python 3.12 for the app.', text)
                    self.assertNotIn('keeps', text)
                self.assertEqual({'env': version}, self.versions())
                self.environment('.env-next', '3.12')
                self.assertEqual(self.plan('.env-next', '3.12', fallback=True), self.confirm(python='3.12')['value'])
                done = self.activate(python='3.12')
                self.assertEqual(self.plan('env', '3.12'), done['value'])
                self.assertIn('The app now uses Python 3.12', done['shown'])
                self.assertEqual({'env': '3.12', '.env-previous': version}, self.versions())
                later = self.select()
                self.assertEqual(self.plan('env', '3.12'), later['value'])
                self.assertIn('The last move to Python 3.14 did not work, so the update tries again in 30 days', later['shown'])
                for name in ('env', '.env-previous'):
                    shutil.rmtree(self.app / name, ignore_errors=True)
                (self.app / '.env-wait').unlink()

    def test_try_with_the_older_set_that_fails_keeps_the_environment_and_says_when_it_goes_on(self):
        self.environment('env', '3.10')
        for why, broken in (('could not use the GPU', NO_GPU), ('is not complete', dict(WORKING, torch=False)),
                            ('could not use fastapi', dict(WORKING, fastapi=False)), ('could not be downloaded', None)):
            with self.subTest(why=why):
                self.environment('.env-next', '3.14', NO_GPU)
                self.assertTrue(self.activate()['value']['again'])
                self.environment('.env-next', '3.12', broken)
                kept = (self.activate if broken else self.confirm)(python='3.12')
                self.assertEqual(self.plan('env', '3.10'), kept['value'])
                for fact in (why, 'keeps Python 3.10 and works as before', 'Update again'):
                    self.assertIn(fact, kept['shown'])
                self.assertEqual({'env': '3.10'}, self.versions())
                # Only a finished 3.12 that cannot use the card has to wait.
                waits = why == 'could not use the GPU'
                self.assertEqual(waits, 'tries again in 30 days' in kept['shown'] and 'delete the file app/.env-wait' in kept['shown'])
                self.assertEqual(not waits, 'Each update tries Python 3.12 again and can download PyTorch again. To keep Python 3.10 '
                                 'for 30 days, create an empty file named app/.env-wait.' in kept['shown'])
                self.assertEqual(self.plan('env', '3.10') if waits else self.plan('.env-next', '3.12', fallback=True), self.select()['value'])

    def test_stop_in_the_second_try_costs_no_wait_and_no_other_download_of_the_newer_set(self):
        self.environment('env', '3.10')
        self.environment('.env-next', '3.14', NO_GPU)
        self.assertTrue(self.activate()['value']['again'])
        self.environment('.env-next', '3.12', None)
        later = self.select()
        self.assertEqual(self.plan('.env-next', '3.12', fallback=True), later['value'])
        self.assertIn('moves the app from Python 3.10 to Python 3.12', later['shown'])
        self.assertEqual({'env': '3.10'}, self.versions(), 'half an environment is never used')
        wait = self.app / '.env-wait'
        failed = wait.read_text()
        self.environment('.env-next', '3.12')
        self.assertEqual(self.plan('env', '3.12'), self.activate(python='3.12')['value'])
        shutil.rmtree(self.app / 'env')
        (self.app / '.env-previous').rename(self.app / 'env')
        self.assertEqual(self.plan('env', '3.10'), self.select()['value'], 'the user went back to the old Python')
        wait.write_text(failed)
        os.utime(wait, (time.time() - 31 * 86400,) * 2)
        self.assertEqual(self.plan('.env-next', '3.14', fallback=True), self.select()['value'], 'the newer set gets its next try')

    def test_wait_file_of_the_user_keeps_the_old_python(self):
        """An empty one is in the README. The others are what a user, a tool or a damaged disk can make of it."""
        self.environment('env', '3.10')
        wait = self.app / '.env-wait'

        def touch(minutes):
            self.environment('.env-next', '3.14', NO_GPU)
            self.assertTrue(self.activate()['value']['again'])
            self.assertEqual(self.plan('.env-next', '3.12', fallback=True), self.select()['value'], 'nobody touched the file')
            python, made = wait.read_text().split()
            wait.write_text(f'{python} {int(made) - minutes * 60000}')
        for why, make in (('empty', wait.touch), ('touched a minute later', lambda: touch(1)),
                          ('older than its text', lambda: touch(-1)), ('text', lambda: wait.write_text('ECHO is on.')),
                          ('a version only', lambda: wait.write_text('3.14')), ('damaged', lambda: wait.write_bytes(b'\xff\xfe\0\0')),
                          ('cannot be read', wait.mkdir)):
            with self.subTest(why=why):
                make()
                kept = self.select()
                self.assertEqual(self.plan('env', '3.10'), kept.get('value'))
                self.assertIn('tries again in 30 days', kept['shown'])
                if why != 'cannot be read':
                    wait.unlink()

    def test_older_set_is_no_help_for_these(self):
        fits = {'size': 10, 'free': 12}
        for why, version, lacking, disk in (
                ('a supported Python stays', '3.12', NO_GPU, fits), ('a supported Python stays', '3.13', NO_GPU, fits),
                ('a download may have stopped', '3.10', dict(NO_GPU, fastapi=False), fits),
                ('no room for it', '3.10', NO_GPU, {'size': 10, 'free': 11})):
            with self.subTest(why=why, version=version):
                self.environment('env', version, **disk)
                self.environment('.env-next', '3.14', lacking)
                kept = self.activate()
                self.assertEqual(self.plan('env', version), kept['value'])
                self.assertIn(f'keeps Python {version}', kept['shown'])
                self.assertEqual(why == 'no room for it', 'Python 3.12 may work, but it needs 12 GB of free disk space' in kept['shown'])
                shutil.rmtree(self.app / 'env')
        self.environment('env', '3.10', **fits)
        self.environment('.env-next', '3.14', NO_GPU)
        self.assertTrue(self.activate()['value']['again'], 'exactly enough disk space is enough')
        self.environment('.env-next', '3.14', NO_GPU)
        locked = "fs.promises.rm = async () => { throw new Error('in use') };"
        self.assertEqual(self.plan('env', '3.10'), self.activate(locked)['value'], 'the next try needs the same folder')

    def test_what_the_old_environment_could_not_do_does_not_stop_the_move(self):
        lacking = dict(WORKING, llama_cpp=False)
        self.environment('env', '3.10', lacking)
        self.environment('.env-next', '3.14', lacking)
        self.assertIn('now uses Python 3.14', self.activate()['shown'])

    def test_leftover_that_cannot_go_keeps_the_old_environment(self):
        for name, version in (('env', '3.10'), ('.env-previous', '3.9'), ('.env-next', '3.14')):
            self.environment(name, version)
        shown = self.activate("fs.promises.rm = async () => { throw new Error('locked') };")['shown']
        self.assertIn('keeps Python 3.10', shown)
        self.assertIn('app/.env-previous is in use', shown)
        self.assertEqual('3.10', self.versions()['env'])

    def test_new_environment_that_was_never_made_is_refused(self):
        self.environment('env', '3.10')
        self.assertIn('keeps Python 3.10', self.activate()['shown'])
        self.assertEqual({'env': '3.10'}, self.versions())

    def test_new_environment_may_repair_a_broken_one(self):
        self.environment('env', '3.10', None)
        self.assertEqual(self.plan('.env-next', fallback=True), self.select()['value'])
        self.environment('.env-next', '3.14')
        self.assertEqual(self.plan('env'), self.activate()['value'])
        self.assertEqual({'env': '3.14', '.env-previous': '3.10'}, self.versions())

    def test_broken_environment_is_not_replaced_by_another_broken_one(self):
        self.environment('env', '3.10', None)
        for broken in (None, dict(WORKING, torch=False)):
            with self.subTest(broken=broken):
                self.environment('.env-next', '3.14', broken)
                self.assertTrue(self.activate()['value']['again'])
                self.environment('.env-next', '3.12', broken)
                self.assertIn('is not complete', self.activate(python='3.12', fallback=False)['error'])
                self.assertEqual({'env': '3.10'}, self.versions())

    def test_environment_without_pytorch_gets_no_packages_before_the_move(self):
        self.environment('env', '3.10', dict(WORKING, torch=False))
        self.assertEqual(self.plan('.env-next', fallback=True), self.select()['value'])

    def test_stop_between_the_two_renames_brings_the_old_environment_back(self):
        self.environment('.env-previous', '3.10')
        self.environment('.env-next', '3.14')
        self.assertEqual('.env-next', self.select()['value']['venv'])
        self.assertEqual({'env': '3.10'}, self.versions())

    def test_empty_environment_that_pinokio_made_does_not_cost_the_old_one(self):
        """Pinokio makes a missing app/env when the app starts after such a stop."""
        for version in ('3.10', '3.14'):
            with self.subTest(version=version):
                self.environment('env', version, dict(WORKING, torch=False))
                self.environment('.env-previous', '3.10')
                self.assertEqual(self.plan('.env-next', fallback=True), self.select()['value'])
                self.assertEqual({'env': '3.10'}, self.versions())
                shutil.rmtree(self.app / 'env')

    def test_old_leftover_that_cannot_go_costs_no_download(self):
        self.environment('env', '3.10')
        self.environment('.env-previous', '3.9')
        chosen = self.select("fs.promises.rm = async () => { throw new Error('in use') };")
        self.assertEqual(self.plan('env', '3.10'), chosen['value'])
        self.assertIn('delete the folder app/.env-previous', chosen['shown'])

    def test_free_space_is_that_of_the_app_disk(self):
        """app/env can be a link to another disk. The new environment is not made there."""
        elsewhere = self.root / 'other-disk'
        self.real_environment('env', {'torch': '', 'shutil': (
            'import types\n'
            f'disk_usage = lambda path: types.SimpleNamespace(free=77e9 if path == {str(self.app)!r} else 0)\n')})
        (self.app / 'env').rename(elsewhere)
        python = elsewhere / 'bin' / 'python'
        python.write_text(python.read_text().replace(str(self.app / 'env'), str(elsewhere)))
        (self.app / 'env').symlink_to(elsewhere)
        self.move_to_another_python()
        self.assertIn('77 GB are free', self.select()['log'])

    def test_failed_rename_brings_the_old_environment_back(self):
        for refused in ('env', '.env-next'):
            with self.subTest(refused=refused):
                self.environment('env', '3.10')
                self.environment('.env-next', '3.14')
                refuse = RESTART + '''
const rename = fs.promises.rename;
fs.promises.rename = async (from, to) => { if (from.endsWith('/%s')) { throw new Error('in use') } await rename(from, to) };
''' % refused
                shown = self.activate(refuse)['shown']
                self.assertIn('keeps Python 3.10', shown)
                self.assertIn('in use', shown)
                self.assertEqual({'env': '3.10'}, self.versions())
                shutil.rmtree(self.app / 'env')

    def test_old_environment_that_cannot_come_back_stops_the_install(self):
        """The next step would make an empty app/env, and the menu would offer Start."""
        self.environment('env', '3.10')
        self.environment('.env-next', '3.14')
        stuck = RESTART + '''
const rename = fs.promises.rename;
fs.promises.rename = async (from, to) => { if (to.endsWith('/env')) { throw new Error('in use') } await rename(from, to) };
'''
        self.assertIn('in use', self.activate(stuck)['error'])
        self.assertEqual({'.env-previous': '3.10', '.env-next': '3.14'}, self.versions())
        self.assertTrue(self.select()['value']['fallback'])
        self.assertEqual({'env': '3.10'}, self.versions())

    def test_menu_offers_to_finish_a_move_that_stopped_between_its_two_renames(self):
        """The folders that activate() really leaves, not a copy of their names (#4229)."""
        self.environment('env', '3.10')
        self.environment('.env-next', '3.14')
        self.assertIn('in use', self.activate(RESTART + '''
const rename = fs.promises.rename;
fs.promises.rename = async (from, to) => { if (to.endsWith('/env')) { throw new Error('in use') } await rename(from, to) };
''')['error'])
        shutil.copyfile(ROOT / 'pinokio.js', self.root / 'pinokio.js')
        menu = json.loads(subprocess.run(['node', '-e', '''
const path = require('path'), root = process.argv[1];
const info = {exists: name => require('fs').existsSync(path.join(root, name)), running: () => false, local: () => null};
require(path.join(root, 'pinokio.js')).menu({}, info).then(menu => console.log(JSON.stringify(menu)));
''', str(self.root)], capture_output=True, text=True, timeout=30, check=True).stdout)
        self.assertEqual([('Finish the Python update', 'install.js', True)],
                         [(item['text'], item['href'], item['default']) for item in menu])
        # What the label promises: install.js starts with the old environment back in its place.
        self.assertEqual('.env-next', self.select()['value']['venv'])
        self.assertEqual({'env': '3.10'}, self.versions())

    def test_short_lock_on_a_folder_does_not_stop_the_move(self):
        self.environment('env', '3.10')
        self.environment('.env-next', '3.14')
        locked = RESTART + '''
const rename = fs.promises.rename;
let tries = 0;
fs.promises.rename = async (from, to) => { if (tries++ < 3) { throw new Error('in use') } await rename(from, to) };
'''
        self.assertIn('now uses Python 3.14', self.activate(locked)['shown'])
        self.assertEqual({'env': '3.14', '.env-previous': '3.10'}, self.versions())

    def test_full_disk_updates_the_old_environment_in_place(self):
        self.environment('env', '3.10', size=10, free=11)
        self.environment('.env-next', '3.14')
        chosen = self.select()
        self.assertEqual(self.plan('env', '3.10'), chosen['value'])
        for text in (chosen['log'], chosen['shown']):
            for fact in ('keeps Python 3.10', '12 GB', '11 GB', 'free disk space', 'Update again'):
                self.assertIn(fact, text)
        self.assertEqual({'env': '3.10'}, self.versions())
        self.assertEqual({'value': chosen['value'], 'log': '', 'shown': ''}, self.activate('', 'env', '3.10', False))
        self.assertEqual({'env': '3.10'}, self.versions())

    def test_exactly_enough_disk_space_is_enough(self):
        self.environment('env', '3.10', size=10, free=12)
        self.assertEqual('.env-next', self.select()['value']['venv'])

    def test_current_environment_is_updated_in_place_and_leftovers_go(self):
        self.environment('env', '3.14', free=0)
        self.environment('.env-previous', '3.10')
        self.environment('.env-next', '3.14')
        self.assertEqual(self.plan('env'), self.select()['value'])
        self.assertEqual({'env': '3.14'}, self.versions())

    def test_locked_leftovers_do_not_stop_an_update(self):
        self.environment('env', '3.14')
        self.environment('.env-previous', '3.10')
        locked = "fs.promises.rm = async () => { throw new Error('in use') };"
        chosen = self.select(locked)
        self.assertEqual(self.plan('env'), chosen['value'])
        self.assertIn('app/.env-previous', chosen['log'])

    def test_locked_unfinished_environment_keeps_the_current_one(self):
        self.environment('env', '3.10')
        self.environment('.env-next', '3.14')
        locked = "fs.promises.rm = async () => { throw new Error('in use') };"
        chosen = self.select(locked)
        self.assertEqual(self.plan('env', '3.10'), chosen['value'])
        self.assertIn('app/.env-next', chosen['shown'])
        (self.app / 'env').rename(self.root / 'elsewhere')
        self.assertIn('app/.env-next', self.select(locked)['error'])

    def test_python_that_did_not_arrive_leaves_the_update_to_the_old_environment(self):
        self.environment('env', '3.10')
        for broken in (False, True):
            with self.subTest(broken=broken):
                if broken:
                    self.environment('.env-next', '3.14', None)
                kept = self.confirm()
                self.assertEqual(self.plan('env', '3.10'), kept['value'])
                for text in (kept['log'], kept['shown']):
                    for fact in ('keeps Python 3.10', 'could not be downloaded', 'internet connection', 'Update again'):
                        self.assertIn(fact, text)
                self.assertEqual({'env': '3.10'}, self.versions())

    def test_python_that_arrived_goes_on_with_the_move(self):
        self.environment('env', '3.10')
        self.assertEqual({'value': self.plan('env', '3.10'), 'log': '', 'shown': ''},
                         self.confirm('env', '3.10', False))
        self.environment('.env-next', '3.14')
        self.assertEqual({'value': self.plan('.env-next', fallback=True), 'log': '', 'shown': ''}, self.confirm())
        self.assertEqual({'env': '3.10', '.env-next': '3.14'}, self.versions())

    def test_failed_step_is_final_only_without_another_way(self):
        steps = get_install_steps()
        select = [step.get('method') for step in steps].index('select')
        chosen, again, refresh, create, confirm, confirmed, _, torch, packages = steps[select + 1:select + 10]
        # The old environment gets the packages of the new code before the long part begins.
        self.assertEqual("{{local.venv !== 'env' && exists('app/env')}}", refresh['when'])
        self.assertEqual('env', refresh['params']['venv'])
        self.assertEqual('{{local.venv}}', packages['params']['venv'])
        # Without the constraint, a package can replace PyTorch with one that does not fit the GPU.
        self.assertEqual({'UV_CONSTRAINT': 'torch-constraints.txt', 'PIP_CONSTRAINT': 'torch-constraints.txt'}, packages['params']['env'])
        self.assertEqual({'uri': 'torch.js', 'params': {'path': 'app', 'venv': '{{local.venv}}', 'torch': '{{local.torch}}'}},
                         torch['params'])
        for key in ('path', 'env', 'message'):
            self.assertEqual(refresh['params'][key], packages['params'][key])
        self.assertEqual([('/error:/i', False), ('/errno /i', False)],
                         [(event['event'], event['break']) for event in refresh['params']['on']])
        for step in (create, packages):
            self.assertEqual([('/error:/i', '{{!local.fallback}}'), ('/errno /i', '{{!local.fallback}}')],
                             [(event['event'], event['break']) for event in step['params']['on']])

    def test_installer_follows_each_answer_and_goes_back_if_asked(self):
        steps = get_install_steps()
        answers = ('venv', 'python', 'torch', 'fallback', 'again')
        self.assertEqual(set(answers), set(self.plan('env')))
        self.assertEqual(['make-app-environment', 'make-preparer-environment'], [step['id'] for step in steps if 'id' in step])
        asked = [index for index, step in enumerate(steps) if step.get('uri') == 'python_environment.js']
        self.assertEqual([(environment, method) for environment in ('app', 'preparer') for method in ('select', 'confirm', 'activate')],
                         [(steps[index]['params']['environment'], steps[index]['method']) for index in asked])
        for index in asked:
            step, answer, back = steps[index:index + 3]
            environment, method = step['params'].pop('environment'), step['method']
            with self.subTest(environment=environment, method=method):
                # Pinokio passes nothing on from a step that it skips, so the steps after it must not run either.
                only = {} if environment == 'app' else {'when': '{{%s}}' % AMD}
                again = ' && '.join([AMD] * bool(only) + ['local.again'])
                self.assertEqual(only.get('when'), step.get('when'))
                self.assertEqual({name: '{{local.%s}}' % name for name in ('venv', 'python', 'fallback')} if method != 'select'
                                 else {'python': '{{local.python}}'} if only else {}, step['params'])
                self.assertEqual({**only, 'method': 'local.set', 'params': {name: '{{input.%s}}' % name for name in answers}}, answer)
                self.assertEqual({'when': '{{%s}}' % again, 'method': 'jump', 'params': {'id': f'make-{environment}-environment'}}, back)

    def test_installer_builds_in_the_selected_folder_and_then_activates_it(self):
        steps = get_install_steps()
        methods = [step.get('method') for step in steps]
        make = [step.get('id') for step in steps].index('make-app-environment')
        confirm, activate = methods.index('confirm'), methods.index('activate')
        create = steps[make]
        self.assertEqual("{{!exists('app/' + local.venv)}}", create['when'])
        self.assertEqual('uv venv --python {{local.python}} --relocatable {{local.venv}}', create['params']['message'])
        # Pinokio's cache button deletes the folder where uv keeps a Python by default,
        # and an upgrade of the system can delete the Python of the system.
        self.assertEqual({'UV_PYTHON_INSTALL_DIR': '../.python', 'UV_PYTHON_PREFERENCE': 'only-managed'},
                         create['params']['env'])
        self.assertEqual(make + 1, confirm)
        self.assertEqual(3, activate - confirm - 3)
        for step in steps[confirm + 3:activate]:
            params = step['params'].get('params', step['params'])
            self.assertEqual(('app', '{{local.venv}}'), (params['path'], params['venv']))

    def test_each_computer_has_its_row(self):
        for name, computers in COMPUTERS.items():
            for computer in computers:
                with self.subTest(computer=computer):
                    self.assertEqual(name, get_computer(*computer)['name'])

    def test_amd_card_gets_the_pytorch_that_was_tested_on_one(self):
        row = get_computer(*COMPUTERS['Linux with an AMD card'][0])
        rocm = ('uv pip install torch=={1} torchaudio=={2} --index-url https://download.pytorch.org/whl/{0}'
                ' --force-reinstall --no-deps && uv pip install triton-rocm=={3}'
                ' --index-url https://download.pytorch.org/whl/{0}')
        self.assertEqual({'python': '3.14', 'torch': rocm.format('rocm7.2', '2.14.1', '2.11.0', '3.8.0'),
                          'older': rocm.format('rocm7.0', '2.10.0', '2.10.0', '3.6.0')},
                         {name: row[name] for name in ('python', 'torch', 'older')})

    def test_every_computer_gets_pytorch_parts_that_belong_together(self):
        """uv installs parts that do not load together without an error (#3736)."""
        for name, (computer, *_) in COMPUTERS.items():
            row = get_computer(*computer)
            for python, command in ((row['python'], row['torch']), ('3.12', row['older'])):
                with self.subTest(name=name, python=python):
                    parts = dict(re.findall(r' ([a-z-]+)==(\S+)', command))
                    torchvision, torchaudio, triton, newest = PYTORCH[parts.pop('torch')]
                    self.assertEqual(torchaudio, parts.pop('torchaudio'))
                    self.assertLessEqual(int(python.split('.')[1]), newest)
                    # The PyTorch for AMD cards has no torchvision, and an own triton.
                    self.assertEqual({'triton-rocm': triton} if row['name'] == 'Linux with an AMD card'
                                     else {'torchvision': torchvision}, parts)
                    self.assertEqual(1, len(set(re.findall(r'--index-url (\S+)', command))))

    def test_each_readme_names_the_download_of_the_table(self):
        sizes = {name: get_computer(*computers[0])['gigabytes'] for name, computers in COMPUTERS.items()}
        amd = sizes.pop('Linux with an AMD card')
        for file in ('README.md', 'README_ES.md', 'README_JA.md', 'README_CN.md'):
            with self.subTest(file=file):
                line, = re.findall(r'(?m)^- .*\d GB.*`preparer_env`.*$', (ROOT / file).read_text(encoding='utf-8'))
                self.assertEqual([str(max(sizes.values())), str(amd)], re.findall(r'(\d+) GB', line))

    def test_rows_with_a_gpu_need_one(self):
        self.assertEqual({'Linux with an AMD card', 'NVIDIA RTX 50 card', 'NVIDIA card'},
                         {name for name, computers in COMPUTERS.items() if get_computer(*computers[0]).get('gpu')})

    def test_nvidia_card_gets_the_cuda_that_supports_it(self):
        """CUDA 12.6 has no support for the RTX 50, and CUDA 13.0 none for the GTX 10."""
        for name, cuda in (('NVIDIA RTX 50 card', 'cu130'), ('NVIDIA card', 'cu126')):
            for computer in COMPUTERS[name]:
                self.assertIn(f'/whl/{cuda} ', get_computer(*computer)['torch'])

    def test_torch_script_installs_what_the_table_says_and_nothing_else(self):
        step, = run_node('console.log(JSON.stringify(require(process.argv[1]).run))', str(ROOT / 'torch.js'))
        self.assertEqual({'method': 'shell.run', 'params': {'venv': '{{args.venv}}', 'path': '{{args.path}}',
                                                            'message': '{{args.torch}}'}}, step)

    def test_docker_image_leaves_out_what_a_move_makes(self):
        """They are large, and the image makes its own environment."""
        self.assertLessEqual({'app/env/', 'app/.env-next/', 'app/.env-previous/', '.python/',
                              'preparer_env/', '.preparer_env-next/', '.preparer_env-previous/'},
                             set((ROOT / '.dockerignore').read_text().splitlines()))

    def test_each_python_gets_one_version_of_each_package(self):
        """2.2.6 of numpy and 3.8.14 of spaCy have no build for Python 3.14; librosa 1.1.0 needs Python 3.13 and numpy 2.3+."""
        for minor, numpy, spacy, audioop, pillow, librosa_v in (
                (10, '2.2.6', '3.8.14', [], '12.3.0', '0.11.0'),
                (12, '2.2.6', '3.8.14', [], '13.0.0', '0.11.0'),
                (13, '2.3.5', '3.8.14', ['0.2.2'], '13.0.0', '1.1.0'),
                (14, '2.3.5', '3.8.16', ['0.2.2'], '13.0.0', '1.1.0')):
            for file, others in (('app/requirements.txt', ([spacy], [pillow], audioop)), ('requirements-preparer.txt', ([], [], []))):
                with self.subTest(python=minor, file=file):
                    pins = re.findall(r'(?m)^([\w-]+)==([^\s;]+)(?:; python_version (<|>=) "3\.(\d+)")?$', (ROOT / file).read_text())
                    found = {name: [] for name, *_ in pins}
                    for name, version, side, limit in pins:
                        if not side or (minor < int(limit)) == (side == '<'):
                            found[name].append(version)
                    self.assertEqual(([numpy], [librosa_v], *others),
                                     (found['numpy'], found['librosa'], found.get('spacy', []), found.get('Pillow', []), found.pop('audioop-lts', [])))
                    self.assertEqual([], [name for name, versions in found.items() if len(versions) != 1])

    def test_packages_wait_for_pytorch(self):
        """Without PyTorch, the packages would install one that does not fit the GPU."""
        for environment, constraints, installed in (
                ('app', 'torch-constraints.txt', ['uv pip uninstall google-genai gradio orjson', 'uv pip install --reinstall-package selectolax -r requirements.txt',
                                                  'uv pip install --no-deps qwen-tts==0.1.1']),
                # One command: a second one can replace the numpy of the first (pytorch-metric-learning wants a newer one).
                ('preparer', '../preparer_env/torch-constraints.txt',
                 ['uv pip install -r ../requirements-preparer.txt -r ../requirements-diarization.txt'])):
            with self.subTest(environment=environment):
                self.check_packages_wait_for_pytorch(environment, constraints, installed)

    def check_packages_wait_for_pytorch(self, environment, constraints, installed):
        shutil.rmtree(self.root / 'site', ignore_errors=True)
        shutil.rmtree(self.root / 'bin', ignore_errors=True)
        (self.root / 'preparer_env').mkdir(exist_ok=True)
        steps = get_install_steps()
        make = [step.get('id') for step in steps].index(f'make-{environment}-environment')
        packages = next(step['params'] for step in steps[make:]
                        if step.get('params', {}).get('venv') == '{{local.venv}}' and 'on' in step['params'])
        command = packages['message'].replace('{{local.venv}}', '../preparer_env')
        for name in ('UV_CONSTRAINT', 'PIP_CONSTRAINT'):
            self.assertEqual(constraints, packages['env'][name].replace('{{local.venv}}', '../preparer_env'))
        self.assertNotRegex(command, '(?i)error:', 'Pinokio reads the echoed command as well')
        torch = self.root / 'site' / 'torch-9.9.dist-info'
        tools = self.root / 'bin'
        tools.mkdir()
        # -S hides the packages of the Python that runs this test.
        for name, body in (('uv', 'echo "uv $*" >> "$CALLS"'), ('python', f"""case "$1" in
  -c) exec {shlex.quote(sys.executable)} -S "$@";;
  *) echo "python $*" >> "$CALLS";;
esac""")):
            (tools / name).write_text(f'#!/bin/sh\n{body}\n')
            (tools / name).chmod(0o755)
        calls = self.root / 'calls'
        calls.write_text('')

        def run():
            return subprocess.run(['bash', '-c', command], cwd=self.app, capture_output=True, text=True, timeout=60,
                                  env=dict(os.environ, PYTHONPATH=str(torch.parent), CALLS=str(calls),
                                           PATH=f'{tools}{os.pathsep}{os.environ["PATH"]}'))
        missing = run()
        self.assertNotEqual(0, missing.returncode)
        self.assertRegex(missing.stderr, '(?i)error: ')
        self.assertEqual('', calls.read_text())
        torch.mkdir(parents=True)
        (torch / 'METADATA').write_text('Metadata-Version: 2.1\nName: torch\nVersion: 9.9\n')
        self.assertEqual(0, run().returncode)
        self.assertEqual('torch==9.9\n', (self.app / constraints).read_text())
        self.assertEqual([*installed, 'python ../tools/prepare_librosa_cache.py'], calls.read_text().splitlines())


class PreparerEnvironmentMoveTests(EnvironmentCase):
    """preparer_env moves like app/env and after it. Only its names, its packages and its program differ."""
    environment_name = 'preparer'
    working = dict.fromkeys((*PREPARER_STUBS, 'the Preparer', 'the GPU'), True)
    LIVE, NEXT, PREVIOUS = '../preparer_env', '../.preparer_env-next', '../.preparer_env-previous'

    def setUp(self):
        super().setUp()
        program = 'alexandria_preparer_rocm_compatible.py'
        self.assertIn('argparse.ArgumentParser(', (ROOT / program).read_text(encoding='utf-8'), 'it prints "usage:"')
        (self.root / program).write_text(
            "import sys\nassert sys.argv[1:] == ['--help']\nprint('usage: preparer')")
        self.environment('env', '3.14')

    def select(self, python='3.14', before=''):
        return self.call('select', {'python': python}, before)

    def activate(self, before='', venv=NEXT, python='3.14', fallback=True, gpu='nvidia'):
        return super().activate(before, venv, python, fallback, gpu)

    def confirm(self, venv=NEXT, python='3.14', fallback=True):
        return super().confirm(venv, python, fallback)

    def versions(self):
        """The environments of the Preparer. The one of the app never changes."""
        self.assertEqual({'env': '3.14'}, super().versions())
        return {folder.name: (folder / 'version').read_text() 
                for folder in self.root.iterdir() if folder.is_dir() and 'preparer_env' in folder.name}

    def test_new_installation_gets_the_python_of_the_app(self):
        self.assertEqual(self.plan(self.NEXT, fallback=True), self.select()['value'])
        self.environment(self.NEXT, '3.14')
        self.assertEqual({'value': self.plan(self.LIVE), 'shown': ''},
                         {name: value for name, value in self.activate().items() if name != 'log'})
        self.assertEqual({'preparer_env': '3.14'}, self.versions())

    def test_update_moves_the_old_one_and_keeps_it_until_the_next_update(self):
        self.environment(self.LIVE, '3.10')
        chosen = self.select()
        self.assertEqual(self.plan(self.NEXT, fallback=True), chosen['value'])
        for text in (chosen['log'], chosen['shown']):
            for fact in ('moves the Preparer from Python 3.10 to Python 3.14', 'up to 1 GB'):
                self.assertIn(fact, text)
        self.assertEqual({'preparer_env': '3.10'}, self.versions())
        self.environment(self.NEXT, '3.14')
        self.assertEqual({'value': self.plan(self.NEXT, fallback=True), 'log': '', 'shown': ''}, self.confirm())
        done = self.activate()
        self.assertEqual(self.plan(self.LIVE), done['value'])
        for fact in ('The Preparer now uses Python 3.14', ' in .preparer_env-previous until the next update'):
            self.assertIn(fact, done['shown'])
        self.assertEqual({'preparer_env': '3.14', '.preparer_env-previous': '3.10'}, self.versions())
        self.assertEqual({'value': self.plan(self.LIVE), 'log': 'Removing .preparer_env-previous...\r\n', 'shown': ''}, self.select())
        self.assertEqual({'preparer_env': '3.14'}, self.versions())

    def test_preparer_never_gets_another_python_than_the_app(self):
        """Its PyTorch would then be one more download, and the app has just refused the newer one."""
        self.assertEqual(self.plan(self.NEXT, '3.12'), self.select('3.12')['value'], 'the app got the second try')
        for version, app in (('3.10', '3.10'), ('3.12', '3.12'), ('3.14', '3.10'), ('3.14', '3.12')):
            with self.subTest(preparer=version, app=app):
                self.environment(self.LIVE, version)
                self.assertEqual({'value': self.plan(self.LIVE, version), 'log': '', 'shown': ''}, self.select(app))
                self.assertEqual({'preparer_env': version}, self.versions())
                shutil.rmtree(self.root / 'preparer_env')

    def test_preparer_follows_an_app_that_got_the_older_set(self):
        for version in ('3.10', '3.11'):
            with self.subTest(preparer=version):
                self.environment(self.LIVE, version)
                chosen = self.select('3.12')
                self.assertEqual(self.plan(self.NEXT, '3.12'), chosen['value'])
                self.assertIn(f'moves the Preparer from Python {version} to Python 3.12', chosen['shown'])
                self.environment(self.NEXT, '3.12', dict(self.working, llama_cpp=False))
                kept = self.activate(python='3.12', fallback=False)
                self.assertEqual(self.plan(self.LIVE, version), kept['value'], 'there is no third set')
                self.assertIn('delete the file .preparer_env-wait', kept['shown'])
                (self.root / '.preparer_env-wait').unlink()
                self.environment(self.NEXT, '3.12')
                self.assertEqual(self.plan(self.LIVE, '3.12'), self.activate(python='3.12', fallback=False)['value'])
                self.assertEqual({'preparer_env': '3.12', '.preparer_env-previous': version}, self.versions())
                for name in self.versions():
                    shutil.rmtree(self.root / name)

    def test_unsupported_preparer_gets_the_older_set_too(self):
        self.environment(self.LIVE, '3.10')
        self.environment(self.NEXT, '3.14', dict(self.working, llama_cpp=False))
        self.assertEqual(self.plan(self.NEXT, '3.12', fallback=True, again=True), self.activate()['value'])
        self.assertEqual((True, False), ((self.root / '.preparer_env-wait').exists(), (self.app / '.env-wait').exists()))
        self.assertIn('create an empty file named .preparer_env-wait.', self.confirm(python='3.12')['shown'])
        self.assertEqual(self.plan(self.LIVE, '3.10'), self.select('3.10')['value'], 'the user went back to the old Python of the app')

    def test_move_that_fails_keeps_the_old_preparer_and_says_so(self):
        self.environment(self.LIVE, '3.12')
        for why, broken in (('is not complete', dict(self.working, torch=False)), ('could not use llama_cpp', {'llama_cpp': False}),
                            ('could not use the Preparer', {'the Preparer': False})):
            with self.subTest(why=why):
                self.environment(self.NEXT, '3.14', dict(self.working, **broken))
                kept = self.activate()
                self.assertEqual(self.plan(self.LIVE, '3.12'), kept['value'])
                for fact in (why, 'The Preparer keeps Python 3.12 and works as before', 'Update again'):
                    self.assertIn(fact, kept['shown'])
                self.assertEqual({'preparer_env': '3.12'}, self.versions())
                # Only a missing llama_cpp or GPU waits, and only for the Preparer.
                waits = 'llama_cpp' in why
                self.assertEqual((waits, False), ((self.root / '.preparer_env-wait').exists(), (self.app / '.env-wait').exists()))
                if waits:
                    self.assertIn('delete the file .preparer_env-wait', kept['shown'])
                    self.assertIn('delete the file .preparer_env-wait', self.select()['shown'])
                    (self.root / '.preparer_env-wait').unlink()

    def test_no_network_keeps_the_old_preparer(self):
        self.environment(self.LIVE, '3.10')
        self.assertIn('The Preparer keeps Python 3.10', self.confirm()['shown'])
        self.assertEqual({'preparer_env': '3.10'}, self.versions())

    def test_installation_without_a_preparer_says_that_the_app_works(self):
        for call in (self.confirm, self.activate):
            with self.subTest(method=call.__name__):
                self.assertEqual(self.plan(self.NEXT, '3.12', again=True), call()['value'])
                error = call(python='3.12', fallback=False)['error']
                self.assertIn('The app works without the Preparer. Check the log above, then run Update again.', error)

    def test_last_try_accepts_a_slow_preparer_but_not_an_incomplete_one(self):
        """Without the GPU it uses the processor. Without a package it fails at the first book, and nobody reads why."""
        self.environment(self.NEXT, '3.12', dict(self.working, ebooklib=False))
        self.assertIn('could not use ebooklib. The app works without the Preparer.', self.activate(python='3.12', fallback=False).get('error', ''))
        self.assertEqual({}, self.versions())
        self.environment(self.NEXT, '3.12', dict(self.working, llama_cpp=False, **{'the GPU': False}))
        self.assertEqual(self.plan(self.LIVE, '3.12'), self.activate(python='3.12', fallback=False).get('value'))

    def test_full_disk_keeps_the_old_preparer(self):
        """The app has its new environment by now, so only this one counts."""
        self.environment(self.LIVE, '3.10', size=10, free=11)
        chosen = self.select()
        self.assertEqual(self.plan(self.LIVE, '3.10'), chosen['value'])
        for fact in ('The Preparer keeps Python 3.10', 'needs 12 GB of free disk space', '11 GB are free'):
            self.assertIn(fact, chosen['shown'])
        self.assertEqual({'preparer_env': '3.10'}, self.versions())

    def test_size_is_that_of_the_preparer(self):
        self.environment(self.LIVE, '3.9')
        (self.root / 'preparer_env/bin/python').write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
        self.move_to_another_python()
        for folder in (self.app / 'env', self.root / 'preparer_env'):
            with open(folder / 'weights', 'wb') as sparse:
                sparse.truncate(2 * 10**9)
        self.assertIn('needs 3 GB of free disk space', self.select('9.9')['log'])

    def test_free_space_is_that_of_the_disk_beside_the_preparer(self):
        """The folder app can be a link to another disk."""
        self.real_environment(self.LIVE, {'torch': '', 'shutil': (
            'import types\n'
            f'disk_usage = lambda path: types.SimpleNamespace(free=77e9 if path == {str(self.root)!r} else 0)\n')})
        self.move_to_another_python()
        self.assertIn('77 GB are free', self.select('9.9')['log'])

    def test_stop_between_the_two_renames_brings_the_old_preparer_back(self):
        self.environment(self.PREVIOUS, '3.10')
        self.environment(self.NEXT, '3.14')
        self.assertEqual(self.NEXT, self.select()['value']['venv'])
        self.assertEqual({'preparer_env': '3.10'}, self.versions())

    def test_leftover_that_cannot_go_is_named(self):
        self.environment(self.NEXT, '3.14')
        locked = "fs.promises.rm = async () => { throw new Error('in use') };"
        self.assertEqual('Delete the folder .preparer_env-next, then run Update again.', self.select(before=locked)['error'])
        self.environment(self.LIVE, '3.10')
        self.assertIn('delete the folder .preparer_env-next and run Update again', self.select(before=locked)['shown'])

    def test_each_package_the_program_and_the_gpu_count(self):
        self.real_environment(self.LIVE, PREPARER_STUBS)
        program = self.root / 'alexandria_preparer_rocm_compatible.py'
        works = program.read_text()
        for missing in (*PREPARER_STUBS, 'the Preparer', 'the GPU'):
            with self.subTest(missing=missing):
                stubs = {name: source for name, source in PREPARER_STUBS.items() if name != missing}
                if missing == 'the GPU':
                    stubs['torch'] = OLD_CARD
                self.real_environment(self.NEXT, stubs)
                program.write_text(works if missing != 'the Preparer' else
                                   "import sys\nif '-next' in str(sys.path): raise SystemExit('cannot import name')\n" + works)
                kept = self.activate()
                self.assertIn('is not complete' if missing == 'torch' else f'could not use {missing}. ', kept['shown'])
                self.assertFalse((self.root / '.preparer_env-next').exists())
        self.real_environment(self.NEXT, PREPARER_STUBS)
        self.assertIn('The Preparer now uses Python', self.activate()['shown'])

    def test_steps_are_those_of_the_app_with_the_names_of_the_preparer(self):
        steps = get_install_steps()
        begin = [index for index, step in enumerate(steps) if step.get('method') == 'select']
        app, preparer = steps[begin[0]:begin[0] + 14], steps[begin[1]:begin[1] + 14]
        self.assertEqual([step['method'] for step in app], [step['method'] for step in preparer])
        for own, step in zip(app, preparer, strict=True):
            with self.subTest(method=step['method']):
                self.assertTrue(step['when'].startswith('{{' + AMD), 'only this computer has preparer_env')
                condition = own.get('when', '{{}}')[2:-2].replace("'env'", "'../preparer_env'").replace('app/env', 'app/../preparer_env')
                self.assertEqual('{{' + ' && '.join(filter(None, [AMD, condition])) + '}}', step['when'])
                params, expected = step['params'], own.get('params', {})
                if step['method'] == 'shell.run':
                    self.assertEqual('app', params['path'])
                    # Built aside, an error leads to a sentence of python_environment.js. In place, it stops the script.
                    stops = {'{{!local.fallback}}': "{{local.venv === '../preparer_env'}}", False: False}
                    self.assertEqual([(event['event'], stops[event['break']]) for event in expected['on']],
                                     [(event['event'], event['break']) for event in params['on']])
                if own.get('id'):
                    self.assertEqual({**expected, 'on': None}, {**params, 'on': None}, 'both use the same Python, in the same folder')
        children = [step['params']['params'] for step in preparer if step['method'] == 'script.start']
        self.assertEqual([{'path': 'app', 'venv': '{{local.venv}}', 'torch': '{{local.torch}}'},
                          {'path': 'app', 'venv': '{{local.venv}}', 'constraints': '{{local.venv}}/torch-constraints.txt'}], children)
        refresh = preparer[3]['params']
        self.assertEqual(('../preparer_env', '../preparer_env/torch-constraints.txt'), (refresh['venv'], refresh['env']['UV_CONSTRAINT']))

    def test_preparer_comes_after_everything_that_the_app_needs(self):
        """If its part stops, the app and its whisper.cpp are complete."""
        steps = get_install_steps()
        begin = [index for index, step in enumerate(steps) if step.get('method') == 'select'][1]
        self.assertEqual(['notify', 'notify'], [step['method'] for step in steps[begin + 14:]])
        self.assertIn('build_whisper.py hip', json.dumps(steps[:begin]))

    def test_stopped_select_does_not_delete_next_runs_preparer_folder(self):
        """Stop during preparer select() leaves a newer run's .preparer_env-next untouched (#4034)."""
        self.environment(self.LIVE, '3.10')
        setup = '''
onProbe = async () => {
  local[installer] = {};
  fs.mkdirSync(path.join(root, '.preparer_env-next'), {recursive: true});
  fs.writeFileSync(path.join(root, '.preparer_env-next', 'version'), '3.14');
  fs.writeFileSync(path.join(root, '.preparer_env-next', 'marker.txt'), 'run2');
};
'''
        done = self.call_race('select', {'python': '3.14'}, setup=setup)
        self.assertEqual('no answer', done['value'])
        self.assertEqual({'preparer_env': '3.10', '.preparer_env-next': '3.14'}, self.versions())
        self.assertEqual('run2', (self.root / '.preparer_env-next' / 'marker.txt').read_text())
        self.assertEqual('', done['shown'])
