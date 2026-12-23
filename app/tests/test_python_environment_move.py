"""app/env moves to a newer Python without ever leaving the app without an environment."""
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

ROOT = Path(__file__).resolve().parents[2]
STUBS = dict.fromkeys(('torchaudio', 'transformers', 'qwen_tts', 'peft', 'llama_cpp', 'fastapi', 'librosa',
                       'soundfile', 'pydub', 'speechbrain'), '')
STUBS['torch'] = '''class cuda:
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


@unittest.skipIf(os.name == 'nt', 'the stand-in interpreters are POSIX scripts')
class PythonEnvironmentMoveTests(unittest.TestCase):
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
                'older': self.computer['older'], 'fallback': fallback, 'again': again}

    def move_to_another_python(self):
        """For probes that report the Python of this test run."""
        script = self.root / 'python_environment.js'
        script.write_text(script.read_text().replace('python: "3.14"', 'python: "9.9"'))

    def environment(self, name, version, capabilities=WORKING, size=10, free=100):
        """Makes an environment whose Python answers both probes. None as capabilities: it does not run."""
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
            (site / f'{package}.py').write_text(source)
        python = self.app / name / 'bin' / 'python'
        python.parent.mkdir()
        python.write_text(f'#!/bin/sh\nPYTHONPATH={shlex.quote(str(site))} exec {shlex.quote(sys.executable)} -S "$@"\n')
        python.chmod(0o755)

    def call(self, method, params=None, before='', gpu='nvidia'):
        script = '''
const Environment = require(process.argv[1] + '/python_environment.js');
const fs = require('fs');
let log = '', shown = '';
const stopped = [], api = {stop: async ({params}) => { stopped.push(require('path').relative(process.argv[1], params.uri)) }};
const local = {}, installer = process.argv[1] + '/install.js';
%s
new Environment()[process.argv[2]]({params: JSON.parse(process.argv[3])}, (part, type) => {
  if (type === 'notify') { shown += part.html } else { log += part.raw }
}, {platform: 'linux', gpu: process.argv[4], arch: 'x64', api, memory: {local}}).then(value => console.log(JSON.stringify({value, log, shown, stopped})),
        error => console.log(JSON.stringify({error: error.message, log, shown, stopped})));
''' % before
        done = subprocess.run(['node', '-e', script, str(self.root), method, json.dumps(params or {}), gpu],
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

    def versions(self):
        return {folder.name: (folder / 'version').read_text() for folder in self.app.iterdir() if folder.is_dir()}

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
        self.assertEqual(self.plan('.env-next', '3.10', again=True), chosen['value'])
        self.assertNotEqual(self.plan('env')['torch'], chosen['value']['torch'])
        for fact in ('could not use the GPU', 'makes an environment with Python 3.10'):
            self.assertIn(fact, chosen['shown'])
        self.assertEqual({}, self.versions())
        self.environment('.env-next', '3.10')
        self.assertEqual(self.plan('env', '3.10'), self.activate(python='3.10', fallback=False)['value'])
        self.assertEqual({'env': '3.10'}, self.versions())
        self.assertEqual(self.plan('env', '3.10'), self.select()['value'], 'the same download would fail again')

    def test_last_try_of_a_first_install_needs_only_pytorch(self):
        """The app shows what is missing better than an installation that stops."""
        self.environment('.env-next', '3.10', NO_GPU)
        self.assertEqual(self.plan('env', '3.10'), self.activate(python='3.10', fallback=False).get('value'))
        self.assertEqual({'env': '3.10'}, self.versions())

    def test_first_install_goes_on_without_llama_cpp(self):
        """It does not build on every computer, and the app works without it."""
        self.environment('.env-next', '3.14', dict(WORKING, llama_cpp=False))
        done = self.activate()
        self.assertEqual((self.plan('env'), ''), (done['value'], done['shown']))

    def test_first_install_without_the_new_python_tries_the_older_one_once(self):
        chosen = self.confirm()
        self.assertEqual(self.plan('.env-next', '3.10', again=True), chosen['value'])
        self.assertIn('Python 3.14 could not be downloaded', chosen['shown'])
        self.assertIn('run Install again', self.confirm(python='3.10', fallback=False)['error'])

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
        self.environment('env', '3.10')
        incomplete = 'is not complete. A download that stopped is the usual cause'
        for why, broken in (('could not use the GPU', NO_GPU),
                            ('could not use fastapi, the GPU', dict(WORKING, fastapi=False, **{'the GPU': False})),
                            (incomplete, {name: False for name in WORKING}), (incomplete, None)):
            with self.subTest(why=why, broken=broken):
                self.environment('.env-next', '3.14', broken)
                kept = self.activate()
                for text in (kept['log'], kept['shown']):
                    for fact in (why, 'keeps Python 3.10', 'Update again'):
                        self.assertIn(fact, text)
                self.assertEqual({'env': '3.10'}, self.versions())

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
        script.write_text(script.read_text().replace('threading.Timer(180,', 'threading.Timer(1,'))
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
        self.assertEqual(self.plan('.env-next', '3.10', again=True), chosen['value'])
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
        for why, stop in (('Stop', 'delete local[installer]'), ('Stop, then a new run', 'local[installer] = {}')):
            for method, new in (('select', ()), ('confirm', ('.env-next',)), ('activate', ('.env-next',))):
                with self.subTest(why=why, method=method):
                    self.environment('env', '3.10')
                    for name in new:
                        self.environment(name, '3.14')
                    there = self.versions()
                    done = self.call(method, {'venv': '.env-next', 'python': '3.14', 'fallback': True},
                                     f'setImmediate(() => {{ {stop} }});')
                    self.assertEqual(('no answer', there), (done.get('value'), self.versions()))
                    for name in there:
                        shutil.rmtree(self.app / name)

    def test_error_of_a_stopped_run_does_not_end_the_next_one(self):
        """Pinokio shows an error on the page of the new run, and the page then stops that run."""
        self.environment('.env-next', '3.10')
        done = self.call('confirm', {'venv': '.env-next', 'python': '3.14', 'fallback': False},
                         'setImmediate(() => { local[installer] = {} });')
        self.assertEqual('no answer', done.get('value', done.get('error')))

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
        self.environment('env', '3.10')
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
        self.assertEqual(self.plan('env', '3.10'), chosen['value'])
        for fact in ('keeps Python 3.10', '30 days', 'app/.env-wait'):
            self.assertIn(fact, chosen['shown'])
        os.utime(wait, (time.time() - 31 * 86400,) * 2)
        self.assertEqual('.env-next', self.select()['value']['venv'])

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
                self.environment('.env-next', '3.10', broken)
                self.assertIn('is not complete', self.activate(python='3.10', fallback=False)['error'])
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
        answers = ('venv', 'python', 'torch', 'older', 'fallback', 'again')
        self.assertEqual(set(answers), set(self.plan('env')))
        self.assertEqual(['make-environment'], [step['id'] for step in steps if 'id' in step])
        for method in ('select', 'confirm', 'activate'):
            with self.subTest(method=method):
                asked = [step.get('method') for step in steps].index(method)
                step, answer, back = steps[asked:asked + 3]
                self.assertEqual('python_environment.js', step['uri'])
                self.assertNotIn('when', step)
                if method != 'select':
                    self.assertEqual({name: '{{local.%s}}' % name for name in ('venv', 'python', 'fallback')}, step['params'])
                self.assertEqual({'method': 'local.set', 'params': {name: '{{input.%s}}' % name for name in answers}}, answer)
                self.assertEqual({'when': '{{local.again}}', 'method': 'jump', 'params': {'id': 'make-environment'}}, back)

    def test_installer_builds_in_the_selected_folder_and_then_activates_it(self):
        steps = get_install_steps()
        methods = [step.get('method') for step in steps]
        make = [step.get('id') for step in steps].index('make-environment')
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
        later = steps[activate + 3:]
        self.assertNotIn('local.venv', json.dumps(later))
        # preparer_env keeps its Python, so it keeps the PyTorch for that Python.
        self.assertEqual([{'path': '.', 'venv': 'preparer_env', 'torch': '{{local.older}}'}],
                         [step['params']['params'] for step in later if step['params'].get('uri') == 'torch.js'])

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
            for python, command in ((row['python'], row['torch']), ('3.10', row['older'])):
                with self.subTest(name=name, python=python):
                    parts = dict(re.findall(r' ([a-z-]+)==(\S+)', command))
                    torchvision, torchaudio, triton, newest = PYTORCH[parts.pop('torch')]
                    self.assertEqual(torchaudio, parts.pop('torchaudio'))
                    self.assertLessEqual(int(python.split('.')[1]), newest)
                    # The PyTorch for AMD cards has no torchvision, and an own triton.
                    self.assertEqual({'triton-rocm': triton} if row['name'] == 'Linux with an AMD card'
                                     else {'torchvision': torchvision}, parts)
                    self.assertEqual(1, len(set(re.findall(r'--index-url (\S+)', command))))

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
        self.assertLessEqual({'app/env/', 'app/.env-next/', 'app/.env-previous/', '.python/'},
                             set((ROOT / '.dockerignore').read_text().splitlines()))

    def test_each_python_gets_one_version_of_each_package(self):
        """2.2.6 of numpy and 3.8.14 of spaCy have no build for Python 3.14."""
        pins = re.findall(r'(?m)^([\w-]+)==([^\s;]+)(?:; python_version (<|>=) "3\.(\d+)")?$', (ROOT / 'app/requirements.txt').read_text())
        for minor, numpy, spacy, audioop in ((10, '2.2.6', '3.8.14', []), (12, '2.2.6', '3.8.14', []), (14, '2.3.5', '3.8.16', ['0.2.2'])):
            with self.subTest(python=minor):
                found = {name: [] for name, *_ in pins}
                for name, version, side, limit in pins:
                    if not side or (minor < int(limit)) == (side == '<'):
                        found[name].append(version)
                self.assertEqual(([numpy], [spacy], audioop), (found['numpy'], found['spacy'], found.pop('audioop-lts', [])))
                self.assertEqual([], [name for name, versions in found.items() if len(versions) != 1])

    def test_packages_wait_for_pytorch(self):
        """Without PyTorch, the packages would install one that does not fit the GPU."""
        packages = next(step['params'] for step in get_install_steps()
                        if step.get('params', {}).get('venv') == '{{local.venv}}' and 'on' in step['params'])
        command = packages['message']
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
        calls.touch()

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
        self.assertEqual('torch==9.9\n', (self.app / 'torch-constraints.txt').read_text())
        self.assertEqual(['uv pip uninstall google-genai', 'uv pip install -r requirements.txt',
                          'uv pip install qwen-tts==0.1.1', 'python ../tools/prepare_librosa_cache.py'],
                         calls.read_text().splitlines())
