"""app/env moves to a newer Python without ever leaving the app without an environment."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
WORKING = {'torch': True, 'fastapi': True, 'the GPU': True}
RESTART = "global.setTimeout = run => setImmediate(run);"


def get_install_steps():
    return json.loads(subprocess.check_output(
        ['node', '-e', 'console.log(JSON.stringify(require(process.argv[1]).run))', str(ROOT / 'install.js')],
        text=True))


@unittest.skipIf(os.name == 'nt', 'the stand-in interpreters are POSIX scripts')
class PythonEnvironmentMoveTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        shutil.copyfile(ROOT / 'python_environment.js', self.root / 'python_environment.js')
        self.app = self.root / 'app'
        self.app.mkdir()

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

    def call(self, method, params=None, before=''):
        script = '''
const Environment = require(process.argv[1] + '/python_environment.js');
const fs = require('fs');
let log = '', shown = '';
%s
new Environment()[process.argv[2]]({params: JSON.parse(process.argv[3])}, (part, type) => {
  if (type === 'notify') { shown += part.html } else { log += part.raw }
}).then(value => console.log(JSON.stringify({value, log, shown})),
        error => console.log(JSON.stringify({error: error.message, log, shown})));
''' % before
        done = subprocess.run(['node', '-e', script, str(self.root), method, json.dumps(params or {})],
                              capture_output=True, text=True, timeout=30, check=True)
        return json.loads(done.stdout)

    def select(self, before=''):
        return self.call('select', before=before)

    def activate(self, before='', venv='.env-next'):
        return self.call('activate', {'venv': venv}, before)

    def versions(self):
        return {folder.name: (folder / 'version').read_text() for folder in self.app.iterdir()}

    def test_first_install_builds_aside_and_becomes_the_environment(self):
        self.assertEqual({'venv': '.env-next', 'fallback': False}, self.select()['value'])
        self.environment('.env-next', '3.12')
        self.assertEqual('', self.activate()['shown'])
        self.assertEqual({'env': '3.12'}, self.versions())

    def test_older_environment_stays_in_use_until_the_new_one_is_complete(self):
        self.environment('env', '3.10')
        chosen = self.select()
        self.assertEqual({'venv': '.env-next', 'fallback': True}, chosen['value'])
        self.assertEqual({'env': '3.10'}, self.versions())
        self.environment('.env-next', '3.12')
        done = self.activate()
        self.assertEqual({'env': '3.12', '.env-previous': '3.10'}, self.versions())
        for text in (done['log'], done['shown']):
            self.assertIn('now uses Python 3.12', text)
            self.assertIn('app/.env-previous', text)

    def test_the_user_reads_what_the_move_does_before_it_starts(self):
        self.environment('env', '3.10', size=10, free=100)
        chosen = self.select()
        for text in (chosen['log'], chosen['shown']):
            self.assertIn('from Python 3.10 to Python 3.12', text)
            self.assertIn('30 minutes', text)
            self.assertIn('stand still', text)
            self.assertIn('books', text)
        for fact in ('5 GB', '12 GB of free disk space', '100 GB are free', 'If the update stops'):
            self.assertIn(fact, chosen['log'])

    def test_preparer_environment_counts_because_the_same_update_renews_it(self):
        """It keeps its own Python, so the update downloads a second PyTorch for it."""
        script = self.root / 'python_environment.js'
        script.write_text(script.read_text().replace('const PYTHON = "3.12"', 'const PYTHON = "9.9"'))
        self.environment('env', '3.10')
        (self.app / 'env/bin/python').write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
        for folder, needed, download in ((self.app / 'env', 3, '5 GB'), (self.root / 'preparer_env/lib', 5, '11 GB')):
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / 'weights', 'wb') as sparse:
                sparse.truncate(2 * 10**9)
            chosen = self.select('fs.statfsSync = undefined;')
            self.assertIn(f'needs {needed} GB of free disk space', chosen['log'])
            if chosen['value']['venv'] == '.env-next':
                self.assertIn(f'downloads up to {download}', chosen['log'])

    def test_unfinished_environment_is_never_used_again(self):
        self.environment('env', '3.10')
        self.environment('.env-next', '3.12')
        self.assertEqual('.env-next', self.select()['value']['venv'])
        self.assertEqual({'env': '3.10'}, self.versions(), 'a package can be half copied')

    def test_new_environment_that_lost_something_is_refused(self):
        self.environment('env', '3.10')
        incomplete = 'is not complete. A download that stopped is the usual cause'
        for why, broken in (('could not use the GPU', dict(WORKING, **{'the GPU': False})),
                            ('could not use fastapi, the GPU', dict(WORKING, fastapi=False, **{'the GPU': False})),
                            (incomplete, {name: False for name in WORKING}), (incomplete, None)):
            with self.subTest(why=why, broken=broken):
                self.environment('.env-next', '3.12', broken)
                kept = self.activate()
                for text in (kept['log'], kept['shown']):
                    for fact in (why, 'keeps Python 3.10', 'Update again'):
                        self.assertIn(fact, text)
                self.assertEqual({'env': '3.10'}, self.versions())

    def test_what_the_old_environment_could_not_do_does_not_stop_the_move(self):
        lacking = dict(WORKING, llama_cpp=False)
        self.environment('env', '3.10', lacking)
        self.environment('.env-next', '3.12', lacking)
        self.assertIn('now uses Python 3.12', self.activate()['shown'])

    def test_leftover_that_cannot_go_keeps_the_old_environment(self):
        for name, version in (('env', '3.10'), ('.env-previous', '3.9'), ('.env-next', '3.12')):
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
        self.assertEqual({'venv': '.env-next', 'fallback': False}, self.select()['value'])
        self.environment('.env-next', '3.12', dict(WORKING, **{'the GPU': False}))
        self.assertNotIn('error', self.activate())
        self.assertEqual({'env': '3.12', '.env-previous': '3.10'}, self.versions())

    def test_broken_environment_is_not_replaced_by_another_broken_one(self):
        self.environment('env', '3.10', None)
        self.environment('.env-next', '3.12', None)
        self.assertIn('does not run', self.activate()['error'])
        self.assertEqual('3.10', self.versions()['env'])

    def test_environment_without_pytorch_gets_no_packages_before_the_move(self):
        self.environment('env', '3.10', dict(WORKING, torch=False))
        self.assertEqual({'venv': '.env-next', 'fallback': False}, self.select()['value'])

    def test_stop_between_the_two_renames_brings_the_old_environment_back(self):
        self.environment('.env-previous', '3.10')
        self.environment('.env-next', '3.12')
        self.assertEqual('.env-next', self.select()['value']['venv'])
        self.assertEqual({'env': '3.10'}, self.versions())

    def test_failed_rename_brings_the_old_environment_back(self):
        for refused in ('env', '.env-next'):
            with self.subTest(refused=refused):
                self.environment('env', '3.10')
                self.environment('.env-next', '3.12')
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
        self.environment('.env-next', '3.12')
        stuck = RESTART + '''
const rename = fs.promises.rename;
fs.promises.rename = async (from, to) => { if (to.endsWith('/env')) { throw new Error('in use') } await rename(from, to) };
'''
        self.assertIn('in use', self.activate(stuck)['error'])
        self.assertEqual({'.env-previous': '3.10', '.env-next': '3.12'}, self.versions())
        self.assertTrue(self.select()['value']['fallback'])
        self.assertEqual({'env': '3.10'}, self.versions())

    def test_short_lock_on_a_folder_does_not_stop_the_move(self):
        self.environment('env', '3.10')
        self.environment('.env-next', '3.12')
        locked = RESTART + '''
const rename = fs.promises.rename;
let tries = 0;
fs.promises.rename = async (from, to) => { if (tries++ < 3) { throw new Error('in use') } await rename(from, to) };
'''
        self.assertIn('now uses Python 3.12', self.activate(locked)['shown'])
        self.assertEqual({'env': '3.12', '.env-previous': '3.10'}, self.versions())

    def test_full_disk_updates_the_old_environment_in_place(self):
        self.environment('env', '3.10', size=10, free=11)
        self.environment('.env-next', '3.12')
        chosen = self.select()
        self.assertEqual({'venv': 'env', 'fallback': False}, chosen['value'])
        for text in (chosen['log'], chosen['shown']):
            for fact in ('keeps Python 3.10', '12 GB', '11 GB', 'free disk space', 'Update again'):
                self.assertIn(fact, text)
        self.assertEqual({'env': '3.10'}, self.versions())
        self.assertEqual({'log': '', 'shown': ''}, self.activate(venv='env'))
        self.assertEqual({'env': '3.10'}, self.versions())

    def test_exactly_enough_disk_space_is_enough(self):
        self.environment('env', '3.10', size=10, free=12)
        self.assertEqual('.env-next', self.select()['value']['venv'])

    def test_current_environment_is_updated_in_place_and_leftovers_go(self):
        self.environment('env', '3.12', free=0)
        self.environment('.env-previous', '3.10')
        self.environment('.env-next', '3.12')
        self.assertEqual({'venv': 'env', 'fallback': False}, self.select()['value'])
        self.assertEqual({'env': '3.12'}, self.versions())

    def test_locked_leftovers_do_not_stop_an_update(self):
        self.environment('env', '3.12')
        self.environment('.env-previous', '3.10')
        locked = "fs.promises.rm = async () => { throw new Error('in use') };"
        chosen = self.select(locked)
        self.assertEqual({'venv': 'env', 'fallback': False}, chosen['value'])
        self.assertIn('app/.env-previous', chosen['log'])

    def test_locked_unfinished_environment_keeps_the_current_one(self):
        self.environment('env', '3.10')
        self.environment('.env-next', '3.12')
        locked = "fs.promises.rm = async () => { throw new Error('in use') };"
        chosen = self.select(locked)
        self.assertEqual({'venv': 'env', 'fallback': False}, chosen['value'])
        self.assertIn('app/.env-next', chosen['shown'])
        (self.app / 'env').rename(self.root / 'elsewhere')
        self.assertIn('app/.env-next', self.select(locked)['error'])

    def test_python_that_did_not_arrive_leaves_the_update_to_the_old_environment(self):
        self.environment('env', '3.10')
        building = {'venv': '.env-next', 'fallback': True}
        for broken in (False, True):
            with self.subTest(broken=broken):
                if broken:
                    self.environment('.env-next', '3.12', None)
                kept = self.call('confirm', building)
                self.assertEqual({'venv': 'env', 'fallback': False}, kept['value'])
                for text in (kept['log'], kept['shown']):
                    for fact in ('keeps Python 3.10', 'could not be downloaded', 'internet connection', 'Update again'):
                        self.assertIn(fact, text)
                self.assertEqual({'env': '3.10'}, self.versions())

    def test_python_that_arrived_goes_on_with_the_move(self):
        self.environment('env', '3.10')
        in_place = {'venv': 'env', 'fallback': False}
        self.assertEqual({'value': in_place, 'log': '', 'shown': ''}, self.call('confirm', in_place))
        self.environment('.env-next', '3.12')
        building = {'venv': '.env-next', 'fallback': True}
        self.assertEqual({'value': building, 'log': '', 'shown': ''}, self.call('confirm', building))
        self.assertEqual({'env': '3.10', '.env-next': '3.12'}, self.versions())

    def test_failed_step_is_final_only_without_an_environment_to_fall_back_on(self):
        steps = get_install_steps()
        select = [step['method'] for step in steps].index('select')
        chosen, refresh, create, confirm, confirmed, torch, packages = steps[select + 1:select + 8]
        for step in (chosen, confirmed):
            self.assertEqual(('local.set', {'venv': '{{input.venv}}', 'fallback': '{{input.fallback}}'}),
                             (step['method'], step['params']))
        self.assertEqual(('confirm', {'venv': '{{local.venv}}', 'fallback': '{{local.fallback}}'}),
                         (confirm['method'], confirm['params']))
        self.assertNotIn('when', confirm)
        # The old environment gets the packages of the new code before the long part begins.
        self.assertEqual('{{local.fallback}}', refresh['when'])
        self.assertEqual('env', refresh['params']['venv'])
        self.assertEqual('{{local.venv}}', packages['params']['venv'])
        self.assertEqual('torch.js', torch['params']['uri'])
        for key in ('path', 'env', 'message'):
            self.assertEqual(refresh['params'][key], packages['params'][key])
        self.assertEqual([('/error:/i', False), ('/errno /i', False)],
                         [(event['event'], event['break']) for event in refresh['params']['on']])
        for step in (create, packages):
            self.assertEqual([('/error:/i', '{{!local.fallback}}'), ('/errno /i', '{{!local.fallback}}')],
                             [(event['event'], event['break']) for event in step['params']['on']])

    def test_installer_builds_in_the_selected_folder_and_then_activates_it(self):
        steps = get_install_steps()
        methods = [step['method'] for step in steps]
        select, activate = methods.index('select'), methods.index('activate')
        create = steps[select + 3]
        self.assertEqual("{{!exists('app/' + local.venv)}}", create['when'])
        self.assertEqual('uv venv --python 3.12 --relocatable {{local.venv}}', create['params']['message'])
        # Pinokio's cache button deletes the folder where uv keeps a Python by default.
        self.assertEqual({'UV_PYTHON_INSTALL_DIR': '../.python'}, create['params']['env'])
        for step in steps[select + 6:activate]:
            params = step['params'].get('params', step['params'])
            self.assertEqual(('app', '{{local.venv}}'), (params['path'], params['venv']))
        self.assertEqual({'venv': '{{local.venv}}'}, steps[activate]['params'])
        self.assertNotIn('local.venv', json.dumps(steps[activate + 1:]))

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
