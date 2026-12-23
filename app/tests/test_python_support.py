"""An unsupported Python still starts the app, and its user reads what to do."""
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import python_support
from routers import system

APP = Path(__file__).resolve().parent.parent
ROOT = APP.parent
OLD, OLDEST = (3, 10, 20), (3, 12, 0)


class PythonSupportTests(unittest.TestCase):
    def test_only_versions_below_the_oldest_one_are_unsupported(self):
        for version, answer in (((3, 9, 1), '3.9'), (OLD, '3.10'), ((3, 11, 13), '3.11'),
                                (OLDEST, None), ((3, 14, 8), None), ((4, 0, 0), None)):
            with self.subTest(version=version), patch.object(sys, 'version_info', version):
                unsupported = python_support.get_unsupported_python()
                self.assertEqual(answer and {'version': answer, 'oldest': '3.12'}, unsupported)
                self.assertEqual(answer is None, python_support.get_unsupported_python_notice() is None)

    def test_the_notice_says_what_to_do_in_each_kind_of_installation(self):
        with patch.object(sys, 'version_info', OLD):
            notice = python_support.get_unsupported_python_notice()
        for fact in ('Python 3.10', 'no longer tested or supported', 'Python 3.12 or newer',
                     'With Pinokio: stop the app, then click Update', 'the log of the update says why',
                     'With your own environment', python_support.README_STEPS, 'Your books, voices and settings'):
            self.assertIn(fact, notice)
        self.assertTrue(notice.isascii(), 'a Windows console may have another encoding')
        # start.js stops the app at these words.
        stops, = (event for event in re.findall(r'event: "/(.*)/i?"', (ROOT / 'start.js').read_text(encoding='utf-8'))
                  if 'Traceback' in event)
        self.assertIsNone(re.search(stops.replace('\\\\', '\\'), notice, re.IGNORECASE))

    def start_app(self, version, name='__main__'):
        """Runs app.py like that Python would, with a package that this Python cannot load."""
        script = ('import runpy, sys\nsys.version_info = %r\nsys.modules["fastapi"] = None\n'
                  'runpy.run_path("app.py", run_name=%r)' % (version, name))
        done = subprocess.run([sys.executable, '-c', script], cwd=APP, capture_output=True, text=True, timeout=60)
        self.assertIn('fastapi', done.stderr)
        return done.stdout

    def test_the_app_prints_the_notice_once_and_before_anything_can_fail(self):
        with patch.object(sys, 'version_info', OLD):
            notice = python_support.get_unsupported_python_notice()
        self.assertEqual(notice + '\n', self.start_app(OLD))
        self.assertEqual('', self.start_app(OLDEST))
        self.assertEqual('', self.start_app(OLD, 'app'), 'a process that the app starts says nothing')

    def test_the_app_receives_the_versions_for_its_notice(self):
        app = FastAPI()
        app.include_router(system.router)
        for answer in ({'version': '3.10', 'oldest': '3.12'}, None):
            with self.subTest(answer=answer), patch.object(system, 'get_unsupported_python', return_value=answer), \
                    patch.object(system, 'get_gpu_stats', return_value=None), \
                    patch.object(system, 'system_has_gpu', return_value=(False, None)):
                self.assertEqual(answer, system.get_system_stats().get('unsupported_python', 'no answer'))
        with TestClient(app) as client:
            self.assertIn('unsupported_python', client.get('/api/system/stats').json())

    def test_the_bar_shows_once_and_stays_closed(self):
        script = r'''const assert = require('assert'), fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8'), elements = {};
const document = {getElementById: id => elements[id] = elements[id] || {style: {display: 'none'}, textContent: '', title: '', classList: {add() {}, remove() {}}}};
let unsupported_python = null, language = '';
const context = {document, console: {error(error) { throw error; }}, checkStaleBuild() {},
  t: (key, text, values = {}) => language + key + ': ' + text.replace(/\{(\w+)\}/g, (_, name) => values[name]),
  API: {get: async () => ({runtime: {}, gpu: null, disk: {free_gb: 1, low_space: false}, unsupported_python})}};
vm.createContext(context);
const start = source.indexOf('function applySystemStatusText(');
vm.runInContext(source.slice(start, source.indexOf('// Format a duration', start)), context);
(async () => {
  const bar = document.getElementById('unsupported-python-banner'), text = document.getElementById('unsupported-python-text');
  await context.updateSystemStats();
  assert.deepStrictEqual([bar.style.display, text.textContent], ['none', '']);
  unsupported_python = {version: '3.10', oldest: '3.12'};
  await context.updateSystemStats();
  assert.strictEqual(bar.style.display, 'block');
  for (const fact of ['safety.shell.unsupported_python: ', 'Python 3.10', 'Python 3.12 or newer', 'click Update']) {
    assert(text.textContent.includes(fact), text.textContent);
  }
  bar.style.display = 'none';
  language = 'other ';
  await context.updateSystemStats();
  assert.strictEqual(bar.style.display, 'none', 'a later poll must not open what the user closed');
  assert(text.textContent.startsWith('other '), 'the text follows the language');
  console.log(JSON.stringify('done'));
})();'''
        done = subprocess.run(['node', '-e', script, str(APP / 'static/js/app-workbench.js')],
                              capture_output=True, text=True, timeout=20)
        self.assertEqual('"done"\n', done.stdout, done.stderr)

    def test_the_bar_links_to_the_steps_and_can_be_closed(self):
        page = (APP / 'static/index.html').read_text(encoding='utf-8')
        self.assertIn('<div id="unsupported-python-banner"', page)
        bar = page[page.index('<div id="unsupported-python-banner"'):]
        bar = bar[:bar.index('</div>')]
        self.assertIn('style="display:none;" role="alert"', bar)
        self.assertIn('<span id="unsupported-python-text"></span>', bar)
        self.assertIn(f'href="{python_support.README_STEPS}" target="_blank" rel="noopener"', bar)
        self.assertIn('text-reset', bar, "Bootstrap's own link colour is dark brown, also on the dark bars of the dark themes")
        self.assertIn("document.getElementById('unsupported-python-banner').style.display='none'", bar)
        heading = python_support.README_STEPS.split('#')[1]
        headings = re.findall(r'^#+ (.*)$', (ROOT / 'README.md').read_text(encoding='utf-8'), re.MULTILINE)
        self.assertIn(heading, [re.sub(r'[^\w -]', '', text.lower()).replace(' ', '-') for text in headings])

    def test_one_number_everywhere(self):
        def read(name):
            return (ROOT / name).read_text(encoding='utf-8')
        major, minor = python_support.OLDEST_PYTHON
        number = f'{major}.{minor}'
        for name, line in (('.github/workflows/oldest-python.yml', f'python_version: "{number}"'),
                           ('ruff.toml', f'target-version = "py{major}{minor}"'),
                           ('tools/typecheck/ty-pilot.toml', f'python-version = "{number}"'),
                           *((f'README{language}.md', f'badge/Python-{number}%2B-blue') for language in ('', '_CN', '_ES', '_JA'))):
            with self.subTest(name=name):
                self.assertTrue(line in read(name), line)
        # A tool on an older Python stops at the first line of the app that needs the new one.
        fixed = {(path.relative_to(ROOT).as_posix(), found) for folder, pattern, version in (
            ('.github/workflows', '*.yml', r"python-version: ['\"]([\d.]+)"), ('tools', '*/run.sh', r'uv venv .*--python ([\d.]+)'))
            for path in (ROOT / folder).glob(pattern) for found in re.findall(version, path.read_text(encoding='utf-8'))}
        self.assertGreater(len(fixed), 15)
        self.assertEqual([], sorted(row for row in fixed if tuple(map(int, row[1].split('.'))) < python_support.OLDEST_PYTHON))
        given = json.loads(subprocess.check_output(
            ['node', '-e', 'const file = require(process.argv[1]); console.log(JSON.stringify('
             '[file.OLDER_PYTHON, ...file.computers.map(computer => computer.python)]))', str(ROOT / 'python_environment.js')], text=True))
        for version in given:
            self.assertGreaterEqual(tuple(map(int, version.split('.'))), python_support.OLDEST_PYTHON,
                                    'the installer must not make an environment that is unsupported')


if __name__ == '__main__':
    unittest.main()
