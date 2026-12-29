"""An unsupported Python still starts the app, and its user reads what to do."""
from datetime import date
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import python_support
from routers import system
from tests import hypothesis_profile  # noqa: F401 - use the bounded CI profile
from tests.old_python_start import OLD_PYTHON_PROMISE
from tests.test_support import HANG_SECONDS

APP = Path(__file__).resolve().parent.parent
ROOT = APP.parent
OLD, OLDEST = (3, 10, 20), (3, 12, 0)
LAST_DAY = python_support.LAST_DAY_OF_OLDER_PYTHON
# Minutes from local time to UTC, from the last place on Earth where a day ends to the first where it starts.
ZONES = {'Etc/GMT+12': 720, 'America/Phoenix': 420, 'Etc/UTC': 0, 'Asia/Tokyo': -540, 'Etc/GMT-14': -840}
MONTHS = ('January February March April May June July August September October November December'.split(),
          'enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre'.split())


class PythonSupportTests(unittest.TestCase):
    def test_only_versions_below_the_oldest_one_are_unsupported(self):
        for version, answer in (((3, 9, 1), '3.9'), (OLD, '3.10'), ((3, 11, 13), '3.11'),
                                (OLDEST, None), ((3, 14, 8), None), ((4, 0, 0), None)):
            with self.subTest(version=version), patch.object(sys, 'version_info', version):
                unsupported = python_support.get_unsupported_python()
                self.assertEqual(answer and {'version': answer, 'oldest': '3.12', 'last_day': LAST_DAY}, unsupported)
                self.assertEqual(answer is None, python_support.get_unsupported_python_notice() is None)

    def test_the_notice_says_what_to_do_in_each_kind_of_installation(self):
        with patch.object(sys, 'version_info', OLD):
            notice = python_support.get_unsupported_python_notice()
        for fact in ('Python 3.10', 'no longer tested or supported', 'The version that you have now keeps starting.',
                     f'Only an update after {LAST_DAY} may need Python 3.12 or newer.',
                     'With Pinokio: stop the app, then click Update', 'the log of the update says why',
                     'With your own environment', python_support.README_STEPS, 'Your books, voices and settings'):
            self.assertIn(fact, notice)
        self.assertTrue(notice.isascii(), 'a Windows console may have another encoding')
        # start.js stops the app at these words.
        stops, = (event for event in re.findall(r'event: "/(.*)/i?"', (ROOT / 'start.js').read_text(encoding='utf-8'))
                  if 'Traceback' in event)
        self.assertIsNone(re.search(stops.replace('\\\\', '\\'), notice, re.IGNORECASE))

    def start_app(self, version, name='__main__', server=False):
        """Runs app.py like that Python would: up to a package that this Python cannot load, or up to the server.

        Up to the server, its modules are loaded before. FastAPI needs the real version for that.
        """
        first, end = 'sys.modules["fastapi"] = None', 'fastapi'
        if server:
            first, end = 'import app, uvicorn\nuvicorn.run = lambda *args, **options: sys.exit("the server starts")', 'the server starts'
        script = 'import runpy, sys\n%s\nsys.version_info = %r\nrunpy.run_path("app.py", run_name=%r)' % (first, version, name)
        with tempfile.TemporaryDirectory() as data:
            done = subprocess.run([sys.executable, '-c', script], cwd=APP, env={**os.environ, 'ALEXANDRIA_DATA_DIR': data},
                                  capture_output=True, text=True, timeout=HANG_SECONDS)
        self.assertIn(end, done.stderr.rstrip().rpartition('\n')[2], OLD_PYTHON_PROMISE + done.stdout + done.stderr)
        return done.stdout

    def test_the_app_prints_the_notice_once_and_before_anything_can_fail(self):
        for version in (OLD, (3, 11, 13)):
            with self.subTest(version=version), patch.object(sys, 'version_info', version):
                self.assertEqual(python_support.get_unsupported_python_notice() + '\n', self.start_app(version))
        self.assertEqual('', self.start_app(OLDEST))
        self.assertEqual('', self.start_app(OLD, 'app'), 'a process that the app starts says nothing')

    def test_the_app_still_starts_on_an_old_python(self):
        """This pretends. old-python-start.yml starts it on a real 3.10, and tests/ruff_checks.py finds newer syntax."""
        self.assertIn('Python 3.10', self.start_app(OLD, server=True))

    def test_the_app_receives_the_versions_for_its_notice(self):
        app = FastAPI()
        app.include_router(system.router)
        for answer in ({'version': '3.10', 'oldest': '3.12', 'last_day': LAST_DAY}, None):
            with self.subTest(answer=answer), patch.object(system, 'get_unsupported_python', return_value=answer), \
                    patch.object(system, 'get_gpu_stats', return_value=None), \
                    patch.object(system, 'system_has_gpu', return_value=(False, None)):
                self.assertEqual(answer, system.get_system_stats().get('unsupported_python', 'no answer'))
        with TestClient(app) as client:
            self.assertIn('unsupported_python', client.get('/api/system/stats').json())

    def test_the_bar_shows_once_and_stays_closed_until_the_badge_opens_it(self):
        script = r'''const assert = require('assert'), fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8'), settings = fs.readFileSync(process.argv[2], 'utf8'), elements = {};
const document = {getElementById: id => elements[id] = elements[id] || {style: {display: 'none'}, textContent: '', title: '', classList: {add() {}, remove() {}},
  scrollIntoView() { this.scrolled = this.style.display; }}};
let unsupported_python = null, language = '';
const context = {document, console: {error(error) { throw error; }}, checkStaleBuild() {},
  t: (key, text, values = {}) => language + key + ': ' + text.replace(/\{(\w+)\}/g, (_, name) => values[name]),
  API: {get: async () => ({runtime: {}, gpu: null, disk: {free_gb: 1, low_space: false}, unsupported_python})}, getIntlUiLocale: () => 'en', renderSetupSearchStatus() {}};
vm.createContext(context);
const start = source.indexOf('function applySystemStatusText(');
vm.runInContext(source.slice(start, source.indexOf('// Format a duration', start)), context);
vm.runInContext(settings.slice(settings.indexOf('function renderUiLocaleChrome('), settings.indexOf('function applyUiLocaleAndSearchStatus(')), context);
(async () => {
  const bar = document.getElementById('unsupported-python-banner'), text = document.getElementById('unsupported-python-text');
  const badge = document.getElementById('unsupported-python-badge'), short = document.getElementById('unsupported-python-badge-text');
  await context.updateSystemStats();
  assert.deepStrictEqual([bar.style.display, text.textContent, badge.hidden, short.textContent], ['none', '', true, '']);
  unsupported_python = {version: '3.10', oldest: '3.12'};
  await context.updateSystemStats();
  assert.deepStrictEqual([bar.style.display, badge.hidden], ['none', true], 'a server from before the update gives no day');
  assert.notStrictEqual(document.getElementById('sys-build-val').textContent, '', 'the rest of the page goes on');
  assert.notStrictEqual(document.getElementById('sys-disk-val').textContent, '', 'the rest of the page goes on');
  unsupported_python.last_day = '2027-02-28';
  await context.updateSystemStats();
  assert.deepStrictEqual([bar.style.display, badge.hidden], ['block', false]);
  assert.strictEqual(short.textContent, 'safety.shell.unsupported_python_badge: Python 3.10: updates until Feb 28, 2027');
  for (const fact of ['safety.shell.unsupported_python: ', 'Python 3.10', 'The version that you have now keeps working.',
                      'Only an update after February 28, 2027 may need Python 3.12 or newer.', 'click Update']) {
    assert(text.textContent.includes(fact), text.textContent);
  }
  bar.style.display = 'none';
  language = 'other ';
  await context.updateSystemStats();
  assert.strictEqual(bar.style.display, 'none', 'a later poll must not open what the user closed');
  assert.strictEqual(badge.hidden, false, 'the badge stays');
  assert(text.textContent.startsWith('other '), 'the text follows the language');
  language = 'third ';
  context.renderUiLocaleChrome();
  assert(text.textContent.startsWith('third ') && short.textContent.startsWith('third '), 'both follow the language at once, without a poll');
  assert.strictEqual(bar.style.display, 'none', 'another language must not open what the user closed');
  context.openUnsupportedPythonNotice();
  assert.deepStrictEqual([bar.style.display, bar.scrolled], ['block', 'block'], 'the badge opens the bar first and then scrolls to it');
  unsupported_python = null;
  await context.updateSystemStats();
  assert.deepStrictEqual([bar.style.display, badge.hidden], ['none', true], 'after the move to a newer Python both go away');
  context.renderUiLocaleChrome();
  assert.deepStrictEqual([bar.style.display, badge.hidden], ['none', true]);
  console.log(JSON.stringify('done'));
})();'''
        done = subprocess.run(['node', '-e', script, str(APP / 'static/js/app-kishirika-system-stats.js'), str(APP / 'static/js/app-settings.js')],
                              capture_output=True, text=True, timeout=20)
        self.assertEqual('"done"\n', done.stdout, done.stderr)

    def get_dates_on_the_page(self, day, zone):
        """Returns that day of the server's answer as the bar and the badge write it in each language, in a browser in that time zone."""
        script = r'''const fs = require('fs'), vm = require('vm'), source = fs.readFileSync(process.argv[1], 'utf8');
const start = source.indexOf('let _unsupportedPython = null'), dates = {bar: {}, badge: {}};
for (const language of ['en', 'es-419', 'zh-CN', 'ja']) {
  const context = {document: {getElementById: () => ({style: {}})}, getIntlUiLocale: () => language,
    t: (key, text, values) => values.last_day, applySystemStatusText: (id, text) => { dates[id.includes('badge') ? 'badge' : 'bar'][language] = text; }};
  vm.createContext(context);
  vm.runInContext(source.slice(start, source.indexOf('let _systemStatsPending', start)), context);
  vm.runInContext(`_unsupportedPython = {version: '3.10', oldest: '3.12', last_day: '${process.argv[2]}'}; renderUnsupportedPython()`, context);
}
console.log(JSON.stringify([new Date(0).getTimezoneOffset(), dates]));'''
        offset, dates = json.loads(subprocess.check_output(
            ['node', '-e', script, str(APP / 'static/js/app-kishirika-system-stats.js'), day], env={**os.environ, 'TZ': zone}, timeout=20))
        self.assertEqual(ZONES[zone], offset, 'node must use the time zone')
        return dates

    @given(st.dates(date(2026, 1, 1), date(2099, 12, 31)), st.sampled_from(sorted(ZONES)))
    @example(date.fromisoformat(LAST_DAY), 'Etc/GMT+12')
    @example(date.fromisoformat(LAST_DAY), 'Etc/GMT-14')
    def test_the_bar_and_the_badge_name_the_day_of_the_server_in_every_time_zone(self, day, zone):
        dates = self.get_dates_on_the_page(day.isoformat(), zone)
        self.assertEqual({'en': f'{MONTHS[0][day.month - 1]} {day.day}, {day.year}',
                          'es-419': f'{day.day} de {MONTHS[1][day.month - 1]} de {day.year}',
                          'zh-CN': f'{day.year}年{day.month}月{day.day}日', 'ja': f'{day.year}年{day.month}月{day.day}日'}, dates['bar'])
        # September can be "sep" or "sept" in Spanish.
        spanish = re.sub(r'(?<= sep)t(?= )', '', dates['badge'].pop('es-419'))
        self.assertEqual(f'{day.day} {MONTHS[1][day.month - 1][:3]} {day.year}', spanish)
        self.assertEqual({'en': f'{MONTHS[0][day.month - 1][:3]} {day.day}, {day.year}',
                          'zh-CN': f'{day.year}年{day.month}月{day.day}日', 'ja': f'{day.year}/{day.month:02}/{day.day:02}'}, dates['badge'])

    def test_every_text_names_the_same_last_day(self):
        dates = self.get_dates_on_the_page(LAST_DAY, 'Etc/UTC')['bar']
        for name, language, times in (('README.md', 'en', 2), ('README_ES.md', 'es-419', 2), ('README_CN.md', 'zh-CN', 2),
                                      ('README_JA.md', 'ja', 2), ('.github/CONTRIBUTING.md', 'en', 1)):
            with self.subTest(name=name):
                self.assertEqual(times, (ROOT / name).read_text(encoding='utf-8').count(dates[language]),
                                 f'{name} must name {dates[language]}, the day in app/python_support.py')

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

    def test_the_badge_is_a_button_beside_the_link_with_the_build_number(self):
        page = (APP / 'static/index.html').read_text(encoding='utf-8')
        block = page[page.index('<div class="navbar-brand-block'):]
        link, _, after = block[:block.index('</div>')].partition('</a>')
        self.assertIn('id="app-build-badge"', link)
        self.assertNotIn('unsupported-python-badge', link, 'a click on it would follow the link')
        self.assertIn('<button id="unsupported-python-badge" type="button" onclick="openUnsupportedPythonNotice()" hidden>', after)
        self.assertIn('<span id="unsupported-python-badge-text"></span>', after)
        self.assertNotIn('aria-label', after, 'its text is its name for a screen reader')
        self.assertRegex((APP / 'static/css/navbar-theme.css').read_text(encoding='utf-8'),
                         r'#unsupported-python-badge:focus-visible \{\s*outline-color: #fff;', 'the usual ring is too dark on the bar (#3521)')

    def test_every_path_of_the_type_check_names_a_file(self):
        text = (ROOT / 'tools/typecheck/ty-pilot.toml').read_text(encoding='utf-8')
        # AFTER-PY310: use tomllib.loads (3.11)
        listed = re.findall(r'^    "([^"]+)",$', text[text.index('include = ['):], re.MULTILINE)
        self.assertEqual(text.count('.py"'), len(listed), 'every path of the list was read')
        self.assertEqual(sorted(set(listed)), listed, 'sorted, and each path once')
        # ty skips a listed path that does not exist, so a renamed module would leave the check unnoticed.
        self.assertEqual([], [name for name in listed if not (ROOT / name).is_file()])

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
        # The one job for the day in python_support.py. Remove it here together with that file.
        self.assertEqual([('.github/workflows/old-python-start.yml', '3.10')],
                         sorted(row for row in fixed if tuple(map(int, row[1].split('.'))) < python_support.OLDEST_PYTHON))
        given = json.loads(subprocess.check_output(
            ['node', '-e', 'const file = require(process.argv[1]); console.log(JSON.stringify('
             '[file.OLDER_PYTHON, ...file.computers.map(computer => computer.python)]))', str(ROOT / 'python_environment.js')], text=True))
        for version in given:
            self.assertGreaterEqual(tuple(map(int, version.split('.'))), python_support.OLDEST_PYTHON,
                                    'the installer must not make an environment that is unsupported')


if __name__ == '__main__':
    unittest.main()
