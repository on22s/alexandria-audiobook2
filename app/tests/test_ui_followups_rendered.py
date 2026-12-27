"""Rendered #1938 controls and real browser audio decoding; no model calls."""
import base64
import contextlib
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen
import wave

from subprocess_ownership import (
    get_owned_exit_result, start_owned_subprocess, stop_owned_subprocess)
from tests.test_dropdown_layers import find_browser
from tests.test_table_themes import extract_function
from tests.frontend_source import build_frontend_js_dir

STATIC = Path(__file__).resolve().parents[1] / 'static'
_COMPLETION_GRACE_SECONDS = 0.5


def get_rendered_cases(width):
    source = (STATIC / 'index.html').read_text(encoding='utf-8')
    source = re.sub(r'<script\b[^>]*>.*?</script>', '', source, flags=re.S | re.I)
    source = re.sub(r'<link\b[^>]*>', '', source, flags=re.I)
    css = (STATIC / 'vendor/bootstrap-5.3.0/bootstrap.min.css').read_text(encoding='utf-8')
    source = source.replace('<style>', '<style>' + css + '</style><style>', 1)
    core = ((build_frontend_js_dir() / 'app-core.js')).read_text(encoding='utf-8')
    review = (STATIC / 'js/app-editor-review.js').read_text(encoding='utf-8')
    functions = re.search(r'const THEMES = \[[\s\S]*?\];', core).group(0)
    functions += '\n' + extract_function(core, 'applyTheme')
    functions += '\n' + extract_function(core, 'getThemeLabel')
    functions += '\n' + extract_function(core, 'renderThemeControl')
    functions += '\n' + review[review.index('let editorWaveformContext ='):review.index('function getEditorToolPanels(')]
    audio = io.BytesIO()
    with wave.open(audio, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b''.join(struct.pack('<h', int(1000 * math.sin(i * math.tau * 440 / 8000))) for i in range(32000)))
    functions = 'const chunkSnapshotBookToken = "synthetic-book";\n' + functions
    functions += '\nconst SYNTHETIC_WAV = ' + json.dumps('data:audio/wav;base64,' + base64.b64encode(audio.getvalue()).decode()) + ';\n'
    functions += "function t(key,english,values={}) { return english.replace(/\\{(\\w+)\\}/g,(_,name)=>values[name]); }\n"
    functions += Path(__file__).with_name('ui_followups_fixture.js').read_text(encoding='utf-8')
    source = source.replace('</body>', '<script>' + functions + '</script></body>')
    # Browser media decoding runs outside Chromium's virtual clock. Wait for
    # the fixture's completion receipt in real time instead of dumping the DOM
    # while loadedmetadata/decodeAudioData can still be pending.
    functions = """
    window.uiFollowupChecks.then(async () => {
        await fetch('/results', {method: 'POST', body:
            document.getElementById('followup-results').textContent});
    });
    """
    source = source.replace('</body>', '<script>' + functions + '</script></body>')
    data = get_browser_result(source, width)
    if data.get('error'):
        raise RuntimeError(data['error'])
    if len(data['rows']) != 8:
        raise RuntimeError('All eight themes must render')
    return data['rows']


def get_browser_exit_status(process, exit_notice):
    """Return an exited browser's status, or None while it still runs.

    The owned process is a reaper, so polling it alone misses a root browser
    that exited while a descendant lingered. The owner records the root status
    in `exit_notice` in that case.
    """
    poll = getattr(process, 'poll', None)
    if callable(poll):
        status = poll()
        if isinstance(status, int):
            return status
    return get_owned_exit_result(exit_notice)


def get_fixture_timeout_message(result, page_requested, exit_status, timeout):
    """Name the stage that stalled so startup is not blamed for a fixture hang."""
    prefix = 'Rendered follow-ups did not complete'
    if exit_status is not None:
        return prefix + f': browser exited with status {exit_status} before the fixture reported a result'
    wait = f'within {timeout:g}s plus the {_COMPLETION_GRACE_SECONDS:g}s completion grace'
    if 'stage' in result:
        return prefix + f" at {result['stage']!r} {wait}"
    if not page_requested:
        return prefix + f': browser did not request the page {wait}, so the fixture never started'
    return prefix + f': page loaded but the fixture reported no progress stage {wait}'


def get_browser_result(source, width, timeout=30, startup_timeout=None):
    if startup_timeout is None:
        startup_timeout = max(timeout, 90) if timeout > 0 else timeout
    completed = threading.Event()
    result = {}
    state = {'page_requested': False, 'fixture_started_at': None}
    diagnostics = '''<script>
    window.addEventListener('error', event => {
        fetch('/results', {method: 'POST', body: JSON.stringify({error: event.message})});
    });
    </script>'''
    document = (source.replace('<head>', '<head>' + diagnostics, 1) if '<head>' in source else diagnostics + source).encode('utf-8')

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle(self):
            try:
                super().handle()
            except ConnectionResetError:
                # Chromium may drop an idle keep-alive connection on shutdown.
                pass

        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == '/':
                state['page_requested'] = True
                if state['fixture_started_at'] is None:
                    state['fixture_started_at'] = time.monotonic()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(document)))
            self.end_headers()
            self.wfile.write(document)

        def do_POST(self):
            if self.path == '/progress':
                result['stage'] = self.rfile.read(int(self.headers['Content-Length'])).decode('utf-8')
                if state['fixture_started_at'] is None:
                    state['fixture_started_at'] = time.monotonic()
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path != '/results':
                self.send_error(404)
                return
            try:
                result['data'] = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            except (ValueError, KeyError) as error:
                result['data'] = {'error': str(error)}
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            completed.set()

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory(prefix='aa2-followups-') as directory:
                with tempfile.TemporaryFile() as errors:
                    exit_notice = Path(directory) / 'browser-exit.json'
                    browser = start_owned_subprocess([find_browser(), '--headless=new', '--disable-gpu',
                        '--no-sandbox', '--disable-dev-shm-usage', '--disable-background-networking',
                        '--no-first-run', '--no-default-browser-check',
                        '--user-data-dir=' + str(Path(directory) / 'profile'),
                        f'--window-size={width},1000', f'http://127.0.0.1:{server.server_port}/'],
                        stdout=subprocess.DEVNULL, stderr=errors,
                        start_new_session=os.name == 'posix', termination_grace=1,
                        exit_notice_path=str(exit_notice))
                    try:
                        # Measure browser startup separately from fixture run time
                        # so a slow headless Chromium launch does not consume the
                        # page's own deadline (#3792).
                        started = time.monotonic()
                        while True:
                            fixture_started = state['fixture_started_at']
                            active_timeout = timeout if fixture_started is not None else startup_timeout
                            anchor = fixture_started if fixture_started is not None else started
                            remaining = anchor + active_timeout - time.monotonic()
                            if completed.wait(max(0.0, min(0.25, remaining))):
                                return result['data']
                            exit_notice_error = None
                            try:
                                exit_status = get_browser_exit_status(browser, exit_notice)
                            except (OSError, ValueError) as error:
                                exit_status = None
                                exit_notice_error = error
                            fixture_started = state['fixture_started_at']
                            active_timeout = timeout if fixture_started is not None else startup_timeout
                            anchor = fixture_started if fixture_started is not None else started
                            if exit_status is None and time.monotonic() < anchor + active_timeout:
                                continue
                            # A result already on the wire may land just as the
                            # browser exits or the deadline passes.
                            if completed.wait(_COMPLETION_GRACE_SECONDS):
                                return result['data']
                            errors.seek(0)
                            diagnostics = errors.read().decode('utf-8', errors='replace')[-2000:]
                            label = ('browser stderr' if exit_status is not None
                                     else 'browser stderr (D-Bus warnings are advisory)')
                            reported_timeout = timeout if state['fixture_started_at'] is not None else startup_timeout
                            message = get_fixture_timeout_message(
                                result, state['page_requested'], exit_status, reported_timeout)
                            if exit_notice_error is not None:
                                message += f'; browser exit notice unavailable: {exit_notice_error}'
                            raise RuntimeError(
                                message + '; ' + label + ': ' + diagnostics) from exit_notice_error
                    finally:
                        try:
                            stop_owned_subprocess(browser, timeout=3, force_after_grace=True)
                        finally:
                            control = getattr(browser, '_alexandria_control', None)
                            if control is not None:
                                control.close()
        finally:
            server.shutdown()
            worker.join(timeout=5)


def get_localized_page_source():
    source = (STATIC / 'index.html').read_text(encoding='utf-8')
    source = re.sub(r'<script\b[^>]*>.*?</script>', '', source, flags=re.S | re.I)
    def stylesheet(match):
        filename = match.group(1).split('?')[0].removeprefix('/static/')
        return '<style>' + (STATIC / filename).read_text(encoding='utf-8') + '</style>'
    source = re.sub(r'<link\b[^>]*href="(/static/[^\"]+)"[^>]*>', stylesheet, source)
    return source


class RenderedUiFollowupTests(unittest.TestCase):
    def test_audio_timer_keeps_neighboring_navbar_items_in_place(self):
        self.check_timer_layout(['9/345', '10/345', '100/345'])

    def test_batch_progress_keeps_neighboring_navbar_items_in_place(self):
        self.check_timer_layout(['item 1/12 (9/345)', 'item 1/12 (10/345)', 'item 12/12 (345/345)'])

    def check_timer_layout(self, progress):
        source = get_localized_page_source()
        workbench = (STATIC / 'js/app-kishirika-system-stats.js').read_text(encoding='utf-8')
        scripts = (STATIC / 'js/app-i18n.js').read_text(encoding='utf-8')
        scripts += '\n' + extract_function(workbench, 'applySystemStatusText')
        scripts += workbench[workbench.index('        function formatDuration('):
                             workbench.index('        async function updateEtaStatus(')]
        for locale in ('zh-CN', 'ja', 'es-419'):
            messages = json.loads((STATIC / f'i18n/ui.{locale}.json').read_text(encoding='utf-8'))
            scripts += '\nuiCatalogs.set(' + json.dumps(locale) + ',{messages:' + json.dumps(messages) + '});'
        scripts += '\nconst progress = ' + json.dumps(progress) + ';'
        scripts += r'''
        const node = id => document.getElementById(id);
        node('sys-eta').style.display = 'flex';
        const value = node('sys-eta-val'), pill = value.closest('.status-pill');
        const measurements = [];
        for (const locale of UI_SUPPORTED_LOCALES) {
            document.documentElement.lang = uiLocale = locale;
            for (const field of ['eta_seconds', 'elapsed_seconds', null]) {
                _etaStatusSnapshot = {running:true, label:'Audio generation'};
                const rows = [0, 9, 10, 59, 60, 69, 70, 600, 3599, 3600, 4200, 36000, 86399].map(seconds => {
                    if (field) { _etaStatusSnapshot[field] = seconds; }
                    _etaStatusSnapshot.progress = progress[seconds < 10 ? 0 : seconds < 70 ? 1 : 2];
                    renderEtaLocaleChrome();
                    const range = document.createRange();
                    range.selectNodeContents(value);
                    const selection = document.getSelection();
                    selection.removeAllRanges();
                    selection.addRange(range);
                    const positions = ['theme-toggle', 'sys-build', 'sys-eta', 'sys-gpu', 'sys-disk'].map(id => {
                        const {x,y,width,height} = node(id).getBoundingClientRect();
                        return [x,y,width,height];
                    });
                    return {positions, text:value.textContent, selected:selection.toString(),
                        spill:node('sys-eta').getBoundingClientRect().right > pill.getBoundingClientRect().right,
                        overflow:document.documentElement.scrollWidth > innerWidth};
                });
                measurements.push({locale, field, rows});
            }
        }
        fetch('/results', {method:'POST', body:JSON.stringify(measurements)});
        '''
        source = source.replace('</body>', '<script>' + scripts + '</script></body>')
        for width in (1024, 1440, 1920):
            results = get_browser_result(source, width)
            self.assertIsInstance(results, list, results)
            for group in results:
                with self.subTest(width=width, locale=group['locale'], field=group['field']):
                    first = group['rows'][0]['positions']
                    self.assertTrue(all(item_width > 0 for _, _, item_width, _ in first))
                    self.assertIn(progress[0], group['rows'][0]['text'])
                    self.assertIn(progress[-1], group['rows'][-1]['text'])
                    if group['locale'] == 'en' and group['field']:
                        self.assertIn('23h 59m', group['rows'][-1]['text'])
                    for row in group['rows']:
                        self.assertEqual(first, row['positions'], row['text'])
                        self.assertEqual(row['text'], row['selected'])
                        self.assertFalse(row['spill'], row['text'])
                        self.assertFalse(row['overflow'], row['text'])

    def test_populated_collection_keeps_locale_overflow_inside_its_container(self):
        from collection_overview import _unreadable_book_row
        source = get_localized_page_source()
        scripts = (STATIC / 'js/app-i18n.js').read_text(encoding='utf-8')
        scripts += '\n' + (STATIC / 'js/app-workspace.js').read_text(encoding='utf-8')
        for locale in ('zh-CN', 'ja', 'es-419'):
            messages = json.loads((STATIC / f'i18n/ui.{locale}.json').read_text(encoding='utf-8'))
            scripts += '\nuiCatalogs.set(' + json.dumps(locale) + ',{messages:' + json.dumps(messages) + '});'
        row = _unreadable_book_row('.', 'SYNTHETIC Locale Evidence', ValueError())
        scripts += '\nconst row=' + json.dumps(row) + ';\n' + r'''
        (async()=>{
            const rows=[];
            for(const pane of document.querySelectorAll('.tab-content')){pane.style.display='none';}
            document.getElementById('home-tab').style.display='block';
            for(const locale of ['en','zh-CN','ja','es-419','qps-ploc']){
                await applyUiLocale(locale);
                renderCollectionOverview([row]);
                await new Promise(resolve=>requestAnimationFrame(resolve));
                const container=document.getElementById('workspace-collection');
                rows.push({locale,width:innerWidth,scroll:document.documentElement.scrollWidth,
                           overflow:getComputedStyle(container).overflowX,text:container.textContent});
            }
            await fetch('/results',{method:'POST',body:JSON.stringify({rows})});
        })();
        '''
        source = source.replace('</body>', '<script>' + scripts + '</script></body>')
        for width in (390, 1440):
            frame = '<iframe style="border:0;width:' + str(width) + 'px;height:1000px" srcdoc="' + html.escape(source, quote=True) + '"></iframe>'
            result = get_browser_result(frame, 1600)
            self.assertNotIn('error', result, result)
            self.assertEqual(5, len(result['rows']))
            for row in result['rows']:
                with self.subTest(width=width, locale=row['locale']):
                    self.assertLessEqual(row['scroll'], row['width'])
                    self.assertEqual('auto', row['overflow'])
                    if row['locale'] != 'en':
                        self.assertNotIn('Inspect saved book', row['text'])

    def test_script_header_wraps_in_all_locales_at_phone_and_desktop_widths(self):
        source = get_localized_page_source()
        scripts = (STATIC / 'js/app-i18n.js').read_text(encoding='utf-8')
        for locale in ('zh-CN', 'ja', 'es-419'):
            messages = json.loads((STATIC / f'i18n/ui.{locale}.json').read_text(encoding='utf-8'))
            scripts += '\nuiCatalogs.set(' + json.dumps(locale) + ',{messages:' + json.dumps(messages) + '});'
        scripts += r'''
        (async()=>{
            const rows=[];
            for(const pane of document.querySelectorAll('.tab-content')){pane.style.display='none';}
            document.getElementById('script-tab').style.display='block';
            for(const locale of ['en','zh-CN','ja','es-419','qps-ploc']){
                applyUiLocale(locale);
                await new Promise(resolve=>requestAnimationFrame(resolve));
                const target=document.getElementById('script-batch-mode').closest('.form-switch').getBoundingClientRect();
                rows.push({locale,width:innerWidth,scroll:document.documentElement.scrollWidth,right:target.right,height:target.height});
            }
            await fetch('/results',{method:'POST',body:JSON.stringify({rows})});
        })();
        '''
        source = source.replace('</body>', '<script>' + scripts + '</script></body>')
        for width in (390, 1440):
            frame = '<iframe style="border:0;width:' + str(width) + 'px;height:1000px" srcdoc="' + html.escape(source, quote=True) + '"></iframe>'
            result = get_browser_result(frame, 1600)
            self.assertNotIn('error', result, result)
            self.assertEqual(5, len(result['rows']))
            for row in result['rows']:
                with self.subTest(width=width, locale=row['locale']):
                    self.assertEqual(width, row['width'])
                    self.assertLessEqual(row['scroll'], width, row)
                    self.assertLessEqual(row['right'], width, row)
                    if width == 390:
                        self.assertGreaterEqual(row['height'], 44, row)

    def test_the_badge_for_an_old_python_fits_under_the_build_number(self):
        """In every language, at every width: nothing overlaps, and the menu stays where it is without the badge."""
        source = get_localized_page_source()
        scripts = (STATIC / 'js/app-i18n.js').read_text(encoding='utf-8')
        for locale in ('zh-CN', 'ja', 'es-419'):
            messages = json.loads((STATIC / f'i18n/ui.{locale}.json').read_text(encoding='utf-8'))
            scripts += '\nuiCatalogs.set(' + json.dumps(locale) + ',{messages:' + json.dumps(messages) + '});'
        workbench = (STATIC / 'js/app-kishirika-system-stats.js').read_text(encoding='utf-8')
        scripts += '\n' + workbench[workbench.index('function applySystemStatusText('):workbench.index('let _systemStatsPending')]
        scripts += r'''
        (async()=>{
            const rows=[],nav=document.querySelector('nav.navbar'),badge=document.getElementById('unsupported-python-badge'),toggler=nav.querySelector('.navbar-toggler');
            const box=element=>{const r=element.getBoundingClientRect();return [r.left,r.top,r.right,r.bottom];};
            const others=()=>[...nav.querySelectorAll('.navbar-brand,.navbar-toggler,.me-auto>.nav-item,#theme-toggle,.status-cluster')].filter(element=>element.getClientRects().length);
            for(const width of [360,768,992,1280,1400,1920]){
                frameElement.style.width=width+'px';
                document.getElementById('app-build-badge').textContent=width===360?'dd02ced4 · feature/a-branch-with-a-long-name':'dd02ced4 · main';
                for(const theme of ['light','night']){
                    if(theme==='light'){document.documentElement.removeAttribute('data-theme');}else{document.documentElement.dataset.theme=theme;}
                    for(const locale of ['en','zh-CN','ja','es-419']){
                        await applyUiLocale(locale);
                        _unsupportedPython=null;renderUnsupportedPython();
                        const before=others().map(element=>box(element)[0]),hidden=!badge.getClientRects().length;
                        _unsupportedPython={version:'3.10',oldest:'3.12',last_day:'2027-02-28'};renderUnsupportedPython();
                        await new Promise(resolve=>requestAnimationFrame(resolve));
                        const [left,top,right,bottom]=box(badge),text=badge.firstElementChild,shown=box(text);
                        rows.push({locale,theme,width:innerWidth,hidden,scroll:document.documentElement.scrollWidth,left,right,height:bottom-top,
                                   moved:JSON.stringify(before)!==JSON.stringify(others().map(element=>box(element)[0])),
                                   overlaps:others().filter(element=>{const r=box(element);return Math.min(r[2],right)-Math.max(r[0],left)>.5&&Math.min(r[3],bottom)-Math.max(r[1],top)>.5;}).map(element=>element.className),
                                   cut:text.scrollWidth>text.clientWidth+1||shown[2]>right+.5||shown[3]>bottom+.5,under:top>=box(document.getElementById('app-build-badge'))[3],
                                   menuBeside:!toggler.getClientRects().length||box(toggler)[0]>=right});
                    }
                }
            }
            await fetch('/results',{method:'POST',body:JSON.stringify({rows})});
        })();
        '''
        source = source.replace('</body>', '<script>' + scripts + '</script></body>')
        result = get_browser_result('<iframe style="border:0;height:1000px" srcdoc="' + html.escape(source, quote=True) + '"></iframe>', 2000)
        self.assertNotIn('error', result, result)
        self.assertEqual(48, len(result['rows']))
        self.assertEqual({360, 768, 992, 1280, 1400, 1920}, {row['width'] for row in result['rows']})
        for row in result['rows']:
            with self.subTest(width=row['width'], locale=row['locale'], theme=row['theme']):
                self.assertTrue(row['hidden'], 'on a supported Python it takes no space')
                self.assertEqual([], row['overlaps'], row)
                self.assertFalse(row['moved'] or row['cut'], row)
                self.assertTrue(row['under'] and row['menuBeside'], row)
                self.assertGreaterEqual(row['left'], 0, row)
                self.assertLessEqual(row['right'], row['width'], row)
                self.assertLessEqual(row['scroll'], row['width'], row)
                self.assertGreaterEqual(row['height'], 44 if row['width'] == 360 else 16, row)

    def test_browser_tree_stops_before_profile_cleanup_on_success_and_timeout(self):
        temporary_directory = tempfile.TemporaryDirectory
        for reply in (True, False):
            with self.subTest(reply=reply):
                state = {'stopped': False}
                browser = Mock()
                browser._alexandria_control = Mock()

                @contextlib.contextmanager
                def profile_directory(**kwargs):
                    with temporary_directory(**kwargs) as directory:
                        try:
                            yield directory
                        finally:
                            self.assertTrue(state['stopped'], 'profile cleanup preceded descendant teardown')
                            browser._alexandria_control.close.assert_called_once_with()

                def start(command, **kwargs):
                    if reply:
                        request = Request(command[-1] + 'results', data=b'{"finished": true}', method='POST')
                        with urlopen(request, timeout=5) as response:
                            self.assertEqual(204, response.status)
                    return browser

                def stop(process, **kwargs):
                    self.assertIs(browser, process)
                    state['stopped'] = True

                with patch(__name__ + '.find_browser', return_value='fixture-browser'), \
                     patch(__name__ + '.tempfile.TemporaryDirectory', side_effect=profile_directory), \
                     patch(__name__ + '.subprocess.Popen', side_effect=start), \
                     patch(__name__ + '.start_owned_subprocess', side_effect=start, create=True), \
                     patch(__name__ + '.stop_owned_subprocess', side_effect=stop, create=True):
                    if reply:
                        self.assertEqual({'finished': True}, get_browser_result('', 500, timeout=5))
                    else:
                        with self.assertRaisesRegex(
                                RuntimeError,
                                'did not complete: browser did not request the page'):
                            get_browser_result('', 500, timeout=0)

    def test_exited_browser_fails_fast_instead_of_waiting_for_the_fixture(self):
        # A real child that rejects the Chromium flags exits 2 at launch. The
        # harness must report that exit, not a page-startup timeout.
        with patch(__name__ + '.find_browser', return_value=sys.executable):
            started = time.monotonic()
            with self.assertRaisesRegex(
                    RuntimeError,
                    'did not complete: browser exited with status 2 before the fixture'):
                get_browser_result('', 500)
            self.assertLess(time.monotonic() - started, 10)

    def test_loaded_page_without_a_result_names_the_stalled_stage(self):
        for stage in (None, 'decoding waveform'):
            with self.subTest(stage=stage):
                browser = Mock()
                browser._alexandria_control = Mock()
                browser.poll.return_value = None

                def start(command, **kwargs):
                    if stage is None:
                        with urlopen(command[-1], timeout=5) as response:
                            self.assertEqual(200, response.status)
                    else:
                        request = Request(command[-1] + 'progress', data=stage.encode(), method='POST')
                        with urlopen(request, timeout=5) as response:
                            self.assertEqual(204, response.status)
                    return browser

                expected = ('did not complete: page loaded but the fixture reported no progress stage'
                            if stage is None else "did not complete at 'decoding waveform'")
                with patch(__name__ + '.find_browser', return_value='fixture-browser'), \
                     patch(__name__ + '.start_owned_subprocess', side_effect=start, create=True), \
                     patch(__name__ + '.stop_owned_subprocess', side_effect=lambda *a, **k: None,
                           create=True):
                    with self.assertRaisesRegex(RuntimeError, re.escape(expected)):
                        get_browser_result('', 500, timeout=0)

    def test_browser_exit_notice_is_read_when_the_reaper_outlives_the_root(self):
        browser = Mock()
        browser._alexandria_control = Mock()
        browser.poll.return_value = None
        with patch(__name__ + '.find_browser', return_value='fixture-browser'), \
             patch(__name__ + '.start_owned_subprocess', side_effect=lambda *a, **k: browser,
                   create=True), \
             patch(__name__ + '.get_owned_exit_result', return_value=9), \
             patch(__name__ + '.stop_owned_subprocess', side_effect=lambda *a, **k: None,
                   create=True):
            with self.assertRaisesRegex(
                    RuntimeError,
                    'did not complete: browser exited with status 9 before the fixture'):
                get_browser_result('', 500, timeout=0)

    def test_browser_result_can_arrive_during_completion_grace(self):
        completed = Mock()
        browser = Mock()
        browser.poll.return_value = 2
        waits = []

        def start(command, **kwargs):
            def wait(seconds):
                waits.append(seconds)
                if seconds == 0:
                    return False
                request = Request(command[-1] + 'results', data=b'{"finished": true}', method='POST')
                with urlopen(request, timeout=5) as response:
                    self.assertEqual(204, response.status)
                return True

            completed.wait.side_effect = wait
            return browser

        with patch(__name__ + '.threading', wraps=threading) as fixture_threading, \
             patch(__name__ + '.find_browser', return_value='fixture-browser'), \
             patch(__name__ + '.start_owned_subprocess', side_effect=start), \
             patch(__name__ + '.stop_owned_subprocess') as stop:
            fixture_threading.Event.return_value = completed
            self.assertEqual({'finished': True}, get_browser_result('', 500, timeout=0))

        self.assertEqual([0, 0.5], waits)
        completed.set.assert_called_once_with()
        stop.assert_called_once_with(browser, timeout=3, force_after_grace=True)
        browser._alexandria_control.close.assert_called_once_with()

    def test_browser_exit_notice_error_preserves_fixture_diagnostics(self):
        for cause in (ValueError, OSError):
            with self.subTest(cause=cause.__name__):
                browser = Mock()
                browser.poll.return_value = None

                def start(command, *, exit_notice_path, **kwargs):
                    notice = Path(exit_notice_path)
                    if cause is ValueError:
                        notice.write_text('{', encoding='utf-8')
                    else:
                        notice.mkdir()
                    return browser

                with patch(__name__ + '.find_browser', return_value='fixture-browser'), \
                     patch(__name__ + '.start_owned_subprocess', side_effect=start), \
                     patch(__name__ + '.stop_owned_subprocess') as stop:
                    with self.assertRaisesRegex(
                            RuntimeError, r'browser did not request the page within 0s plus the '
                                          r'0\.5s completion grace.*browser exit notice unavailable') as raised:
                        get_browser_result('', 500, timeout=0)

                self.assertIsInstance(raised.exception.__cause__, cause)
                stop.assert_called_once_with(browser, timeout=3, force_after_grace=True)
                browser._alexandria_control.close.assert_called_once_with()

    def test_slow_browser_startup_gets_its_own_budget_while_stalled_page_still_times_out(self):
        for post_result in (True, False):
            with self.subTest(post_result=post_result):
                browser = Mock()
                browser._alexandria_control = Mock()
                browser.poll.return_value = None
                worker_errors = []

                def start(command, browser=browser, send_result=post_result, errors=worker_errors, **kwargs):
                    url = command[-1]

                    def delayed(target=url, send=send_result, caught=errors):
                        try:
                            # Longer than the 0.2 s page limit plus the 0.5 s completion grace.
                            time.sleep(1.5)
                            with urlopen(target, timeout=5) as response:
                                self.assertEqual(200, response.status)
                            if send:
                                time.sleep(0.05)
                                request = Request(target + 'results', data=b'{"finished": true}', method='POST')
                                with urlopen(request, timeout=5) as response:
                                    self.assertEqual(204, response.status)
                        except (OSError, AssertionError) as error:
                            caught.append(error)

                    threading.Thread(target=delayed, daemon=True).start()
                    return browser

                with patch(__name__ + '.find_browser', return_value='fixture-browser'), \
                     patch(__name__ + '.start_owned_subprocess', side_effect=start), \
                     patch(__name__ + '.stop_owned_subprocess', side_effect=lambda *a, **k: None):
                    if post_result:
                        self.assertEqual(
                            {'finished': True},
                            get_browser_result('', 500, timeout=0.2, startup_timeout=10.0),
                        )
                    else:
                        with self.assertRaisesRegex(
                                RuntimeError,
                                r'page loaded but the fixture reported no progress stage within 0\.2s'):
                            get_browser_result('', 500, timeout=0.2, startup_timeout=10.0)
                self.assertEqual([], worker_errors)

    def test_browser_waits_for_async_fixture_completion(self):
        source = """<script>
        setTimeout(async () => {
            await fetch('/results', {method: 'POST', body: JSON.stringify({finished: true})});
        }, 750);
        </script>"""
        self.assertEqual({'finished': True}, get_browser_result(source, 500))

    def test_waveform_seek_decode_and_theme_states_at_desktop_width(self):
        for case in get_rendered_cases(1280):
            with self.subTest(theme=case['theme']):
                self.assertTrue(all(value for key, value in case.items() if key != 'theme'), case)

    def test_metrics_remain_available_on_compact_navigation(self):
        for case in get_rendered_cases(500):
            with self.subTest(theme=case['theme']):
                self.assertTrue(case['buildVisible'] and case['badges'], case)
