"""Regression tests for theme mascot and Script artwork visibility (#4350).

Unlike tests.test_pixel_art, this module simulates applyUiCatalog() wrapping
every static data-i18n="safety.*" node in .ui-safety-primary and resetAbsPreview()
populating #abs-status with safety.abs.preview_cleared, matching live app boot.
"""
import json
from pathlib import Path
import subprocess
import unittest

from tests.test_pixel_art import (
    INDEX,
    STATIC,
    THEME_ART,
    THEMES,
    get_styled_page,
    render_frames,
)

ALL_TABS = (
    'home-tab',
    'setup-tab',
    'script-tab',
    'voices-tab',
    'designer-tab',
    'casting-tab',
    'preparer-tab',
    'voicelab-tab',
    'training-tab',
    'dataset-builder-tab',
    'editor-tab',
    'audio-tab',
    'reports-tab',
)

CHECKS = r'''
const themes = __THEMES__, tabs = __TABS__, whole = document.body.innerHTML;
const $ = selector => {
    const found = document.querySelectorAll(selector);
    if (found.length !== 1) { throw new Error(`${selector}: ${found.length} elements`); }
    return found[0];
};
const setTheme = theme => {
    if (theme === 'light') { document.documentElement.removeAttribute('data-theme'); }
    else { document.documentElement.setAttribute('data-theme', theme); }
};
// Mirror applyUiCatalog() in app-i18n.js for safety.* nodes and resetAbsPreview() in app-audiobookshelf.js.
const applyRuntimeSafetyMarkup = () => {
    for (const node of document.querySelectorAll('[data-i18n^="safety."]')) {
        const span = document.createElement('span');
        span.className = 'ui-safety-primary';
        span.textContent = node.textContent;
        node.replaceChildren(span);
    }
    const absStatus = document.getElementById('abs-status');
    if (absStatus) {
        const span = document.createElement('span');
        span.className = 'ui-safety-primary';
        span.textContent = 'Preview cleared. Preview the destination and file again before sending.';
        absStatus.replaceChildren(span);
    }
};
const openTab = (tabId, change = '') => {
    document.body.innerHTML = whole;
    applyRuntimeSafetyMarkup();
    const tab = $(`#${tabId}`);
    for (const other of document.querySelectorAll('.tab-content')) {
        other.style.display = other === tab ? '' : 'none';
    }
    if (change) { new Function('$', change)($); }
    return tab;
};
const read = slot => {
    if (!slot || !slot.getClientRects().length) { return null; }
    const cs = getComputedStyle(slot);
    const bs = getComputedStyle(slot, '::before');
    const box = slot.getBoundingClientRect();
    const parentBox = slot.parentElement.getBoundingClientRect();
    return {
        visible: cs.visibility === 'visible',
        pic: (bs.backgroundImage.match(/([a-z_]+)\.png/) || [])[1] || null,
        loops: bs.animationIterationCount,
        movement: bs.animationName,
        position: cs.position,
        left: box.left,
        right: box.right,
        top: box.top,
        bottom: box.bottom,
        mainRight: parentBox.right,
        mainBottom: parentBox.bottom,
        inside: box.bottom <= parentBox.bottom + 0.5,
        scrollWidth: document.documentElement.scrollWidth,
    };
};

const result = {
    width: innerWidth,
    tabs: {},
    themeTabs: {},
    switches: [],
    scriptStates: {},
    audioStates: {},
    castingStates: {},
    safetyErrors: {},
    staticSafetyIds: [],
};
try {
    setTheme('cyberpunk');
    for (const tabId of tabs) {
        openTab(tabId);
        const tabEl = $(`#${tabId}`);
        result.tabs[tabId] = {
            safetyCount: tabEl.querySelectorAll('.ui-safety-primary').length,
            mascot: read($('[data-pixel-art="mascot"]')),
        };
    }

    // All 8 themes on Script, Result (#audio-tab), and Casting (#casting-tab).
    for (const theme of themes) {
        result.themeTabs[theme] = {};
        for (const [tabId, change] of [
            ['script-tab', "$('#upload-status').innerHTML = '<span class=\"text-success\">Loaded: book.txt</span>'; $('#script-ingest-feedback').dataset.state = 'snapshot';"],
            ['audio-tab', ''],
            ['casting-tab', "$('#casting-results').innerHTML = '<div class=\"row\"><p>Voice</p></div>';"],
        ]) {
            openTab(tabId, change);
            setTheme(theme);
            result.themeTabs[theme][tabId] = read($('[data-pixel-art="mascot"]'));
        }
    }

    // Repeated tab switching keeps Script storybook and theme mascot intact without resetting DOM.
    document.body.innerHTML = whole;
    applyRuntimeSafetyMarkup();
    setTheme('cyberpunk');
    const show = id => {
        const tab = $(`#${id}`);
        for (const other of document.querySelectorAll('.tab-content')) {
            other.style.display = other === tab ? '' : 'none';
        }
    };
    $('#upload-status').innerHTML = '<span class="text-success">Loaded: book.txt</span>';
    for (const [tabId, ingestState] of [
        ['setup-tab', ''],
        ['script-tab', 'checking'],
        ['script-tab', 'snapshot'],
        ['audio-tab', 'snapshot'],
        ['casting-tab', 'snapshot'],
        ['script-tab', 'checking'],
        ['script-tab', 'saved'],
        ['script-tab', 'checking'],
        ['script-tab', 'empty'],
    ]) {
        show(tabId);
        $('#script-ingest-feedback').dataset.state = ingestState;
        result.switches.push({
            tabId,
            ingestState,
            upload: read($('[data-pixel-art="upload"]')),
            mascot: read($('[data-pixel-art="mascot"]')),
        });
    }

    // Script tab upload + ingest states.
    for (const [name, change] of [
        ['idle', ''],
        ['loaded_success', "$('#upload-status').innerHTML = '<span class=\"text-success\">Loaded: book.txt</span>';"],
        ['loading_info', "$('#upload-status').innerHTML = '<span class=\"text-info\">Loading...</span>';"],
        ['ingest_checking', "$('#script-ingest-feedback').dataset.state = 'checking';"],
        ['ingest_empty', "$('#script-ingest-feedback').dataset.state = 'empty';"],
        ['ingest_saved', "$('#script-ingest-feedback').dataset.state = 'saved';"],
        ['ingest_snapshot', "$('#script-ingest-feedback').dataset.state = 'snapshot';"],
        ['ingest_unavailable', "$('#script-ingest-feedback').dataset.state = 'unavailable';"],
        ['upload_danger', "$('#upload-status').innerHTML = '<span class=\"text-danger\">Failed</span>';"],
        ['upload_warning', "$('#upload-status').innerHTML = '<span class=\"text-success\">Loaded</span><span class=\"text-warning\">warn</span>';"],
        ['upload_plain', "$('#upload-status').textContent = 'refused';"],
        ['script_progress', "$('#script-progress').hidden = false;"],
        ['status_danger', "$('#cast-list-status').innerHTML = '<span class=\"text-danger\">err</span>';"],
    ]) {
        openTab('script-tab', change);
        setTheme('cyberpunk');
        result.scriptStates[name] = {
            upload: read($('[data-pixel-art="upload"]')),
            mascot: read($('[data-pixel-art="mascot"]')),
        };
    }

    // Result tab states (with static safety.abs.* and resetAbsPreview() active).
    for (const [name, change] of [
        ['empty', ''],
        ['book_no_log', "$('#audio-player-container').style.display = 'block';"],
        ['book_with_log', "$('#audio-player-container').style.display = 'block'; $('#audio-logs').textContent = 'done';"],
        ['check_failed', "$('#audio-empty-state').dataset.i18n = 'audio.final.check-failed';"],
        ['readalong_stopped', "$('#readalong-status').dataset.build = 'stopped';"],
        ['readaloud_stopped', "$('#readaloud-status').dataset.build = 'stopped';"],
        ['abs_failed', "$('#abs-status').dataset.state = 'failed';"],
        ['chapter_danger', "$('#chapter-status').innerHTML = '<span class=\"text-danger\">err</span>';"],
    ]) {
        openTab('audio-tab', change);
        setTheme('cyberpunk');
        result.audioStates[name] = {
            result: read($('[data-pixel-art="result"]')),
            mascot: read($('[data-pixel-art="mascot"]')),
        };
    }

    // Casting tab states (with static safety.casting.similarity_unavailable active).
    for (const [name, change] of [
        ['empty', ''],
        ['loaded', "$('#casting-results').innerHTML = '<div class=\"row\"><p>Voice</p></div>';"],
    ]) {
        openTab('casting-tab', change);
        setTheme('cyberpunk');
        result.castingStates[name] = {
            casting: read($('[data-pixel-art="casting"]')),
            mascot: read($('[data-pixel-art="mascot"]')),
        };
    }

    // Genuine dynamic .ui-safety-primary error/warning containers still hide the mascot.
    for (const [name, tabId, targetSel] of [
        ['workspace_feedback', 'home-tab', '#workspace-feedback'],
        ['setup_preview_unmanaged', 'setup-tab', '#setup-preview-unmanaged'],
        ['readalong_status', 'audio-tab', '#readalong-status'],
        ['readaloud_status', 'audio-tab', '#readaloud-status'],
    ]) {
        openTab(tabId, `const s = document.createElement('span'); s.className = 'ui-safety-primary'; s.textContent = 'err'; $('${targetSel}').replaceChildren(s);`);
        setTheme('cyberpunk');
        result.safetyErrors[name] = read($('[data-pixel-art="mascot"]'));
    }

    // Record static safety.* node ids for the guard test.
    document.body.innerHTML = whole;
    result.staticSafetyIds = [...document.querySelectorAll('[data-i18n^="safety."]')].map(e => ({
        id: e.id || '',
        key: e.getAttribute('data-i18n'),
        closestId: e.closest('[id]')?.id || '',
    }));
} catch (error) {
    result.error = String(error.stack || error);
}
parent.postMessage(result, '*');
'''


def render_visibility_checks(reduced_motion=False, widths=(1280, 1120, 1119, 390)):
    page = get_styled_page()
    checks = CHECKS.replace('__THEMES__', json.dumps(THEMES)).replace('__TABS__', json.dumps(ALL_TABS))
    page = page.replace('</body>', f'<script>{checks}</script></body>')
    results = render_frames([(width, page) for width in widths], reduced_motion)
    return {row['width']: row for row in results}


class MascotVisibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = render_visibility_checks()
        cls.still = render_visibility_checks(reduced_motion=True, widths=(1280,))[1280]

    def test_mascot_visible_across_all_tabs_with_runtime_safety_markup(self):
        desktop = self.pages[1280]
        self.assertEqual(9, desktop['tabs']['script-tab']['safetyCount'])
        self.assertEqual(1, desktop['tabs']['casting-tab']['safetyCount'])
        self.assertEqual(3, desktop['tabs']['audio-tab']['safetyCount'])
        for width in (1280, 1120, 1119, 390):
            page = self.pages[width]
            for tab_id in ALL_TABS:
                with self.subTest(width=width, tab=tab_id):
                    m = page['tabs'][tab_id]['mascot']
                    self.assertTrue(m['visible'], m)
                    self.assertEqual('neonsign', m['pic'])
                    self.assertLessEqual(m['right'], width)
                    self.assertLessEqual(m['scrollWidth'], width)
                    if width >= 1120:
                        self.assertEqual('absolute', m['position'])
                        self.assertGreaterEqual(m['left'], m['mainRight'] + 7.5)
                    else:
                        self.assertEqual('static', m['position'])
                        self.assertTrue(m['inside'], m)

    def test_all_eight_themes_show_mascot_on_script_result_and_casting(self):
        for width in (1280, 390):
            page = self.pages[width]
            for theme, (mascot, _, m_loops, m_play, _, _) in THEME_ART.items():
                for tab_id, expected_loops in (
                    ('script-tab', '0'),
                    ('audio-tab', '0'),
                    ('casting-tab', m_loops),
                ):
                    with self.subTest(width=width, theme=theme, tab=tab_id):
                        m = page['themeTabs'][theme][tab_id]
                        self.assertTrue(m['visible'], m)
                        self.assertEqual((mascot, expected_loops, m_play), (m['pic'], m['loops'], m['movement']))

    def test_tab_switching_keeps_storybook_and_mascot_visible(self):
        for row in self.pages[1280]['switches']:
            with self.subTest(tab=row['tabId'], ingest=row['ingestState']):
                self.assertTrue(row['mascot']['visible'], row)
                if row['tabId'] == 'script-tab':
                    self.assertTrue(row['upload']['visible'], row)
                    self.assertEqual('storybook', row['upload']['pic'])
                    self.assertEqual('0', row['mascot']['loops'])

    def test_script_upload_hides_only_for_error_warning_plain_or_active_progress(self):
        states = self.pages[1280]['scriptStates']
        for name in ('idle', 'loaded_success', 'loading_info', 'ingest_checking', 'ingest_empty', 'ingest_saved', 'ingest_snapshot'):
            with self.subTest(visible_state=name):
                self.assertTrue(states[name]['upload']['visible'], states[name])
                self.assertTrue(states[name]['mascot']['visible'], states[name])
                self.assertEqual('0', states[name]['mascot']['loops'])
        for name in ('upload_danger', 'upload_warning', 'upload_plain', 'script_progress'):
            with self.subTest(upload_hidden_state=name):
                self.assertFalse(states[name]['upload']['visible'], states[name])
        for name in ('ingest_unavailable', 'status_danger'):
            with self.subTest(both_hidden_state=name):
                self.assertFalse(states[name]['upload']['visible'], states[name])
                self.assertFalse(states[name]['mascot']['visible'], states[name])

    def test_result_and_casting_mascot_motion_and_error_hiding(self):
        audio = self.pages[1280]['audioStates']
        self.assertEqual((True, '0'), (audio['empty']['mascot']['visible'], audio['empty']['mascot']['loops']))
        self.assertEqual((True, '0'), (audio['book_no_log']['mascot']['visible'], audio['book_no_log']['mascot']['loops']))
        self.assertEqual((True, '1'), (audio['book_with_log']['mascot']['visible'], audio['book_with_log']['mascot']['loops']))
        for name in ('check_failed', 'readalong_stopped', 'readaloud_stopped', 'abs_failed', 'chapter_danger'):
            with self.subTest(audio_error=name):
                self.assertFalse(audio[name]['mascot']['visible'], audio[name])
                self.assertFalse(audio[name]['result']['visible'], audio[name])
        casting = self.pages[1280]['castingStates']
        self.assertEqual((True, '0'), (casting['empty']['mascot']['visible'], casting['empty']['mascot']['loops']))
        self.assertEqual((True, '1'), (casting['loaded']['mascot']['visible'], casting['loaded']['mascot']['loops']))

    def test_dynamic_safety_error_containers_still_hide_mascot(self):
        for name, got in self.pages[1280]['safetyErrors'].items():
            with self.subTest(container=name):
                self.assertFalse(got['visible'], got)

    def test_reduced_motion_keeps_mascot_and_storybook_visible_and_still(self):
        for tab_id in ('script-tab', 'audio-tab', 'casting-tab'):
            with self.subTest(tab=tab_id):
                m = self.still['tabs'][tab_id]['mascot']
                self.assertTrue(m['visible'], m)
                self.assertEqual('none', m['movement'])
        u = self.still['scriptStates']['loaded_success']['upload']
        self.assertTrue(u['visible'], u)
        self.assertEqual('none', u['movement'])

    def test_no_static_safety_node_lives_inside_a_mascot_hiding_container(self):
        guarded = {'workspace-feedback', 'setup-preview-unmanaged', 'readalong-status', 'readaloud-status'}
        for item in self.pages[1280]['staticSafetyIds']:
            with self.subTest(key=item['key']):
                self.assertNotIn(item['closestId'], guarded, item)
                self.assertNotIn(item['id'], guarded, item)
        self.assertIn('safety.casting.similarity_unavailable', INDEX)


class MascotStateSignalsJsTests(unittest.TestCase):
    def _run_node(self, script):
        proc = subprocess.run(
            ['node', '-e', script, str(Path(STATIC))],
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=25,
        )
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)

    def test_saved_book_ingest_probe_uses_saved_state_without_masking_real_errors(self):
        self._run_node(r'''
const assert = require('assert'), fs = require('fs'), vm = require('vm');
const root = process.argv[1];
const elements = {};
const el = id => elements[id] ??= {
    textContent: '',
    dataset: {},
    setAttribute() {},
    removeAttribute() {},
};
const ctx = {
    window: {},
    currentBookFilename: 'saved_demo.json',
    document: { getElementById: el },
    describeApiError: e => e.message,
    t: (k, s, v = {}) => String(s).replace(/\{(\w+)\}/g, (_, n) => v[n]),
    API: { get: async () => { throw currentError; } },
};
let currentError = null;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(root + '/js/app-i18n.js', 'utf8'), ctx);
vm.runInContext(fs.readFileSync(root + '/js/app-ui-followups.js', 'utf8'), ctx);
const savedDetail = 'Source preview is unavailable for this saved book: no retained original prose is linked to its saved script, and the annotated JSON is not original prose. Inspect the saved script in Script instead.';
let finished = false;
process.on('beforeExit', () => assert(finished));
(async () => {
    currentError = Object.assign(new Error(savedDetail), { status: 409, ingestState: 'saved' });
    await ctx.refreshScriptIngestFacts();
    assert.strictEqual(el('script-ingest-feedback').dataset.state, 'saved');
    assert.strictEqual(el('script-ingest-feedback').textContent, savedDetail);

    // Repeat tab switch on the same saved book keeps state='saved'.
    await ctx.refreshScriptIngestFacts();
    assert.strictEqual(el('script-ingest-feedback').dataset.state, 'saved');

    // Genuine 409 without ingestState header (e.g. corrupt state or token mismatch) stays 'unavailable'.
    currentError = Object.assign(new Error('Saved ingest facts could not be verified; refresh.'), {
        status: 409,
    });
    await ctx.refreshScriptIngestFacts();
    assert.strictEqual(el('script-ingest-feedback').dataset.state, 'unavailable');

    // Unavailable book identity stays 'unavailable' even with ingestState='saved'.
    ctx.window._selectedUploadIdentity = { filename: 'saved_demo.json', token: null, unavailable: true };
    currentError = Object.assign(new Error(savedDetail), { status: 409, ingestState: 'saved' });
    await ctx.refreshScriptIngestFacts();
    assert.strictEqual(el('script-ingest-feedback').dataset.state, 'unavailable');

    // Missing source file (404) stays 'unavailable'.
    ctx.window._selectedUploadIdentity = null;
    currentError = Object.assign(new Error('Active source file not found.'), { status: 404 });
    await ctx.refreshScriptIngestFacts();
    assert.strictEqual(el('script-ingest-feedback').dataset.state, 'unavailable');

    // Prior live facts turning into a 409 probe stays 'unavailable'.
    vm.runInContext("scriptIngestFacts = { source: { source_name: 'book.txt' } };", ctx);
    currentError = Object.assign(new Error(savedDetail), { status: 409, ingestState: 'saved' });
    await ctx.refreshScriptIngestFacts();
    assert.strictEqual(el('script-ingest-feedback').dataset.state, 'unavailable');

    finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
''')

    def test_api_errors_carry_the_ingest_state_header(self):
        self._run_node(r'''
const assert = require('assert'), fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1] + '/js/app-core.js', 'utf8');
const start = source.indexOf('_handleError: async (res) =>');
const end = source.indexOf('get: async (url', start);
assert(start > 0 && end > start);
const handle = vm.runInNewContext('({' + source.slice(start, end) + '})._handleError');
const reply = headers => ({ ok: false, status: 409, statusText: 'Conflict', headers: new Headers(headers), json: async () => ({ detail: 'x' }) });
let finished = false;
process.on('beforeExit', () => assert(finished));
(async () => {
    await assert.rejects(handle(reply({ 'X-Alexandria-Ingest-State': 'saved' })), e => e.status === 409 && e.ingestState === 'saved');
    await assert.rejects(handle(reply({})), e => e.status === 409 && e.ingestState === undefined);
    finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
''')

    def test_ingest_status_route_sets_saved_header_only_for_saved_book_probe(self):
        from contextlib import ExitStack
        import tempfile
        from tests.test_single_narrator_source_preview import SingleNarratorSourcePreviewTests

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            client, _, _ = SingleNarratorSourcePreviewTests().fixture(root, stack)
            saved = root / 'saved.json'
            saved.write_text('[{"speaker":"NARRATOR","text":"Synthetic saved line."}]', encoding='utf-8')
            (root / 'state.json').write_text(
                json.dumps({'active_book_id': 'saved', 'book_generation': 'one', 'input_file_path': str(saved)}),
                encoding='utf-8',
            )
            probe = client.get('/api/script/ingest-status')
            self.assertEqual(409, probe.status_code)
            self.assertEqual('saved', probe.headers.get('X-Alexandria-Ingest-State'))
            other = client.get('/api/script/ingest-status', params={'expected_book_token': 'f' * 64})
            self.assertEqual(409, other.status_code)
            self.assertIsNone(other.headers.get('X-Alexandria-Ingest-State'))
            self.assertEqual('Selected book changed; refresh ingest status.', other.json()['detail'])
            preview = client.get('/api/single-narrator/source-preview')
            self.assertEqual(409, preview.status_code)
            self.assertIsNone(preview.headers.get('X-Alexandria-Ingest-State'))
            (root / 'state.json').write_text('{', encoding='utf-8')
            corrupt = client.get('/api/script/ingest-status')
            self.assertEqual(409, corrupt.status_code)
            self.assertIsNone(corrupt.headers.get('X-Alexandria-Ingest-State'))

    def test_audiobookshelf_status_marks_failed_only_on_refusals_and_failures(self):
        self._run_node(r'''
const assert = require('assert'), fs = require('fs'), vm = require('vm');
const root = process.argv[1];
const elements = {};
const mk = () => ({
    style: {},
    textContent: '',
    value: '',
    checked: false,
    disabled: false,
    dataset: {},
    children: [],
    replaceChildren(...nodes) { this.children = nodes; },
    appendChild(child) { this.children.push(child); },
});
const el = id => elements[id] ??= mk();
let postHandler = async () => ({});
let getHandler = async () => ({ deliveries: [] });
const ctx = {
    document: { getElementById: el, createElement: () => mk() },
    console: { error() {} },
    chunkSnapshotBookToken: 'a'.repeat(64),
    showActionError() {},
    setInterval: () => 0,
    clearInterval: () => {},
    t: (k, e, v = {}) => String(e).replace(/\{(\w+)\}/g, (m, n) => Object.prototype.hasOwnProperty.call(v, n) ? String(v[n]) : m),
    formatUiSafetyText: (k, e) => String(e),
    tSafety: () => ({ primary: '', secondary: null }),
    renderUiSafety: (target, k, e) => { target.textContent = String(e); },
    getIntlUiLocale: () => 'en',
    API: {
        get: (...args) => getHandler(...args),
        post: (...args) => postHandler(...args),
    },
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(root + '/js/app-audiobookshelf.js', 'utf8'), ctx);
let finished = false;
process.on('beforeExit', () => assert(finished));
(async () => {
    const absStatus = el('abs-status');
    ctx.resetAbsPreview();
    assert.strictEqual(absStatus.dataset.state, '');

    // Preview refusal marks failed.
    el('abs-library').value = 'lib_1';
    el('abs-folder').value = 'fol_1';
    el('abs-title').value = 'Book';
    postHandler = async () => { throw new Error('refused'); };
    await ctx.previewAbsSend();
    assert.strictEqual(absStatus.dataset.state, 'failed');

    // Successful preview clears failed state.
    postHandler = async () => ({
        preview_id: 'p1', book_token: 'a'.repeat(64), export_file: 'book.mp3',
        base_url: 'http://abs.test', library_id: 'lib_1', folder_id: 'fol_1',
        title: 'Book', author: '', series: '', sha256: 's', output_bytes: 10, input_revision: 'r',
    });
    await ctx.previewAbsSend();
    assert.strictEqual(absStatus.dataset.state, '');

    // Missing rights checkbox marks failed; reset clears it.
    el('abs-right-to-share').checked = false;
    await ctx.sendAbsExport();
    assert.strictEqual(absStatus.dataset.state, 'failed');
    ctx.resetAbsPreview();
    assert.strictEqual(absStatus.dataset.state, '');

    // Send outcome failed/unknown marks failed when deliveries list is still pending.
    await ctx.previewAbsSend();
    el('abs-right-to-share').checked = true;
    getHandler = () => new Promise(() => {});
    postHandler = async () => ({ status: 'failed', output_bytes: 10, sha256: 's' });
    await ctx.sendAbsExport();
    assert.strictEqual(absStatus.dataset.state, 'failed');

    ctx.resetAbsPreview();
    await ctx.previewAbsSend();
    el('abs-right-to-share').checked = true;
    postHandler = async () => ({ status: 'sent', output_bytes: 10, sha256: 's' });
    await ctx.sendAbsExport();
    assert.strictEqual(absStatus.dataset.state, '');

    // Reconcile unknown marks failed; sent clears it.
    postHandler = async () => ({ status: 'unknown' });
    await ctx.reconcileAbsDelivery('d1');
    assert.strictEqual(absStatus.dataset.state, 'failed');
    postHandler = async () => ({ status: 'sent' });
    await ctx.reconcileAbsDelivery('d1');
    assert.strictEqual(absStatus.dataset.state, '');

    // Failed server save marks failed; successful save clears it.
    el('abs-server-url').value = 'http://abs.test';
    postHandler = async () => { throw new Error('save refused'); };
    await ctx.saveAbsConfig();
    assert.strictEqual(absStatus.dataset.state, 'failed');
    assert.match(absStatus.textContent, /Could not save the server/);
    postHandler = async () => ({ base_url: 'http://abs.test', has_key: false, key_status: 'missing' });
    await ctx.saveAbsConfig();
    assert.strictEqual(absStatus.dataset.state, '');
    assert.match(absStatus.textContent, /Server saved/);

    // Failed library load marks failed; successful load clears it.
    getHandler = async () => { throw new Error('libraries unavailable'); };
    await ctx.loadAbsLibraries();
    assert.strictEqual(absStatus.dataset.state, 'failed');
    assert.match(absStatus.textContent, /Could not load libraries/);
    getHandler = async () => ({ base_url: 'http://abs.test', libraries: [{ id: 'lib_1', name: 'Lib', folders: [] }] });
    await ctx.loadAbsLibraries();
    assert.strictEqual(absStatus.dataset.state, '');
    assert.match(absStatus.textContent, /Loaded 1 library/);

    // Thrown/refused send marks failed.
    el('abs-library').value = 'lib_1';
    el('abs-folder').value = 'fol_1';
    postHandler = async () => ({
        preview_id: 'p2', book_token: 'a'.repeat(64), export_file: 'book.mp3',
        base_url: 'http://abs.test', library_id: 'lib_1', folder_id: 'fol_1',
        title: 'Book', author: '', series: '', sha256: 's', output_bytes: 10, input_revision: 'r',
    });
    await ctx.previewAbsSend();
    el('abs-right-to-share').checked = true;
    postHandler = async () => { throw new Error('send refused'); };
    await ctx.sendAbsExport();
    assert.strictEqual(absStatus.dataset.state, 'failed');
    assert.match(absStatus.textContent, /Send refused/);

    finished = true;
})().catch(e => { console.error(e); process.exitCode = 1; });
''')


if __name__ == '__main__':
    unittest.main()
