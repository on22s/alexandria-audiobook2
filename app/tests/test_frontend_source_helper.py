"""The page sets the order. A joined view cannot simulate script execution."""

import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests import frontend_source
from tests.frontend_source import HELPER, STATIC, build_frontend_js_dir, extract_section, read_core_source


def tag(name):
    return f'<script src="/static/js/{name}.js?v=__APP_BUILD__"></script>'


class FrontendSourceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.static = Path(folder.name)
        self.js = self.static / 'js'
        self.js.mkdir()

    def write_page(self, *tags):
        html = '\n'.join([tag('app-script-recovery'), *tags, tag('app-ui-followups')])
        (self.static / 'index.html').write_text(html, encoding='utf-8')

    def run_node(self, body):
        script = """
            const assert = require('node:assert/strict');
            const vm = require('node:vm');
            const {readCoreSource, extractSection, runCoreScripts} = require(process.argv[1]);
            const dir = process.argv[2];
        """ + body
        result = subprocess.run(['node', '-e', script, str(HELPER), str(self.static)],
                                env={**os.environ, 'PYTHON': sys.executable},
                                capture_output=True, encoding='utf-8', timeout=30)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_current_page_is_byte_identical(self):
        expected = (
            'app-core.js', 'app-eris-setup.js', 'app-eris-book-state.js',
            'app-eris-script-source.js', 'app-eris-script-pickers.js',
            'app-eris-script-generate.js', 'app-eris-script-runs.js',
            'app-eris-script-batch.js', 'app-eris-review.js', 'app-eris-cast-list.js',
            'app-eris-personas.js', 'app-eris-voice-roster.js',
            'app-eris-voice-cards.js', 'app-eris-voice-actions.js',
            'app-eris-voice-suggestions.js', 'app-eris-cast-series.js',
            'app-eris-voice-states.js', 'app-eris-voice-save.js',
            'app-eris-progress-bars.js', 'app-eris-editor-integrity.js',
            'app-eris-editor.js', 'app-eris-playback.js', 'app-eris-export.js',
            'app-eris-task-polling.js',
        )
        original = b''.join((STATIC / 'js' / name).read_bytes() for name in expected)
        self.assertEqual(original, read_core_source(expected_order=expected).encode('utf-8'))
        joined = build_frontend_js_dir()
        self.assertEqual(original, (joined / 'app-core.js').read_bytes())
        self.assertEqual((STATIC / 'js' / 'app-ui-followups.js').read_bytes(),
                         (joined / 'app-ui-followups.js').read_bytes())
        self.run_node("""
            const fs = require('node:fs');
            const path = require('node:path');
            const jsDir = path.join(path.dirname(process.argv[1]), '../static/js');
            const names = [
                'app-core.js', 'app-eris-setup.js', 'app-eris-book-state.js',
                'app-eris-script-source.js', 'app-eris-script-pickers.js',
                'app-eris-script-generate.js', 'app-eris-script-runs.js',
                'app-eris-script-batch.js', 'app-eris-review.js', 'app-eris-cast-list.js',
                'app-eris-personas.js', 'app-eris-voice-roster.js',
                'app-eris-voice-cards.js', 'app-eris-voice-actions.js',
                'app-eris-voice-suggestions.js', 'app-eris-cast-series.js',
                'app-eris-voice-states.js', 'app-eris-voice-save.js',
                'app-eris-progress-bars.js', 'app-eris-editor-integrity.js',
                'app-eris-editor.js', 'app-eris-playback.js', 'app-eris-export.js',
                'app-eris-task-polling.js',
            ];
            const original = Buffer.concat(names.map(name => fs.readFileSync(path.join(jsDir, name))));
            assert.deepEqual(Buffer.from(readCoreSource()), original);
        """)

    def test_classic_scripts_restore_voice_review_visibility_at_startup(self):
        self.run_node("""
            const element = {
                addEventListener() {}, getAttribute() { return null; }, setAttribute() {}, removeAttribute() {},
                classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
                style: {}, dataset: {}, value: '', querySelectorAll() { return []; }
            };
            const toggle = {};
            const context = runCoreScripts(undefined, {
                document: {
                    documentElement: element, body: element, addEventListener() {},
                    querySelectorAll() { return []; }, querySelector() { return element; },
                    getElementById(id) { return id === 'voices-show-reviews' ? toggle : element; }
                },
                addEventListener() {}, MutationObserver: class { observe() {} },
                t: (key, fallback) => fallback,
                localStorage: { getItem: key => key === 'alex-voice-reviews-shown' ? 'false' : null },
                // Check synchronous startup before either request completes.
                fetch: () => new Promise(() => {})
            });
            assert.equal(toggle.checked, false);
            assert.equal(context.resolveThemeKey(null, true), 'night');
        """)

    def test_init_theme_does_not_call_later_voice_review_visibility(self):
        # Splitting app-core.js after initTheme() must never call
        # restoreVoiceReviewVisibility() before its defining script executes.
        self.run_node("""
            const core = readCoreSource();
            const splitAt = core.indexOf('        initTheme();') + '        initTheme();'.length;
            assert(splitAt > '        initTheme();'.length);
            const part1 = core.slice(0, splitAt);
            const part2 = core.slice(splitAt);
            const element = {
                addEventListener() {}, getAttribute() { return null; }, setAttribute() {}, removeAttribute() {},
                classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
                style: {}, dataset: {}, value: '', querySelectorAll() { return []; }
            };
            const toggle = {};
            const context = vm.createContext({
                document: {
                    documentElement: element, body: element, addEventListener() {},
                    querySelectorAll() { return []; }, querySelector() { return element; },
                    getElementById(id) { return id === 'voices-show-reviews' ? toggle : element; }
                },
                addEventListener() {}, MutationObserver: class { observe() {} },
                t: (key, fallback) => fallback,
                localStorage: { getItem: key => key === 'alex-voice-reviews-shown' ? 'false' : null },
                fetch: () => new Promise(() => {})
            });
            context.window = context;
            new vm.Script(part1, { filename: 'app-core.js' }).runInContext(context);
            assert.equal(toggle.checked, undefined);
            assert.equal(context.resolveThemeKey(null, true), 'night');
            new vm.Script(part2, { filename: 'app-after-theme.js' }).runInContext(context);
            assert.equal(toggle.checked, false);
        """)

    def test_early_nav_and_model_picker_listeners_wait_for_dom_content_loaded(self):
        self.run_node("""
            const domListeners = [];
            const navListeners = [];
            const refreshListeners = [];
            const modelListeners = [];
            const windowListeners = {};
            const makeEl = (listeners = []) => ({
                addEventListener(type, fn, opts) { listeners.push({ type, fn, opts }); },
                getAttribute() { return null; }, setAttribute() {}, removeAttribute() {},
                classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
                style: {}, dataset: {}, value: '', children: [], querySelectorAll() { return []; }
            });
            const navLink = makeEl(navListeners);
            navLink.dataset.tab = 'voices';
            const refreshBtn = makeEl(refreshListeners);
            const modelInput = makeEl(modelListeners);
            const docElement = makeEl();
            const context = runCoreScripts(undefined, {
                document: {
                    readyState: 'loading',
                    documentElement: docElement, body: docElement,
                    addEventListener(type, fn, opts) { domListeners.push({ type, fn, opts }); },
                    querySelectorAll(sel) { return sel === '.nav-link' ? [navLink] : []; },
                    querySelector() { return docElement; },
                    getElementById(id) {
                        if (id === 'llm-model-refresh') { return refreshBtn; }
                        if (id === 'llm-model') { return modelInput; }
                        return makeEl();
                    }
                },
                addEventListener(type, fn) { windowListeners[type] = fn; },
                MutationObserver: class { observe() {} },
                t: (key, fallback) => fallback,
                localStorage: { getItem: () => null },
                fetch: () => new Promise(() => {})
            });
            assert.equal(navListeners.length, 0);
            assert.equal(refreshListeners.length, 0);
            assert.equal(modelListeners.length, 0);
            assert.equal(windowListeners.popstate, undefined);
            assert.equal(windowListeners.hashchange, undefined);
            const ready = domListeners.filter(entry => entry.type === 'DOMContentLoaded');
            assert.equal(ready.length, 2);
            for (const entry of ready) {
                assert.equal(entry.opts?.once, true);
                entry.fn();
            }
            assert.equal(navListeners.length, 1);
            assert.equal(refreshListeners.length, 1);
            assert.equal(modelListeners.length, 1);
            assert.equal(typeof windowListeners.popstate, 'function');
            assert.equal(typeof windowListeners.hashchange, 'function');
            assert.equal(typeof context.bindTabNavigationListeners, 'function');
            assert.equal(typeof context.bindLlmModelPickerListeners, 'function');
        """)

    def test_show_key_waits_for_setup_handler(self):
        self.run_node(r"""
            const fs = require('node:fs');
            const path = require('node:path');
            const root = path.join(path.dirname(process.argv[1]), '../static');
            const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
            const tag = html.match(/<button\b[^>]*\bid="llm-key-toggle"[^>]*>/)[0];
            const click = tag.match(/onclick="([^"]+)"/)[1];
            const input = {type: 'password', value: 'synthetic'};
            const button = {disabled: /\sdisabled\b/.test(tag), setAttribute(k, v) { this[k] = v; }};
            const el = {style: {}, dataset: {}, classList: {toggle() {}, add() {}, remove() {}, contains: () => false},
                addEventListener() {}, getAttribute: () => null, setAttribute() {}, removeAttribute() {}};
            const ctx = vm.createContext({
                document: {body: el, documentElement: el, readyState: 'loading',
                    querySelectorAll: () => [], querySelector: () => el, addEventListener() {},
                    getElementById: id => id === 'llm-key' ? input : id === 'llm-key-toggle' ? button : el},
                localStorage: {getItem: () => null}, MutationObserver: class { observe() {} },
                t: (_, fallback) => fallback, addEventListener() {}, fetch: () => new Promise(() => {})
            });
            ctx.window = ctx;
            const load = name => vm.runInContext(fs.readFileSync(path.join(root, 'js', name), 'utf8'), ctx);
            load('app-core.js');
            assert.equal(button.disabled, true);
            assert.equal(input.type, 'password');
            load('app-eris-setup.js');
            assert.equal(button.disabled, false);
            for (const visible of [true, false]) {
                vm.runInContext(click, ctx);
                assert.equal(input.type, visible ? 'text' : 'password');
                assert.equal(button['aria-pressed'], String(visible));
                assert.equal(button.textContent, visible ? 'Hide key' : 'Show key');
                assert.equal(input.value, 'synthetic');
            }
        """)

    def test_split_preserves_bytes_scope_and_order(self):
        self.write_page(tag('app-core'), tag('app-z'), tag('app-a'))
        first = 'let count = initial;\r\n'
        middle = 'const more = "é"; count += more.length;'
        last = 'window.answer = count; window.label = more;'
        for name, text in [('app-core', first), ('app-z', middle), ('app-a', last)]:
            (self.js / (name + '.js')).write_bytes(text.encode('utf-8'))
        order = ['app-core.js', 'app-z.js', 'app-a.js']
        self.assertEqual(first + middle + last, read_core_source(self.static, expected_order=order))
        joined = build_frontend_js_dir(self.static, expected_order=order)
        self.assertEqual((first + middle + last).encode('utf-8'), (joined / 'app-core.js').read_bytes())
        self.assertEqual(first.encode('utf-8'), (self.js / 'app-core.js').read_bytes())
        self.run_node(r"""
            assert.equal(extractSection(readCoreSource(dir), 'initial', ' count +='), 'initial;\r\nconst more = "é";');
            for (const initial of [2, 7]) {
                const context = runCoreScripts(dir, {initial});
                assert.equal(context.answer, initial + 1);
                assert.equal(context.count, undefined);
                assert.equal(vm.runInContext('count', context), initial + 1);
            }
        """)
        self.write_page(tag('app-core'), tag('app-a'), tag('app-z'))
        with self.assertRaisesRegex(ValueError, 'order'):
            read_core_source(self.static, expected_order=order)
        with self.assertRaisesRegex(ValueError, 'order'):
            build_frontend_js_dir(self.static, expected_order=order)
        self.run_node("""
            const order = ['app-core.js', 'app-z.js', 'app-a.js'];
            assert.throws(() => readCoreSource(dir, order), /order/);
            assert.throws(() => runCoreScripts(dir, {initial: 2}, order), /order/);
            // Without a reference order the VM must still execute the served sequence.
            assert.throws(() => runCoreScripts(dir, {initial: 2}), /more is not defined/);
        """)

    def test_function_in_a_later_script_is_not_hoisted(self):
        self.write_page(tag('app-core'), tag('later'))
        (self.js / 'app-core.js').write_text('window.answer = later();', encoding='utf-8')
        (self.js / 'later.js').write_text('function later() { return 42; }', encoding='utf-8')
        self.run_node("""
            assert.equal(vm.runInNewContext(readCoreSource(dir), {window: {}}), 42);
            assert.throws(() => runCoreScripts(dir), /later is not defined/);
        """)

    def test_bad_tags_and_empty_parts_fail(self):
        core = tag('app-core')
        part = tag('part')
        (self.js / 'app-core.js').write_text('let x = 1;', encoding='utf-8')
        (self.js / 'part.js').write_text('x++;', encoding='utf-8')
        (self.static / 'index.html').write_text(core, encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'boundaries'):
            read_core_source(self.static)
        nonclassic = [part.replace(' src', f' {attr} src') for attr in ('async', 'defer', 'type="module"')]
        for tags in [(part,), (part, core), (core, core), (core, part, part),
                     (core, part.replace('?v=__APP_BUILD__', '')), (core, tag('../part')),
                     *((core, bad) for bad in nonclassic)]:
            with self.subTest(tags=tags), self.assertRaisesRegex(ValueError, 'Invalid core script'):
                self.write_page(*tags)
                read_core_source(self.static)
        self.write_page(core, part)
        page = (self.static / 'index.html').read_text(encoding='utf-8')
        for html, reason in (
            (page + core, 'Repeated core'),
            (part.replace('src=', 'defer SRC=').replace('?v=__APP_BUILD__', '') + page, 'Repeated core'),
            (page + "<script async src='./static/js/%61pp-core.js#copy'></script>", 'Repeated core'),
            (page + '<script src=/static/js/part.js></script>', 'Repeated core'),
            (page.replace(core, core.replace('core', 'co<!-- -->re')), 'Invalid core script'),
            ('<template><template>' + page + '</template></template>', 'boundaries'),
            ('<textarea>' + page + '</textarea>', 'boundaries'),
            ('<script>' + page + '</script>', 'boundaries'),
            ('<noscript>' + page + '</noscript>', 'boundaries'),
            ('<div title=\'' + page + '\'></div>', 'boundaries'),
            ('<!--' + page + '-->', 'boundaries'),
            ('<svg>' + page + '</svg>', 'foreign'),
            ('<math>' + page + '</math>', 'foreign'),
            ('<template/>' + page, 'Invalid core'),
            ('<base href="/elsewhere/">' + page, 'Unexpected base'),
            (page + '<!-->' + core + '<!-- tail -->', 'comment'),
            (page + '<!-- text --!>' + core + '<!-- tail -->', 'comment'),
            (page + '<![CDATA[>' + core + ']]>', 'HTML declaration'),
            ('<!doctype html><html><head></head><frameset>' + page + '</frameset></html>', 'frameset'),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                (self.static / 'index.html').write_text(html, encoding='utf-8')
                read_core_source(self.static)
        self.write_page(core, part)
        (self.js / 'part.js').write_bytes(b' ')
        with self.assertRaisesRegex(ValueError, 'Empty core script'):
            read_core_source(self.static)
        self.run_node("assert.throws(() => readCoreSource(dir), /Empty core script/);")

    def test_only_canonical_classic_tags_can_make_up_the_block(self):
        core = tag('app-core')
        (self.js / 'app-core.js').write_bytes(b'let x;')
        for altered in (core.replace('"', "'"), core.replace(' src=', '   src = '),
                        core.replace(' src=', ' crossorigin src='), core.replace('></', ' defer></'),
                        core.replace('></', '>alert(1)</'), core.replace('></', '><!-- --> </'),
                        core.replace('v=', 'bad='), core.replace('src=', 'src="other.js" src='),
                        core.replace('core', 'c&#111;re')):
            self.write_page(altered)
            with self.subTest(altered=altered), self.assertRaisesRegex(ValueError, 'Invalid core'):
                read_core_source(self.static)
        self.run_node("assert.throws(() => readCoreSource(dir), /Invalid core/);")

    def test_duplicate_outside_the_block_uses_parsed_attributes(self):
        self.write_page(tag('app-core'))
        (self.js / 'app-core.js').write_bytes(b'let x;')
        page = (self.static / 'index.html').read_text(encoding='utf-8')
        for copy in ("<SCRIPT async data-x='>' SRC = '/static/js/app-c&#111;re.js?old'></SCRIPT>",
                     '<script title="src=x" src=/static/js/app-core.js>ignored</script>'):
            (self.static / 'index.html').write_text(page + copy, encoding='utf-8')
            with self.subTest(copy=copy), self.assertRaisesRegex(ValueError, 'Repeated core'):
                read_core_source(self.static)
        self.run_node("assert.throws(() => readCoreSource(dir), /Repeated core/);")

    def test_inert_duplicates_do_not_count_as_scripts(self):
        (self.js / 'app-core.js').write_text('let x = 1;', encoding='utf-8')
        core = tag('app-core')
        self.write_page(core)
        page = (self.static / 'index.html').read_text(encoding='utf-8')
        inert = '<!--' + core + '--><template>' + core + '</template>'
        inert += '<script data-src="/static/js/app-core.js" title="src=/static/js/app-core.js"></script>'
        inert += '<svg><svg/><path d="M0 0"/></svg>'
        inert += '<noscript><plaintext>fallback</noscript>'
        (self.static / 'index.html').write_text(inert + page, encoding='utf-8')
        self.assertEqual('let x = 1;', read_core_source(self.static))
        self.run_node("assert.equal(readCoreSource(dir), 'let x = 1;');")

    def test_base_target_keeps_script_urls_and_href_requires_review(self):
        self.write_page(tag('app-core'))
        (self.js / 'app-core.js').write_bytes(b'let x;')
        index = self.static / 'index.html'
        page = '<!DOCTYPE html><html><head>{}</head><body>' + index.read_text(encoding='utf-8') + '</body></html>'
        for base in ('<base target="_blank">', '<BASE TARGET="_self">', '<template><base href="/"></template>'):
            with self.subTest(base=base):
                index.write_text(page.format(base), encoding='utf-8')
                try:
                    self.assertEqual('let x;', read_core_source(self.static))
                except ValueError as exc:
                    self.fail(f'{base} leaves the script URLs unchanged but the reader rejected it: {exc}')
                self.run_node("assert.equal(readCoreSource(dir), 'let x;');")
        for base in ('<base href="https://example.org/">', '<base target="_blank" HREF="">', '<base href>'):
            with self.subTest(base=base):
                index.write_text(page.format(base), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'base URL'):
                    read_core_source(self.static)
                self.run_node("assert.throws(() => readCoreSource(dir), /base URL/);")

    def test_foreign_template_cannot_hide_a_script_or_base(self):
        core = tag('app-core')
        self.write_page(core)
        (self.js / 'app-core.js').write_bytes(b'let x;')
        index = self.static / 'index.html'
        page = index.read_text(encoding='utf-8')
        for wrapper in ('<svg>', '<math>', '<svg><g>', '<svg><foreignObject><svg>'):
            for hidden in (core, '<base href="https://example.org/">'):
                with self.subTest(wrapper=wrapper, hidden=hidden):
                    index.write_text(page + wrapper + '<template><p>' + hidden + '</p></template>', encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, 'foreign'):
                        read_core_source(self.static)
                    self.run_node("assert.throws(() => readCoreSource(dir), /foreign/);")
        for wrapper, close in (
            ('<svg><foreignObject>', '</foreignObject></svg>'),
            ('<svg><desc>', '</desc></svg>'),
            ('<math><mtext>', '</mtext></math>'),
        ):
            with self.subTest(wrapper=wrapper):
                html = wrapper + '<template><p>' + core + '<base href="/"></p></template>' + close
                index.write_text(page + html, encoding='utf-8')
                try:
                    self.assertEqual('let x;', read_core_source(self.static))
                except ValueError as exc:
                    self.fail(f'Inert HTML template inside {wrapper} was rejected: {exc}')
                self.run_node("assert.equal(readCoreSource(dir), 'let x;');")

    def test_raw_text_with_native_scripting_and_legacy_parser(self):
        self.write_page(tag('app-core'))
        core = tag('app-core')
        page = (self.static / 'index.html').read_text(encoding='utf-8')
        (self.js / 'app-core.js').write_bytes(b'let x;')
        for native in {False, frontend_source.SUPPORTS_SCRIPTING}:
            with self.subTest(native=native), patch.object(frontend_source, 'SUPPORTS_SCRIPTING', native):
                for source in (
                    '<!DOCTYPE html><noscript><plaintext>fallback</noscript>' + page,
                    '<noscript>' + page + '</noscript>' + page,
                    '<noscript><frameset><![CDATA[></noscript>' + page,
                    '<template><frameset></frameset></template>' + page,
                    '<svg><title>A &lt; B</title><![CDATA[' + core + ']]></svg>' + page,
                    '<math><mi><textarea>' + core + '</textarea></mi></math>' + page,
                    '<math><![CDATA[' + core + ']]></math>' + page,
                    '<template><!--' + core + '--></template>' + page,
                    '<script>let name = "<script>";</script>' + page,
                    '<script><!--\nlet n = 1;\n//--></script>' + page,
                    page + '<plaintext>fallback</plaintext>' + page,
                ):
                    with self.subTest(source=source):
                        scripts = frontend_source._Scripts(source).scripts
                        self.assertEqual(['/static/js/' + name for name in
                                          (frontend_source.BEFORE, 'app-core.js', frontend_source.AFTER)],
                                         [path for _, path in scripts if path.startswith('/static/js/')])
                        (self.static / 'index.html').write_text(source, encoding='utf-8')
                        self.assertEqual('let x;', read_core_source(self.static))
                for source, reason in (
                    ('<plaintext></plaintext>' + page, 'boundaries'),
                    (page + '<![CDATA[>', 'declaration'),
                    ('<!DOCTYPE other>' + page, 'declaration'),
                    ('<?xml version="1.0"?>' + page, 'declaration'),
                    ('<frameset>' + page + '</frameset>', 'frameset'),
                ):
                    with self.subTest(source=source), self.assertRaisesRegex(ValueError, reason):
                        (self.static / 'index.html').write_text(source, encoding='utf-8')
                        read_core_source(self.static)
        (self.static / 'index.html').write_text('<frameset>' + page + '</frameset>', encoding='utf-8')
        self.run_node("assert.throws(() => readCoreSource(dir), /frameset/);")

        # Older parsers can resume callbacks after a literal </plaintext>.
        # In HTML the remaining bytes are still plain text.
        parser = frontend_source._Scripts('<plaintext>')
        parser.handle_endtag('plaintext')
        parser.handle_starttag('script', [('src', '/static/js/app-core.js')])
        self.assertEqual([], parser.scripts)

    def test_template_foreign_and_script_boundaries_match_in_both_readers(self):
        core = tag('app-core')
        self.write_page(core)
        page = (self.static / 'index.html').read_text(encoding='utf-8')
        (self.js / 'app-core.js').write_bytes(b'let x;')
        # The HTML tokenizer sees a second core tag in the first cases.
        # A double-escaped inline script hides the entire block in the last two.
        for source, reason in (
            (page + '<template><![CDATA[></template>' + core + ']]>', 'HTML declaration'),
            (page + '<template><!--></template>' + core + '<!-- tail -->', 'comment'),
            (page + '<template><!--x--!></template>' + core + '<!-- tail -->', 'comment'),
            (page + '<svg><title>' + core + '</title></svg>', 'foreign text'),
            (page + '<svg><foreignObject><![CDATA[>' + core + ']]></foreignObject></svg>', 'declaration'),
            (page + '<svg><desc><![CDATA[>' + core + ']]></desc></svg>', 'declaration'),
            (page + '<math><mtext><![CDATA[>' + core + ']]></mtext></math>', 'declaration'),
            (page + '<math><annotation-xml encoding="text/html"><![CDATA[>' + core
             + ']]></annotation-xml></math>', 'declaration'),
            ('<script><!--\n<script>\n</script>\n' + page + '\n</script>', 'escaped script'),
            ('<script><!--\n<ScRiPt>\n</script>\n' + page + '\n</script>', 'escaped script'),
        ):
            (self.static / 'index.html').write_text(source, encoding='utf-8')
            with self.subTest(source=source):
                for native in {False, frontend_source.SUPPORTS_SCRIPTING}:
                    with patch.object(frontend_source, 'SUPPORTS_SCRIPTING', native), self.assertRaisesRegex(
                            ValueError, reason):
                        read_core_source(self.static)
                self.run_node(f'assert.throws(() => readCoreSource(dir), /{reason}/);')

    def test_missing_or_reversed_markers_are_never_offsets(self):
        source = 'a:b a:c'
        self.assertEqual('a:', extract_section(source, 'a', 'c', 2))
        with self.assertRaises(ValueError):
            extract_section('start only', 'start', 'end')
        for start, end in [('missing', 'b'), ('a', 'missing'), ('c', 'a'), ('a', -1), ('', 'c')]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                extract_section(source, start, end)
        self.run_node("""
            assert.equal(extractSection('a:b a:c', 'a', 'c', 2), 'a:');
            assert.throws(() => extractSection('start only', 'start', 'end'), /Missing/);
            for (const [start, end] of [['missing', 'b'], ['a', 'missing'], ['c', 'a'], ['a', -1], ['', 'c']]) {
                assert.throws(() => extractSection('a:b a:c', start, end));
            }
        """)

    def test_ambiguous_markers_fail_in_both_readers(self):
        for source in ('start start end', 'start end end', 'start end start end'):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'Ambiguous'):
                extract_section(source, 'start', 'end')
        self.run_node("""
            for (const source of ['start start end', 'start end end', 'start end start end']) {
                assert.throws(() => extractSection(source, 'start', 'end'), /Ambiguous/);
            }
        """)

    def test_foreign_text_cannot_hide_active_markup(self):
        core = tag('app-core')
        self.write_page(core)
        (self.js / 'app-core.js').write_bytes(b'let x;')
        index = self.static / 'index.html'
        page = index.read_text(encoding='utf-8')
        for root in ('svg', 'math'):
            for element in ('style', 'title', 'textarea', 'xmp', 'iframe', 'noembed',
                            'noframes', 'noscript', 'plaintext', 'script'):
                for hidden in (core, '<base href="https://example.test/">'):
                    with self.subTest(root=root, element=element, hidden=hidden):
                        suffix = f'<{root}><{element}><p>{hidden}</p></{element}></{root}>'
                        index.write_text(page + suffix, encoding='utf-8')
                        for native in {False, frontend_source.SUPPORTS_SCRIPTING}:
                            with patch.object(frontend_source, 'SUPPORTS_SCRIPTING', native):
                                with self.assertRaisesRegex(ValueError, 'foreign'):
                                    read_core_source(self.static)
                        self.run_node("assert.throws(() => readCoreSource(dir), /foreign/);")
        for suffix in (
            f'<style><p>{core}</p></style>',
            f'<svg><foreignObject><style><p>{core}</p></style></foreignObject></svg>',
            '<svg><style>circle { fill: red }</style></svg>',
            '<math><plaintext>text</plaintext></math>',
            '<svg><script>let n = 1;</script></svg>',
            f'<svg><foreignObject><script><p>{core}</p></script></foreignObject></svg>',
        ):
            with self.subTest(suffix=suffix):
                index.write_text(page + suffix, encoding='utf-8')
                try:
                    self.assertEqual('let x;', read_core_source(self.static))
                except ValueError as exc:
                    self.fail(f'Harmless text in {suffix} was rejected: {exc}')
                self.run_node("assert.equal(readCoreSource(dir), 'let x;');")

    def test_html_raw_text_and_mathml_exceptions_preserve_script_visibility(self):
        core = tag('app-core')
        self.write_page(core)
        (self.js / 'app-core.js').write_bytes(b'let x;')
        index = self.static / 'index.html'
        page = index.read_text(encoding='utf-8')

        def check(html, reason=None):
            with self.subTest(html=html):
                index.write_text(html, encoding='utf-8')
                for native in {False, frontend_source.SUPPORTS_SCRIPTING}:
                    with patch.object(frontend_source, 'SUPPORTS_SCRIPTING', native):
                        if reason:
                            with self.assertRaisesRegex(ValueError, reason):
                                read_core_source(self.static)
                        else:
                            try:
                                self.assertEqual('let x;', read_core_source(self.static))
                            except ValueError as exc:
                                self.fail(f'Valid script block rejected: {exc}')
                if reason:
                    self.run_node(f'assert.throws(() => readCoreSource(dir), /{reason}/);')
                else:
                    self.run_node("assert.equal(readCoreSource(dir), 'let x;');")

        for element in ('style', 'iframe', 'xmp', 'noembed', 'noframes', 'script',
                        'template', 'noscript', 'textarea', 'title', 'plaintext', 'frameset'):
            check(f'<{element}/>{page}</{element}>', 'context')
            check(f'<svg><{element}/></svg>' + page)
        for breakout in ('<p>', '<font color="red">', '</br>'):
            check(f'<svg>{breakout}<style/></svg>{page}</style>', 'context')
        style = f'<style><p>{core}</p></style>'
        for element, other in (('mglyph', 'malignmark'), ('malignmark', 'mglyph')):
            start = page + '<math><mtext>'
            end = '</mtext></math>'
            check(start + f'<{element}/>' + end)
            check(start + f'<{element}/>' + style + end)
            check(start + f'<{element}></{element}>' + style + end)
            check(start + f'<{element}></{other}>' + style + end, 'foreign')
            check(start + f'<{element}><mi>{style}</mi></{element}>' + end)
            for parent in ('mi', 'mn', 'mo', 'ms', 'mtext'):
                check(page + f'<math><{parent}><{element}>' + style, 'foreign')

    def test_select_raw_text_cannot_hide_a_duplicate_script(self):
        core = tag('app-core')
        self.write_page(core)
        (self.js / 'app-core.js').write_text('let x;', encoding='utf-8')
        index = self.static / 'index.html'
        page = index.read_text(encoding='utf-8')
        for element in ('style', 'iframe', 'xmp', 'noembed', 'noframes', 'title', 'noscript', 'plaintext',
                        'svg', 'math'):
            with self.subTest(element=element):
                index.write_text(page + f'<select><option><{element}>{core}</{element}></select>', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'text in select'):
                    read_core_source(self.static)
                self.run_node('assert.throws(() => readCoreSource(dir), /text in select/);')
        for start in ('<select/>', '<select><template><select></select></template>', '<template><select>'):
            with self.subTest(start=start):
                index.write_text(page + start + '<style>' + core + '</style></select>', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Invalid core|text in select'):
                    read_core_source(self.static)
                self.run_node('assert.throws(() => readCoreSource(dir), /Invalid core|text in select/);')
        inert = '<style>' + core + '</style>'
        for markup in ('<select><option>One</option></select>' + inert, '<select><input>' + inert,
                       '<select><keygen>' + inert, '<select><select>' + inert,
                       '<select><textarea>' + core + '</textarea>' + inert,
                       '<template><select></template><template>' + inert + '</template>'):
            with self.subTest(markup=markup):
                index.write_text(markup + page, encoding='utf-8')
                try:
                    self.assertEqual('let x;', read_core_source(self.static))
                except ValueError as exc:
                    self.fail(f'Closed select still affects the next script: {exc}')
                self.run_node("assert.equal(readCoreSource(dir), 'let x;');")

    def test_forked_child_does_not_delete_cached_frontend_js_dir(self):
        probe = Path(tempfile.mkdtemp(prefix='frontend-owner-'))
        try:
            (probe / 'marker.txt').write_text('ok', encoding='utf-8')
            frontend_source._cleanup_dir(probe, os.getpid() + 1)
            self.assertTrue((probe / 'marker.txt').is_file())
            frontend_source._cleanup_dir(probe, os.getpid())
            self.assertFalse(probe.exists())
        finally:
            if probe.exists():
                frontend_source.shutil.rmtree(probe, ignore_errors=True)
        if hasattr(os, 'fork') and 'fork' in multiprocessing.get_all_start_methods():
            joined = build_frontend_js_dir()
            self.assertTrue((joined / 'app-core.js').is_file())
            child = multiprocessing.get_context('fork').Process(target=lambda: None)
            child.start()
            child.join(timeout=15)
            self.assertEqual(0, child.exitcode)
            self.assertTrue((joined / 'app-core.js').is_file())
