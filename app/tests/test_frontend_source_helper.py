"""The page sets the order. A joined view cannot simulate script execution."""

from pathlib import Path
import subprocess
import tempfile
import unittest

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
                                capture_output=True, encoding='utf-8', timeout=30)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_current_page_is_byte_identical(self):
        original = (STATIC / 'js' / 'app-core.js').read_bytes()
        self.assertEqual(original, read_core_source(expected_order=['app-core.js']).encode('utf-8'))
        joined = build_frontend_js_dir()
        self.assertEqual(original, (joined / 'app-core.js').read_bytes())
        self.assertEqual((STATIC / 'js' / 'app-ui-followups.js').read_bytes(),
                         (joined / 'app-ui-followups.js').read_bytes())
        self.run_node("""
            const fs = require('node:fs');
            const path = require('node:path');
            const original = path.join(path.dirname(process.argv[1]), '../static/js/app-core.js');
            assert.deepEqual(Buffer.from(readCoreSource()), fs.readFileSync(original));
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
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                (self.static / 'index.html').write_text(html, encoding='utf-8')
                read_core_source(self.static)
        self.write_page(core, part)
        (self.js / 'part.js').write_bytes(b' ')
        with self.assertRaisesRegex(ValueError, 'Empty core script'):
            read_core_source(self.static)
        self.run_node("assert.throws(() => readCoreSource(dir), /Empty core script/);")

    def test_inert_duplicates_do_not_count_as_scripts(self):
        (self.js / 'app-core.js').write_text('let x = 1;', encoding='utf-8')
        core = tag('app-core')
        self.write_page(core)
        page = (self.static / 'index.html').read_text(encoding='utf-8')
        inert = '<!--' + core + '--><template>' + core + '</template>'
        inert += '<script data-src="/static/js/app-core.js" title="src=/static/js/app-core.js"></script>'
        (self.static / 'index.html').write_text(inert + page, encoding='utf-8')
        self.assertEqual('let x = 1;', read_core_source(self.static))
        self.run_node("assert.equal(readCoreSource(dir), 'let x = 1;');")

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
