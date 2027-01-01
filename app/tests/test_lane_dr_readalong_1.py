"""Fail-first regression and property tests for DR-ReadAlong-1 (#4643, #4672, #4717, #4725)."""
import codecs
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from hypothesis import example, given, strategies as st

import alexandria_alignment as alignment
from book_state_transaction import ensure_book_state, get_snapshot_digest
import epub_package
import epub_readaloud
from literal_policy import bind_literal_policy, get_literal_policy
import nanahoshi_epub_markup_cleanup as markup_cleanup
from project import ProjectManager, group_into_chunks
from project_scope_apply import (
    apply_source_scope,
    discard_source_scope_undo,
    get_source_scope_undo_preview,
)
import project_scope_plan as scope_plan
from readalong_export import build_epub_export
from ruijerd_epub_text_import import extract_epub_text
from script_selection_binding import BINDING_NAME, _serialize_binding, make_script_selection_binding
from source_encoding import get_decoded_source_text, get_legacy_source_text
from speech_text import get_speech_preparation
from tests import hypothesis_profile  # noqa: F401
from tests.frontend_source import build_frontend_js_dir
from tests.test_epub_hidden_attribute import make_epub
from tests.test_epub_readaloud import _put_member
from tests.test_epub_readaloud_removed_pages import (
    CHAPTERS,
    GUTENBERG_HEADER,
    GUTENBERG_LICENCE,
    PART,
    RIGHTS,
    WHOLE,
    _book as _ra_book,
    _build as _ra_build,
    _get_highlights,
    _get_lines as _ra_lines,
)
from tests.test_epub_readaloud_uri import _rewrite, make_epub3
from tests.test_issue_4649_4651_epub_upload_links import (
    CONTROL_KEY,
    OPF,
    OPF_XMLNS,
    _import as _epub_import,
    _open_package,
    _upload,
    upload_client,
)
from tests.test_issue_4674_central_european_text import _CENTRAL_EUROPEAN
from tests.test_support import keep_html5_helper
from three_pass_generate import prepare_source_text

setUpModule = keep_html5_helper

XHTML = 'http://www.w3.org/1999/xhtml'
NS = f'xmlns="{XHTML}"'
MEMBER = 'OEBPS/ch1.xhtml'
I18N_DIR = Path(__file__).resolve().parent.parent / 'static' / 'i18n'
LOCALES = ('en', 'es-419', 'ja', 'zh-CN')


def _words(text):
    return ' '.join(text.split())


def _export_refusal(raw, media_type='application/xhtml+xml'):
    try:
        epub_readaloud.get_xhtml_segments(raw, MEMBER, media_type=media_type)
    except ValueError as error:
        return str(error)
    return None


class Issue4643EpubWarningAndCdataTests(unittest.TestCase):
    """#4643: non-well-formed warnings, Py 3.10.19 <xmp> tail, and &#12 CDATA parity."""

    def test_non_well_formed_and_missing_namespace_chapters_emit_readaloud_warning(self):
        cases = (
            ('loose br', f'<html {NS}><body><p>Hello<br>world.</p></body></html>',
             'Spine document is malformed:'),
            ('bare ampersand', f'<html {NS}><body><p>Tom & Ann walked home.</p></body></html>',
             'Spine document is malformed:'),
            ('missing xhtml namespace', '<html><body><p>Hello world.</p></body></html>',
             'Spine document is not in the XHTML namespace:'),
            ('unclosed bold tag', f'<html {NS}><body><p>Hello <b>world.</p></body></html>',
             'Spine document is malformed:'),
        )
        for label, doc, expected in cases:
            raw = make_epub('', raw_document=doc)
            with self.subTest(label=label):
                refusal = _export_refusal(raw)
                self.assertIsNotNone(refusal)
                self.assertIn(expected, refusal)
                text, details = _epub_import(raw)
                self.assertTrue(text.strip())
                self.assertEqual('script.upload.readaloud-warning', details.get('readaloud_warning_key'))
                self.assertIn(refusal, details.get('readaloud_warning', ''))

    def test_valid_chapters_do_not_warn_or_call_segment_reader(self):
        raw = make_epub('<p>Tom &amp; Ann, 5 &lt; 6 &#160; fine.</p>')
        with patch('epub_readaloud.get_xhtml_segments') as reader:
            text, details = _epub_import(raw)
        self.assertIn('Tom & Ann', text)
        self.assertNotIn('readaloud_warning', details)
        reader.assert_not_called()

    def test_python_3_10_19_xmp_rawtext_cdata_tail_is_refused(self):
        # Simulate CPython 3.10.19: RCDATA_CONTENT_ELEMENTS exists, while
        # CDATA_CONTENT_ELEMENTS only has ('script', 'style') without 'xmp'.
        class _Py31019HTMLParser(HTMLParser):
            CDATA_CONTENT_ELEMENTS = ('script', 'style')
            RCDATA_CONTENT_ELEMENTS = ('textarea', 'title')

        self.assertTrue(hasattr(_Py31019HTMLParser, 'RCDATA_CONTENT_ELEMENTS'))
        self.assertNotIn('xmp', _Py31019HTMLParser.CDATA_CONTENT_ELEMENTS)
        extra = markup_cleanup._get_extra_cdata_rawtext_elements(_Py31019HTMLParser)
        for tag in ('xmp', 'iframe', 'noembed', 'noframes'):
            self.assertIn(tag, extra)
        self.assertNotIn('textarea', extra)

        class _Py31019Probe(markup_cleanup.Html5CommentMixin, _Py31019HTMLParser):
            CDATA_CONTENT_ELEMENTS = _Py31019HTMLParser.CDATA_CONTENT_ELEMENTS + extra

            def __init__(self):
                super().__init__(convert_charrefs=False)
                self.hazardous = False
                self.ruby_depth = 0

            def handle_starttag(self, tag, attrs):
                if tag in markup_cleanup.HTML_SKIPPED_TAGS or tag == 'plaintext':
                    self.hazardous = True
                elif tag == markup_cleanup._RUBY_TAG:
                    self.ruby_depth += 1

            def handle_endtag(self, tag):
                if tag == markup_cleanup._RUBY_TAG and self.ruby_depth:
                    self.ruby_depth -= 1

        with patch.object(markup_cleanup, '_HtmlCdataTailProbe', _Py31019Probe):
            for tag in ('xmp', 'iframe', 'noembed', 'noframes'):
                with self.subTest(tag=tag):
                    self.assertTrue(markup_cleanup._is_hazardous_html_cdata_tail(f'<{tag}>hidden'))
                    doc = (f'<html><body><p>Before &copy; <![CDATA[x > <{tag}>hidden]]> after.</p>'
                           '<p>Rest.</p></body></html>')
                    raw = make_epub('', toc_links=[], raw_document=doc)
                    with self.assertRaisesRegex(ValueError, 'unclosed HTML markup in CDATA'):
                        extract_epub_text('', archive_bytes=raw)

    def test_trailing_control_code_entity_in_cdata_tail_matches_alignment(self):
        for tail in ('<b>y</b> &#12', '<b>y</b> &#12;', '&#12', '<b>y</b> &#x0c', '<b>y</b> &#1;'):
            for head in ('<head><title>T</title></head>', ''):
                doc = (f'<html>{head}<body><p>Before &copy; <![CDATA[x > {tail}]]> after.</p>'
                       '<p>Rest.</p></body></html>')
                raw = make_epub('', toc_links=[], raw_document=doc)
                with self.subTest(tail=tail, head=bool(head)):
                    imp = _words(extract_epub_text('', archive_bytes=raw))
                    aln = _words(alignment.load_epub(io.BytesIO(raw)))
                    self.assertEqual(imp, aln)
                    self.assertNotIn('\ufffd', aln)
        # A real replacement character stays U+FFFD in both readers.
        real_fffd = make_epub('', toc_links=[], raw_document=(
            '<html><body><p>Before &copy; <![CDATA[x > <b>y</b> &#xFFFD;]]> after.</p></body></html>'))
        self.assertEqual(_words(extract_epub_text('', archive_bytes=real_fffd)),
                         _words(alignment.load_epub(io.BytesIO(real_fffd))))
        self.assertIn('\ufffd', alignment.load_epub(io.BytesIO(real_fffd)))
        # Entity-encoded sentinel text in text, tails, and attributes must stay intact
        # with O(1) bounded marker length even under long underscore runs or stacked IDs.
        import nanahoshi_epub_text_decode as epub_decode
        from ebooklib import epub as ebooklib_epub
        from ebooklib.utils import parse_html_string

        for label, html_body, expected in (
            ('decimal entity', '<p>&#95;_AA2C0_0C__ Before &copy; <![CDATA[x > <b>y</b> &#12]]> after.</p>',
             '__AA2C0_0C__'),
            ('hex entities and overlapping ids',
             '<p>&#x5f;_AA2C0_0C__ &#x5F;_AA2C0_0_0C__ __AA2C0_1__AA2C0_2_0C__ Before &#x0c; &#x0C; after.</p>',
             '__AA2C0_1__AA2C0_2_0C__'),
            ('tail entity', '<p><span>Before</span>&#95;_AA2C0_0C__ &#12; after.</p>', '__AA2C0_0C__'),
        ):
            marker_doc = make_epub('', toc_links=[], raw_document=f'<html><body>{html_body}</body></html>')
            with self.subTest(marker=label):
                self.assertEqual(_words(extract_epub_text('', archive_bytes=marker_doc)),
                                 _words(alignment.load_epub(io.BytesIO(marker_doc))))
                self.assertIn(expected, alignment.load_epub(io.BytesIO(marker_doc)))
        # Attribute values carrying entity-encoded marker text must survive XML serialization.
        attr_item = ebooklib_epub.EpubHtml(uid='c1', file_name='c1.xhtml')
        attr_item.content = b'<html><body><p title="&#95;_AA2C0_0C__">Hi &#12; there</p></body></html>'
        self.assertIn(b'title="__AA2C0_0C__"', epub_decode._get_epub_item_content(attr_item))
        # Long underscore runs and dense DOM nodes must keep a short bounded sentinel in O(N).
        bomb_raw = (
            '<html><body>' + ('<p>a</p>' * 2000)
            + '<p>&#95;_AA2C0_' + ('_' * 2000) + '0C__ ' + ('&#12;' * 500) + ' end.</p></body></html>'
        ).encode('utf-8')
        bomb_body = parse_html_string(bomb_raw).find('body')
        pattern = epub_decode._preserve_c0_controls_for_xml((bomb_body,), bomb_raw)
        self.assertIsNotNone(pattern)
        self.assertLessEqual(len(pattern.pattern), 32)
        bomb_item = ebooklib_epub.EpubHtml(uid='c2', file_name='c2.xhtml')
        bomb_item.content = bomb_raw
        bomb_out = epub_decode._get_epub_item_content(bomb_item)
        self.assertIn(('__AA2C0_' + ('_' * 2000) + '0C__').encode('ascii'), bomb_out)
        self.assertEqual(500, bomb_out.count(b'&#12;'))

    @example(has_ns=True, body='<p>Hello<br>world.</p>')
    @example(has_ns=True, body='<p>Tom & Ann.</p>')
    @example(has_ns=False, body='<p>Hello world.</p>')
    @example(has_ns=True, body='<p>Hello &amp; world.</p>')
    @given(
        has_ns=st.booleans(),
        body=st.sampled_from([
            '<p>Hello world.</p>',
            '<p>Hello<br>world.</p>',
            '<p>Hello<br/>world.</p>',
            '<p>Tom & Ann.</p>',
            '<p>Tom &amp; Ann.</p>',
            '<p>Hello&nbsp;world.</p>',
            '<p><b>Bold text.</p>',
            '<p><b>Bold</b> text.</p>',
        ]),
    )
    def test_property_chapter_warning_agrees_with_export_refusal(self, has_ns, body):
        root = f'<html {NS}>' if has_ns else '<html>'
        raw = make_epub('', raw_document=f'{root}<body>{body}</body></html>')
        refusal = _export_refusal(raw)
        warning = _epub_import(raw)[1].get('readaloud_warning')
        if refusal is None:
            self.assertIsNone(warning)
        else:
            self.assertIsNotNone(warning)
            self.assertIn(refusal, warning)


class Issue4672UploadWarningsAndUtf16OpfTests(unittest.IsolatedAsyncioTestCase):
    """#4672: control-char i18n, Batch warnings, TXT control chars, UTF-16 xmlns, off-spine."""

    def test_control_character_warning_is_translated_in_all_locales_and_composes(self):
        source = build_frontend_js_dir() / 'app-core.js'
        code = r'''
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const text = fs.readFileSync(process.argv[1], 'utf8');
const i18nDir = process.argv[2];
const start = text.indexOf('function renderEpubExtractionReport(');
const end = text.indexOf('window.renderEpubExtractionReport =', start);
const ctx = {
    window: {},
    document: { getElementById: () => null },
    joinUiSentences: (parts) => parts.filter(Boolean).join(' '),
};
vm.createContext(ctx);
vm.runInContext(text.slice(start, end), ctx);
for (const locale of ['en', 'es-419', 'ja', 'zh-CN']) {
    const cat = JSON.parse(fs.readFileSync(path.join(i18nDir, 'ui.' + locale + '.json'), 'utf8'));
    ctx.t = (key, english, values) => {
        assert.ok(cat[key], `Missing key ${key} in ${locale}`);
        return Object.keys(values || {}).reduce(
            (s, name) => s.split('{' + name + '}').join(String(values[name])),
            cat[key],
        );
    };
    const epubOne = ctx.getReadaloudWarning({
        readaloud_warning: 'FALLBACK',
        readaloud_warning_key: 'script.upload.control-characters',
        readaloud_warning_values: { count: 1, characters: 'U+009D', places: 'OEBPS/ch1.xhtml, line 1 ("a[U+009D]")' },
        control_character_warning: { count: 1, characters: 'U+009D', places: 'OEBPS/ch1.xhtml, line 1 ("a[U+009D]")', source_kind: 'epub' },
    });
    assert.ok(epubOne.includes('U+009D') && !epubOne.includes('FALLBACK') && !epubOne.includes('{'), `${locale}: ${epubOne}`);
    const txtMany = ctx.getReadaloudWarning({
        readaloud_warning: 'FALLBACK',
        readaloud_warning_key: 'script.upload.control-characters',
        readaloud_warning_values: { count: 2, characters: 'U+009D, U+202E', places: 'book.txt, line 1 ("a")' },
        control_character_warning: { count: 2, characters: 'U+009D, U+202E', places: 'book.txt, line 1 ("a")', source_kind: 'text' },
    });
    assert.ok(txtMany.includes('2') && txtMany.includes('U+202E') && !txtMany.includes('FALLBACK') && !txtMany.includes('{'), `${locale}: ${txtMany}`);
    const combined = ctx.getReadaloudWarning({
        readaloud_warning: 'FALLBACK',
        readaloud_warning_key: 'script.upload.control-characters',
        readaloud_warning_values: { count: 1, characters: 'U+009D', places: 'OEBPS/ch1.xhtml, line 1 ("x")' },
        control_character_warning: { count: 1, characters: 'U+009D', places: 'OEBPS/ch1.xhtml, line 1 ("x")', source_kind: 'epub' },
        secondary_readaloud_warning: { key: 'script.upload.unsafe-member', values: { member: 'OPS/./bad.css' }, text: 'FALLBACK' },
        ambiguous_navigation_encoding: true,
        html_reader_warning: { count: 2, resource: 'ch1.html', command: '' },
    });
    assert.ok(combined.includes('U+009D') && combined.includes('OPS/./bad.css') && combined.includes('ch1.html'), `${locale}: ${combined}`);
    assert.ok(!combined.includes('FALLBACK') && !combined.includes('{'), `${locale}: ${combined}`);
}
'''
        result = subprocess.run(['node', '-e', code, str(source), str(I18N_DIR)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_batch_page_shows_upload_warnings_in_banner_and_confirm(self):
        source = build_frontend_js_dir() / 'app-core.js'
        code = r'''
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const text = fs.readFileSync(process.argv[1], 'utf8');
const fields = {}, confirms = [], requests = [];
const el = (id) => fields[id] || (fields[id] = {
    value: id === 'script-collision-policy' ? 'suffix' : '',
    style: {},
    disabled: false,
    innerHTML: '',
    textContent: '',
    checked: false,
});
const ctx = {
    window: null,
    console: { log() {}, error() {} },
    document: { getElementById: el, querySelectorAll: () => [] },
    joinUiSentences: (parts) => parts.filter(Boolean).join(' '),
    escapeHtml: (s) => String(s),
    _batchPauseResume() {},
    _resetPauseBtn() {},
    _isStripFrontMatterChecked: () => true,
    confirmIfRemote: async () => true,
    showToast() {},
    showConfirm: async (msg) => { confirms.push(msg); return true; },
    _pollScriptBatchLogs() {},
    API: {
        upload: async (file) => file.name === 'warn.epub'
            ? {
                stored_filename: 'warn.txt',
                readaloud_warning: 'Raw warning',
                readaloud_warning_key: 'script.upload.unsafe-member',
                readaloud_warning_values: { member: 'OPS/./bad.css' },
            }
            : { stored_filename: file.name },
        post: async (url, data) => {
            requests.push({ url, data });
            if (url.endsWith('/preflight')) {
                return {
                    books: [{ scripts: ['Latin'], exceeds_output_ceiling: false }],
                    book_count: 2,
                    workers: 1,
                    loaded_parallel: 1,
                    per_slot_context: 10000,
                    worst_request_tokens: 1000,
                };
            }
            return {};
        },
    },
};
ctx.window = ctx;
vm.createContext(ctx);
ctx.t = (key, english, values) => Object.keys(values || {}).reduce(
    (s, name) => s.split('{' + name + '}').join(String(values[name])),
    String(english),
);
ctx.formatUiSafetyText = ctx.t;
ctx.tSafety = (key, english, values) => ({ primary: ctx.t(key, english, values), secondary: null });
const rwStart = text.indexOf('function renderEpubExtractionReport(');
vm.runInContext(text.slice(rwStart, text.indexOf('window.renderEpubExtractionReport =', rwStart)), ctx);
vm.runInContext(text.slice(text.indexOf('function _isLiteralSourcePreservingChecked('), text.indexOf('function _isStripFrontMatterChecked(')), ctx);
vm.runInContext(text.slice(text.indexOf('function showActionError('), text.indexOf('function showConfirm(')), ctx);
const admStart = text.indexOf('async function ensureScriptStartConfirmed(');
vm.runInContext(text.slice(admStart, text.indexOf('// navigator.clipboard', admStart)), ctx);
vm.runInContext(
    'let scriptBatchQueue = [{ file: { name: "warn.epub" } }, { file: { name: "clean.txt" } }];'
    + text.slice(text.indexOf('async function cancelTask('), text.indexOf('// Same "unknown error" fallback'))
    + text.slice(text.indexOf('let scriptBatchStartOperation ='), text.indexOf('        loadExistingScriptUploads();', text.indexOf('async function _startBatchScript()'))),
    ctx,
);
(async () => {
    await ctx._startBatchScript();
    const banner = el('script-batch-upload-warnings');
    assert.strictEqual(banner.style.display, '', 'upload warnings banner must become visible');
    assert.ok(banner.textContent.includes('warn.epub'), 'banner must name the file');
    assert.ok(banner.textContent.includes('OPS/./bad.css'), 'banner must include the warning detail');
    assert.strictEqual(confirms.length, 1);
    assert.ok(confirms[0].includes('warn.epub') && confirms[0].includes('OPS/./bad.css'),
        'preflight confirm must include upload warnings');
})().catch((e) => { console.error(e); process.exitCode = 1; });
'''
        result = subprocess.run(['node', '-e', code, str(source)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    async def test_txt_upload_warns_about_invisible_control_characters(self):
        lines = [f'Line {number} is calm.' for number in range(10)]
        lines[4] = 'Mara said, “Stay here.\x9d Then the door closed.'
        payload = '\n'.join(lines).encode('utf-8')
        async with upload_client() as client:
            first = await client.post('/api/upload?select_active=false',
                                      files={'file': ('notes.txt', payload, 'text/plain')})
            self.assertEqual(200, first.status_code, first.text)
            data = first.json()
            self.assertEqual(payload, Path(data['path']).read_bytes())
            self.assertEqual(CONTROL_KEY, data.get('readaloud_warning_key'))
            self.assertEqual('text', (data.get('control_character_warning') or {}).get('source_kind'))
            self.assertIn('U+009D', data.get('readaloud_warning', ''))
            self.assertIn('notes.txt, line 5', data.get('readaloud_warning', ''))
            self.assertIn('Remove it from the file', data.get('readaloud_warning', ''))
            # Reused duplicate upload emits the same warning too.
            second = await client.post('/api/upload?select_active=false',
                                       files={'file': ('notes.txt', payload, 'text/plain')})
            self.assertEqual(200, second.status_code, second.text)
            self.assertTrue(second.json()['reused'])
            self.assertEqual(CONTROL_KEY, second.json().get('readaloud_warning_key'))
            # Clean TXT upload stays silent.
            clean = await client.post('/api/upload?select_active=false',
                                      files={'file': ('clean.txt', b'Calm prose.\n', 'text/plain')})
            self.assertEqual(200, clean.status_code, clean.text)
            self.assertNotIn('readaloud_warning', clean.json())

    @given(text=st.text(
        alphabet=st.sampled_from(['a', ' ', '\n', '\t', '—', '\u00ad', '\u200b', '\x9d', '\u202e', '\x0c', '\x85']),
        min_size=1, max_size=40,
    ))
    def test_property_txt_control_warning_matches_generation_refusal(self, text):
        from ruijerd_epub_text_import import get_text_control_character_warning

        raw = text.encode('utf-8')
        warning = get_text_control_character_warning(raw, 'sample.txt')
        decoded = get_decoded_source_text(raw)[0]
        try:
            prepare_source_text(decoded)
        except ValueError as error:
            refused = 'unsafe control characters' in str(error)
        else:
            refused = False
        self.assertEqual(refused, warning is not None)

    def test_utf16_opf_with_repeated_xmlns_is_repaired_and_different_values_refused(self):
        base = make_epub3()
        with zipfile.ZipFile(io.BytesIO(base)) as archive:
            opf_text = archive.read(OPF).decode('utf-8')
        repeated = opf_text.replace(OPF_XMLNS.decode(), f'{OPF_XMLNS.decode()} {OPF_XMLNS.decode()}', 1)
        repeated_decl = repeated.replace('encoding="UTF-8"', 'encoding="UTF-16"')
        for label, encoded in (
            ('utf-16-le bom', codecs.BOM_UTF16_LE + repeated_decl.encode('utf-16-le')),
            ('utf-16-be bom', codecs.BOM_UTF16_BE + repeated_decl.encode('utf-16-be')),
            ('utf-16-le no decl', codecs.BOM_UTF16_LE + repeated.split('?>', 1)[1].encode('utf-16-le')),
            ('utf-16-le bomless', repeated_decl.encode('utf-16-le')),
            ('utf-16-be bomless', repeated_decl.encode('utf-16-be')),
        ):
            raw = _put_member(base, OPF, encoded)
            with self.subTest(label=label):
                _, _, details = _open_package(raw, include_details=True)
                self.assertTrue(details.get('repeated_xmlns_repair_applied'))
                text = extract_epub_text('utf16.epub', archive_bytes=raw)
                self.assertTrue(text.strip())
                built, _ = _ra_build(raw, _ra_lines(raw), qwen=False)
                self.assertTrue(built)
        # Different xmlns values and nested <package> repeats stay refused in UTF-16.
        diff_ns = opf_text.replace(OPF_XMLNS.decode(), f'{OPF_XMLNS.decode()} xmlns="urn:other"', 1)
        for label, bad_text in (
            ('different xmlns', diff_ns),
            ('nested package repeat', opf_text.replace(
                '</metadata>', f'<package {OPF_XMLNS.decode()} {OPF_XMLNS.decode()}/></metadata>', 1)),
        ):
            raw = _put_member(base, OPF, codecs.BOM_UTF16_LE + bad_text.replace(
                'encoding="UTF-8"', 'encoding="UTF-16"').encode('utf-16-le'))
            with self.subTest(bad=label), self.assertRaisesRegex(ET.ParseError, 'duplicate attribute'):
                _open_package(raw)
        # allow_source_faults=False still refuses UTF-16 repeated xmlns.
        raw_utf16 = _put_member(base, OPF, codecs.BOM_UTF16_LE + repeated_decl.encode('utf-16-le'))
        with zipfile.ZipFile(io.BytesIO(raw_utf16)) as archive:
            with self.assertRaisesRegex(ET.ParseError, 'duplicate attribute'):
                epub_package.get_epub_package(archive, allow_source_faults=False)

    async def test_upload_warns_when_unreadable_off_spine_page_fails_readaloud_export(self):
        extra_item = b'<item id="extra" href="extra.xhtml" media-type="application/xhtml+xml"/></manifest>'
        bad_xhtml = f'<html {NS}><body><p>Extra<br>broken.</p></body></html>'.encode('utf-8')
        good_xhtml = f'<html {NS}><body><p>Extra clean.</p></body></html>'.encode('utf-8')
        raw_bad = _put_member(_rewrite(make_epub3(), OPF, b'</manifest>', extra_item), 'OEBPS/extra.xhtml', bad_xhtml)
        raw_good = _put_member(_rewrite(make_epub3(), OPF, b'</manifest>', extra_item), 'OEBPS/extra.xhtml', good_xhtml)
        # Confirm export itself refuses raw_bad and accepts raw_good.
        with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed'):
            _ra_build(raw_bad, _ra_lines(raw_bad), qwen=False)
        _ra_build(raw_good, _ra_lines(raw_good), qwen=False)
        # Upload must warn for raw_bad and stay silent for raw_good.
        _, notice_bad = _epub_import(raw_bad)
        _, notice_good = _epub_import(raw_good)
        self.assertEqual('script.upload.readaloud-warning', notice_bad.get('readaloud_warning_key'))
        self.assertIn('OEBPS/extra.xhtml', notice_bad.get('readaloud_warning', ''))
        self.assertNotIn('readaloud_warning', notice_good)
        response = await _upload(raw_bad)
        self.assertEqual(200, response.status_code, response.text)
        self.assertIn('OEBPS/extra.xhtml', response.json().get('readaloud_warning', ''))
        # Case-recovered linear="no" spine XHTML must warn on upload too.
        nl_item = b'<item id="notes" href="Notes.xhtml" media-type="application/xhtml+xml"/></manifest>'
        nl_ref = b'<itemref idref="notes" linear="no"/></spine>'
        raw_nl = _rewrite(_rewrite(make_epub3(), OPF, b'</manifest>', nl_item), OPF, b'</spine>', nl_ref)
        raw_nl = _put_member(raw_nl, 'OEBPS/notes.xhtml', bad_xhtml)
        with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed'):
            _ra_build(raw_nl, _ra_lines(raw_nl), qwen=False)
        _, notice_nl = _epub_import(raw_nl)
        self.assertEqual('script.upload.readaloud-warning', notice_nl.get('readaloud_warning_key'))
        self.assertIn('OEBPS/notes.xhtml', notice_nl.get('readaloud_warning', ''))

    def test_norn_epub_structure_comment_matches_safe_space_handling(self):
        source = (Path(__file__).resolve().parent.parent / 'norn_epub_structure.py').read_text(encoding='utf-8')
        self.assertNotIn('Only bracketed local paths in source', source)


class Issue4717Windows1250ScopePreviewTests(unittest.TestCase):
    """#4717: Keep a later part of this book accepts finished pre-fix Windows-1250 scripts."""

    def _make_project(self, root, raw_bytes, legacy_text, *, strip_front_matter=None):
        source = root / 'book.txt'
        source.write_bytes(raw_bytes)
        lines = [line.strip() for line in legacy_text.splitlines() if line.strip()]
        speakers = ('ALICE', 'BOB', 'CHARLIE', 'DANA')
        script = [{'speaker': speakers[index % len(speakers)], 'text': line, 'instruct': ''}
                  for index, line in enumerate(lines)]
        chunks = [dict(row, id=index, uid=f'uid-{index}', status='pending', audio_path=None)
                  for index, row in enumerate(group_into_chunks(script))]
        state = {
            'active_book_id': 'win1250-book',
            'book_generation': 'gen-1',
            'input_file_path': str(source),
        }
        if strip_front_matter is not None:
            state['script_generation_input_file'] = str(source)
            state['script_generation_options'] = {'strip_front_matter': strip_front_matter}
        for name, data in (
            ('state.json', state),
            ('annotated_script.json', script),
            ('chunks.json', chunks),
            ('voice_config.json', {}),
        ):
            (root / name).write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        return source, script

    def test_scope_preview_and_apply_accept_finished_pre_fix_windows_1250_scripts(self):
        for language in ('Polish', 'Hungarian'):
            text = '\n\n'.join([
                _CENTRAL_EUROPEAN[language],
                _CENTRAL_EUROPEAN[language],
                'Second retained chapter line.',
                'Third retained chapter line.',
            ])
            raw = text.encode('cp1250')
            legacy_text, legacy_enc = get_legacy_source_text(raw)
            self.assertEqual('cp1252', legacy_enc)
            self.assertNotEqual(text, legacy_text)
            for strip_choice in (None, False, True):
                with self.subTest(language=language, strip=strip_choice), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp).resolve()
                    self._make_project(root, raw, legacy_text, strip_front_matter=strip_choice)
                    with ensure_book_state(root, recover=False):
                        plan = scope_plan.get_scope_preview(root, 2)
                        self.assertEqual('cp1252', plan['source_file']['encoding'])
                        self.assertEqual(2, plan['source_scope']['script_start_entry'])
                    # Applying the first trim and previewing a second trim both work.
                    with patch('project_scope_apply.is_scope_admitted', return_value=True), \
                            ensure_book_state(root, recover=False):
                        apply_source_scope(root, 2, plan['revision'])
                        plan2 = scope_plan.get_scope_preview(root, 1)
                        self.assertEqual(3, plan2['source_scope']['script_start_entry'])

    def test_scope_preview_accepts_pre_fix_ftfy_repaired_romanian_and_refuses_edits(self):
        text = '\n\n'.join([
            'O CASĂ VECHE',
            _CENTRAL_EUROPEAN['Romanian'],
            'Al treilea rând păstrat.',
        ])
        raw = text.encode('cp1250')
        fixer = SimpleNamespace(fix_and_explain=lambda s, **_: SimpleNamespace(text=s.replace('Ã ', 'à')))
        with patch.dict(sys.modules, ftfy=fixer), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            repaired_legacy = raw.decode('cp1252').replace('Ã ', 'à')
            self._make_project(root, raw, repaired_legacy, strip_front_matter=False)
            with ensure_book_state(root, recover=False):
                plan = scope_plan.get_scope_preview(root, 1)
                self.assertEqual('cp1252', plan['source_file']['encoding'])
            # A mutated word in the script must still be refused.
            bad_script = json.loads((root / 'annotated_script.json').read_text(encoding='utf-8'))
            bad_script[1]['text'] = 'Completely different invented sentence.'
            bad_chunks = [dict(row, id=index, uid=f'uid-{index}', status='pending', audio_path=None)
                          for index, row in enumerate(group_into_chunks(bad_script))]
            (root / 'annotated_script.json').write_text(json.dumps(bad_script), encoding='utf-8')
            (root / 'chunks.json').write_text(json.dumps(bad_chunks), encoding='utf-8')
            with ensure_book_state(root, recover=False), self.assertRaisesRegex(ValueError, 'ordered words differ'):
                scope_plan.get_scope_preview(root, 1)

    def test_literal_bound_pre_fix_windows_1250_recut_succeeds(self):
        text = '\n\n'.join([
            _CENTRAL_EUROPEAN['Polish'],
            _CENTRAL_EUROPEAN['Polish'],
            'Second retained chapter line.',
            'Third retained chapter line.',
            'Fourth retained chapter line.',
        ])
        raw = text.encode('cp1250')
        legacy_text, legacy_enc = get_legacy_source_text(raw)
        self.assertEqual('cp1252', legacy_enc)
        raw_sha = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / 'book.txt'
            source.write_bytes(raw)
            lines = [line.strip() for line in legacy_text.splitlines() if line.strip()]
            script, pos = [], 0
            for idx, line in enumerate(lines):
                start = legacy_text.index(line, pos)
                end = start + len(line)
                pos = end
                script.append({
                    'speaker': ('ALICE', 'BOB')[idx % 2],
                    'text': line,
                    'instruct': '',
                    'source_span': [start, end],
                })
            bound_script = bind_literal_policy(
                legacy_text, script, input_sha256=raw_sha, strip_front_matter=False)
            chunks = [dict(row, id=index, uid=f'uid-{index}', status='pending', audio_path=None)
                      for index, row in enumerate(group_into_chunks(bound_script))]
            state = {
                'active_book_id': 'win1250-lit',
                'book_generation': 'gen-1',
                'input_file_path': str(source),
                'script_generation_input_file': str(source),
                'script_generation_options': {'strip_front_matter': False},
            }
            for name, data in (
                ('state.json', state),
                ('annotated_script.json', bound_script),
                ('chunks.json', chunks),
                ('voice_config.json', {}),
            ):
                (root / name).write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            token = get_snapshot_digest([str(root), 'win1250-lit', 'gen-1'])
            binding = make_script_selection_binding(
                token, raw_sha, (root / 'annotated_script.json').read_bytes(), source_path=str(source))
            (root / BINDING_NAME).write_bytes(_serialize_binding(binding))
            with patch('project_scope_apply.is_scope_admitted', return_value=True), \
                    ensure_book_state(root, recover=False):
                plan1 = scope_plan.get_scope_preview(root, 1)
                self.assertEqual('cp1252', plan1['source_file']['encoding'])
                apply_source_scope(root, 1, plan1['revision'])
                scoped_script = json.loads((root / 'annotated_script.json').read_text(encoding='utf-8'))
                pol = get_literal_policy(scoped_script)
                proofs = scope_plan._get_explicit_scope_proofs(root, {}, scoped_script, raw_sha)
                self.assertIn((raw_sha, pol['scope_source']['prepared_source_sha256']), proofs)
                self.assertEqual([], scope_plan._get_explicit_scope_proofs(root, {}, scoped_script, '0' * 64))
                undo_rev = get_source_scope_undo_preview(root)['revision']
                discard_source_scope_undo(root, undo_rev)
                plan2 = scope_plan.get_scope_preview(root, 1)
                self.assertEqual('cp1252', plan2['source_file']['encoding'])
                apply_source_scope(root, 1, plan2['revision'])
        # Older literal-bound projects without script_generation_options (strip_front_matter=None)
        # must also recut cleanly even when the raw text starts with front/publisher lines.
        front_text = '\n\n'.join([
            'Title: Old Harbour Tales',
            'Copyright 2019 North Star Press. All rights reserved.',
            'ISBN 978-0-00-000000-0',
            'Chapter 1',
            _CENTRAL_EUROPEAN['Polish'],
            _CENTRAL_EUROPEAN['Polish'],
            'Second retained chapter line.',
            'Third retained chapter line.',
        ])
        front_raw = front_text.encode('cp1250')
        front_legacy, front_enc = get_legacy_source_text(front_raw)
        self.assertEqual('cp1252', front_enc)
        front_sha = hashlib.sha256(front_raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / 'book.txt'
            source.write_bytes(front_raw)
            front_lines = [line.strip() for line in front_legacy.splitlines() if line.strip()]
            front_script, pos = [], 0
            for idx, line in enumerate(front_lines):
                start = front_legacy.index(line, pos)
                end = start + len(line)
                pos = end
                front_script.append({
                    'speaker': ('ALICE', 'BOB')[idx % 2],
                    'text': line,
                    'instruct': '',
                    'source_span': [start, end],
                })
            bound_front = bind_literal_policy(
                front_legacy, front_script, input_sha256=front_sha, strip_front_matter=None)
            front_chunks = [dict(row, id=index, uid=f'uid-{index}', status='pending', audio_path=None)
                            for index, row in enumerate(group_into_chunks(bound_front))]
            front_state = {
                'active_book_id': 'win1250-lit-none',
                'book_generation': 'gen-1',
                'input_file_path': str(source),
            }
            for name, data in (
                ('state.json', front_state),
                ('annotated_script.json', bound_front),
                ('chunks.json', front_chunks),
                ('voice_config.json', {}),
            ):
                (root / name).write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            token = get_snapshot_digest([str(root), 'win1250-lit-none', 'gen-1'])
            binding = make_script_selection_binding(
                token, front_sha, (root / 'annotated_script.json').read_bytes(), source_path=str(source))
            (root / BINDING_NAME).write_bytes(_serialize_binding(binding))
            with patch('project_scope_apply.is_scope_admitted', return_value=True), \
                    ensure_book_state(root, recover=False):
                fp1 = scope_plan.get_scope_preview(root, 1)
                self.assertEqual('cp1252', fp1['source_file']['encoding'])
                apply_source_scope(root, 1, fp1['revision'])
                discard_source_scope_undo(root, get_source_scope_undo_preview(root)['revision'])
                fp2 = scope_plan.get_scope_preview(root, 1)
                self.assertEqual('cp1252', fp2['source_file']['encoding'])
                apply_source_scope(root, 1, fp2['revision'])


class Issue4725ReadaloudFollowupsTests(unittest.TestCase):
    """#4725: © alignment, Imprint label, Cover+Gutenberg, partial ruby retry, and UI skipped pages."""

    def test_copyright_symbol_verbalization_mismatch_exports_in_both_modes(self):
        chapters = {
            'ch1.xhtml': '<h1>The Lantern</h1><p>Copyright © 2019 North Star.</p><p>Mara lit the lantern.</p>',
            'ch2.xhtml': '<h1>The Harbour</h1><p>© Copyright 2020 East Quay.</p><p>The boats came home.</p>',
        }
        raw = _ra_book(chapters=chapters)
        raw_lines = _ra_lines(raw, prepare=False)
        chunks = group_into_chunks([{'speaker': 'NARRATOR', 'text': line, 'instruct': ''} for line in raw_lines])
        narrated = [get_speech_preparation(chunk['text'])['text'] for chunk in chunks]
        self.assertTrue(any('copyright copyright 2019' in line.lower() for line in narrated), narrated)
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                built, report = _ra_build(raw, narrated, qwen=qwen)
                self.assertEqual(2, report['spine_documents'])
                highlights = _get_highlights(built)
                self.assertTrue(any('Copyright © 2019 North Star.' in item for item in highlights['ch1.xhtml']),
                                highlights['ch1.xhtml'])
                self.assertTrue(any('© Copyright 2020 East Quay.' in item for item in highlights['ch2.xhtml']),
                                highlights['ch2.xhtml'])
        # Real word mismatches still fail closed.
        broken = [line.replace('Mara', 'Nora') for line in narrated]
        with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization'):
            _ra_build(raw, broken, qwen=False)
        # Saved pre-#4441 reading in chapter 1 with Copyright © deep in chapter 2 also exports.
        saved_chapters = {
            'ch1.xhtml': '<h1>The Lantern</h1><p>Price is 3~5 dollars at the quay.</p><p>She walked to the harbor.</p>',
            'ch2.xhtml': (
                '<h1>The Harbour</h1>'
                + ''.join(f'<p>Paragraph {i} tells a quiet story about boats and rain.</p>' for i in range(1, 15))
                + '<p>The sign read Copyright © 2019 North Star Shipping Company.</p>'
                + ''.join(f'<p>Closing paragraph {i} ends the long journey home.</p>' for i in range(1, 15))
            ),
        }
        raw_saved = _ra_book(chapters=saved_chapters)
        saved_chunks = group_into_chunks(
            [{'speaker': 'NARRATOR', 'text': line, 'instruct': ''} for line in _ra_lines(raw_saved, prepare=False)])
        saved_narrated = [get_speech_preparation(chunk['text'])['text'].replace('3-5', '35') for chunk in saved_chunks]
        built_saved, report_saved = _ra_build(raw_saved, saved_narrated, qwen=False)
        self.assertEqual(2, report_saved['spine_documents'])
        self.assertTrue(any('Copyright © 2019' in item for item in _get_highlights(built_saved)['ch2.xhtml']))
        # Reverse order: Copyright © in chapter 1 with pre-#4441 (3~5) or pre-#4343
        # (~~struck~~ + silent ornament) in chapter 2 must also export.
        from speech_text import SPEECH_BEFORE_4343, SPEECH_BEFORE_TCI3, get_speech_normalization
        front_copy = (
            '<h1>The Lantern</h1>'
            + ''.join(f'<p>Paragraph {i} tells a quiet story about boats and rain in the harbor.</p>' for i in range(1, 15))
            + '<p>The sign read Copyright © 2019 North Star Shipping Company.</p>'
            + ''.join(f'<p>Closing paragraph {i} ends the long journey home by the quay.</p>' for i in range(1, 15))
        )
        for label, ch2_mid, reading in (
            ('before_tci3', '<p>Price is 3~5 dollars at the quay.</p>', SPEECH_BEFORE_TCI3),
            ('before_4343', '<p>He said ~~never~~ always come back before dark.</p><p>――☆――</p>', SPEECH_BEFORE_4343),
        ):
            rev_book = _ra_book(chapters={
                'ch1.xhtml': front_copy,
                'ch2.xhtml': (
                    '<h1>The Harbour</h1>'
                    + ''.join(f'<p>Harbor line {i} describes the calm evening tide along the stone wall.</p>' for i in range(1, 15))
                    + ch2_mid
                    + ''.join(f'<p>Final line {i} closes the chapter as lanterns flicker across the water.</p>' for i in range(1, 15))
                ),
            })
            rev_narrated = [
                spoken for line in _ra_lines(rev_book, prepare=False)
                for spoken in (get_speech_normalization(line.replace('©', 'copyright'), reading)['text'],)
                if spoken.strip()
            ]
            with self.subTest(reverse_saved=label):
                built_rev, report_rev = _ra_build(rev_book, rev_narrated, qwen=False)
                self.assertEqual(2, report_rev['spine_documents'])
                self.assertTrue(any('Copyright © 2019' in item for item in _get_highlights(built_rev)['ch1.xhtml']))

    def test_image_only_page_label_imprint_exports_in_both_modes(self):
        raw = _ra_book(
            ['<p><img src="imprint.png" alt=""/></p>'],
            links=[('front0.xhtml', 'Imprint'), ('ch1.xhtml', 'The Lantern')],
        )
        lines = _ra_lines(raw)
        self.assertEqual('Imprint', lines[0])
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                built, report = _ra_build(raw, lines, qwen=qwen)
                self.assertEqual(len(CHAPTERS), report['spine_documents'])
                highlights = _get_highlights(built)
                self.assertEqual('The Lantern', highlights['ch1.xhtml'][0])
        # Consecutive image-only pages (Cover + Imprint) and a trailing image-only page also work.
        raw_multi = _ra_book(
            ['<p><img src="cover.jpg" alt=""/></p>', '<p><img src="imprint.png" alt=""/></p>'],
            ['<p><img src="back.jpg" alt=""/></p>'],
            links=[('front0.xhtml', 'Cover'), ('front1.xhtml', 'Imprint'),
                   ('ch1.xhtml', 'The Lantern'), ('back0.xhtml', 'Colophon')],
        )
        multi_lines = _ra_lines(raw_multi)
        self.assertEqual(['Cover', 'Imprint'], multi_lines[:2])
        self.assertEqual('Colophon', multi_lines[-1])
        for qwen in (False, True):
            with self.subTest(multi=True, qwen=qwen):
                _ra_build(raw_multi, multi_lines, qwen=qwen)

    def test_gutenberg_header_preceded_by_kept_cover_label_exports_in_both_modes(self):
        cases = (
            ('image cover before pg page',
             _ra_book(['<p><img src="cover.jpg" alt=""/></p>', GUTENBERG_HEADER], [GUTENBERG_LICENCE],
                      links=[('front0.xhtml', 'Cover'), ('ch1.xhtml', 'The Lantern')])),
            ('cover label on pg page',
             _ra_book([GUTENBERG_HEADER], [GUTENBERG_LICENCE],
                      links=[('front0.xhtml', 'Cover'), ('ch1.xhtml', 'The Lantern')])),
        )
        for label, raw in cases:
            lines = _ra_lines(raw)
            self.assertEqual('Cover', lines[0])
            for qwen in (False, True):
                with self.subTest(label=label, qwen=qwen):
                    built, report = _ra_build(raw, lines, qwen=qwen)
                    highlights = _get_highlights(built)
                    self.assertEqual('The Lantern', highlights['ch1.xhtml'][0])
                    self.assertTrue(any(row['reason'] == WHOLE for row in report['skipped_spine_items']))

    def test_partial_cut_with_decomposed_ruby_exports_under_older_ruby_rule(self):
        ruby = '<ruby>額<rt>か\u3099く</rt></ruby>'
        raw = _ra_book(
            [], [RIGHTS],
            chapters={
                **CHAPTERS,
                'ch1.xhtml': RIGHTS + f'<p>© 2019 {ruby}</p>' + CHAPTERS['ch1.xhtml'].replace(
                    'Mara', f'{ruby}を見た。Mara'),
            },
        )
        modern = _ra_lines(raw)
        legacy = [line.replace('\u304cく', '額') for line in modern]
        for label, lines in (('modern', modern), ('legacy', legacy)):
            for qwen in (False, True):
                with self.subTest(label=label, qwen=qwen):
                    built, report = _ra_build(raw, lines, qwen=qwen)
                    skipped = [(row['resource'].rsplit('/', 1)[1], row['reason'])
                               for row in report['skipped_spine_items']]
                    self.assertEqual([('ch1.xhtml', PART), ('back0.xhtml', WHOLE)], skipped)
                    highlights = _get_highlights(built)
                    self.assertEqual('The Lantern', highlights['ch1.xhtml'][0])

    def test_readalong_ui_displays_skipped_pages_in_all_locales(self):
        js_path = Path(__file__).resolve().parent.parent / 'static' / 'js' / 'app-readalong.js'
        code = r'''
const fs = require('fs'), path = require('path'), vm = require('vm'), assert = require('assert');
const js = fs.readFileSync(process.argv[1], 'utf8');
const i18nDir = process.argv[2];
for (const locale of ['en', 'es-419', 'ja', 'zh-CN']) {
    const cat = JSON.parse(fs.readFileSync(path.join(i18nDir, 'ui.' + locale + '.json'), 'utf8'));
    const els = {};
    const mk = (id) => ({ id, textContent: '', style: {}, disabled: false, dataset: {}, options: [], addEventListener() {} });
    for (const id of ['readaloud-status', 'readaloud-cancel-btn', 'readaloud-build-btn',
                      'readalong-status', 'readalong-cancel-btn', 'readalong-build-btn']) {
        els[id] = mk(id);
    }
    const clicks = [];
    const ctx = {
        window: null,
        console,
        setTimeout: (fn) => { fn(); return 1; },
        clearTimeout() {},
        document: {
            getElementById: (id) => els[id] || null,
            createElement: () => ({ click() { clicks.push(true); } }),
        },
        joinUiSentences: (parts) => parts.filter(Boolean).join(' '),
        t: (key, english, values) => {
            assert.ok(cat[key], `Missing key ${key} in ${locale}`);
            return Object.keys(values || {}).reduce(
                (s, name) => s.split('{' + name + '}').join(String(values[name])),
                cat[key],
            );
        },
        renderUiSafety(el, key, english, values) { el.textContent = ctx.t(key, english, values); },
        getTaskOwnershipMessage: () => 'busy',
        API: {
            get: (url) => {
                if (url === '/api/status/readaloud_epub') {
                    return Promise.resolve({
                        running: false,
                        task_claim_id: 'claim-1',
                        readalong_book_token: 'book-1',
                        result: {
                            status: 'done',
                            message: 'readaloud.epub',
                            skipped_spine_items: [
                                { resource: 'OEBPS/front0.xhtml', reason: 'removed_from_source', message: 'removed' },
                                { resource: 'OEBPS/ch1.xhtml', reason: 'partly_removed_from_source', message: 'partly' },
                            ],
                        },
                    });
                }
                return Promise.resolve({ capability: { available: false, devices: [] }, policy: { available: false, reason: 'none' } });
            },
            post: () => Promise.resolve({ status: 'started', claim_id: 'claim-1', book_token: 'book-1' }),
        },
    };
    ctx.window = ctx;
    ctx.window.ensureReadalongIntegrityApproval = () => Promise.resolve('a'.repeat(64));
    vm.createContext(ctx);
    vm.runInContext(js, ctx);
    ctx.window.buildReadaloudEpub();
    setImmediate(() => {
        const text = els['readaloud-status'].textContent;
        assert.ok(text.includes('OEBPS/front0.xhtml') && text.includes('OEBPS/ch1.xhtml'), `${locale}: ${text}`);
        assert.ok(!text.includes('{') && !text.includes('undefined'), `${locale}: ${text}`);
        ctx.window.resetReadalongViews();
        assert.ok(!els['readaloud-status'].textContent.includes('OEBPS/front0.xhtml'), `${locale}: reset must clear skipped list`);
    });
}
'''
        result = subprocess.run(['node', '-e', code, str(js_path), str(I18N_DIR)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_epub_export_message_carries_skipped_items_into_task_result(self):
        import talhand_export_builders as builders
        from routers import ariel_readalong

        msg = builders._EpubExportMessage(
            'readaloud.epub (2 spine documents, 1234 bytes)',
            skipped_spine_items=[
                {'resource': 'OEBPS/front0.xhtml', 'reason': 'removed_from_source', 'message': 'Removed.'},
            ],
        )
        self.assertIsInstance(msg, str)
        self.assertEqual('readaloud.epub (2 spine documents, 1234 bytes)', str(msg))
        self.assertEqual(1, len(msg.skipped_spine_items))
        result = ariel_readalong._get_epub_export_task_result(True, msg)
        self.assertEqual('done', result['status'])
        self.assertEqual(
            [{'resource': 'OEBPS/front0.xhtml', 'reason': 'removed_from_source', 'message': 'Removed.'}],
            result['skipped_spine_items'],
        )
        plain = ariel_readalong._get_epub_export_task_result(True, 'readaloud.epub (2 spine documents, 100 bytes)')
        self.assertNotIn('skipped_spine_items', plain)
        # End-to-end build_epub_export must wrap skipped_spine_items on the returned message.
        from tests import test_readalong_r4 as fixtures
        source = fixtures._make_source_epub_nested()
        nl_item = b'<item id="extra_nl" href="extra_nl.xhtml" media-type="application/xhtml+xml"/></manifest>'
        nl_ref = b'<itemref idref="extra_nl" linear="no"/></spine>'
        nl_doc = f'<html {NS}><body><p>Extra note.</p></body></html>'.encode('utf-8')
        raw_nl = _rewrite(_rewrite(source, 'OEBPS/content.opf', b'</manifest>', nl_item),
                          'OEBPS/content.opf', b'</spine>', nl_ref)
        raw_nl = _put_member(raw_nl, 'OEBPS/extra_nl.xhtml', nl_doc)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(fixtures, '_make_source_epub_nested', return_value=raw_nl):
                fixtures._setup_epub_book(tmp, ['Chapter One', 'Hello synthetic world.',
                                                'Second paragraph here.', 'Quoted line here.',
                                                'First list item.'])
            messages = []
            ok, exported = build_epub_export(ProjectManager(tmp), lambda: False, messages.append)
            self.assertTrue(ok, exported)
            self.assertIsInstance(exported, builders._EpubExportMessage)
            task_result = ariel_readalong._get_epub_export_task_result(ok, exported)
            self.assertEqual(
                [{'resource': 'OEBPS/extra_nl.xhtml', 'reason': 'non_linear_spine_item',
                  'message': 'Chapter is outside the primary reading order.'}],
                task_result.get('skipped_spine_items'),
            )
            self.assertTrue(any('OEBPS/extra_nl.xhtml' in line for line in messages), messages)


if __name__ == '__main__':
    unittest.main()
