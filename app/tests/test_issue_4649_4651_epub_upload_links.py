"""Repeated package namespaces, picture-only books, plain spaces in links and
control characters in an uploaded EPUB (#4649, #4650, #4651, #4660)."""
import io
import json
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import quote

from hypothesis import example, given, strategies as st

import epub_package
from alexandria_alignment import load_epub
from epub_package import get_epub_package, split_epub_navigation_href
from epub_readaloud import get_spine_documents, validate_epub_readaloud
from ruijerd_epub_text_import import extract_epub_text
from source_encoding import get_decoded_source_text
from tests import hypothesis_profile  # noqa: F401
from tests.frontend_source import build_frontend_js_dir
from tests.test_epub_hidden_attribute import make_epub, make_multi_epub
from tests.test_epub_navigation_document import navigation_epub, upload_client
from tests.test_epub_readaloud import _put_member
from tests.test_epub_readaloud_uri import _build, _opf_items, _rewrite, make_epub2, make_epub3
from tests.test_ui_help_js import DOM_FIXTURE
from three_pass_generate import prepare_source_text

OPF = 'OEBPS/content.opf'
OPF_XMLNS = b'xmlns="http://www.idpf.org/2007/opf"'
OTHER_XMLNS = b'xmlns="urn:example:other"'
NO_EXPORT = 'Read-along export is unavailable. '
CONTROL_KEY = 'script.upload.control-characters'


def _words(text):
    return ' '.join(text.split())


def _import(raw):
    """Extract as the upload route does: (text, notice)."""
    text, notice, _ = extract_epub_text('', archive_bytes=raw, include_navigation_only=True)
    return text, notice or {}


def _get_export_refusal(raw):
    """Return why the whole export refuses a book, or None."""
    try:
        validate_epub_readaloud(_build(raw)[0])
    except ValueError as error:
        return str(error)
    return None


async def _upload(raw, **params):
    async with upload_client() as client:
        return await client.post('/api/upload', params={'select_active': 'false', **params},
                                 files={'file': ('book.epub', raw, 'application/epub+zip')})


def _open_package(raw, **options):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return get_epub_package(archive, **options)


class RepeatedPackageNamespaceTests(unittest.IsolatedAsyncioTestCase):
    def test_every_reader_reads_a_repeated_namespace(self):
        for make in (make_epub2, make_epub3):
            control = make()
            for repeats in (b' ' + OPF_XMLNS, b'\n\t' + OPF_XMLNS.replace(b'"', b"'"), (b' ' + OPF_XMLNS) * 3):
                raw = _rewrite(control, OPF, OPF_XMLNS, OPF_XMLNS + repeats)
                with self.subTest(make=make.__name__, repeats=repeats):
                    self.assertEqual(_import(control), _import(raw))
                    self.assertEqual(_words(load_epub(io.BytesIO(raw))), _words(_import(raw)[0]))
                    self.assertEqual(get_spine_documents(control)[4], get_spine_documents(raw)[4])
                    built, _ = _build(raw)
                    self.assertEqual(1, validate_epub_readaloud(built)['toc_links'])
                    details = _open_package(raw, include_details=True)[2]
                    self.assertTrue(details['repeated_xmlns_repair_applied'])
                    self.assertFalse(details['narrow_refines_repair_applied'])
        self.assertNotIn('repeated_xmlns_repair_applied', _open_package(control, include_details=True)[2])

    async def test_upload_accepts_a_repeated_namespace(self):
        raw = _rewrite(make_epub3(), OPF, OPF_XMLNS, OPF_XMLNS + b' ' + OPF_XMLNS)
        response = await _upload(raw, include_extraction_report='true')
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual('available', response.json()['publication_status'])
        package = next(row for row in response.json()['extraction_report']['rows'] if row['kind'] == 'package')
        self.assertIs(True, package['repeated_xmlns_repair_applied'])
        raw = _rewrite(make_epub3(), OPF, OPF_XMLNS, OPF_XMLNS + b' ' + OTHER_XMLNS)
        response = await _upload(raw)
        self.assertEqual(400, response.status_code, response.text)
        self.assertEqual('error.upload.epub_corrupt', response.json()['message_key'])

    def test_different_values_and_other_repeats_still_refuse(self):
        for before, after in (
                (OPF_XMLNS, OPF_XMLNS + b' ' + OTHER_XMLNS),
                (OPF_XMLNS, OTHER_XMLNS + b' ' + OPF_XMLNS),
                (OPF_XMLNS, b' '.join((OPF_XMLNS, OPF_XMLNS, OTHER_XMLNS))),
                (OPF_XMLNS, OPF_XMLNS + b' ' + OPF_XMLNS.replace(b'opf"', b'opf "')),
                (OPF_XMLNS, OPF_XMLNS + b' version="3.0"'),
                (b'<metadata ', b'<metadata ' + OPF_XMLNS + b' ' + OPF_XMLNS + b' '),
                (OPF_XMLNS, OPF_XMLNS + b' ' + OPF_XMLNS + b' version="3.0"')):
            raw = _rewrite(make_epub3(), OPF, before, after)
            with self.subTest(after=after):
                for read in (_import, get_spine_documents):
                    with self.assertRaisesRegex(ET.ParseError, 'duplicate attribute'):
                        read(raw)

    def test_only_the_root_tag_changes(self):
        repeated = b'<package ' + OPF_XMLNS + b' ' + OPF_XMLNS + b'>'
        root = b'<?x ' + repeated + b'?><!-- ' + repeated + b' -->' + repeated
        rest = b'<metadata><![CDATA[' + repeated + b']]></metadata></package>'
        fixed = root[:-len(repeated)] + b'<package ' + OPF_XMLNS + b'>' + rest
        self.assertEqual(fixed, epub_package.get_opf_without_repeated_xmlns(root + rest))
        self.assertEqual(fixed, epub_package.get_opf_without_repeated_xmlns(fixed))
        prefixed = b'\xef\xbb\xbf<opf:package xmlns:opf="u" ' + OPF_XMLNS + b' ' + OPF_XMLNS + b'/>'
        self.assertEqual(prefixed.replace(b' ' + OPF_XMLNS, b'', 1),
                         epub_package.get_opf_without_repeated_xmlns(prefixed))

    def test_both_known_package_faults_can_be_repaired_together(self):
        sigil = b'<meta refines="#id" property="identifier-type" refines">"#pub-i">15</meta></metadata>'
        raw = _rewrite(make_epub3(), OPF, b'</metadata>', sigil)
        self.assertNotIn('repeated_xmlns_repair_applied', _open_package(raw, include_details=True)[2])
        raw = _rewrite(raw, OPF, OPF_XMLNS, OPF_XMLNS + b' ' + OPF_XMLNS)
        details = _open_package(raw, include_details=True)[2]
        self.assertTrue(details['repeated_xmlns_repair_applied'] and details['narrow_refines_repair_applied'])
        self.assertEqual(_import(make_epub3()), _import(raw))

    @example(parts=[(' ', '"', 'same'), ('\n', "'", 'same')], other=' version="3.0"')
    @example(parts=[(' ', '"', 'same'), (' ', '"', 'different')], other='')
    @given(parts=st.lists(st.tuples(st.sampled_from([' ', '\n', '\t \r\n']), st.sampled_from('"\''),
                                    st.sampled_from(['same', 'different'])), min_size=1, max_size=5),
           other=st.sampled_from(['', ' version="3.0"', ' xmlns:x="same" id="a&gt;b"']))
    def test_repair_keeps_exactly_one_copy_or_changes_nothing(self, parts, other):
        raw = ('<package' + ''.join(f'{gap}xmlns={mark}{value}{mark}' for gap, mark, value in parts)
               + other + '><metadata/></package>').encode()
        repaired = epub_package.get_opf_without_repeated_xmlns(raw)
        values = {value for _, _, value in parts}
        if len(values) > 1:
            self.assertEqual(raw, repaired)
        else:
            self.assertEqual(f'{{{values.pop()}}}package', ET.fromstring(repaired).tag)
            self.assertEqual(ET.fromstring(repaired).attrib, ET.fromstring('<package' + other + '/>').attrib)


class PictureOnlyBookTests(unittest.IsolatedAsyncioTestCase):
    PICTURE = '<p><img src="page.jpg" alt=""/></p>'

    async def _assert_empty(self, raw):
        response = await _upload(raw)
        self.assertEqual(400, response.status_code, response.text)
        self.assertEqual('error.upload.epub_empty', response.json()['message_key'])

    async def test_contents_labels_alone_are_not_a_book(self):
        # Without a contents file this book was always refused.
        await self._assert_empty(make_epub(self.PICTURE, toc_links=[]))
        for name, raw in (
                ('EPUB 3 contents', make_epub(self.PICTURE)),
                ('EPUB 2 contents', make_epub2(body=self.PICTURE)),
                ('two pages', navigation_epub(empty_body=True)),
                ('removed characters', make_epub('<p>\u200b\ufeff\u00a0</p>'))):
            with self.subTest(book=name):
                self.assertTrue(_import(raw)[0])  # Only the route refuses the labels.
                self.assertTrue(_import(raw)[1]['navigation_labels_only'])
                await self._assert_empty(raw)
                response = await _upload(raw, include_extraction_report='true')
                self.assertEqual('error.upload.epub_empty', response.json().get('message_key'))

    async def test_a_picture_page_in_a_normal_book_keeps_its_label(self):
        raw = navigation_epub()
        for name, words in (('one.xhtml', b'<p>Story begins.</p>'), ('two.xhtml', b'<p>Story ends.</p>')):
            book = _rewrite(raw, name, words, self.PICTURE.encode())
            with self.subTest(picture=name):
                text, notice = _import(book)
                self.assertIn('A Cold Morning', text)
                self.assertIn('The Bridge', text)
                self.assertNotIn('navigation_labels_only', notice)
                response = await _upload(book)
                self.assertEqual(200, response.status_code, response.text)
                self.assertNotIn('navigation_labels_only', response.json())


class PlainSpaceLinkTests(unittest.IsolatedAsyncioTestCase):
    NAME = 'Tale - Part 1 - One.xhtml'

    @example(name='Tale - Part 1 - One.xhtml')
    @example(name='Text/Left [1 of 2.xhtml')
    @example(name='Text/Right 1] of 2.xhtml')
    @example(name='A  b/c d.xhtml')
    @given(name=st.from_regex(r"[A-Za-z0-9]{1,6}( [-A-Za-z0-9,'()é]{1,6}){1,3}\.xhtml", fullmatch=True))
    def test_every_reader_names_the_same_member(self, name):
        raw = make_epub3(zip_path='OEBPS/' + name, href=name)
        *_, spine, meta = get_spine_documents(raw)
        self.assertEqual('OEBPS/' + name, spine[0]['path'])
        self.assertEqual('OEBPS/' + name, meta['toc'][0]['path'])
        text, notice = _import(raw)
        self.assertNotIn('readaloud_warning', notice)
        self.assertEqual(_words(load_epub(io.BytesIO(raw))), _words(text))

    def test_export_escapes_each_link_and_reads_its_own_output(self):
        name = 'Text/' + self.NAME
        for make, contents in ((make_epub2, 'ncx_src'), (make_epub3, 'nav_href')):
            for label, href, toc in (('both', name, name), ('manifest only', name, quote(name)),
                                     ('contents only', quote(name), name),
                                     ('parent folder', '../OEBPS/' + name, '../OEBPS/' + name)):
                raw = make(zip_path='OEBPS/' + name, href=href, **{contents: toc})
                self.assertNotIn('readaloud_warning', _import(raw)[1])
                for generation in range(2):
                    with self.subTest(make=make.__name__, links=label, generation=generation):
                        raw, _ = _build(raw)
                        self.assertEqual(1, validate_epub_readaloud(raw)['toc_links'])
                        items, names, files = _opf_items(raw, OPF)
                        self.assertIn('OEBPS/' + name, names)
                        self.assertEqual(quote(href, safe='/%'), items['c1'].get('href'))
                        self.assertNotIn(' ', ET.fromstring(files['OEBPS/nav.xhtml']).find('.//{*}a').get('href'))

    def test_a_finished_export_still_requires_escaped_spaces(self):
        built, _ = _build(make_epub3(zip_path='OEBPS/' + self.NAME, href=self.NAME))
        for member in (OPF, 'OEBPS/nav.xhtml', 'OEBPS/' + self.NAME.replace('.xhtml', '.smil')):
            bad = _rewrite(built, member, quote(self.NAME).encode(), self.NAME.encode())
            with self.subTest(member=member), self.assertRaisesRegex(ValueError, 'Invalid URI'):
                validate_epub_readaloud(bad)

    def test_unsafe_links_with_spaces_still_refuse(self):
        name = self.NAME
        for href in ('../../' + name, '%2e%2e/%2e%2e/' + name, 'a b/../' + name, 'a//' + name, '/' + name, '%2f' + name,
                     'http://example.invalid/' + name, 'file:///' + name, '//host/' + name, 'mailto:' + name,
                     'C:/' + name, 'x%3Ay ' + name, ' ' + name, name + ' ', name + '%5C', 'a\\' + name,
                     '&#9;' + name, 'a&#10;' + name, name + '%0A', name + '%C2%85', name + '\x85', name + '%7F',
                     name + '%XX', name + '%FF', 'a^' + name, name + '#a b', name + '?a b'):
            raw = make_epub3(zip_path='OEBPS/' + name, href=href, nav_href=quote(name))
            with self.subTest(manifest=href), self.assertRaises(ValueError):
                get_spine_documents(raw)
            raw = make_epub3(zip_path='OEBPS/' + name, href=quote(name), nav_href=href)
            with self.subTest(contents=href):
                self.assertIsNotNone(_get_export_refusal(raw))
        for href in ('chap%20one.xhtml?parts=[1 2]', 'chap one.xhtml?parts=1 2', 'chap one.xhtml#a b', '#a b'):
            with self.subTest(href=href), self.assertRaisesRegex(ValueError, 'Invalid URI in nav href'):
                split_epub_navigation_href(href, allow_query=True)
        for path in ('/a b.xhtml', '/a[.xhtml', '/a].xhtml', 'a [/../b.xhtml'):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'Invalid URI in link'):
                epub_package.get_epub_local_uri(path, 'link')

    async def test_upload_warns_about_each_manifest_link_that_export_refuses(self):
        cover = b'href="cover.png"'
        for label, change in (
                ('missing file', b'href="missing.png"'), ('missing file with a space', b'href="Missing 1.png"'),
                ('missing bracketed file', b'href="[Missing 1].png"'),
                ('web address', b'href="http://example.invalid/a.png"'),
                ('query', b'href="cover.png?x"'), ('fragment', b'href="cover.png#x"'),
                ('bad percent', b'href="50% off.png"'),
                ('outside the book', b'href="../../a b.png"'), ('leading space', b'href=" a b.png"'),
                ('no link', b''), ('two spellings match', b'href="COVER.png"')):
            raw = _rewrite(make_epub3(), OPF, cover, change)
            if label == 'two spellings match':
                raw = _put_member(raw, 'OEBPS/Cover.png', b'')
            refusal = _get_export_refusal(raw)
            text, notice = _import(raw)
            with self.subTest(link=label):
                self.assertIsNotNone(refusal)
                self.assertEqual(_import(make_epub3())[0], text)  # The import still reads the book.
                self.assertEqual('script.upload.readaloud-warning', notice.get('readaloud_warning_key'))
                if label != 'missing bracketed file':  # Export refuses that one earlier, in other words.
                    self.assertEqual(NO_EXPORT + refusal, notice['readaloud_warning'])
                response = await _upload(raw)
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(notice['readaloud_warning'], response.json().get('readaloud_warning'))
        # Export finds a file by its case variant, and adds a contents page to an EPUB 2 book.
        missing_page = b'<item id="page" href="nav.xhtml" media-type="application/xhtml+xml"/></manifest>'
        for raw in (_rewrite(make_epub3(), OPF, cover, b'href="Cover.png"'),
                    _rewrite(make_epub2(), OPF, b'</manifest>', missing_page)):
            self.assertIsNone(_get_export_refusal(raw))
            self.assertNotIn('readaloud_warning', _import(raw)[1])
        # A book with its own contents page gets no second one, so the missing page still counts.
        # The same-length name changes in the archive and in the package.
        raw = make_epub3().replace(b'OEBPS/nav.xhtml', b'OEBPS/toc.xhtml')
        raw = _rewrite(raw, OPF, b'href="nav.xhtml"', b'href="toc.xhtml"')
        raw = _rewrite(raw, OPF, b'</manifest>', missing_page)
        self.assertEqual(NO_EXPORT + _get_export_refusal(raw), _import(raw)[1].get('readaloud_warning'))

    def test_an_old_overlay_warns_only_if_export_refuses_its_link(self):
        # Export removes the overlays of the source, so a missing one is fine.
        for attributes, refused in (
                ('id="old" href="gone.smil"', False), ('href="gone.smil"', False), ('id="old"', False),
                ('href="http://example.invalid/a.smil"', True), ('href="a b.smil?x"', True), ('href="a^b.smil"', True),
                ('id="old" href="a^b.smil"', True), ('id="old" href="cover.png"', True), ('href="cover.png"', True)):
            item = f'<item {attributes} media-type="application/smil+xml"/></manifest>'
            raw = _rewrite(make_epub3(), OPF, b'</manifest>', item.encode())
            with self.subTest(overlay=attributes):
                refusal = _get_export_refusal(raw)
                self.assertEqual(refused, refusal is not None)
                self.assertEqual(NO_EXPORT + refusal if refused else None, _import(raw)[1].get('readaloud_warning'))


class ControlCharacterWarningTests(unittest.IsolatedAsyncioTestCase):
    def _book(self, *lines, **options):
        return make_epub(''.join(f'<p>{line}</p>' for line in lines), **options)

    async def test_upload_names_the_place_and_generation_still_refuses(self):
        lines = [f'Line {number} is calm.' for number in range(400)]
        for spelling in ('\x9d', '&#x9D;', '&#157;'):
            lines[250] = f'Mara said, “Stay here.{spelling} Then the door closed.'
            async with upload_client() as client:
                response = await client.post('/api/upload?select_active=false',
                                             files={'file': ('book.epub', self._book(*lines))})
                saved = Path(response.json()['path']).read_text(encoding='utf-8')
            with self.subTest(spelling=spelling):
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(1, saved.count('\x9d'))  # The import keeps the text as it was.
                line = saved[:saved.index('\x9d')].count('\n') + 1
                self.assertEqual(
                    'Script generation refuses this book because of 1 invisible control character (U+009D). '
                    f'It is in OEBPS/ch1.xhtml, line {line} of the imported text '
                    '("Mara said, “Stay here.[U+009D] Then the door closed."). '
                    'Remove it from the EPUB, then upload the book again.',
                    response.json().get('readaloud_warning'))
                self.assertEqual(CONTROL_KEY, response.json()['readaloud_warning_key'])
                with self.assertRaisesRegex(ValueError, 'unsafe control characters'):
                    prepare_source_text(get_decoded_source_text(saved.encode())[0])

    def test_the_warning_appears_exactly_when_generation_refuses(self):
        good = 'She said, “Stay.” Then she left.'
        # Generation repairs this text if it has ftfy, and refuses it if not.
        misread = good.encode().decode('latin-1')
        fixer = SimpleNamespace(fix_and_explain=lambda text, **_: SimpleNamespace(text=text.replace(misread, good)))
        for line, ftfy, refused in (
                ('Plain words.', None, False), ('Bad \x9d.', fixer, True), ('Turned \u202d.', None, True),
                ('Soft\u00adhyphen, no\u00a0break, zero\u200bwidth, \u200emark.', None, False),
                (misread, fixer, False), (misread, None, True)):
            with self.subTest(line=line, ftfy=bool(ftfy)), patch.dict(sys.modules, ftfy=ftfy):
                text, notice = _import(self._book(line))
                try:
                    prepare_source_text(get_decoded_source_text(text.encode())[0])
                except ValueError as error:
                    self.assertTrue(refused, error)
                else:
                    self.assertFalse(refused)
                self.assertEqual(refused, notice.get('readaloud_warning_key') == CONTROL_KEY)

    def test_each_place_names_its_own_file(self):
        page = '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head><body>%s</body></html>'
        raw = make_multi_epub([('a.xhtml', page % '<p>First \x9d.</p>'), ('b.xhtml', page % '<p>Clean.</p>'),
                               ('c.xhtml', page % '<p>Then \u202e and \x85.</p><p>Last \x9d.</p>')])
        text, notice = _import(raw)
        values = notice['readaloud_warning_values']
        self.assertEqual(4, values['count'])
        self.assertEqual('U+0085, U+009D, U+202E', values['characters'])
        self.assertEqual(
            'OEBPS/a.xhtml, line 1 of the imported text ("First [U+009D]."); '
            'OEBPS/c.xhtml, line 5 of the imported text ("Then [U+202E] and [U+0085]."); '
            'OEBPS/c.xhtml, line 7 of the imported text ("Last [U+009D].")',
            values['places'])
        self.assertIn('4 invisible control characters', notice['readaloud_warning'])
        self.assertIn('Remove them', notice['readaloud_warning'])
        self.assertEqual('Last \x9d.', text.split('\n')[6])
        self.assertFalse(set('\x85\x9d\u202e') & set(notice['readaloud_warning']))

    def test_long_lines_and_long_lists_are_cut(self):
        notice = _import(self._book(*['a' * 90 + '\x9d' + 'b' * 90] * 5))[1]
        cut = '("…' + 'a' * 60 + '[U+009D]' + 'b' * 60 + '…")'
        self.assertEqual(
            '; '.join(f'OEBPS/ch1.xhtml, line {line} of the imported text {cut}' for line in (3, 5, 7))
            + '; and 2 more',
            notice['readaloud_warning_values']['places'])
        self.assertEqual(5, notice['readaloud_warning_values']['count'])

    def test_a_character_in_an_added_title_names_the_contents_file(self):
        for raw, member in ((self._book('Calm words.', toc_links=[('ch1.xhtml', 'The \x9dGate')]), 'OEBPS/nav.xhtml'),
                            (_rewrite(make_epub2(body='<p>Calm words.</p>'), 'OEBPS/toc.ncx', b'>Chapter One<',
                                      '>The \x9dGate<'.encode()), 'OEBPS/toc.ncx')):
            with self.subTest(member=member):
                self.assertTrue(_import(raw)[1]['readaloud_warning_values']['places'].startswith(
                    member + ', line 1 of the imported text ("The [U+009D]Gate")'))

    def test_the_page_shows_every_warning_once(self):
        unsafe = _put_member(self._book('Bad \x9d.'), 'OPS/./asset.css', b'')
        gbk = ('<?xml version="1.0" encoding="GBK"?>'
               '<html xmlns:epub="http://www.idpf.org/2007/ops"><nav epub:type="toc">'
               '<a href="ch1.xhtml">尴尬</a></nav></html>')
        two_encodings = _put_member(self._book('Bad \x9d.'), 'OEBPS/nav.xhtml', gbk.encode())
        older = make_epub('', raw_document='<html><body><td>One \x9d.</td><td>Two.</td></body></html>',
                          media_type='text/html')
        control, member, encodings, reader = 'invisible control character', './asset.css', 'two encodings', 'older'
        cases = (
            (self._book('Bad \x9d.'), {control}), (unsafe, {control, member}),
            (two_encodings, {control, encodings}),
            (_put_member(two_encodings, 'OPS/./asset.css', b''), {control, member, encodings}),
            (older, {control, reader}), (_put_member(older, 'OPS/./asset.css', b''), {control, member, reader}))
        notices = [_import(raw)[1] for raw, _ in cases]
        code = DOM_FIXTURE + r'''
const source=fs.readFileSync(process.argv[1],'utf8');
const start=source.indexOf('function renderEpubExtractionReport(');
vm.runInContext(source.slice(start,source.indexOf('window.renderEpubExtractionReport =',start)),context);
context.t=(id,english,values)=>english.replace(/\{(\w+)\}/g,(all,name)=>values[name]);
process.stdout.write(JSON.stringify(JSON.parse(process.argv[2]).map(notice=>context.getReadaloudWarning(notice))));
'''
        result = subprocess.run(['node', '-e', code, str(build_frontend_js_dir() / 'app-core.js'), json.dumps(notices)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)
        for (_, expected), shown in zip(cases, json.loads(result.stdout), strict=True):
            with self.subTest(expected=expected):
                for phrase in (control, member, encodings, reader):
                    self.assertEqual(int(phrase in expected), shown.count(phrase), shown)


if __name__ == '__main__':
    unittest.main()
