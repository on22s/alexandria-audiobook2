"""Alignment reads the books that import reads, and names each refusal (#4621, #4618, #4239, #3918, #4425)."""

import ast
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from hypothesis import example, given, strategies as st

import alexandria_alignment as alignment
import epub_html5
import epub_package
import nanahoshi_epub_navigation_text
from ruijerd_epub_text_import import extract_epub_text
from tests import hypothesis_profile
from tests.test_epub_navigation_document import CHAPTERS, extract, navigation_epub, navigation_sources, upload_client
from tests.test_epub_readaloud import _put_member
from tests.test_epub_readaloud_conformance import make_epub3
from tests.test_epub_readaloud_title_prefix import _build
from tests.test_fuzz_harness_corpus import common
from tests.test_qwen_final_epub_repairs import _with_compression_method

assert hypothesis_profile.ACTIVE_SETTINGS is not None

_OPF = 'OEBPS/content.opf'
_MARKER = ' refines">"#pub-i"'
_SIGIL = f'<meta refines="#id" property="identifier-type"{_MARKER}>15</meta>'
_READERS = (alignment.read_epub_book, alignment.load_epub)


def _item(href, media_type='video/mp4', item_id='extra'):
    return f'<item id="{item_id}" href="{href}" media-type="{media_type}"/>'


def _read_opf(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return archive.read(_OPF)


class _ReaderCase(unittest.TestCase):
    def assert_both_refuse(self, raw, error, pattern=''):
        for read in _READERS:
            with self.subTest(read=read.__name__), self.assertRaisesRegex(error, pattern):
                read(io.BytesIO(raw))

    def assert_same_chapters(self, raw):
        """Return the book, after import and alignment read the same two chapters."""
        expected = extract_epub_text('book.epub', archive_bytes=raw)
        self.assertIn('Hello synthetic world.', expected)
        self.assertIn('Final synthetic paragraph.', expected)
        self.assertEqual(expected.split(), alignment.load_epub(io.BytesIO(raw)).split())
        book = alignment.read_epub_book(io.BytesIO(raw))
        self.assertEqual([('c1', 'yes'), ('c2', 'yes')], book.spine)
        self.assertEqual(['Chapter One', 'Chapter Two'], [link.title for link in book.toc])
        return book


class RemoteResourceTests(_ReaderCase):
    """EPUB 3 lets a book keep its audio, video and fonts on the web (#4621)."""

    def test_remote_media_does_not_stop_the_book(self):
        items = (_item('https://example.com/clip.mp4'), _item('http://example.com/a/clip.mp3?x=1#t=5', 'audio/mpeg'),
                 _item('HTTPS://EXAMPLE.COM/clip.mp4'), _item('https://example.com/f.woff2', 'font/woff2'),
                 _item('https://example.com/media/'), _item('https://example.com/style.css', 'text/css'),
                 _item('https://example.com/extra.xhtml', 'application/xhtml+xml'))
        with patch('socket.socket', side_effect=AssertionError('the reader opened a connection')):
            for item in (*items, _item('https://example.com/1.mp4', item_id='v1') + _item('http://example.com/2.mp4', item_id='v2')):
                with self.subTest(item=item):
                    book = self.assert_same_chapters(make_epub3(extra_manifest=item))
                    self.assertEqual(['nav', 'c1', 'c2', 'cover'], [entry.id for entry in book.get_items()])

    @given(scheme=st.sampled_from(['http', 'https', 'HtTpS']), path=st.text('abc/.%#?é ', max_size=12),
           media_type=st.sampled_from(['video/mp4', 'audio/mpeg', 'font/otf', 'image/jpeg', 'application/x-other', '']))
    @example(scheme='https', path='clip.mp4', media_type='video/mp4')
    def test_any_remote_item_outside_the_reading_order_is_optional(self, scheme, path, media_type):
        raw = make_epub3(extra_manifest=_item(f'{scheme}://example.com/{path}', media_type))
        self.assertEqual(alignment.load_epub(io.BytesIO(make_epub3())), alignment.load_epub(io.BytesIO(raw)))

    def test_remote_contents_leave_the_local_contents_in_use(self):
        remote_nav = navigation_epub(include_ncx=True, omit_nav_member=True, nav_in_spine=False)
        opf = zipfile.ZipFile(io.BytesIO(remote_nav)).read('book.opf')
        cases = (('nav.xhtml', ['A Cold Morning', 'The Bridge']), ('toc.ncx', []))
        for name, titles in cases:
            with self.subTest(remote=name):
                raw = _put_member(remote_nav, 'book.opf', opf.replace(
                    f'href="{name}"'.encode(), f'href="https://example.com/{name}"'.encode()))
                imported = extract_epub_text('book.epub', archive_bytes=raw)
                self.assertEqual(titles, [line for line in imported.split('\n\n') if not line.startswith('Story')])
                # Alignment reads the words of the chapters, and never the titles.
                self.assertEqual('Story begins. Story ends.', ' '.join(alignment.load_epub(io.BytesIO(raw)).split()))
                book = alignment.read_epub_book(io.BytesIO(raw))
                self.assertEqual(titles, [link.title for link in book.toc])

    def test_a_remote_chapter_is_still_required(self):
        raw = make_epub3()
        for linear in ('yes', 'no'):
            opf = _read_opf(raw).replace(b'</manifest>', _item('https://example.com/ch3.xhtml', 'application/xhtml+xml').encode()
                                         + b'</manifest>').replace(
                b'</spine>', f'<itemref idref="extra" linear="{linear}"/></spine>'.encode())
            with self.subTest(linear=linear):
                self.assert_both_refuse(_put_member(raw, _OPF, opf), (KeyError, ValueError), 'example.com')

    def test_only_a_web_address_counts_as_remote(self):
        for href in ('//example.com/clip.mp4', 'file:///etc/passwd', 'file://host/clip.mp4', 'ftp://example.com/clip.mp4',
                     'https:clip.mp4', 'https:///clip.mp4', 'http://[', 'C:/clip.mp4', 'data:video/mp4;base64,AAAA',
                     '../../clip.mp4', '/etc/passwd'):
            with self.subTest(href=href):
                self.assert_both_refuse(make_epub3(extra_manifest=_item(href)), (KeyError, ValueError))

    def test_a_remote_item_does_not_hide_a_repeated_id(self):
        raw = make_epub3(extra_manifest=_item('https://example.com/clip.mp4', item_id='c1'))
        self.assert_both_refuse(raw, ValueError, "duplicate manifest id 'c1'")

    def test_a_remote_item_without_an_id_is_not_skipped(self):
        # No reader can name such an item, so it cannot leave the list alone.
        raw = make_epub3(extra_manifest='<item href="https://example.com/clip.mp4" media-type="video/mp4"/>')
        self.assert_both_refuse(raw, (KeyError, ValueError), 'example.com')

    def test_a_book_cannot_keep_its_scripts_on_the_web(self):
        for media_type in ('application/javascript', 'text/javascript', 'Application/ECMAScript; charset=utf-8',
                           'application/x-javascript'):
            with self.subTest(media_type=media_type):
                raw = make_epub3(extra_manifest=_item('https://example.com/a.js', media_type))
                self.assert_both_refuse(raw, (KeyError, ValueError), 'example.com')


class DirectoryReferenceTests(_ReaderCase):
    """A manifest item that names a folder is not a missing file (#4618)."""

    def test_a_folder_is_not_a_missing_file(self):
        for href in ('images/', 'images/.', 'images/./', 'images//', 'images/a/..', 'images/a/../', 'images%2F',
                     'images/%2E', 'images%2f%2e%2f', './images/', '../images/', '.', '..'):
            with self.subTest(href=href):
                self.assert_both_refuse(make_epub3(extra_manifest=_item(href, 'image/jpeg')), (KeyError, ValueError))

    def test_a_drive_is_not_a_missing_file(self):
        for href in ('C%3A/a.jpg', './C%3A/a.jpg', 'b/../C%3A/a.jpg'):
            with self.subTest(href=href):
                self.assert_both_refuse(make_epub3(extra_manifest=_item(href, 'image/jpeg')), (KeyError, ValueError))

    def test_a_missing_file_is_still_optional(self):
        for href in ('images/a', 'images/a.', 'images/...', 'images/./a.jpg', 'images/b/../a.jpg', 'images/%2Ea', '..a'):
            with self.subTest(href=href):
                book = self.assert_same_chapters(make_epub3(extra_manifest=_item(href, 'image/jpeg')))
                self.assertIsNone(book.get_item_with_id('extra'))


class SigilMarkerTests(_ReaderCase):
    """Only the damaged tag that Sigil wrote is repaired (#4618)."""

    def test_marker_text_does_not_change_how_a_damaged_package_is_read(self):
        # EbookLib's parser skips each of these faults if the marker is absent.
        after, before = ('', '\n<junk'), ('<dc:creator>a & b</dc:creator>', '')
        for name, text in (
                ('text', '<dc:description>Literal{} text</dc:description>'),
                ('title', "<meta name='note' content='Literal{} text'/>"),
                ('cdata', '<dc:description><![CDATA[Literal{} text]]></dc:description>'),
                ('comment', '<!-- Literal{} text -->'),
                ('old tag', '<!-- <meta property="x"{}>15</meta> -->')):
            for head, tail in (after, before) if name in ('text', 'cdata', 'comment') else (after,):
                with self.subTest(place=name, head=head, tail=tail):
                    books = []
                    for marker in (_MARKER, ' neutral'):
                        raw = make_epub3(extra_metadata=head + text.format(marker))
                        raw = _put_member(raw, _OPF, _read_opf(raw) + tail.encode())
                        books.append((alignment.load_epub(io.BytesIO(raw)), alignment.read_epub_book(io.BytesIO(raw))))
                    (words, book), (expected, neutral) = books
                    self.assertIn('Final synthetic paragraph.', words)
                    self.assertEqual(expected, words)
                    self.assertEqual(neutral.spine, book.spine)
                    self.assertEqual([item.id for item in neutral.get_items()], [item.id for item in book.get_items()])
                    self.assertEqual(neutral.get_metadata('DC', 'title'), book.get_metadata('DC', 'title'))
                    described = [value.replace(_MARKER, ' neutral') for value, _ in book.get_metadata('DC', 'description')]
                    self.assertEqual([value for value, _ in neutral.get_metadata('DC', 'description')], described)

    def test_marker_text_in_a_package_that_expat_cannot_decode(self):
        raw = make_epub3(extra_metadata=f'<dc:description>朝{_MARKER} text</dc:description>')
        opf = _read_opf(raw).decode().replace('encoding="UTF-8"', 'encoding="shift_jis"')
        self.assertIn('shift_jis', opf)
        raw = _put_member(raw, _OPF, opf.encode('shift_jis'))
        self.assertIn('Final synthetic paragraph.', alignment.load_epub(io.BytesIO(raw)))
        book = alignment.read_epub_book(io.BytesIO(raw))
        self.assertEqual(f'朝{_MARKER} text', book.get_metadata('DC', 'description')[0][0])

    def test_the_damaged_tag_under_that_encoding_is_still_refused(self):
        raw = make_epub3(extra_metadata=_SIGIL)
        raw = _put_member(raw, _OPF, _read_opf(raw).replace(b'encoding="UTF-8"', b'encoding="shift_jis"'))
        self.assert_both_refuse(raw, epub_package.EpubXmlEncodingError, 'multi-byte encodings')

    def test_the_damaged_tag_is_repaired_wherever_it_is(self):
        literal = f'<dc:description>Literal{_MARKER} text</dc:description>'
        for metadata in (_SIGIL, literal + _SIGIL, _SIGIL + literal, _SIGIL * 2, f'<meta property="a>b"{_MARKER}>15</meta>'):
            with self.subTest(metadata=metadata):
                self.assert_same_chapters(make_epub3(extra_metadata=metadata))

    def test_a_second_fault_gives_a_refusal_that_names_the_package(self):
        ampersand = '<dc:creator>a & b</dc:creator>'
        books = [make_epub3(extra_metadata=metadata)
                 for metadata in (_SIGIL + '<extra>', '<extra>' + _SIGIL, _SIGIL + ampersand, ampersand + _SIGIL)]
        books.append(_put_member(books[0], _OPF, _read_opf(make_epub3(extra_metadata=_SIGIL)) + b'\n<junk'))
        for raw in books:
            for read in _READERS:
                with self.subTest(read=read.__name__, opf=_read_opf(raw)[330:480]):
                    try:
                        read(io.BytesIO(raw))
                    except alignment.EpubMarkupRefusal as error:
                        # Callers that handle a parser error keep working.
                        self.assertIsInstance(error, ET.ParseError)
                        self.assertRegex(str(error), r"\AInvalid EPUB: package document is not well-formed XML: "
                                                     r"'OEBPS/content.opf': \w")
                        self.assertIs(ET.ParseError, type(error.__cause__))
                        self.assertTrue(common.is_expected_load_epub_value_error(error))
                    else:
                        self.fail('the reader accepted the package')


class CorruptArchiveErrorTests(unittest.TestCase):
    def test_the_damage_list_has_the_error_if_python_has_the_codec(self):
        class ZstdError(Exception):
            pass

        def get_errors(codec):
            spec = importlib.util.spec_from_file_location('alignment_copy', alignment.__file__)
            module = importlib.util.module_from_spec(spec)
            with patch.object(zipfile, 'zstd', codec, create=True):
                spec.loader.exec_module(module)
            return module.EPUB_CORRUPT_ARCHIVE_ERRORS

        without = get_errors(None)
        self.assertIn(zipfile.BadZipFile, without)
        self.assertTrue(all(isinstance(error, type) for error in without))
        self.assertEqual((*without, ZstdError), get_errors(type('codec', (), {'ZstdError': ZstdError})))
        native = getattr(getattr(zipfile, 'zstd', None), 'ZstdError', None)
        self.assertEqual(without + ((native,) if native else ()), alignment.EPUB_CORRUPT_ARCHIVE_ERRORS)


class CorruptZstandardUploadTests(unittest.IsolatedAsyncioTestCase):
    """Python 3.14 reads Zstandard members, and names their damage with its own error (#3918)."""

    async def test_a_damaged_zstandard_part_has_the_translated_answer(self):
        # Method 93 is Zstandard. The bytes of these members are not.
        for member in ('META-INF/container.xml', 'book.opf', 'one.xhtml'):
            raw = _with_compression_method(navigation_epub(), member, 93)
            async with upload_client() as client:
                with self.subTest(member=member):
                    response = await client.post('/api/upload', params={'select_active': 'false'},
                                                 files={'file': ('book.epub', raw, 'application/epub+zip')})
                    self.assertEqual(400, response.status_code, response.text)
                    if hasattr(zipfile, 'ZIP_ZSTANDARD'):
                        self.assertEqual('error.upload.epub_corrupt', response.json().get('message_key'))
                        self.assertEqual('Failed to process EPUB: the archive is corrupt.', response.json()['detail'])
                    else:
                        self.assertIn('unsupported compression method', response.json()['detail'])


def _page(body, encoding='windows-1252'):
    page = (f'<?xml version="1.0" encoding="{encoding}"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:e="http://www.idpf.org/2007/ops">'
            f'<head><title>Book</title></head><body>{body}</body></html>')
    return page.encode(encoding)


def _wrap(tag, count, text):
    return f'<{tag}>' * count + text + f'</{tag}>' * count


class LegacyNavigationTests(unittest.TestCase):
    """A legacy page without a contents list gives way to the NCX (#4239)."""

    def test_the_ncx_replaces_a_page_with_deeply_nested_labels(self):
        for tag in ('h1', 'a'):
            for count, replaced in ((8, False), (9, True), (2000, True)):
                with self.subTest(tag=tag, count=count):
                    raw = navigation_epub(nav_body=_page(_wrap(tag, count, 'Café')), include_ncx=True)
                    text, report = extract(raw)
                    self.assertEqual(CHAPTERS, text)
                    reason = 'missing_or_malformed_navigation' if replaced else 'no_usable_toc_entries'
                    sources = navigation_sources(report)
                    self.assertEqual(('nav.xhtml', reason), sources[0])
                    self.assertEqual(('toc.ncx', 'selected_epub2_navigation'), sources[-1])
                    self.assertEqual(replaced, 'readaloud_warning' in report)
                    output, _ = _build(raw, text.split('\n\n'))
                    with zipfile.ZipFile(io.BytesIO(output)) as archive:
                        nav = ET.fromstring(archive.read('nav.xhtml'))
                    toc = alignment.get_toc_navigation(nav)
                    self.assertEqual(['A Cold Morning', 'The Bridge'],
                                     [''.join(link.itertext()) for link in toc.iterfind('.//{*}a')])
                    self.assertEqual(not replaced, 'Café' in ''.join(nav.itertext()))

    def test_without_an_ncx_the_export_still_refuses_the_page(self):
        raw = navigation_epub(nav_body=_page(_wrap('h1', 9, 'Café')))
        text, _ = extract(raw)
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'text collection limits'):
            _build(raw, text.split('\n\n'))

    def test_an_ordinary_page_is_not_prepared_for_export_at_import(self):
        raw = navigation_epub(nav_body=_page(_wrap('h1', 8, 'Café')), include_ncx=True)
        with patch.object(epub_package, 'get_epub_navigation_export_bytes', side_effect=AssertionError):
            self.assertEqual(CHAPTERS, extract(raw)[0])

    def test_a_utf8_page_keeps_its_nested_headings(self):
        raw = navigation_epub(nav_body=_page(_wrap('h1', 9, 'Café'), 'utf-8'), include_ncx=True)
        text, report = extract(raw)
        self.assertEqual(('nav.xhtml', 'no_usable_toc_entries'), navigation_sources(report)[0])
        self.assertNotIn('readaloud_warning', report)
        output, _ = _build(raw, text.split('\n\n'))
        with zipfile.ZipFile(io.BytesIO(output)) as archive:
            self.assertIn('Café', ''.join(ET.fromstring(archive.read('nav.xhtml')).itertext()))


class LandmarkLimitTests(unittest.TestCase):
    """Each exception for landmarks has a page that only it decides (#4239)."""

    def assert_limit(self, body, refused):
        page = _page(body)
        if refused:
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'text collection limits'):
                alignment.get_epub_navigation_export_bytes(page, 'nav.xhtml')
            self.assertEqual((None, []), alignment.get_epub_navigation_import_bytes(page, 'nav.xhtml'))
        else:
            self.assertEqual(page, alignment.get_epub_navigation_export_bytes(page, 'nav.xhtml'))
            self.assertEqual((page, []), alignment.get_epub_navigation_import_bytes(page, 'nav.xhtml'))

    def test_depth_starts_at_each_label_and_untyped_list(self):
        for name, refused, body in (
                ('label', False, _wrap('div', 70, '<a href="one.xhtml">' + _wrap('em', 63, 'Café') + '</a>')),
                ('label', True, _wrap('div', 70, '<a href="one.xhtml">' + _wrap('em', 64, 'Café') + '</a>')),
                ('untyped list', False, '<nav>' + _wrap('div', 63, 'Café') + '</nav>'),
                ('untyped list', True, '<nav>' + _wrap('div', 64, 'Café') + '</nav>')):
            with self.subTest(name=name, refused=refused):
                self.assert_limit(f'<nav e:type="landmarks">{body}</nav>', refused)

    def test_a_page_without_any_list_keeps_the_depth_limit(self):
        self.assert_limit(_wrap('div', 62, 'Café'), False)
        self.assert_limit(_wrap('div', 63, 'Café'), True)

    def test_text_around_the_labels_counts_as_work(self):
        words = 'Café ' * 20
        for name, body in (('text', f'<p>{words}</p>'), ('tail', f'<p/>{words}')):
            body = f'<nav e:type="landmarks">{body}</nav>'
            for work, refused in ((200, False), (100, True)):
                with self.subTest(name=name, work=work), patch.object(
                        nanahoshi_epub_navigation_text, '_MAX_NAVIGATION_TEXT_WORK', work):
                    self.assert_limit(body, refused)


class SharedHelperTests(unittest.TestCase):
    """The fuzz targets start one HTML5 process, and not one for each input (#4425)."""

    def setUp(self):
        self.events = events = []

        class Helper:
            def __init__(self):
                events.append('start')

            def get_answer(self, _ids, page, _deadline):
                events.append(page)
                if page.startswith(b'bad') or (page == b'once' and events.count(b'once') == 1):
                    raise RuntimeError(page.decode())
                return b'xhtml', 'shown'

            def close(self):
                events.append('stop')

        patcher = patch.object(epub_html5, '_Helper', Helper)
        patcher.start()
        self.addCleanup(patcher.stop)
        common.share_html5_helper()

    def read(self, *pages):
        """Read the pages of one book, as Html5Reader does."""
        helper = epub_html5._Helper()
        try:
            return [helper.get_answer(b'', page, 0) for page in pages]
        finally:
            helper.close()

    def test_the_next_book_uses_the_same_process(self):
        for page in (b'one', b'two', b'three'):
            self.assertEqual([(b'xhtml', 'shown')] * 2, self.read(page, page))
        self.assertEqual(['start', *(page for page in (b'one', b'two', b'three') for _ in range(2))], self.events)

    def test_a_failed_process_is_not_used_again(self):
        for page in (b'bad', b'bad after a good one'):
            self.events.clear()
            with self.subTest(page=page), self.assertRaises(RuntimeError):
                self.read(b'good', page) if b'good' in page else self.read(page)
            self.assertEqual('stop', self.events[-1])
            self.events.clear()
            self.read(b'next')
            self.assertEqual(['start', b'next'], self.events)
            epub_html5._Helper().get_answer(b'', b'next', 0)

    def test_an_earlier_book_cannot_fail_the_next_one(self):
        self.read(b'one')
        self.assertEqual([(b'xhtml', 'shown')], self.read(b'once'))
        self.assertEqual(['start', b'one', b'once', 'stop', 'start', b'once'], self.events)
        # A page that a new process cannot read either is a real failure.
        with self.assertRaisesRegex(RuntimeError, 'bad'):
            self.read(b'bad')
        self.assertEqual([b'bad', 'stop', 'start', b'bad', 'stop'], self.events[6:])

    def test_only_the_first_page_of_a_book_blames_an_earlier_book(self):
        self.read(b'one')
        with self.assertRaisesRegex(RuntimeError, 'bad'):
            self.read(b'good', b'bad')
        # Html5Reader itself reads a later page again.
        self.assertEqual([b'good', b'bad', 'stop'], self.events[2:])

    def test_a_process_that_answered_nothing_stops(self):
        self.read()
        self.assertEqual(['start', 'stop'], self.events)

    def test_two_readers_at_once_have_their_own_process(self):
        first, second = epub_html5._Helper(), epub_html5._Helper()
        self.assertIsNot(first, second)
        self.assertEqual(['start', 'start'], self.events)

    def test_each_epub_target_shares_the_process(self):
        for name in ('fuzz_epub_raw.py', 'fuzz_epub_structured.py', 'fuzz_epub_alignment_parity.py'):
            with self.subTest(target=name):
                tree = ast.parse((Path(common.__file__).with_name(name)).read_text(encoding='utf-8'))
                calls = [node.value.func.id for node in tree.body if isinstance(node, ast.Expr)
                         and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)]
                self.assertEqual(1, calls.count('share_html5_helper'))


class SharedHelperProcessTests(unittest.TestCase):
    def test_a_real_process_reads_several_books(self):
        page = b'<html><body><p>One <b>good</b> page.<p>Two.</body></html>'

        def read():
            with epub_html5.Html5Reader() as reader:
                chapter = reader.get_chapter(page, 'text/html', 'ch1')
                return chapter and chapter.xhtml, reader._helper

        expected, _ = read()
        real, started = epub_html5._Helper, []

        class Helper(real):
            def __init__(self):
                super().__init__()
                started.append(self)
                test.addCleanup(real.close, self)

        test = self
        with patch.object(epub_html5, '_Helper', Helper), patch('epub_html5._log_fallback'):
            common.share_html5_helper()
            self.assertEqual([expected] * 3, [read()[0] for _ in range(3)])
        # Without the package, each process says so and stops.
        self.assertEqual(1 if expected else 3, len(started))
        self.assertEqual(expected is not None, started[0]._process.poll() is None)


if __name__ == '__main__':
    unittest.main()
