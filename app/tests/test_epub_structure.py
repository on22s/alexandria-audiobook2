"""Synthetic EPUB navigation, chapter text and exported timing agree."""
import importlib.util
import io
import unittest
import warnings
import zipfile
from pathlib import Path

import alexandria_alignment as alignment
from epub_readaloud import _read_archive_member_bounded, get_spine_documents, get_xhtml_segments
from routers.script import extract_epub_text
from tests.test_epub_head_metadata import _export, _make_epub_to, _report_rows
from tests.test_epub_navigation_document import navigation_epub
from tests.test_epub_readaloud import _put_member
from tests.test_epub_readaloud_multibody import XHTML_NS as X
from tests.test_epub_readaloud_title_prefix import _build, _clips
from tests.test_epub_readaloud_uri import make_epub2, make_epub3


def _load_fuzz_common():
    """Load tools/fuzz/_common.py without leaving it on sys.path."""
    path = Path(__file__).resolve().parents[2] / 'tools' / 'fuzz' / '_common.py'
    spec = importlib.util.spec_from_file_location('epub_structure_fuzz_common', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EpubStructureTests(unittest.TestCase):
    def test_script_copy_recovers_from_package_navigation_refusal(self):
        # CI can import the package before the CLI tests load their own copy.
        from tests.test_alignment_regressions import load_script
        script = load_script('alexandria_alignment')
        self.assertIsNot(script.EpubMarkupRefusal, alignment.EpubMarkupRefusal)
        raw = navigation_epub(nav_body='<html/>'.encode('utf-32'))
        book = script.read_epub_book(io.BytesIO(raw))
        self.assertFalse(book.toc)
        self.assertIn(b'Story begins.', book.get_item_with_id('one').content)
        self.assertIn(b'Story ends.', book.get_item_with_id('two').content)

    def test_empty_first_toc_stops_the_search_across_documents(self):
        raw = navigation_epub(nav_in_spine=False)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('book.opf')
            nav = archive.read('nav.xhtml')
        first = b'<item id="first" href="first.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        raw = _put_member(raw, 'book.opf', package.replace(b'<manifest>', b'<manifest>' + first))
        empty = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops">'
                 '<body><nav epub:type="toc"><ol/></nav></body></html>')
        raw = _put_member(raw, 'first.xhtml', empty)
        self.assertEqual('Story begins.\n\nStory ends.', extract_epub_text('test.epub', archive_bytes=raw))
        self.assertFalse(get_spine_documents(raw)[-1]['toc'])
        control = _put_member(raw, 'first.xhtml', nav.replace(b'epub:type="toc"', b'epub:type="landmarks"'))
        self.assertIn('A Cold Morning', extract_epub_text('test.epub', archive_bytes=control))
        for book, titles in ((raw, []), (control, ['A Cold Morning', 'The Bridge'])):
            self.assertEqual(titles, [link.title for link in alignment.read_epub_book(io.BytesIO(book)).toc])
            self.assertEqual(titles, [row['label'] for row in get_spine_documents(book)[-1]['toc']])

    def test_external_only_toc_has_no_usable_labels(self):
        raw = make_epub3(nav_href='https://example.org/chapter', body='<p>Alpha.</p>')
        self.assertEqual('Alpha.', extract_epub_text('test.epub', archive_bytes=raw))
        self.assertFalse(get_spine_documents(raw)[-1]['toc'])
        self.assertFalse(alignment.read_epub_book(io.BytesIO(raw)).toc)

    def test_ncx_titles_map_in_both_timing_modes(self):
        raw = make_epub2(zip_path='OEBPS/ch1.xhtml', href='ch1.xhtml', body='<p>Alpha.</p>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('OEBPS/content.opf')
        nav = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops">'
               '<body><nav epub:type="toc"><ol/></nav><p>Keep me.</p></body></html>')
        item = b'<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        package = package.replace(b'version="2.0"', b'version="3.0"').replace(b'<manifest>', b'<manifest>' + item)
        fallback = _put_member(_put_member(raw, 'OEBPS/content.opf', package), 'OEBPS/nav.xhtml', nav)
        for version, book in ((2, raw), (3, fallback)):
            with self.subTest(version=version):
                text = extract_epub_text('test.epub', archive_bytes=book)
                self.assertEqual('Chapter One\n\nAlpha.', text)
                self.assertEqual(['Chapter One'], [link.title for link in alignment.read_epub_book(io.BytesIO(book)).toc])
                self.assertEqual(['Chapter One'], [row['label'] for row in get_spine_documents(book)[-1]['toc']])
                for qwen in (False, True):
                    for chunks in ([text], text.split('\n\n')):
                        built, _ = _build(book, chunks, qwen=qwen)
                        self.assertEqual(['Alpha.'], [clip[1] for clip in _clips(built)[0]])
                        with zipfile.ZipFile(io.BytesIO(built)) as archive:
                            output_nav = archive.read('OEBPS/nav.xhtml')
                            self.assertIn(b'Chapter One', output_nav)
                            if version == 3:
                                self.assertIn(b'Keep me.', output_nav)
                with self.assertRaisesRegex(ValueError, 'synchronization'):
                    _build(book, ['Wrong title Alpha.'])

    def test_case_recovery_uses_container_identity_even_with_declared_paths(self):
        raw = make_epub3(opf_path='OEBPS/package.xml', zip_path='OEBPS/story.opf', href='STORY.OPF')
        options = dict(media_type='application/xhtml+xml', declared_paths=['OEBPS/STORY.OPF'])
        with self.assertRaisesRegex(ValueError, 'Spine document is missing'):
            get_xhtml_segments(raw, 'OEBPS/PACKAGE.XML', **options)
        for chapter in ('OEBPS/story.opf', 'OEBPS/STORY.OPF'):
            self.assertIn('Hello synthetic world.', get_xhtml_segments(raw, chapter, **options)[2])
        self.assertEqual('OEBPS/story.opf', get_spine_documents(raw)[4][0]['path'])
        book = alignment.read_epub_book(io.BytesIO(raw))
        self.assertIn(b'Hello synthetic world.', book.get_item_with_id('c1').content)
        self.assertIn('Hello synthetic world.', extract_epub_text('test.epub', archive_bytes=raw))
        _build(raw, ['Chapter One Hello synthetic world.'])

    def test_navigation_aliases_refused_before_import_and_publication(self):
        for filename in ('nav.xhtml', 'toc.ncx'):
            ncx = filename == 'toc.ncx'
            raw = navigation_epub(nav_in_spine=False, include_ncx=ncx, omit_nav_member=ncx)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                package = archive.read('book.opf')
                navigation = archive.read(filename)
            for member in ('.', '..'):
                with self.subTest(filename=filename, member=member):
                    changed = package.replace(filename.encode(), member.encode())
                    book = _put_member(_put_member(raw, 'book.opf', changed), member, navigation)
                    with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
                        extract_epub_text('test.epub', archive_bytes=book)
                    with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
                        _build(book, ['Story begins.', 'Story ends.'])

    def test_unused_member_names_match_publication_rules(self):
        raw = make_epub3()
        fuzz_common = _load_fuzz_common()
        for member in ('.', '..', '/', '//'):
            with self.subTest(member=member):
                book = _put_member(raw, member, b'')
                with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member') as caught:
                    extract_epub_text('test.epub', archive_bytes=book)
                # The weekly fuzz job must read this refusal as expected.
                self.assertTrue(fuzz_common.is_expected_epub_extract_value_error(caught.exception))
                with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
                    _build(book, ['Chapter One Hello synthetic world.'])
        for member in ('OEBPS/..', '/abs.txt', 'C:/x', 'OEBPS/./x', 'a//b', r'OEBPS\img\a.png'):
            with self.subTest(member=member):
                book = _put_member(raw, member, b'')
                self.assert_export_warning(book, 'Unsafe EPUB archive member')
        book = _put_member(raw, 'OEBPS/', b'')
        text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
        self.assertNotIn('readaloud_warning', report)
        self.assertEqual('Chapter One\n\nHello synthetic world.', text)
        _build(book, [text])

    def assert_export_warning(self, book, reason):
        text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
        self.assertEqual('Chapter One\n\nHello synthetic world.', text)
        self.assertEqual(text, extract_epub_text('test.epub', archive_bytes=book))
        self.assertIn(reason, report['readaloud_warning'])
        with self.assertRaisesRegex(ValueError, reason):
            _build(book, [text])

    def test_symlink_and_duplicate_warn_before_strict_export(self):
        for reason in ('symlink', 'duplicate members'):
            with self.subTest(reason=reason):
                buffer = io.BytesIO(make_epub3())
                with zipfile.ZipFile(buffer, 'a') as archive, warnings.catch_warnings():
                    info = zipfile.ZipInfo('OEBPS/asset.css')
                    if reason == 'symlink':
                        info.external_attr = 0o120777 << 16
                    else:
                        archive.writestr(info.filename, 'first')
                        warnings.filterwarnings('ignore', 'Duplicate name')
                    archive.writestr(info, 'second')
                self.assert_export_warning(buffer.getvalue(), reason)

    def test_strict_archive_members_and_tolerant_double_slash(self):
        self.assertFalse(alignment.is_safe_epub_member_name('//', strict=False))
        for name in ('a\\b', 'a\x00b', '/a', 'C:/a', 'a/../b', 'a/./b', 'a//b', 'a/'):
            with self.subTest(name=name):
                self.assertFalse(alignment.is_safe_epub_member_name(name))
        raw = _put_member(make_epub3(), 'OEBPS/./x', b'asset')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
                _read_archive_member_bounded(archive, 'OEBPS/./x', 10)

    def test_existing_title_is_spoken_and_highlighted_once(self):
        for body, expected, position in (
                ('<h2>Chapter One<a id="c1"/></h2><p>Body.</p>', 'Chapter One\n\nBody.', 11),
                ('<p><b>Chapter One</b><a id="c1"/></p><p>Body.</p>', 'Chapter One\n\nBody.', 11),
                ('<p>Chapter One <span id="c1">begins</span> here.</p>', 'Chapter One begins here.', 0),
                ('<p>Before <span id="c1">Chapter One</span> here.</p>', 'Before Chapter One here.', 7)):
            with self.subTest(body=body):
                raw = _make_epub_to(f'<html xmlns="{X}"><body>{body}</body></html>', 'c1')
                text, rows = _report_rows(raw, 'navigation_target')
                self.assertEqual(expected, text)
                self.assertEqual('label_already_near_target', rows[0]['reason'])
                self.assertEqual(position, rows[0]['position'])
                for qwen in (False, True):
                    clips, _ = _clips(_build(raw, text.split('\n\n'), qwen=qwen)[0])
                    self.assertEqual(expected.split('\n\n'), [clip[1] for clip in clips])

    def test_a_heading_that_opens_with_the_title_is_not_doubled(self):
        # The heading may carry a subtitle, or sit just before the paragraph
        # that holds an inline anchor. Prose that mentions the title, and a
        # longer word that starts with it, still get the label.
        for body, expected, reason, position in (
                ('<h1>Chapter One</h1><p>Alpha <span id="c1">rises</span>.</p>',
                 'Chapter One\n\nAlpha rises.', 'label_already_near_target', 13),
                ('<h2>Chapter One: Departure<a id="c1"/></h2><p>Body.</p>',
                 'Chapter One: Departure\n\nBody.', 'label_already_near_target', 22),
                ('<h2>Chapter One<br/>Departure<a id="c1"/></h2><p>Body.</p>',
                 'Chapter One\nDeparture\n\nBody.', 'label_already_near_target', 21),
                ('<p>He read Chapter One.</p><p id="c1">Body.</p>',
                 'He read Chapter One.\n\nChapter One\n\nBody.', 'insert_navigation_label', 22),
                ('<h2>Chapter Ones<a id="c1"/></h2><p>Body.</p>',
                 'Chapter Ones\n\nChapter One\n\nBody.', 'insert_navigation_label', 14),
                ('<p>Chapter Ones.</p><p>Alpha <span id="c1">rises</span>.</p>',
                 'Chapter Ones.\n\nChapter One\n\nAlpha rises.', 'insert_navigation_label', 15)):
            with self.subTest(body=body):
                raw = _make_epub_to(f'<html xmlns="{X}"><body>{body}</body></html>', 'c1')
                text, rows = _report_rows(raw, 'navigation_target')
                self.assertEqual(expected, text)
                self.assertEqual((reason, position), (rows[0]['reason'], rows[0]['position']))
        for body in ('<h1>Chapter One</h1><p>Alpha <span id="c1">rises</span>.</p>',
                     '<h2>Chapter One: Departure<a id="c1"/></h2><p>Body.</p>'):
            with self.subTest(export=body):
                raw = _make_epub_to(f'<html xmlns="{X}"><body>{body}</body></html>', 'c1')
                text, _ = _report_rows(raw, 'navigation_target')
                clips, _ = _clips(_build(raw, text.split('\n\n'))[0])
                self.assertEqual(text.split('\n\n')[0], clips[0][1])
                self.assertEqual(1, sum(clip[1].startswith('Chapter One') for clip in clips))

    def test_title_in_later_chunk_of_a_paragraph_span(self):
        body = '<p>Rain falls.</p><p id="c1">Alpha.</p>'
        raw = _make_epub_to(f'<html xmlns="{X}"><body>{body}</body></html>', 'c1')
        text, rows = _report_rows(raw, 'navigation_target')
        self.assertEqual('Rain falls.\n\nChapter One\n\nAlpha.', text)
        self.assertEqual(len('Rain falls.\n\n'), rows[0]['position'])
        chunks = text.split(' ', 1)
        _build(raw, chunks)
        clips, _ = _clips(_build(raw, chunks, qwen=True)[0])
        self.assertEqual([('Rain falls.', '00:00:00.000', '00:00:00.650'),
                          ('Alpha.', '00:00:01.150', '00:00:01.400')],
                         [(clip[1], *clip[2:]) for clip in clips])

    def test_first_xml_toc_in_all_readers(self):
        link = '<ol><li><a href="one.xhtml">First</a></li></ol>'
        later = '<nav epub:type="toc">' + link.replace('First', 'Later') + '</nav>'
        for attr, content, expected in (
                ('epub:type="landmarks toc"', link, ['First']),
                ('ops:type="landmarks&#9;toc"', link, ['First']),
                ('epub:type="landmarks&#160;toc"', link, ['Later']),
                ('type="toc"', link, ['Later']),
                ('id="toc"', link, ['Later']),
                ('epub:type="toc"', '<ol/>', []),
                ('epub:type="toc"', '<ol><li><a>Empty</a></li></ol>', [])):
            with self.subTest(attr=attr, content=content):
                raw = navigation_epub(nav_body=(
                    f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops" '
                    'xmlns:ops="http://www.idpf.org/2007/ops">'
                    f'<body><nav {attr}>{content}</nav>{later}</body></html>'))
                text = extract_epub_text('test.epub', archive_bytes=raw)
                self.assertEqual(expected + ['Story begins.', 'Story ends.'], text.split('\n\n'))
                self.assertEqual(expected, [row['label'] for row in get_spine_documents(raw)[-1]['toc']])
                book = alignment.read_epub_book(io.BytesIO(raw))
                self.assertEqual(expected, [row.title for row in book.toc])

    def test_inline_and_terminal_targets_start_a_paragraph(self):
        for body, expected in (
                ('<p>Alpha.</p><a id="c1"/>', 'Alpha.'),
                ('<p>Alpha <span id="c1">rises</span> now.</p>', 'Alpha rises now.')):
            with self.subTest(body=body):
                raw = _make_epub_to(f'<html xmlns="{X}"><body>{body}</body></html>', 'c1')
                text, rows = _report_rows(raw, 'navigation_target')
                self.assertEqual('Chapter One\n\n' + expected, text)
                self.assertEqual(0, rows[0]['position'])
                _export(raw, text)
                for qwen in (False, True):
                    for chunks in ([text], text.split('\n\n')):
                        clips, _ = _clips(_build(raw, chunks, qwen=qwen)[0])
                        self.assertEqual([expected], [clip[1] for clip in clips])

    def test_interior_label_stays_out_of_both_paragraphs(self):
        for target in ('<p>Al<i id="c1"/>pha.</p>', '<p>Alpha.</p><a id="c1"/>'):
            with self.subTest(target=target):
                raw = _make_epub_to(f'<html xmlns="{X}"><body><p>Rain.</p>{target}</body></html>', 'c1')
                text = extract_epub_text('test.epub', archive_bytes=raw)
                self.assertEqual('Rain.\n\nChapter One\n\nAlpha.', text)
                _export(raw, text)
                clips, _ = _clips(_build(raw, [text])[0])
                self.assertEqual(['Rain.Alpha.'], [''.join(clip[1].split()) for clip in clips])
                clips, _ = _clips(_build(raw, [text], qwen=True)[0])
                self.assertEqual([('Rain.', '00:00:00.000', '00:00:00.250'),
                                  ('Alpha.', '00:00:00.750', '00:00:01.000')],
                                 [(''.join(clip[1].split()), *clip[2:]) for clip in clips])
                for wrong in (['Rain. Chapter Two Alpha.'],
                              ['Rain.', 'Chapter One', 'Chapter One', 'Alpha.']):
                    with self.assertRaisesRegex(ValueError, 'synchronization|spans multiple'):
                        _build(raw, wrong)

    def test_alias_spine_members_are_refused_by_every_reader(self):
        for href, member in (('../.', '.'), ('..', '.'), ('.', '.'), ('/', '.'), ('/.', '.'),
                             ('../..', '..'), ('/..', '..'), ('%2e%2e/%2e', '.')):
            opf = 'content.opf' if href == '.' else 'OEBPS/content.opf'
            raw = make_epub3(zip_path=member, href=href, opf_path=opf)
            with self.subTest(href=href, reader='import'), self.assertRaisesRegex(ValueError, 'Unsafe EPUB'):
                extract_epub_text('test.epub', archive_bytes=raw)
            with self.subTest(href=href, reader='alignment'), self.assertRaisesRegex(ValueError, 'Unsafe EPUB'):
                alignment.read_epub_book(io.BytesIO(raw))
            with self.subTest(href=href, reader='export'), self.assertRaisesRegex(ValueError, 'Unsafe EPUB|escapes'):
                _build(raw, ['Chapter One Hello synthetic world.'])
        raw = make_epub3(zip_path='chapter.xhtml', href='../chapter.xhtml')
        self.assertIn('Hello synthetic world.', extract_epub_text('test.epub', archive_bytes=raw))
        book = alignment.read_epub_book(io.BytesIO(raw))
        self.assertIn(b'Hello synthetic world.', book.get_item_with_id('c1').content)
        _build(raw, ['Chapter One Hello synthetic world.'])
