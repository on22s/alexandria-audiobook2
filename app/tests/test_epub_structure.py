"""Synthetic EPUB navigation, chapter text and exported timing agree."""
import io
import unittest

import alexandria_alignment as alignment
from epub_readaloud import get_spine_documents
from routers.script import extract_epub_text
from tests.test_epub_head_metadata import _export, _make_epub_to, _report_rows
from tests.test_epub_navigation_document import navigation_epub
from tests.test_epub_readaloud_multibody import XHTML_NS as X
from tests.test_epub_readaloud_title_prefix import _build, _clips
from tests.test_epub_readaloud_uri import make_epub3


class EpubStructureTests(unittest.TestCase):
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
