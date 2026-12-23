"""Regression and property tests for EPUB word-extraction parity and speed."""
import unittest

import epub_readaloud as reader
from alexandria_alignment import HtmlFlowParser, _extract_bs4_visible_text, _parse_html_soup, load_epub
from routers import script
from routers.script import extract_epub_text
from tests.test_epub_hidden_attribute import _load_bytes, make_epub

XHTML = 'application/xhtml+xml'
HTML = 'text/html'


class CutEntityAtEofTests(unittest.TestCase):
    """#3759: import keeps trailing text held behind an incomplete entity at EOF."""

    def test_cut_entity_at_eof_preserves_trailing_words(self):
        cases = (
            (b'<html><body><p>One.</p><p>tail &am', 'One.\n\ntail &am', True),
            (b'<html><body><p>One.</p><p>tail &', 'One.\n\ntail &', True),
            (b'<html><body><p>One.</p><p>A &amp; tail &am', 'One.\n\nA & tail &am', True),
            (b'<html><body><p>One.</p><p>tail &amp', 'One.\n\ntail &', False),
            (b'<html><body><p>One.</p><p>tail &#65', 'One.\n\ntail A', False),
        )
        for doc, expected, check_load in cases:
            with self.subTest(doc=doc):
                raw = make_epub('', media_type=HTML, raw_document=doc, toc_links=[])
                extracted = extract_epub_text('t.epub', archive_bytes=raw)
                self.assertEqual(expected, extracted)
                flow = HtmlFlowParser.read_chapter(doc.decode('utf-8'), omit_hidden=True)
                flow_text = ' '.join(
                    _extract_bs4_visible_text(_parse_html_soup(''.join(flow.parts))).split()
                )
                self.assertEqual(' '.join(expected.split()), flow_text)
                if check_load:
                    self.assertEqual(
                        ' '.join(expected.split()),
                        ' '.join(_load_bytes(raw).split()),
                    )

    def test_cut_entity_inside_hidden_element_stays_hidden(self):
        doc_hidden = b'<html><body><p>One.</p><p hidden="">secret &am'
        raw_hidden = make_epub('', media_type=HTML, raw_document=doc_hidden, toc_links=[])
        self.assertEqual('One.', extract_epub_text('t.epub', archive_bytes=raw_hidden))
        doc_after = b'<html><body><p>One.</p><p hidden="">secret</p><p>tail &am'
        raw_after = make_epub('', media_type=HTML, raw_document=doc_after, toc_links=[])
        self.assertEqual('One.\n\ntail &am', extract_epub_text('t.epub', archive_bytes=raw_after))

    def test_cut_entity_inside_unclosed_ruby_stays_in_ruby(self):
        doc = b'<html><body><p>One.</p><ruby>base &am'
        raw = make_epub('', media_type=HTML, raw_document=doc, toc_links=[])
        self.assertEqual('One.\n\nbase &am', extract_epub_text('t.epub', archive_bytes=raw))

    def test_cut_entity_accessor_and_feed_only_controls(self):
        extractor = script._HTMLTextExtractor(html_rcdata=True)
        extractor.feed('<p>One.</p><p>tail &am')
        self.assertEqual('One.\n\ntail &am', extractor.get_text())
        for doc, expected in (
            (b'<html><body><p>One.</p><p>tail <b', 'One.\n\ntail'),
            (b'<html><body><p>One.</p><!-- secret &am', 'One.'),
        ):
            with self.subTest(doc=doc):
                raw = make_epub('', media_type=HTML, raw_document=doc, toc_links=[])
                self.assertEqual(expected, extract_epub_text('t.epub', archive_bytes=raw))
        raw_script = make_epub(
            '', media_type=HTML, raw_document=b'<html><body><p>One.</p><script>x &am', toc_links=[]
        )
        with self.assertRaisesRegex(ValueError, r'unclosed <script>'):
            extract_epub_text('t.epub', archive_bytes=raw_script)


if __name__ == '__main__':
    unittest.main()
