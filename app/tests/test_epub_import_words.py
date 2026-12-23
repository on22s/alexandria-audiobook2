"""Regression and property tests for EPUB word-extraction parity and speed."""
import unittest

import epub_readaloud as reader
from alexandria_alignment import HtmlFlowParser, _extract_bs4_visible_text, _parse_html_soup, load_epub
from routers import script
from routers.script import extract_epub_text
from tests.test_epub_hidden_attribute import _load_bytes, make_epub
from tests.test_epub_readaloud_title_prefix import _build, _clips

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


class TemplateSkippedTests(unittest.TestCase):
    """#3764: <template> content is skipped by import, alignment, and read-along."""

    def test_template_skipped_across_all_readers_html_and_xhtml(self):
        for media in (HTML, XHTML):
            with self.subTest(media=media):
                raw = make_epub(
                    '<p>One.</p><template><p>Model.</p></template><p>Two.</p>',
                    media_type=media,
                    toc_links=[('ch1.xhtml', 'One')],
                )
                self.assertEqual('One.\n\nTwo.', extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual('One. Two.', ' '.join(_load_bytes(raw).split()))
                self.assertEqual('One.\nTwo.', reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
                for qwen in (False, True):
                    output, _ = _build(raw, ['One.', 'Two.'], qwen=qwen)
                    reader.validate_epub_readaloud(output)
                    rows, _ = _clips(output)
                    self.assertEqual(['One.', 'Two.'], [r[1] for r in rows])

    def test_inline_and_nested_template_do_not_split_paragraph_or_leak(self):
        for media in (HTML, XHTML):
            with self.subTest(media=media):
                raw = make_epub(
                    '<p>One <template><p>Outer <template>Inner</template> tail</p></template>two.</p>',
                    media_type=media,
                    toc_links=[('ch1.xhtml', 'One')],
                )
                self.assertEqual('One two.', extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual('One two.', ' '.join(_load_bytes(raw).split()))
                self.assertEqual('One two.', reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
                for qwen in (False, True):
                    output, _ = _build(raw, ['One two.'], qwen=qwen)
                    reader.validate_epub_readaloud(output)

    def test_foreign_template_in_xhtml_stays_narrated_while_html_template_is_skipped(self):
        raw_foreign = make_epub(
            '<p>One <s:template xmlns:s="urn:x">Model</s:template> two.</p>',
            media_type=XHTML,
            toc_links=[],
        )
        self.assertEqual('One Model two.', extract_epub_text('t.epub', archive_bytes=raw_foreign))
        self.assertEqual('One Model two.', ' '.join(_load_bytes(raw_foreign).split()))
        self.assertEqual('One Model two.', reader.get_xhtml_segments(raw_foreign, 'OEBPS/ch1.xhtml')[2])
        raw_hidden_only = make_epub(
            '<p hidden="">Secret.</p><template><p>Model.</p></template>',
            media_type=XHTML,
            toc_links=[],
        )
        with self.assertRaisesRegex(ValueError, r'no readable text after omitting HTML hidden elements'):
            _load_bytes(raw_hidden_only)


class BlockElementsAndHeadingTests(unittest.TestCase):
    """#3702 and #3707: block elements, <option>, and mismatched heading end tags."""

    def test_block_elements_separate_words_across_all_readers(self):
        cases = (
            ('<center>One.</center><center>Two.</center>', ['One.', 'Two.']),
            ('<details><summary>Head</summary>Body.</details>', ['Head', 'Body.']),
            ('<form><fieldset><legend>Title</legend>Input</fieldset></form><search>Find</search>',
             ['Title', 'Input', 'Find']),
            ('<dir>A</dir><menu>B</menu><listing>C</listing>', ['A', 'B', 'C']),
        )
        for media in (HTML, XHTML):
            for body, expected_parts in cases:
                with self.subTest(media=media, body=body):
                    raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', expected_parts[0])])
                    expected_imp = '\n\n'.join(expected_parts)
                    expected_words = ' '.join(expected_parts)
                    self.assertEqual(expected_imp, extract_epub_text('t.epub', archive_bytes=raw))
                    self.assertEqual(expected_words, ' '.join(_load_bytes(raw).split()))
                    self.assertEqual(
                        expected_words,
                        ' '.join(reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2].split()),
                    )
                    for qwen in (False, True):
                        output, _ = _build(raw, expected_parts, qwen=qwen)
                        reader.validate_epub_readaloud(output)

    def test_select_options_separate_words_in_readalong_and_export(self):
        for media in (HTML, XHTML):
            with self.subTest(media=media):
                raw = make_epub(
                    '<select><option>One</option><option>Two</option></select>',
                    media_type=media,
                    toc_links=[('ch1.xhtml', 'One')],
                )
                self.assertEqual('One\nTwo', extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual('One Two', ' '.join(_load_bytes(raw).split()))
                self.assertEqual('One Two', reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
                for qwen in (False, True):
                    output, _ = _build(raw, ['One\nTwo'], qwen=qwen)
                    reader.validate_epub_readaloud(output)

    def test_mismatched_heading_end_tag_closes_open_heading_in_text_html(self):
        cases = (
            ('<h1>One</h2>Two<p>Three</p>', 'One\n\nTwo\n\nThree', 'One Two Three'),
            ('<h3>Alpha</h1>Beta', 'Alpha\n\nBeta', 'Alpha Beta'),
            ('<h2>First</h4>Second<h3>Third</h5>Fourth',
             'First\n\nSecond\n\nThird\n\nFourth', 'First Second Third Fourth'),
        )
        for body, expected_imp, expected_aln in cases:
            with self.subTest(body=body):
                raw = make_epub(body, media_type=HTML, toc_links=[])
                self.assertEqual(expected_imp, extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual(expected_aln, ' '.join(_load_bytes(raw).split()))


if __name__ == '__main__':
    unittest.main()
