"""Regression and property tests for EPUB word-extraction parity and speed."""
import time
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


class AlignmentXhtmlQuirksTests(unittest.TestCase):
    """#3704, #3705, #3706: load_epub preserves leading body text, inline words, and skips XHTML head."""

    def test_malformed_xhtml_keeps_leading_loose_body_text(self):
        x = reader.XHTML_NS
        cases = (
            (f'<html xmlns="{x}"><body>A & B w1</body></html>', 'A & B w1'),
            (f'<html xmlns="{x}"><body>Loose<br> text.<p>Para.</p></body></html>', 'Loose text. Para.'),
        )
        for doc, expected in cases:
            with self.subTest(doc=doc):
                raw = make_epub('', media_type=XHTML, raw_document=doc.encode('utf-8'), toc_links=[])
                self.assertEqual(expected, ' '.join(extract_epub_text('t.epub', archive_bytes=raw).split()))
                self.assertEqual(expected, ' '.join(_load_bytes(raw).split()))

    def test_adjacent_inline_tags_do_not_split_words_in_alignment(self):
        x = reader.XHTML_NS
        for media in (XHTML, HTML):
            doc = f'<html xmlns="{x}"><body><p><span>O</span><span>nce upon a time.</span></p></body></html>'
            with self.subTest(media=media):
                raw = make_epub('', media_type=media, raw_document=doc.encode('utf-8'), toc_links=[])
                self.assertEqual('Once upon a time.', extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual('Once upon a time.', ' '.join(_load_bytes(raw).split()))
                self.assertEqual('Once upon a time.', reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])

    def test_xhtml_head_paragraph_is_omitted_by_alignment_while_head_body_fallback_works(self):
        x = reader.XHTML_NS
        stray = f'<html xmlns="{x}"><head><p>Stray.</p></head><body><p>Alpha.</p></body></html>'
        raw_stray = make_epub('', media_type=XHTML, raw_document=stray.encode('utf-8'), toc_links=[])
        self.assertEqual('Alpha.', extract_epub_text('t.epub', archive_bytes=raw_stray))
        self.assertEqual('Alpha.', ' '.join(_load_bytes(raw_stray).split()))
        self.assertEqual('Alpha.', reader.get_xhtml_segments(raw_stray, 'OEBPS/ch1.xhtml')[2])

        head_body = f'<html xmlns="{x}"><head><p>Stray.</p><body><p>Alpha.</p></body></head></html>'
        raw_hb = make_epub('', media_type=XHTML, raw_document=head_body.encode('utf-8'), toc_links=[])
        self.assertEqual('Alpha.', extract_epub_text('t.epub', archive_bytes=raw_hb))
        self.assertEqual('Alpha.', ' '.join(_load_bytes(raw_hb).split()))
        self.assertEqual('Alpha.', reader.get_xhtml_segments(raw_hb, 'OEBPS/ch1.xhtml')[2])

        raw_html = make_epub(
            '', media_type=HTML,
            raw_document=b'<html><head><p>Stray.</p></head><body><p>Alpha.</p></body></html>',
            toc_links=[],
        )
        self.assertEqual('Stray. Alpha.', ' '.join(extract_epub_text('t.epub', archive_bytes=raw_html).split()))
        self.assertEqual('Stray. Alpha.', ' '.join(_load_bytes(raw_html).split()))


class ReadaloudRefusalSpeedTests(unittest.TestCase):
    """#3763: repetitive read-along refusal hint stays fast without changing normal scores."""

    def test_repetitive_alignment_score_stays_bounded_and_matches_normal_prose(self):
        import difflib

        a250, b250 = ['v'] * 250, ['v', 's'] * 250
        a1000, b1000 = ['v'] * 1000, ['v', 's'] * 1000
        t0 = time.perf_counter()
        s250 = reader.get_word_alignment_score(a250, b250)
        t250 = time.perf_counter() - t0
        t1 = time.perf_counter()
        s1000 = reader.get_word_alignment_score(a1000, b1000)
        t1000 = time.perf_counter() - t1
        self.assertAlmostEqual(2 / 3, s250, places=2)
        self.assertAlmostEqual(2 / 3, s1000, places=2)
        self.assertLess(t250, 0.5)
        self.assertLess(t1000, 0.5)
        # Normal prose keeps the exact difflib autojunk=False ratio.
        for a, b in (
            (
                'it was the best of times it was the worst of times'.split(),
                'it was the best of times it was the age of wisdom'.split(),
            ),
            (
                'the quick brown fox jumps over the lazy dog and the dog sleeps'.split() * 3,
                'the quick brown fox leaps over the sleepy dog while the dog rests'.split() * 3,
            ),
            ([], []),
            (['one'], []),
            (['same', 'words'], ['same', 'words']),
        ):
            expected = 1.0 if (not a and not b) else difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
            self.assertEqual(expected, reader.get_word_alignment_score(a, b))

    def test_repetitive_chapter_refusal_end_to_end_finishes_promptly(self):
        # Exact shape from #3763: repetitive paragraph with hidden words still in script.
        repeats = 300
        body = '<p>' + 'v <b hidden="">s</b> ' * repeats + '</p>'
        raw = make_epub(body, media_type=XHTML, toc_links=[('ch1.xhtml', 'Ch1')])
        stale_script = ['v s ' * repeats]
        t0 = time.perf_counter()
        with self.assertRaisesRegex(ValueError, r'partial hint 0\.67'):
            _build(raw, stale_script, qwen=False)
        self.assertLess(time.perf_counter() - t0, 1.0)


if __name__ == '__main__':
    unittest.main()
