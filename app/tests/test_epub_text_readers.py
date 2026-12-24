"""Spine words, printed markup and actual overlay targets on synthetic EPUBs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import epub_readaloud as reader
from alexandria_alignment import EPUB_XML_DECL_MAX_BYTES, get_source_word_lists
from routers.script import extract_epub_text
from tests.test_epub_hidden_attribute import _load_bytes, make_epub
from tests.test_epub_readaloud_title_prefix import _build, _clips, get_export_book
from tests.test_qwen_timing_repair import FAKE, _capability
from tests.test_support import keep_html5_helper


setUpModule = keep_html5_helper  # hundreds of books
SVG = 'http://www.w3.org/2000/svg'
XHTML = 'application/xhtml+xml'
HTML = 'text/html'
OTHER_HTML = 'application/other-html'


class TextReaderTests(unittest.TestCase):
    def check_readers(self, body, expected, media=XHTML, *, head=True):
        body = '<p>Alpha.</p>' + body + '<p>Beta.</p>'
        page = None if head else f'<html xmlns="{reader.XHTML_NS}"><body>{body}</body></html>'
        raw = make_epub(body, media_type=media, raw_document=page, toc_links=[('ch1.xhtml', 'Alpha')])
        parts = ['Alpha.', *expected, 'Beta.']
        text = extract_epub_text('test.epub', archive_bytes=raw)
        self.assertEqual(parts, [t.strip() for t in text.split('\n\n')])
        expected_text = ' '.join(parts).replace('\n', ' ')
        self.assertEqual(expected_text, ' '.join(_load_bytes(raw).split()))
        full = reader.get_xhtml_segments(get_export_book(raw), 'OEBPS/ch1.xhtml')[2]
        self.assertEqual(expected_text, ' '.join(full.split()))
        return raw, parts

    def check_builds(self, raw, parts):
        builds = []
        for chunks in (parts, ' '.join(parts).split()):
            for aligned in (False, True):
                with self.subTest(chunks=chunks, aligned=aligned):
                    try:
                        output, _ = _build(raw, chunks, qwen=aligned)
                    except ValueError as error:
                        self.fail(f'the export refused: {error}')
                    rows, tree = _clips(output)
                    self.assertEqual('00:00:00.000', rows[0][2])
                    self.assertTrue(all(a[3] <= b[2] for a, b in zip(rows, rows[1:], strict=False)))
                    builds.append((rows, tree))
        return builds

    def test_inline_words_and_graphic_labels(self):
        for body, expected in (
                ('<s:script xmlns:s="urn:x">Gamma</s:script><s:style xmlns:s="urn:x">Two</s:style>.', 'Gamma Two.'),
                ('Al<em>ph</em>a.', 'Alpha.'),
                ('Al<s:title xmlns:s="urn:x">ph</s:title>a.', 'Alpha.'),
                (f'<svg xmlns="{SVG}"><text>Al<tspan>ph</tspan>a</text>'
                 '<text>Bay</text></svg>.', 'Alpha Bay.'),
                (f'<svg xmlns="{SVG}"><title>A</title></svg>'
                 f'<svg xmlns="{SVG}"><title>B</title></svg>.', 'A B.'),
                ('a<math xmlns="http://www.w3.org/1998/Math/MathML">'
                 '<mi>b</mi><mo>+</mo><mi>c</mi></math>d.', 'ab + cd.')):
            with self.subTest(body=body):
                raw, parts = self.check_readers('<p>See ' + body + '</p>', ['See ' + expected])
                for _, tree in self.check_builds(raw, parts):
                    self.assertIn(expected.replace(' ', ''), ''.join(tree.itertext()).replace(' ', ''))

    def test_html_svg_title_and_labels(self):
        for gap in ('', ' '):
            with self.subTest(gap=gap):
                raw, parts = self.check_readers(
                    f'<svg xmlns="{SVG}"><title>T</title>{gap}<desc>D</desc>{gap}'
                    '<text>T<tspan>x</tspan></text></svg>', ['T D Tx'], 'text/html')
                for rows, tree in self.check_builds(raw, parts):
                    self.assertEqual(['Alpha.', 'T D T x', 'Beta.'], [r[1] for r in rows])
                    self.assertEqual('T', tree.find(f'.//{{{SVG}}}title').text)

    def test_html_foreign_tag_case(self):
        for root, labels, expected in (
                ('svg', '<title>T</title><text>B</text>', 'See T B.'),
                ('svg', '<text>A<TSPAN>B</TSPAN>C</text><text>D</text>', 'See ABC D.'),
                ('svg', '<text>A<textPath>B</textPath>C</text>', 'See ABC.'),
                # The names of a formula are separate words, as in an XHTML chapter.
                ('math', '<mi>T</mi><mi>B</mi>', 'See T B.')):
            for tag in (root, root.title(), root.upper()):
                with self.subTest(tag=tag, labels=labels):
                    raw, parts = self.check_readers(
                        f'<p>See <{tag}>{labels}</{tag}>.</p>', [expected], 'text/html')
                    _, segments, _ = reader.get_xhtml_segments(get_export_book(raw), 'OEBPS/ch1.xhtml')
                    events = reader._inline_events(segments[1]['element'], reader._XHTML_BODY_EXCLUDE)
                    self.assertEqual(expected, ''.join(v if k == 'text' else ' '
                                                       for k, v in events if k in ('text', 'space')))
                    for rows, tree in self.check_builds(raw, parts):
                        self.assertEqual(3, len(rows))
                        self.assertEqual(1, len(tree.findall(f'.//{{*}}{root}')))

    def test_xml_graphic_names_stay_case_sensitive(self):
        self.check_readers(
            f'<p>See <svg xmlns="{SVG}"><text>A<TSPAN>B</TSPAN>C</text></svg>.</p>',
            ['See A B C.'])

    def test_xhtml_element_names_keep_their_case(self):
        # #3298: XML names are case-sensitive, so <RUBY> is no ruby and <P> is no paragraph.
        for body, expected in (
                ('<p><RUBY>Base<RT>read</RT></RUBY> end.</p>', ['Baseread end.']),
                ('<p><RUBY>Base<rt>read</rt></RUBY> end.</p>', ['Baseread end.']),
                ('<p><RUBY>Base<RP>(</RP><RT>read</RT><RP>)</RP></RUBY> end.</p>', ['Base(read) end.']),
                ('<p><ruby>Base<RT>read</RT></ruby> end.</p>', ['Baseread end.']),
                (f'<p xmlns:h="{reader.XHTML_NS}"><h:RUBY>Base<h:RT>read</h:RT></h:RUBY> end.</p>', ['Baseread end.']),
                ('<P>One </P><P>two.</P>', ['One two.']),
                ('<p>One.</p><HR/><p>Two.</p>', ['One.', 'Two.']),
                # The gaps between the labels of a graphic follow the same names.
                (f'<p><RUBY>Base</RUBY> see <svg xmlns="{SVG}"><text>A</text><text>B</text></svg>.</p>',
                 ['Base see A B.']),
                (f'<p>See <svg xmlns="{SVG}" xmlns:h="{reader.XHTML_NS}"><text>A</text>'
                 '<text><h:ruby><h:RT>x</h:RT></h:ruby></text></svg>.</p>', ['See A x.']),
                (f'<p>See <svg xmlns="{SVG}" xmlns:h="{reader.XHTML_NS}"><text><h:ruby>A<h:RUBY>x</h:RUBY>'
                 '<h:rt>read </h:rt></h:ruby></text><text>B</text></svg>.</p>', ['See Ax B.']),
                # A tokenizer would fold the Kelvin sign to k as well.
                ('<p>One <bloc\u212aquote>two</bloc\u212aquote> three.</p>', ['One two three.']),
                # Lowercase names keep their meaning, and every reader folds these few (#3104).
                ('<p><ruby>Base<rt>read</rt></ruby> end.</p>', ['Base end.']),
                ('<p>One<BR/>two.</p>', ['One\ntwo.']),
                (f'<p xmlns:h="{reader.XHTML_NS}">One<h:BR/>two.</p>', ['One\ntwo.']),
                ('<p>One<SCRIPT>no</SCRIPT><STYLE>no</STYLE><TITLE>no</TITLE> two.</p>', ['One two.'])):
            # A head alone sends a chapter through the XML cut, so try both.
            for head in (True, False):
                with self.subTest(body=body, head=head):
                    raw, parts = self.check_readers(body, expected, head=head)
                    original = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[0]
                    for _, tree in self.check_builds(raw, parts):
                        for name in ('RUBY', 'P', 'HR'):
                            self.assertEqual(len(original.findall(f'.//{{*}}{name}')),
                                             len(tree.findall(f'.//{{*}}{name}')))
        # HTML folds every one of them.
        cased = '<P><RUBY>Base<RT>read</RT></RUBY> end.</P><P>Two.</P>'
        raw, parts = self.check_readers(cased, ['Base end.', 'Two.'], HTML)
        self.check_builds(raw, parts)
        # Read-along refuses a root outside the XHTML namespace. The other two still fold there.
        raw = make_epub('', raw_document=f'<html><body>{cased}</body></html>', toc_links=[])
        self.assertEqual('Base end.\n\nTwo.', extract_epub_text('test.epub', archive_bytes=raw))
        self.assertEqual('Base end. Two.', ' '.join(_load_bytes(raw).split()))
        with self.assertRaisesRegex(ValueError, 'not in the XHTML namespace'):
            reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')

    def test_alignment_counts_visible_text_by_exact_xhtml_names(self):
        # Alignment refuses a chapter when hiding leaves no visible text.
        # Text in <HEAD> is visible, and a title in any case is not (#3298).
        page = f'<html xmlns="{reader.XHTML_NS}">%s<p hidden="">no</p></body></html>'

        def load(start):
            try:
                return ' '.join(_load_bytes(make_epub('', raw_document=page % start, toc_links=[])).split())
            except ValueError as error:
                return str(error)

        self.assertEqual('Seen.', load('<head><title>T</title></head><body><HEAD>Seen.</HEAD>'))
        for head in ('<title>T</title>', '<HEAD/><title>T</title>', '<TITLE>T</TITLE>'):
            with self.subTest(head=head):
                self.assertIn('no readable text after omitting HTML hidden elements',
                              load(f'<head>{head}</head><body>'))

    def test_ruby_annotations_outside_a_ruby_are_prose(self):
        for media in (XHTML, HTML):
            with self.subTest(media=media):
                raw, parts = self.check_readers(
                    '<p>Base <rt>read</rt> <rp>(</rp>end.</p>', ['Base read (end.'], media)
                self.check_builds(raw, parts)

    def test_prefixed_xhtml_metadata_is_silent(self):
        raw, parts = self.check_readers(
            f'<p xmlns:h="{reader.XHTML_NS}">One<h:script>no</h:script><h:style>no</h:style>'
            '<h:title>no</h:title> <h:em>two</h:em>.</p>', ['One two.'])
        self.check_builds(raw, parts)

    def test_html_prefixed_names_are_unknown_elements(self):
        # text/html has no namespaces. An HTML parser shows the text of <h:title> and
        # <dc:title>, and hides <h:svg hidden=""> as it hides any other element.
        space = f' xmlns:h="{reader.XHTML_NS}" xmlns:dc="http://purl.org/dc/elements/1.1/"'
        for media in (HTML, OTHER_HTML):
            for body, expected in (
                    ('A <h:title>label</h:title> end.', 'A label end.'),
                    ('A <dc:title>label</dc:title> end.', 'A label end.'),
                    ('A <h:TITLE class="a">label</h:TITLE\n> end.', 'A label end.'),
                    ('A <h:title/><h:script />end.', 'A end.'),
                    ('A <h:script>code</h:script> <dc:style>more</dc:style> end.', 'A code more end.'),
                    ('A <h:svg hidden="">no</h:svg><dc:math hidden="">no</dc:math>end.', 'A end.'),
                    ('A <h:svg><h:title>label</h:title></h:svg> end.', 'A label end.'),
                    ('A <h:ruby>base<h:rp>(</h:rp><h:rt>read</h:rt><h:rp>)</h:rp></h:ruby> end.', 'A base(read) end.'),
                    # Without a prefix the same names keep their rules.
                    ('A <title>no</title><script>no</script><h:b>label</h:b> <h:title>end.</h:title>', 'A label end.')):
                with self.subTest(media=media, body=body):
                    raw, parts = self.check_readers(f'<p{space}>{body}</p>', [expected], media)
                    for _, tree in self.check_builds(raw, parts):
                        self.assertFalse(tree.findall('.//{*}aa2-foreign'))
                        self.assertEqual({'no'} if 'no<' in body else set(), {
                            word for name in ('title', 'script', 'style', 'svg', 'math', 'rt')
                            for element in tree.findall(f'.//{{*}}p//{{*}}{name}') for word in element.itertext()
                        } | {word for element in tree.findall('.//*[@hidden]') for word in element.itertext()})
            # A ruby and its parts need their plain names.
            for body, expected in (('A <h:ruby>base<rt>read</rt></h:ruby> end.', 'A baseread end.'),
                                   ('A <ruby>base<h:rp>(</h:rp></ruby> end.', 'A base( end.')):
                with self.subTest(media=media, body=body):
                    self.check_builds(*self.check_readers(f'<p{space}>{body}</p>', [expected], media))
        # UTF-16 bytes hold no literal "<h:title".
        page = f'<html xmlns="{reader.XHTML_NS}"{space}><body><p>A <h:title>label</h:title> end.</p></body></html>'
        wide = make_epub('', raw_document=page.encode('utf-16'), media_type=HTML, toc_links=[('ch1.xhtml', 'Zq')])
        self.assertEqual('Zq\n\nA label end.', extract_epub_text('test.epub', archive_bytes=wide))
        self.check_builds(wide, ['A label end.'])
        # Without the HTML parser, read-along has no other rule for these names, so <h:p>
        # ends a paragraph. A browser and the other readers show one line (#3760).
        raw = make_epub(f'<div{space}><h:p>One.</h:p> <h:p>Two <h:title>three.</h:title></h:p></div>', media_type=HTML)
        for book, texts in ((raw, ['One.', 'Two three.']), (get_export_book(raw), ['One. Two three.'])):
            self.assertEqual(texts, [segment['text'] for segment in reader.get_xhtml_segments(book, 'OEBPS/ch1.xhtml')[1]])
        # XHTML has namespaces, so <h:title> stays a title there.
        self.check_readers(f'<p{space}>A <h:title>no</h:title>end.</p>', ['A end.'])
        declared = make_epub('', raw_document=(
            f'<!DOCTYPE html [<!ENTITY z "z">]><html xmlns="{reader.XHTML_NS}"{space}><body><p>A <h:title>no</h:title>'
            '<h:ruby>base<h:rt>read</h:rt></h:ruby> end.</p></body></html>'))
        self.assertEqual('A base end.', reader.get_xhtml_segments(declared, 'OEBPS/ch1.xhtml')[2])
        # An SVG prefix draws a graphic in XHTML. In HTML a browser shows plain text (#3757).
        graphic = f'<p>See <s:svg xmlns:s="{SVG}"><s:title>chart</s:title></s:svg> end.</p>'
        for media, drawn in ((XHTML, 'chart'), (HTML, None)):
            for _, tree in self.check_builds(*self.check_readers(graphic, ['See chart end.'], media)):
                self.assertEqual(drawn, tree.findtext(f'.//{{{SVG}}}svg/{{{SVG}}}title'))
                self.assertIn('chart', ''.join(tree.itertext()))
        # An undeclared prefix is malformed XML. HTML has no such error.
        body = '<p>A <x:title>label</x:title></p>'
        for raw in (make_epub(body), make_epub(body, media_type=HTML)):
            with self.assertRaisesRegex(ValueError, 'malformed'):
                reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        self.check_builds(*self.check_readers(body, ['A label'], HTML))

    def test_html_prefixed_graphic_names_are_plain_text_for_every_reader(self):
        # #3757: a browser sees two unknown elements here, not the graphic that
        # XML gives them. The older reader kept the graphic, so its words
        # differed from the script, and the export refused.
        for body, printed, drawn in (
                ('See <s:svg><s:text hidden="">one</s:text></s:svg> end.', 'See end.', 'See one end.'),
                ('See <m:math><m:mi hidden="">one</m:mi></m:math> end.', 'See end.', 'See one end.'),
                ('See <s:title>one</s:title> end.', 'See one end.', 'See end.')):
            with self.subTest(body=body):
                raw = make_epub(f'<p xmlns:s="{SVG}" xmlns:m="http://www.w3.org/1998/Math/MathML">{body}</p>',
                                media_type=HTML, toc_links=[('ch1.xhtml', 'Zq')])
                self.assertEqual(f'Zq {printed}', ' '.join(extract_epub_text('test.epub', archive_bytes=raw).split()))
                self.assertEqual(printed, ' '.join(_load_bytes(raw).split()))
                self.assertEqual(printed, reader.get_xhtml_segments(get_export_book(raw), 'OEBPS/ch1.xhtml')[2])
                self.assertEqual(drawn, reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
                self.check_builds(raw, [printed])
                for aligned in (False, True):
                    with patch('epub_html5._Helper', side_effect=ImportError('selectolax is not installed')), \
                            self.assertRaisesRegex(ValueError, 'No unambiguous synchronization'):
                        _build(raw, [printed], qwen=aligned)

    def test_html_cdata_is_text_only_in_a_graphic_or_formula(self):
        # #3299: HTML5 reads any other CDATA section as a comment.
        for media in (HTML, OTHER_HTML):
            for body, expected in (
                    ('<p>One<![CDATA[no]]> two.</p>', ['One two.']),
                    # Such a comment ends at the first ">", so a page shows the rest.
                    ('<p>One<![CDATA[no > on]]> two.</p>', ['One on]]> two.']),
                    ('<p>One<![CDATA[no]]><![CDATA[no]]> two.</p>', ['One two.']),
                    ('<![CDATA[no]]> more.<p>Para.</p>', ['more.', 'Para.']),
                    ('<p><![CDATA[no]]></p>', []),
                    ('<p>One<b><![CDATA[no]]></b> <b>two</b>.</p>', ['One two.']),
                    ('<p>One<title><![CDATA[no]]></title><style><![CDATA[no > no]]></style> two.</p>', ['One two.']),
                    ('<p>See <math><mi><![CDATA[q]]></mi></math>.</p>', ['See q.']),
                    ('<p>See <MATH><MTEXT><![CDATA[a < b]]></MTEXT></MATH>.</p>', ['See a < b.']),
                    ('<p>See <svg><text><![CDATA[a < b]]></text></svg>.</p>', ['See a < b.']),
                    ('<div>See <svg><foreignObject><b><![CDATA[a]]></b> b</foreignObject></svg>.</div>',
                     ['See a b.'])):
                with self.subTest(media=media, body=body):
                    raw, parts = self.check_readers(body, expected, media)
                    for rows, tree in self.check_builds(raw, parts):
                        if '<style>' in body:
                            # HTML has no CDATA in a stylesheet either. It is text there.
                            self.assertEqual('<![CDATA[no > no]]>', tree.find('.//{*}p/{*}style').text)
                        else:
                            self.assertNotIn('CDATA', ''.join(tree.itertext()))
                            self.assertNotIn('no', ' '.join(tree.itertext()).split())
                            self.assertEqual(' '.join(parts).replace(' ', ''),
                                             ''.join(row[1] for row in rows).replace(' ', ''))
        # Only the comment goes. Hidden markup stays in the published chapter.
        raw, parts = self.check_readers(
            '<p>One<![CDATA[no]]> two.</p><p hidden="">kept</p>', ['One two.'], HTML)
        for _, tree in self.check_builds(raw, parts):
            self.assertEqual(['kept'], [element.text for element in tree.findall('.//*[@hidden]')])

    def test_html_cdata_in_a_text_area_is_text(self):
        # #3757: a text area shows the markup itself. The older read-along reader
        # dropped it, so the texts differed and the export refused.
        raw = make_epub('<p>See <textarea><![CDATA[x]]></textarea>.</p>', media_type=HTML,
                        toc_links=[('ch1.xhtml', 'Zq')])
        shown = 'See <![CDATA[x]]>.'
        self.assertEqual(f'Zq\n\n{shown}', extract_epub_text('test.epub', archive_bytes=raw))
        self.assertEqual(shown, ' '.join(_load_bytes(raw).split()))
        for _, tree in self.check_builds(raw, [shown]):
            self.assertEqual(shown, ''.join(tree.find('.//{*}p').itertext()))
        for aligned in (False, True):
            with patch('epub_html5._Helper', side_effect=ImportError('selectolax is not installed')), \
                    self.assertRaisesRegex(ValueError, r"No unambiguous synchronization for spine text: 'See x\.'"):
                _build(raw, [shown], qwen=aligned)

    def test_html_cdata_opening_the_body_exports(self):
        # #3299: this shape used to end in a bare zip() ValueError.
        raw = make_epub('<![CDATA[no]]> more.<p>Para.</p>', media_type=HTML,
                        toc_links=[('ch1.xhtml', 'more.')])
        self.assertEqual('more.\n\nPara.', extract_epub_text('test.epub', archive_bytes=raw).strip())
        self.assertEqual('more. Para.', ' '.join(_load_bytes(raw).split()))
        for rows, _ in self.check_builds(raw, ['more.', 'Para.']):
            self.assertEqual(['more.', 'Para.'], [row[1] for row in rows])

    def test_html_cdata_rule_covers_utf_16_and_malformed_chapters(self):
        page = (f'<html xmlns="{reader.XHTML_NS}"><head><title>T</title></head><body>'
                '<p>One<![CDATA[no]]> two.%s</p></body></html>')
        # The declaration-free UTF-16 bytes hold no literal "<![CDATA[".
        wide = make_epub('', raw_document=(page % '').encode('utf-16'), media_type=HTML,
                         toc_links=[('ch1.xhtml', 'Zq')])
        self.assertEqual('Zq\n\nOne two.', extract_epub_text('test.epub', archive_bytes=wide))
        self.assertEqual('One two.', ' '.join(_load_bytes(wide).split()))
        self.check_builds(wide, ['One two.'])
        broken = make_epub('', raw_document=page % '<br>', media_type=HTML, toc_links=[('ch1.xhtml', 'Zq')])
        self.assertEqual('Zq\n\nOne two.', extract_epub_text('test.epub', archive_bytes=broken).strip())
        self.assertEqual('One two.', ' '.join(_load_bytes(broken).split()))
        # Only the HTML parser reads a page with an open <br> for the export.
        self.check_builds(broken, ['One two.'])
        for aligned in (False, True):
            with patch('epub_html5._Helper', side_effect=ImportError('selectolax is not installed')), \
                    self.assertRaisesRegex(ValueError, 'malformed'):
                _build(broken, ['One two.'], qwen=aligned)
        # Writing utf-8 over a shorter name must not push a declaration past
        # the size that every reader accepts.
        start, end = '<?xml version="1.0"', ' encoding="L1"?>'
        declaration = start + ' ' * (EPUB_XML_DECL_MAX_BYTES - len(start) - len(end)) + end
        longest = make_epub('', raw_document=(declaration + page % ' Caf\xe9.').encode('latin-1'),
                            media_type=HTML, toc_links=[('ch1.xhtml', 'Zq')])
        self.assertEqual('Zq\n\nOne two. Caf\xe9.', extract_epub_text('test.epub', archive_bytes=longest))
        self.assertEqual('One two. Caf\xe9.', ' '.join(_load_bytes(longest).split()))
        self.check_builds(longest, ['One two. Caf\xe9.'])

    def test_html_title_is_read_only_as_the_label_of_a_graphic(self):
        # #3300: a page never shows a title of its own, inside or outside the head.
        for media in (HTML, OTHER_HTML):
            for body, expected in (
                    ('<p>One<title>no</title> two.</p>', ['One two.']),
                    ('<p>One<TITLE>no</TITLE> two.</p>', ['One two.']),
                    ('<title>no</title>Loose.<p>Para.</p>', ['Loose.', 'Para.']),
                    ('<div><title>no</title>Text.</div>', ['Text.']),
                    ('<section><title>no</title><p>Para.</p></section>', ['Para.']),
                    ('<p><ruby>Base<title>no</title><rt>read</rt></ruby> end.</p>', ['Base end.']),
                    # A formula has no titles, so a browser shows this one. XHTML chapters read it too.
                    ('<p>See <math><title>shown</title><mi>q</mi></math>.</p>', ['See shown q.']),
                    ('<p>See <svg><title>A chart</title><text>Tag</text></svg>.</p>', ['See A chart Tag.']),
                    # HTMLParser would read a title as raw text. HTML5 parses a graphic's.
                    ('<p>See <svg><title><![CDATA[A < B]]></title><text>Tag</text></svg>.</p>', ['See A < B Tag.']),
                    ('<p>See <SVG><TITLE>A &lt; <b>chart</b></TITLE><text>Tag</text></SVG>.</p>',
                     ['See A < chart Tag.'])):
                with self.subTest(media=media, body=body):
                    raw, parts = self.check_readers(body, expected, media)
                    self.check_builds(raw, parts)

    def test_html_hidden_attribute_hides_in_every_reader(self):
        # #3304: hidden="until-found" and any other value hide, as in XHTML (#2326).
        for media in (HTML, OTHER_HTML):
            for body, expected in (
                    ('<p>Seen <span hidden="">no</span>text.</p>', ['Seen text.']),
                    ('<p>Seen <span hidden="until-found">no</span>text.</p>', ['Seen text.']),
                    ('<P>Seen <SPAN HIDDEN="false">no</SPAN>text.</P>', ['Seen text.']),
                    ('<span hidden="">no</span>Lead more.<p>Para.</p>', ['Lead more.', 'Para.']),
                    ('<div hidden=""><p>no</p><p>no</p></div><p>Two.</p>', ['Two.']),
                    ('<table><tr><td>One.</td></tr><tr hidden=""><td>no</td></tr></table>', ['One.']),
                    ('<p><ruby>Base<rt hidden="">no</rt></ruby> <ruby hidden="">no<rt>no</rt></ruby>end.</p>',
                     ['Base end.']),
                    ('<p>Seen <span ARIA-HIDDEN="true">quiet</span>text.</p>', ['Seen text.']),
                    ('<p>See <svg><desc>A <b hidden="">no</b>map</desc></svg>.</p>', ['See A map.']),
                    ('<p>See <svg><text>one</text></svg> <b hidden="">no</b>end.</p>', ['See one end.']),
                    ('<p>See <math><mtext>q<b hidden="">no</b></mtext></math>.</p>', ['See q.']),
                    # SVG and MathML elements have no hidden attribute.
                    ('<p>See <svg hidden=""><text hidden="">one</text></svg>.</p>', ['See one.']),
                    ('<p>See <MATH HIDDEN=""><mi HIDDEN="">q</mi></MATH>.</p>', ['See q.']),
                    ('<p>A hidden <b data-hidden="">door</b> &amp; <i>hidden</i> key.</p>',
                     ['A hidden door & hidden key.'])):
                with self.subTest(media=media, body=body):
                    raw, parts = self.check_readers(body, expected, media)
                    for _, tree in self.check_builds(raw, parts):
                        # What an XML reader shows is exactly what was narrated.
                        for element in tree.iter():
                            words = ' '.join(element.itertext()).split()
                            if 'hidden' in element.keys():
                                self.assertEqual({'no'}, set(words))
                                element.clear()
                        self.assertNotIn('no', ' '.join(tree.itertext()).split())
                        self.assertFalse([key for element in tree.iter() for key in element.keys()
                                          if key.lower() == 'hidden'])

    def test_html_hidden_head_still_supplies_its_body(self):
        # HTML5 moves the body out of the head that a malformed chapter puts it in.
        for media in (HTML, OTHER_HTML):
            for tag in ('head', 'HEAD'):
                with self.subTest(media=media, tag=tag):
                    page = (f'<html xmlns="{reader.XHTML_NS}"><{tag} hidden=""><title>no</title>'
                            f'<body><p>One.</p><p hidden="">no</p><p>Two.</p></body></{tag}></html>')
                    raw = make_epub('', raw_document=page, media_type=media, toc_links=[('ch1.xhtml', 'Zq')])
                    self.assertEqual('Zq\n\nOne.\n\nTwo.', extract_epub_text('test.epub', archive_bytes=raw))
                    self.assertEqual('One. Two.', ' '.join(_load_bytes(raw).split()))
                    self.check_builds(raw, ['One.', 'Two.'])

    def test_html_graphic_title_in_a_body_inside_the_head_is_a_label(self):
        # <body> ends an open <head>, so this is the page itself. The older
        # reader took all of it for the head, and no title there was read.
        label = '<svg><title>chart</title></svg>'
        for body, texts, tags in (
                (f'{label}<p>Two.</p>', ['chart', 'Two.'], ['p', 'p']),
                (f'<p>{label}</p><p>Two.</p>', ['chart', 'Two.'], ['p', 'p']),
                (f'<div>{label}<p>Two.</p></div>', ['chart', 'Two.'], ['p', 'p']),
                (f'<ul><li>{label}<p>Two.</p></li></ul>', ['chart Two.'], ['li']),
                (f'<span><p>{label}</p></span><p>Two.</p>', ['chart', 'Two.'], ['p', 'p']),
                (f'<html><p>{label}</p></html><p>Two.</p>', ['chart', 'Two.'], ['p', 'p']),
                # The title of a page is never shown, and the words on both sides of it are one line.
                ('<svg><foreignObject><div>One <title>no</title> more<p>Two.</p></div></foreignObject></svg>',
                 ['One more', 'Two.'], ['p', 'p'])):
            with self.subTest(body=body):
                page = f'<html xmlns="{reader.XHTML_NS}"><head><title>T</title><body>{body}</body></head></html>'
                raw = make_epub('', raw_document=page, media_type=HTML, toc_links=[('ch1.xhtml', 'Zq')])
                self.assertEqual(['Zq', *' '.join(texts).split()], extract_epub_text('test.epub', archive_bytes=raw).split())
                self.assertEqual(' '.join(texts), ' '.join(_load_bytes(raw).split()))
                root, segments, _ = reader.get_xhtml_segments(get_export_book(raw), 'OEBPS/ch1.xhtml')
                self.assertEqual([*zip(tags, texts, strict=True)],
                                 [(s['element'].tag.rpartition('}')[2], s['text']) for s in segments])
                self.check_builds(raw, texts)
                self.check_builds(raw, ['Two.'] if label in body else texts)  # a script of the older reader

    def test_html_inside_a_graphic_or_formula_obeys_hidden(self):
        # The standard's integration points: their children are HTML again.
        for root, tag in (('svg', 'foreignObject'), ('svg', 'desc'), ('svg', 'title'),
                          ('math', 'annotation-xml'), ('math', 'mi'), ('math', 'mo'),
                          ('math', 'mn'), ('math', 'ms'), ('math', 'mtext')):
            with self.subTest(tag=tag):
                self.check_readers(
                    f'<p>See <{root}><{tag}>one<b hidden="">no</b></{tag}></{root}>.</p>', ['See one.'], HTML)

    def test_html_graphic_and_formula_names_keep_their_case(self):
        # #3655: the exported XHTML is case-sensitive, and HTML5 defines these spellings.
        for body, expected, tags, keys in (
                ('<p>See <svg viewBox="0 0 1 1"><linearGradient id="g" gradientUnits="u"/><text>Tag</text></svg>.</p>',
                 ['See Tag.'], ['svg', 'linearGradient', 'text'], ['viewBox', 'gradientUnits']),
                ('<p>See <SVG VIEWBOX="0 0 1 1" CLASS="c"><LINEARGRADIENT ID="g"/><TEXT>Tag</TEXT></SVG>.</p>',
                 ['See Tag.'], ['svg', 'linearGradient', 'text'], ['viewBox', 'class', 'id']),
                ('<p>See <math><mrow DEFINITIONURL="u"><mi>q</mi></mrow></math>.</p>',
                 ['See q.'], ['math', 'mrow', 'mi'], ['definitionURL']),
                # HTML inside a graphic, and everywhere else, is lowercase.
                ('<div>See <svg><foreignobject><B VIEWBOX="v">bold</B></foreignobject></svg>.</div>',
                 ['See bold.'], ['svg', 'foreignObject', 'b'], ['viewbox']),
                ('<p viewBox="v">See <linearGradient>plain</linearGradient>.</p>',
                 ['See plain.'], ['lineargradient'], ['viewbox']),
                # HTML has no other prefixes, so the attribute of another vocabulary goes.
                ('<p xmlns:e="urn:Mixed" e:Note="1" CLASS="c" epub:type="x" xml:lang="en">See <b>bold</b>.</p>',
                 ['See bold.'], ['b'],
                 ['class', '{http://www.idpf.org/2007/ops}type', '{http://www.w3.org/XML/1998/namespace}lang'])):
            with self.subTest(body=body):
                raw, parts = self.check_readers(body, expected, HTML)
                for _, tree in self.check_builds(raw, parts):
                    names = {element.tag.rpartition('}')[2] for element in tree.iter()}
                    attributes = {key for element in tree.iter() for key in element.keys()}
                    self.assertLessEqual(set(tags), names)
                    self.assertLessEqual(set(keys), attributes)
                    for used in (names, attributes):
                        self.assertEqual(len(used), len({name.lower() for name in used}))

    def test_standalone_html_graphic_stays_one_target(self):
        for tag in ('svg', 'Svg', 'SVG'):
            with self.subTest(tag=tag):
                raw, parts = self.check_readers(
                    f'<p><{tag}><text>One.</text><text>Two.</text></{tag}></p>',
                    ['One. Two.'], 'text/html')
                rows, tree = _clips(_build(raw, parts, qwen=True)[0])
                self.assertEqual(parts, [row[1] for row in rows])
                self.assertEqual(1, len(tree.findall('.//{*}svg')))

    def test_prose_beside_svg_keeps_its_sentence_target(self):
        for body in (f'First. <svg xmlns="{SVG}"><text>Last.</text></svg>',
                     f'<svg xmlns="{SVG}"><text>First.</text></svg> Last.'):
            with self.subTest(body=body):
                raw, parts = self.check_readers(f'<p>{body}</p>', ['First. Last.'])
                rows, _ = _clips(_build(raw, parts, qwen=True)[0])
                self.assertEqual(['First.', 'Last.'], [row[1] for row in rows[1:-1]])

    def test_html_svg_entities_and_label_gaps(self):
        self.check_readers('<p>See <svg><title>A &amp; B &amp;lt;</title></svg>.</p>',
                           ['See A & B &lt;.'], 'text/html')
        self.check_readers('<p><svg><text>A</text></svg>x<svg><text>B</text></svg>.</p>',
                           ['AxB.'], 'text/html')
        self.check_readers('<p><svg><text>A</text></svg><svg><text>B</text></svg>.</p>',
                           ['A B.'], 'text/html')
        self.check_readers('<p><svg><text>A<ruby>B<rt>b</rt></ruby>C</text></svg>.</p>',
                           ['ABC.'], 'text/html')
        for silent in ('<style>.S > a{b:c}</style>', '<defs><STYLE><![CDATA[.s{b:c}]]></STYLE></defs>', '<script>s</script>'):
            with self.subTest(silent=silent):
                self.check_readers(f'<p>x<svg>{silent}<text>B</text></svg>.</p>', ['xB.'], 'text/html')

    def test_svg_title_in_html_head_stays_metadata(self):
        from alexandria_alignment import HtmlFlowParser
        head = '<head><svg><title>Metadata</title></svg></head>'
        self.assertEqual(head, HtmlFlowParser.get_visible_markup(head))

    def test_break_and_mixed_flow_targets(self):
        for body, paragraphs, targets in (
                ('<p>Line one<br/>Line two</p>', ['Line one\nLine two'], ['Line one Line two']),
                ('<ul><li>Lead <p>Para.</p></li></ul>', ['Lead', 'Para.'], ['Lead Para.']),
                ('<table><tr><td>Lead <p>Para.</p></td></tr></table>', ['Lead', 'Para.'], ['Lead Para.']),
                ('<x:div xmlns:x="urn:x">Lead <p>Para.</p></x:div>', ['Lead', 'Para.'], ['Lead Para.']),
                ('Lead <script>x</script>more.<p>Para.</p>', ['Lead more.', 'Para.'], ['Lead more.', 'Para.'])):
            with self.subTest(body=body):
                raw, _ = self.check_readers(body, paragraphs)
                _, segments, _ = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(targets, [s['text'] for s in segments[1:-1]])

    def test_unclosed_ruby_fallback_keeps_the_base(self):
        from ruby_text import RubyCollector
        ruby = RubyCollector()
        ruby.add('Base')
        ruby.start_tag('rp')
        ruby.add('(')
        self.assertEqual('Base', ruby.finish())

    def test_wordless_planning_refusals(self):
        from readalong_export import collect_aligned_rows
        from qwen_align import MAX_TEXT_CHARS
        # Reuse the same punctuation string. Each row fits, but together they exceed 10 MiB.
        oversized = ['.' * MAX_TEXT_CHARS] * (10 * 1024 * 1024 // MAX_TEXT_CHARS + 1)
        for texts, n_bounds, reason in (
                (['…', '?!'], 2, 'book has no alignable words'),
                (['…', 'Beta.'], 1, 'missing row bounds'),
                ([' '], 1, 'row 0 has no sentences'),
                (oversized, len(oversized), 'book exceeds its size limit')):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                data = dict(layout=(1, 24000, 2), pcm_path=str(Path(tmp) / 'unused.pcm'),
                            bounds=[(i * 24000, (i + 1) * 24000) for i in range(n_bounds)],
                            timeline=[({'text': text}, None, 0) for text in texts])
                with self.assertRaisesRegex(ValueError, reason):
                    collect_aligned_rows(data, 'English', _capability(tmp), lambda: False,
                                         Path(tmp), prepared_texts=texts)

    def test_loose_text_after_closed_blocks(self):
        for media in (XHTML, 'text/html'):
            for tag in ('p', 'div', 'li', 'blockquote', 'section', 'h2'):
                for tail in ('Two', '<span>Two</span>'):
                    with self.subTest(media=media, tag=tag, tail=tail):
                        raw, parts = self.check_readers(
                            f'<{tag}>One.</{tag}>{tail}', ['One.', 'Two'], media)
                        for rows, _ in self.check_builds(raw, parts):
                            self.assertEqual(parts, [r[1] for r in rows])

    def test_ampersand_matches_prepared_and_literal_rows(self):
        for literal in ('Smith & Co. went home.', 'The R&D team.'):
            raw, parts = self.check_readers('<p>' + literal.replace('&', '&amp;') + '</p>', [literal])
            prepared = reader.get_spoken_text(literal)
            self.assertEqual(get_source_word_lists(literal)[1], reader.get_normalized_words(prepared))
            for text in (literal, prepared):
                for _, tree in self.check_builds(raw, [parts[0], text, parts[-1]]):
                    self.assertIn(literal, ''.join(tree.itertext()))
            with self.assertRaises(ValueError):
                _build(raw, ['Alpha.', literal.replace('&', ' or '), 'Beta.'])

    def test_invisible_characters_keep_source_and_prepared_words(self):
        for mark in '\u200b\u200c\u200d\ufeff\u00ad\u2060':
            for word in ('a' + mark + 'b', 'می' + mark + 'روم', '東' + mark + '京'):
                with self.subTest(word=word):
                    expected = word.replace(mark, '') + '.'
                    # Source offsets keep discretionary break hints (#2316).
                    printed = word + '.' if mark in '\u00ad\u2060' else expected
                    raw, parts = self.check_readers(f'<p>{word}.</p>', [printed])
                    prepared = reader.get_spoken_text(parts[1])
                    self.assertEqual(expected, prepared)
                    self.assertEqual(([printed], [expected[:-1]]), get_source_word_lists(printed))
                    for text in (printed, prepared):
                        for _, tree in self.check_builds(raw, [parts[0], text, parts[-1]]):
                            self.assertIn(word, ''.join(tree.itertext()))
        self.assertEqual((['a\u00adb', '&', 'c\u2060d.'], ['ab', 'and', 'cd']),
                         get_source_word_lists('a\u00adb&c\u2060d.'))
        raw, parts = self.check_readers(
            f'<p>See<ruby><svg xmlns="{SVG}"><title>Q&#x200B;end</title>'
            '<text>One.</text></svg><rt/></ruby>end.</p>', ['SeeQendOne.end.'])
        for _, tree in self.check_builds(raw, parts):
            self.assertIn('Q\u200bend', ''.join(tree.itertext()))

    def test_wordless_paragraph_uses_recorded_frames(self):
        for mark in ('…', ',', '—', '?!', '“…”'):
            with self.subTest(mark=mark):
                raw, parts = self.check_readers(f'<p>{mark}</p>', [mark])
                for rows, _ in self.check_builds(raw, parts):
                    self.assertEqual(parts, [r[1] for r in rows])
                    self.assertEqual(('00:00:00.400', '00:00:00.450'), rows[1][2:])
                for rows, _ in self.check_builds(raw, list(map(reader.get_spoken_text, parts))):
                    self.assertEqual(parts, [r[1] for r in rows])

    def test_worker_receives_only_alignable_rows(self):
        from readalong_export import collect_aligned_rows
        texts = ['Alpha.', '…', 'Beta.']
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / 'stage'
            pcm = Path(tmp) / 'audio.pcm'
            pcm.write_bytes(b'\0\0' * 72000)
            data = dict(layout=(1, 24000, 2), bounds=[(i*24000, (i+1)*24000) for i in range(3)],
                        timeline=[({'text': text}, None, 0) for text in texts], pcm_path=str(pcm))
            with patch('qwen_runtime.get_qwen_worker_command', return_value=[sys.executable, str(FAKE)]):
                rows, report = collect_aligned_rows(data, 'English', _capability(tmp),
                                                    lambda: False, stage, prepared_texts=texts)
            jobs = json.loads((stage / 'qwen/job.json').read_text())['rows']
            self.assertEqual(['r0', 'r2'], [j['id'] for j in jobs])
            self.assertEqual([['Alpha'], [], ['Beta']],
                             [[token['text'] for token in row['tokens']] for row in rows])
            self.assertEqual(3, report['rows'])
            self.assertEqual(2, report['windows'])
            self.assertEqual(3, len(rows))

    def test_separate_loose_run_and_caption_targets(self):
        for tag, intro, spoken in (
                ('div', 'Intro.', 'Intro.'), ('blockquote', 'He said.', 'He said.'),
                ('div', f'<svg xmlns="{SVG}"><text>Fig. 2.</text>'
                 '<text>Harbour</text></svg>', 'Fig. 2. Harbour')):
            with self.subTest(tag=tag, intro=intro):
                raw, parts = self.check_readers(
                    f'<{tag}>{intro} <p id="cap">Then left.</p></{tag}>', [spoken, 'Then left.'])
                for rows, tree in self.check_builds(raw, parts):
                    self.assertEqual('Then left.', rows[-2][1])
                    self.assertEqual(1, len(tree.findall('.//*[@id="cap"]')))
                    self.assertEqual(int('svg' in intro), len(tree.findall(f'.//{{{SVG}}}svg')))

    def test_nested_ruby_uses_one_outer_reading(self):
        for markup, spoken in (
                ('A<ruby>B<rt>b</rt></ruby><rt>outer</rt>', 'AB'),
                ('A<ruby>B<rt>い</rt></ruby><rt>あ</rt>', 'あ'),
                ('A<ruby>B<rt aria-hidden="true">b</rt></ruby><rt>とう</rt>', 'とう'),
                ('<ruby>東<rt>とう</rt>京<rt>きょう</rt></ruby><rt>Tokyo</rt>', 'とうきょう'),
                ('A<rp>(<rt>あ</rt>)</rp>B<rt>gloss</rt>', 'AB'),
                ('A<rt>あ<!--ignore-->い</rt>', 'あい'),
                ('A<rt><ruby>東<rt>とう</rt></ruby>き</rt>', 'とうき')):
            with self.subTest(markup=markup):
                raw, parts = self.check_readers(f'<p>See <ruby>{markup}</ruby> end.</p>', [f'See {spoken} end.'])
                original = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[0]
                for _, tree in self.check_builds(raw, parts):
                    self.assertEqual(''.join(original.itertext()), ''.join(tree.itertext()))

    def test_nested_ruby_keeps_one_graphic_gap(self):
        self.check_readers(
            f'<p><svg xmlns="{SVG}"><foreignObject><span xmlns="{reader.XHTML_NS}">'
            '<ruby>A<ruby>B</ruby><rt> </rt></ruby></span></foreignObject>'
            '<text>Z</text></svg></p>', ['AB Z'])
        raw, parts = self.check_readers(
            f'<p><svg xmlns="{SVG}"><foreignObject><span xmlns="{reader.XHTML_NS}">'
            '<ruby>A<ruby>B </ruby><rt>あ</rt></ruby></span></foreignObject>'
            '<text>Z</text></svg></p>', ['あ Z'])
        _, segments, _ = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        events = reader._inline_events(segments[1]['element'], reader._XHTML_BODY_EXCLUDE)
        self.assertEqual('AB あ Z', ''.join(v if k == 'text' else ' '
                                          for k, v in events if k in ('text', 'space')))
        for _, tree in self.check_builds(raw, parts):
            self.assertEqual(2, len(tree.findall(f'.//{{{reader.XHTML_NS}}}ruby')))

    def test_ampersand_in_one_chunk_across_paragraphs(self):
        raw, parts = self.check_readers('<p>R&amp;D.</p>', ['R&D.'])
        for text in ('Alpha. R&D. Beta.', 'Alpha. R and D. Beta.'):
            rows, _ = _clips(_build(raw, [text], qwen=True)[0])
            self.assertEqual(parts, [row[1] for row in rows])
            self.assertEqual('00:00:00.750' if '&' in text else '00:00:01.000', rows[2][2])

    def test_html_svg_inherits_html_graphic_context(self):
        raw, parts = self.check_readers(
            '<svg><title>Map</title><desc>West</desc><text>Bay</text></svg>',
            ['Map West Bay'], 'text/html')
        for rows, _ in self.check_builds(raw, parts):
            self.assertEqual(parts, [row[1] for row in rows])

    def test_bad_tokens_still_refuse(self):
        from tests.test_epub_readaloud_title_prefix import _aligned_rows, _script_entries
        raw, parts = self.check_readers('<p>…</p>', ['…'])
        for index, tokens in ((0, []), (1, _aligned_rows(['False'])[0]['tokens'])):
            aligned = _aligned_rows(parts)
            aligned[index]['tokens'] = tokens
            with self.subTest(index=index), self.assertRaises(ValueError):
                reader.build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3', audio_filename='demo.mp3',
                    script_entries=_script_entries(parts), aligned_rows=aligned)
