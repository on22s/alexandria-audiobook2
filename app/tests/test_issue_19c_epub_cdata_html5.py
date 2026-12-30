"""EPUB import warnings, CDATA tails and the HTML reference scanner (#4624, #4637, #4606)."""
from html.parser import HTMLParser
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from hypothesis import example, given, strategies as st

import alexandria_alignment as alignment
from epub_readaloud import _XHTML_BODY_EXCLUDE, _inline_events, get_xhtml_segments
import nanahoshi_epub_html_flow as html_flow
from ruijerd_epub_text_import import extract_epub_text
from tests import hypothesis_profile  # noqa: F401
from tests.test_epub_hidden_attribute import make_epub
from tests.test_epub_readaloud_title_prefix import _build, _clips
from tests.test_support import keep_html5_helper

setUpModule = keep_html5_helper

XHTML = 'http://www.w3.org/1999/xhtml'
NS = f'xmlns="{XHTML}"'
MEMBER = 'OEBPS/ch1.xhtml'
NO_EXPORT = 'Read-along export is unavailable. '
XHTML11 = ('<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
           '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">')


def _words(text):
    return ' '.join(text.split())


def _import(raw):
    """Return the words and the details that the upload page receives."""
    text, details, _ = extract_epub_text('', archive_bytes=raw, include_navigation_only=True)
    return _words(text), details or {}


def _export_refusal(raw, media_type='application/xhtml+xml'):
    try:
        get_xhtml_segments(raw, MEMBER, media_type=media_type)
    except ValueError as error:
        return str(error)
    return None


class ReadalongWarningTests(unittest.TestCase):
    def test_import_warns_about_a_chapter_that_export_refuses(self):
        body = '<body><p>Hello&nbsp;world.</p></body></html>'
        for label, doc, media, reason in (
                ('issue', f'<html>{body}', 'application/xhtml+xml', 'undefined entity: line 1, column 20'),
                ('titled', f'<html {NS}><head><title>T</title></head>{body}', 'application/xhtml+xml',
                 'undefined entity: line 1'),
                ('html5 doctype', f'<!DOCTYPE html><html {NS}>{body}', 'application/xhtml+xml', 'undefined entity'),
                ('xhtml 1.1', f'{XHTML11}<html {NS}><head><title>T</title></head>{body}', 'application/xhtml+xml',
                 'undefined entity &nbsp;'),
                ('text/html without its parser', f'<html {NS}>{body}', 'text/html', 'undefined entity'),
                ('utf-16', f'<html {NS}>{body}'.encode('utf-16'), 'application/xhtml+xml', 'undefined entity'),
                ('no semicolon', f'<html {NS}>{body}'.replace('&nbsp;', '&nbsp '), 'application/xhtml+xml',
                 'not well-formed')):
            raw = make_epub('', raw_document=doc, media_type=media)
            with self.subTest(label=label), patch(
                    'epub_html5._Helper', side_effect=ImportError('selectolax is not installed')):
                refusal = _export_refusal(raw, media)
                self.assertEqual(f'Spine document is malformed: {MEMBER}', refusal)
                words, details = _import(raw)
                self.assertEqual('Chapter One Hello world.', words)
                self.assertEqual('script.upload.readaloud-warning', details['readaloud_warning_key'])
                detail = details['readaloud_warning_values']['detail']
                self.assertTrue(detail.startswith(f'{refusal} ({reason}'), detail)
                self.assertTrue(detail.endswith(')'), detail)
                self.assertTrue(details['readaloud_warning'].startswith(NO_EXPORT + detail))
                with self.assertRaisesRegex(ValueError, 'Spine document is malformed'):
                    _build(raw, ['Chapter One', 'Hello world.'])

    def test_import_stays_silent_when_export_reads_the_chapter(self):
        for label, prolog, body in (
                ('comment', '', '<!-- &nbsp; --><p>Hello world.</p>'),
                ('literal text', '', '<p>Hello <![CDATA[&nbsp;]]> world.</p>'),
                ('xml names', '', '<p>Hello &amp;nbsp; &lt;world&gt;.</p>'),
                ('number', '', '<p>Hello&#160;world.</p>'),
                ('declared', '<!DOCTYPE html [<!ENTITY nbsp "&#160;">]>', '<p>Hello&nbsp;world.</p>')):
            raw = make_epub('', raw_document=f'{prolog}<html {NS}><body>{body}</body></html>')
            with self.subTest(label=label):
                self.assertIsNone(_export_refusal(raw))
                self.assertNotIn('readaloud_warning', _import(raw)[1])
        raw = make_epub('<!-- &nbsp; --><p>Hello world.</p>', toc_links=[('ch1.xhtml', 'Hello')])
        rows, _ = _clips(_build(raw, ['Hello world.'])[0])
        self.assertEqual(['Hello world.'], [row[1] for row in rows])

    def test_an_html_chapter_that_export_converts_does_not_warn(self):
        # Export writes the parser's XHTML, so the names in the book do no harm.
        raw = make_epub('<p>Hello&nbsp;world.</p>', media_type='text/html', toc_links=[('ch1.xhtml', 'Hello')])
        answer = f'<html {NS}><head/><body><p>Hello&#160;world.</p></body></html>'.encode(), 'Hello world.'
        with patch('epub_html5.Html5Reader._get_answer', return_value=answer):
            words, details = _import(raw)
            rows, _ = _clips(_build(raw, ['Hello world.'])[0])
        self.assertIsNotNone(_export_refusal(raw, 'text/html'))
        self.assertEqual(('Hello world.', {}), (words, details))
        self.assertEqual(['Hello world.'], [_words(row[1]) for row in rows])

    def test_the_check_only_adds_a_warning(self):
        doc = f'<html {NS}><body>' + '<div>' * 3000 + '<p>A&nbsp;B.</p>' + '</div>' * 3000 + '</body></html>'
        deep = make_epub('', raw_document=doc.replace('&nbsp;', '<!-- &nbsp; -->'))
        words, details = _import(deep)
        self.assertEqual('Chapter One AB.', words)
        # A failure that is not a parse error keeps export's own sentence.
        self.assertEqual({'detail': f'Spine document is too deeply nested to segment: {MEMBER}'},
                         details['readaloud_warning_values'])
        # Only text/html has a tag limit, so the check must use the chapter's own type.
        with patch('norn_epub_structure.MAX_HTML_TAGS', 4):
            self.assertNotIn('readaloud_warning', _import(make_epub('<!-- &nbsp; -->' + '<p>Go.</p>' * 9))[1])
        named = make_epub('', raw_document=f'<html {NS}><body><p>A&nbsp;B.</p></body></html>', toc_links=[])
        # The first problem keeps its place in the one warning.
        self.assertIn('nav document has no toc links', _import(named)[1]['readaloud_warning'])
        with patch('epub_readaloud.get_xhtml_segments') as read:
            self.assertEqual('A B.', extract_epub_text('', archive_bytes=named))
            _import(make_epub('<p>Tom &amp; Ann, 5 &lt; 6 &#38; more.</p>'))
        read.assert_not_called()

    def test_the_check_opens_an_archive_with_one_chapter(self):
        # The reader opens its archive for each chapter. With the whole book, 4,000 chapters took over a minute.
        with patch('epub_readaloud.get_xhtml_segments', wraps=get_xhtml_segments) as read:
            self.assertEqual({}, _import(make_epub('<!-- &nbsp; --><p>Go.</p>', toc_links=[('ch1.xhtml', 'Go')]))[1])
        (archive, member), _ = read.call_args
        self.assertEqual(MEMBER, member)
        self.assertEqual([MEMBER], zipfile.ZipFile(io.BytesIO(archive)).namelist())

    def test_a_file_and_its_report_carry_the_same_warning(self):
        raw = make_epub('', raw_document=f'<html {NS}><body><p>A&nbsp;B.</p></body></html>')
        expected = _import(raw)[1]['readaloud_warning']
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'book.epub'
            path.write_bytes(raw)
            _, details, navigation_only = extract_epub_text(str(path), include_navigation_only=True)
            self.assertFalse(navigation_only)
            self.assertEqual(expected, details['readaloud_warning'])
            self.assertEqual(expected, extract_epub_text(str(path), include_report=True)[1]['readaloud_warning'])

    def test_a_chapter_outside_the_reading_order_does_not_warn(self):
        raw = make_epub('', raw_document=f'<html {NS}><body><p>A&nbsp;B.</p></body></html>')
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw)) as source, zipfile.ZipFile(out, 'w') as target:
            for info in source.infolist():
                target.writestr(info, source.read(info).replace(
                    b'<itemref idref="c1"/>', b'<itemref idref="c1" linear="no"/>'))
        self.assertNotIn('readaloud_warning', _import(out.getvalue())[1])

    @example(prolog='', pieces=['&nbsp;'])
    @example(prolog='', pieces=['<!-- &nbsp; -->'])
    @given(prolog=st.sampled_from(['', '<!DOCTYPE html>', '<!DOCTYPE html [<!ENTITY copy "(c)">]>']),
           pieces=st.lists(st.sampled_from([
               'word ', '&nbsp;', '&copy;', '&eacute;', '&amp;', '&lt;', '&#160;', '&amp;copy;',
               '<!-- &nbsp; -->', '<![CDATA[&copy;]]>', '<?note &copy;?>', '<b>&hellip;</b>']), max_size=6))
    def test_import_warns_exactly_when_export_refuses_a_name(self, prolog, pieces):
        raw = make_epub('', raw_document=f'{prolog}<html {NS}><body><p>Start {"".join(pieces)} end.</p></body></html>')
        refusal = _export_refusal(raw)
        warning = _import(raw)[1].get('readaloud_warning')
        if refusal is None:
            self.assertIsNone(warning)
        else:
            self.assertIn(refusal, warning)


class CdataTailTests(unittest.TestCase):
    @staticmethod
    def _make_books(tail):
        """Yield a titled and a bare chapter with ``tail`` after the first '>' of a CDATA section."""
        for head in ('<head><title>T</title></head>', ''):
            yield make_epub('', toc_links=[], raw_document=(
                f'<html>{head}<body><p>Before &copy; <![CDATA[x > {tail}]]> after.</p><p>Rest.</p></body></html>'))

    def _check_import_matches_alignment(self, tail):
        for raw in self._make_books(tail):
            text = _words(extract_epub_text('', archive_bytes=raw))
            self.assertEqual(_words(alignment.load_epub(io.BytesIO(raw))), text)
            self.assertTrue(text.startswith('Before ©'), text)
            self.assertTrue(text.endswith('after. Rest.'), text)

    def test_a_harmless_tail_is_imported(self):
        # Python 3.10 once refused a stray '&#' here that 3.14 imported.
        for tail in ('<b>y</b> &# z', '<b>y</b> &#', '<b>y</b> &#x z', '<b>y</b> &#x', '<b>y</b> &#65',
                     '<b>y</b> &#65a; z', '<b title="&#1a; &# z">y</b>', '<b>y</b><!-- &# --> z',
                     # A reference or a '<' that only the closing ]]> completes.
                     '<b>y</b> &am', '<b>y</b> a &', 'a <', '<b>y</b> <',
                     # An end tag without its start opens nothing.
                     '<b>y</b></ruby> z', '</ruby></ruby><ruby>b<rt>r</rt></ruby> z'):
            with self.subTest(tail=tail):
                self._check_import_matches_alignment(tail)

    def test_a_stray_ruby_end_does_not_hide_an_open_ruby(self):
        for raw in self._make_books('</ruby><ruby>base<rt>reading'):
            with self.assertRaisesRegex(ValueError, 'unclosed HTML markup in CDATA'):
                extract_epub_text('', archive_bytes=raw)

    def test_an_open_tail_is_refused_because_alignment_loses_the_rest(self):
        # #4612 chose the refusal for bare chapters too. A script with the
        # last paragraph would not match alignment, which never reads it.
        for tail in ('<!-- open', '<!-- a --', '<span title="open', "<span title='open"):
            for raw in self._make_books(tail):
                with self.subTest(tail=tail):
                    self.assertEqual('Before ©', _words(alignment.load_epub(io.BytesIO(raw))))
                    with self.assertRaisesRegex(ValueError, 'unclosed HTML markup in CDATA'):
                        extract_epub_text('', archive_bytes=raw)

    @example(pieces=['<b>y</b>', '&# '])
    @given(pieces=st.lists(st.sampled_from([
        '<b>y</b>', '&# ', '&#', '&#x ', '&#65', '&#65a; ', '&am', '& ', '&copy', ' z ', ';', '"', '</ruby>',
        '<br/>', '<!-- &# -->', '<b title="&#1a; &#">k</b>', '<ruby>b<rt>r</rt></ruby>',
        '<textarea>&# t</textarea>']), min_size=1, max_size=6))
    def test_closed_markup_and_stray_references_are_never_refused(self, pieces):
        self._check_import_matches_alignment(''.join(pieces))

    def test_a_lone_surrogate_keeps_the_html_reader(self):
        # UTF-7 can declare half of a pair. UTF-8 cannot hold it, so the XML retry must stand aside.
        doc = '<?xml version="1.0" encoding="utf-7"?><html><body><p>A&nbsp;B +2AA- C.</p><p>End.</p></body></html>'
        self.assertIn('\ud800', doc.encode('ascii').decode('utf-7'))
        raw = make_epub('', raw_document=doc.encode('ascii'), toc_links=[])
        self.assertEqual('A B \ud800 C. End.', _words(extract_epub_text('', archive_bytes=raw)))


class ReferenceScannerTests(unittest.TestCase):
    """Branches of ``Html5CommentMixin.goahead()`` that no other test reaches."""

    def test_text_around_a_stalling_reference_stays_in_order(self):
        # CPython reads a tag that the end of the chapter cuts as text before
        # 3.10.19, and <xmp> as markup before 3.10.20.
        keeps_cut_tag = not hasattr(HTMLParser, 'RCDATA_CONTENT_ELEMENTS')
        xmp_is_text = 'xmp' in HTMLParser.CDATA_CONTENT_ELEMENTS
        samples = [
            ('<xmp>&# a</xmp><p>&# b</xmp x="&#1a;">Two.</p>', '&# a&# bTwo.'),
            ('<p title="&#1a; > a &#1a; > b &#1a; > c &#1a; > d">One.</p><p>Two.</p>', 'One.Two.'),
            ('<p>&lt;&# one &amp&# two</p>', '<&# one &&# two'),
            ('</xmp x="&#1a;">&#1a;', '\x01a;'),
            ('\n</xmp x="&#1a;">&#1a;', '\n\x01a;'),
            ('&&#', '&&#'),
            ('<xmp>&#', '&#'),
            ('&#65&# ', 'A&# '),
            ('-->&#"', '-->&#"'),
        ]
        for start, tag in (('<p>One.</p>', '<b title="&#1a; > two &#1a; three > four'), ('', '<b title="&amp&#>'),
                           ('>', '<b &#x"&#1a;')):
            text = start.replace('<p>', '').replace('</p>', '')
            samples.append((start + tag, text + tag if keeps_cut_tag else text))
        if xmp_is_text:
            samples += [
                ('<p>One.</p><xmp>&#1a;</xmp x="&#1a;"><p>Two &#1a;.</p>', 'One.&#1a;Two \x01a;.'),
                ('<xmp>&#x<<title>&#1a;&#</xmp>', '&#x<<title>&#1a;&#'),
                ('--!>&# <xmp></title x="&#1a;>"></textarea></xmp>-->&#1a;',
                 '--!>&# </title x="&#1a;>"></textarea>-->\x01a;'),
            ]
        for sample, expected in samples:
            with self.subTest(sample=sample):
                self.assertEqual(expected, html_flow._parse_html_soup(sample).get_text())
        # Python 3.10 keeps this last number as text and 3.14 decodes it. Neither loses it.
        self.assertIn(html_flow._parse_html_soup('\n&#65').get_text(), ('\n&#65', '\nA'))

    def test_a_literal_less_than_in_a_textarea_costs_one_pass(self):
        sample = '<textarea>' + '<&#1a;' * 500 + '</textarea>'
        scanned = []

        def goahead(parser, end, _goahead=HTMLParser.goahead):
            scanned.append(len(parser.rawdata))
            _goahead(parser, end)

        with patch.object(HTMLParser, 'goahead', goahead):
            self.assertEqual('<\x01a;' * 500, html_flow._parse_html_soup(sample).get_text())
        self.assertLess(sum(scanned), 8 * len(sample))


class LegacyRubyLabelTests(unittest.TestCase):
    def test_legacy_export_keeps_the_gap_before_a_label_made_of_css(self):
        # Exports of older scripts speak an SVG's CSS. A ruby base made of it
        # still needs the space that separates two labels (#3966).
        svg = ET.fromstring(
            f'<g xmlns="http://www.w3.org/2000/svg"><text>Alpha</text><ruby xmlns="{XHTML}">'
            '<svg xmlns="http://www.w3.org/2000/svg"><style>.wheel {}</style></svg></ruby></g>')
        for legacy, gaps in ((True, 1), (False, 0)):
            with self.subTest(legacy=legacy):
                events = _inline_events(svg, _XHTML_BODY_EXCLUDE, legacy_joined=legacy)
                self.assertEqual(gaps, sum(kind == 'space' for kind, _ in events))


if __name__ == '__main__':
    unittest.main()
