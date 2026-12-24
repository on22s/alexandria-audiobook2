"""One script chunk spanning several EPUB blocks (#1844), synthetic EPUB only.

A heading and the paragraph after it often share one audio chunk. CPU
(chunk-timed) mode highlights them together as one wrapper block for the
chunk's real frames; Qwen mode times each block from aligned tokens. No
frame inside a chunk is invented, and mismatches still refuse.
"""
import io
import os
import tempfile
import zipfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch
from urllib.parse import unquote

from epub_readaloud import (_EXCLUDE_METADATA, _apply_span_group_wrappers,
                            build_epub_readaloud, get_xhtml_segments,
                            map_spine_to_chunks, validate_epub_readaloud)
from alexandria_alignment import load_epub
from routers.script import extract_epub_text
from tests.test_epub_readaloud_uri import _rewrite
from tests.test_epub_readaloud_multibody import _make_epub, _script_entries
from tests.test_epub_readaloud_title_prefix import _build, _chapter, _clips
from tests.test_epub_readaloud_sentences import SMIL, XHTML, _source_epub

BODY = '<h2>Chapter 3: River Survey (2)</h2><p>The test began at dawn.</p>'
SPANNING = [{"index": 0,
             "prepared_text": "Chapter 3: River Survey (2). The test began at dawn.",
             "start_frame": 0, "end_frame": 96000, "sample_rate": 24000}]


def _spine(*texts):
    return [{"fragment": None, "text": text} for text in texts]


def _par_clips(smil):
    return [(par.find(SMIL + "text").get("src"),
             par.find(SMIL + "audio").get("clipBegin"),
             par.find(SMIL + "audio").get("clipEnd"))
            for par in smil.iter(SMIL + "par")]


class StructuredChunkTests(unittest.TestCase):
    """#3303: one real clip on an intact table or list, or a useful refusal."""

    def _export_archive(self, body, chunks, *, media='application/xhtml+xml', qwen=False):
        raw = _make_epub(_chapter(body), media_type=media, toc_label='A')
        return _build(raw, chunks, qwen=qwen)[0]

    def _export(self, body, chunks, *, media='application/xhtml+xml', qwen=False):
        return _clips(self._export_archive(body, chunks, media=media, qwen=qwen))

    def _check_targets(self, body, chunks, tags, *, target_texts=None, **options):
        try:
            clips, root = self._export(body, chunks, **options)
        except ValueError as error:
            self.fail(f'Expected a complete target: {error}')
        expected = [(tag, text, f"00:00:{entry['start_frame'] / 24000:06.3f}",
                     f"00:00:{entry['end_frame'] / 24000:06.3f}")
                    for tag, text, entry in zip(tags, target_texts or chunks, _script_entries(chunks), strict=True)]
        self.assertEqual(expected, clips)
        # Ignore only new fragment ids. No inserted div, moved tail, lost
        # attributes or split list item is admissible inside the structure.
        original = ET.fromstring(_chapter(body))
        self.assertEqual([el.tag for el in original.iter()], [el.tag for el in root.iter()])
        for source, result in zip(original.iter(), root.iter(), strict=True):
            self.assertEqual((source.text, source.tail), (result.text, result.tail))
            for key, value in source.items():
                self.assertEqual(value, result.get(key))
        return root.find(XHTML + 'body')

    def test_whole_lists_and_table_keep_their_structure(self):
        for tag, content in (
                ('ul', '<li>A</li><li>B</li>'),
                ('ol', '<li>A</li><li>B</li>'),
                ('dl', '<dt>A</dt><dd>B</dd>'),
                ('table', '<tr><th>A</th></tr><tr><td>B</td></tr>')):
            with self.subTest(tag=tag):
                body = self._check_targets(f'<{tag} id="group">{content}</{tag}>', ['A B'], [tag])
                self.assertEqual('group', body[0].get('id'))

    def test_rows_reuse_xml_id_and_avoid_collisions(self):
        body = self._check_targets(
            '<table id="aa2-g-0001"><tr xml:id="head"><th>A</th><th>B</th></tr>'
            '<tr><td>C</td><td>D</td></tr><tr><td>E</td><td>F</td></tr></table>',
            ['A B', 'C D', 'E F'], ['tr', 'tr', 'tr'])
        self.assertEqual(['head', 'aa2-g-0002', 'aa2-g-0003'], [row.get('id') for row in body[0]])

    def test_row_groups_caption_and_cells(self):
        self._check_targets(
            '<table><caption><p>A</p><p>B</p></caption>'
            '<thead><tr><th>C</th></tr><tr><th>D</th></tr></thead>'
            '<tbody><tr><td>E</td></tr><tr><td>F</td></tr></tbody>'
            '<tfoot><tr><td>G</td></tr><tr><td>H</td></tr></tfoot></table>',
            ['A B', 'C D', 'E F', 'G H'], ['caption', 'thead', 'tbody', 'tfoot'])
        self._check_targets(
            '<table><tr><th><p>A</p><p>B</p></th><td><p>C</p><p>D</p></td></tr></table>',
            ['A B', 'C D'], ['th', 'td'])

    def test_nested_structures_choose_the_smallest_complete_target(self):
        self._check_targets(
            '<ol><li><ul><li>A</li><li>B</li></ul></li>'
            '<li><table><tr><td>C</td></tr><tr><td>D</td></tr></table></li>'
            '<li><p>E</p><p>F</p></li></ol>',
            ['A B', 'C D', 'E F'], ['ul', 'table', 'li'])
        self._check_targets('<dl><dt><p>A</p><p>B</p></dt><dd><p>C</p><p>D</p></dd></dl>',
                            ['A B', 'C D'], ['dt', 'dd'])

    def test_empty_and_hidden_cells_do_not_add_clips(self):
        body = self._check_targets(
            '<table><tr><td>A</td><td hidden="">H</td><td/>'
            '<td aria-hidden="true">I</td><td>B</td></tr></table>',
            ['A B'], ['tr'], target_texts=['A H I B'])
        row = body[0][0]
        self.assertEqual(5, len(row))
        self.assertIn('hidden', row[1].attrib)
        self.assertEqual('true', row[3].get('aria-hidden'))

    def test_partial_groups_explain_where_to_split(self):
        items = '<ul><li>A</li><li>B</li><li>C</li></ul>'
        table = '<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>'
        for markup, chunks, hint in (
                (items, ['A B', 'C'], 'list items'),
                (items, ['A', 'B C'], 'list items'),
                (items.replace('C', '* * *'), ['A B', '* * *'], 'list items'),
                ('<p>Intro</p>' + items, ['Intro A', 'B C'], 'list items'),
                (table, ['A', 'B C', 'D'], 'table cells'),
                (table, ['A B C', 'D'], 'table cells'),
                ('<p>Intro</p>' + table, ['Intro A B', 'C D'], 'table cells'),
                ('<table><tr><td><p>A</p><p>B</p></td><td>C</td></tr></table>',
                 ['A', 'B C'], 'table cells')):
            with self.subTest(markup=markup, chunks=chunks):
                with self.assertRaisesRegex(ValueError, 'cannot be grouped under one wrapper.*' + hint):
                    self._export(markup, chunks)

    def test_case_policy_and_namespace(self):
        cases = (
            ('<OL id="list-1" class="list"><Li><A href="ch1.xhtml#list-1">Alder</A></Li><LI>Birch</LI></OL>',
             ['Alder Birch'], 'ol', ['ol', 'li', 'a', 'li'], ['Alder', 'Birch'], 'list-1', 'list'),
            ('<ol><LI>Alder</LI><li>Birch</li></ol>',
             ['Alder Birch'], 'ol', ['ol', 'li', 'li'], ['Alder', 'Birch'], None, None),
            ('<TABLE><TR id="row-1" class="row"><TD>North</TD><TD>South</TD></TR></TABLE>',
             ['North South'], 'tr', ['table', 'tbody', 'tr', 'td', 'td'], ['North', 'South'], 'row-1', 'row'),
            ('<table><TR><TD>North</TD><TD>South</TD></TR></table>',
             ['North South'], 'tr', ['table', 'tbody', 'tr', 'td', 'td'], ['North', 'South'], None, None),
            ('<DL><DT>Dogwood</DT><DD>Tree</DD><Dd>Flowering</Dd></DL>',
             ['Dogwood Tree Flowering'], 'dl', ['dl', 'dt', 'dd', 'dd'],
             ['Dogwood', 'Tree', 'Flowering'], None, None),
            ('<P>Schedule</P><TABLE><TR><TD>North</TD><TD>South</TD></TR></TABLE>',
             ['Schedule North South'], 'div', ['div', 'p', 'table', 'tbody', 'tr', 'td', 'td'],
             ['Schedule', 'North', 'South'], None, None),
        )
        for body, chunks, target_tag, expected_tags, expected_segs, expected_id, expected_class in cases:
            with self.subTest(body=body):
                try:
                    exported = self._export_archive(body, chunks, media='text/html')
                except ValueError as error:
                    self.fail(f'Expected mixed-case HTML group to export: {error}')
                clips, root = _clips(exported)
                entry = _script_entries(chunks)[0]
                expected_clip = [(target_tag, chunks[0],
                                  f"00:00:{entry['start_frame'] / 24000:06.3f}",
                                  f"00:00:{entry['end_frame'] / 24000:06.3f}")]
                self.assertEqual(expected_clip, clips)
                body_el = root.find(XHTML + 'body')
                descendants = list(body_el.iter())[1:]
                self.assertEqual([XHTML + name for name in expected_tags], [el.tag for el in descendants])
                with zipfile.ZipFile(io.BytesIO(exported)) as archive:
                    smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
                frag = smil.find(f'.//{SMIL}text').get('src').split('#', 1)[1]
                target = next(el for el in body_el.iter() if el.get('id') == frag)
                self.assertEqual(XHTML + target_tag, target.tag)
                if expected_id is not None:
                    self.assertEqual(expected_id, frag)
                if expected_class is not None:
                    self.assertEqual(expected_class, target.get('class'))
                link = body_el.find('.//' + XHTML + 'a')
                if link is not None:
                    self.assertEqual('ch1.xhtml#list-1', link.get('href'))
                # Reopening and re-exporting the published XHTML archive must
                # keep each cell/item separate instead of joining adjacent words.
                _re_root, re_segs, _re_text = get_xhtml_segments(exported, 'OEBPS/ch1.xhtml')
                self.assertEqual(expected_segs, [seg['text'] for seg in re_segs])
                re_clips, _ = _clips(_build(exported, chunks)[0])
                self.assertEqual(expected_clip, re_clips)

        # Both rows keep their XHTML namespace and export independently.
        try:
            exported_rows = self._export_archive(
                '<TABLE><TR><TD>North</TD><TD>South</TD></TR>'
                '<TR><TD>East</TD><TD>West</TD></TR></TABLE>',
                ['North South', 'East West'], media='text/html')
        except ValueError as error:
            self.fail(f'Expected multi-row mixed-case table to export: {error}')
        row_clips, row_root = _clips(exported_rows)
        self.assertEqual(['tr', 'tr'], [clip[0] for clip in row_clips])
        self.assertEqual(
            [XHTML + name for name in ('table', 'tbody', 'tr', 'td', 'td', 'tr', 'td', 'td')],
            [el.tag for el in list(row_root.find(XHTML + 'body').iter())[1:]])
        _re_root, re_row_segs, _ = get_xhtml_segments(exported_rows, 'OEBPS/ch1.xhtml')
        self.assertEqual(['North', 'South', 'East', 'West'], [seg['text'] for seg in re_row_segs])

        # Direct in-memory normalization preserves the XHTML namespace prefix.
        raw_html = _make_epub(_chapter('<OL><Li>Alder</Li><LI>Birch</LI></OL>'),
                              media_type='text/html', toc_label='A')
        html_root, html_segs, _ = get_xhtml_segments(raw_html, 'OEBPS/ch1.xhtml', media_type='text/html')
        html_map, _, _ = map_spine_to_chunks(html_segs, _script_entries(['Alder Birch']), allow_span=True)
        _apply_span_group_wrappers(html_root, html_segs, html_map, set(), _EXCLUDE_METADATA)
        self.assertEqual(
            [XHTML + 'ol', XHTML + 'li', XHTML + 'li'],
            [el.tag for el in list(html_root.find(XHTML + 'body').iter())[1:]])

        # A multi-paragraph item shares a clip while its sibling has its own.
        try:
            exported_nested = self._export_archive(
                '<OL><LI><P>First</P><P>Second</P></LI><LI>Third</LI></OL>',
                ['First Second', 'Third'], media='text/html')
        except ValueError as error:
            self.fail(f'Expected nested mixed-case list to export: {error}')
        _nested_clips, nested_root = _clips(exported_nested)
        self.assertEqual(
            [XHTML + name for name in ('ol', 'li', 'p', 'p', 'li')],
            [el.tag for el in list(nested_root.find(XHTML + 'body').iter())[1:]])
        _re_root, re_nested_segs, _ = get_xhtml_segments(exported_nested, 'OEBPS/ch1.xhtml')
        self.assertEqual(['First', 'Second', 'Third'], [seg['text'] for seg in re_nested_segs])
        _build(exported_nested, ['First Second', 'Third'])

        for body in ('<OL><Li>Alder</Li><LI>Birch</LI></OL>',
                     '<TABLE><TR><TD>North</TD><TD>South</TD></TR></TABLE>'):
            with self.subTest(xml_refused=body):
                with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization.*(table cells|list items)'):
                    self._export(body, ['Alder Birch'] if '<OL>' in body else ['North South'])
        for opening, closing in (('<UL>', '</UL>'),
                                 ('<f:ul xmlns:f="urn:foreign">', '</f:ul>'),
                                 ('<f:ul xmlns:f="http://example.org/">', '</f:ul>')):
            with self.assertRaisesRegex(ValueError, 'cannot be grouped under one wrapper'):
                self._export(opening + '<li>A</li><li>B</li>' + closing, ['A B'])

    def test_html_group_normalization_preserves_xhtml_input_foreign_ns_and_outside_tags(self):
        # Strictly XHTML input must keep custom tag casing intact, including
        # when a caller passes a distinct set equal to _EXCLUDE_METADATA.
        _clips_xml, root_xml = self._export(
            '<ol><li><Custom>Alder</Custom></li><li>Birch</li></ol>', ['Alder Birch'])
        self.assertEqual(
            [XHTML + 'ol', XHTML + 'li', XHTML + 'Custom', XHTML + 'li'],
            [el.tag for el in list(root_xml.find(XHTML + 'body').iter())[1:]])
        raw_copy = _make_epub(_chapter('<ol><li><Custom>Alder</Custom></li><li>Birch</li></ol>'), toc_label='A')
        copy_root, copy_segs, _ = get_xhtml_segments(raw_copy, 'OEBPS/ch1.xhtml')
        copy_map, _, _ = map_spine_to_chunks(copy_segs, _script_entries(['Alder Birch']), allow_span=True)
        _apply_span_group_wrappers(copy_root, copy_segs, copy_map, set(), set(_EXCLUDE_METADATA))
        self.assertEqual(
            [XHTML + 'ol', XHTML + 'li', XHTML + 'Custom', XHTML + 'li'],
            [el.tag for el in list(copy_root.find(XHTML + 'body').iter())[1:]])

        # Foreign SVG and MathML descendants inside an accepted text/html group
        # keep their exact namespace and local names (covering URIs both above
        # and below the XHTML namespace lexicographically).
        svg_ns = '{http://www.w3.org/2000/svg}'
        math_ns = '{http://www.w3.org/1998/Math/MathML}'
        _clips_svg, root_svg = self._export(
            '<OL><Li><svg xmlns="http://www.w3.org/2000/svg"><linearGradient id="g1"/></svg>'
            '<math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mi>x</mi></mrow></math> Alder</Li>'
            '<LI>Birch</LI></OL>', ['x Alder Birch'], media='text/html')
        self.assertEqual(
            [XHTML + 'ol', XHTML + 'li', svg_ns + 'svg', svg_ns + 'linearGradient',
             math_ns + 'math', math_ns + 'mrow', math_ns + 'mi', XHTML + 'li'],
            [el.tag for el in list(root_svg.find(XHTML + 'body').iter())[1:]])

        # In HTML5, xmlns:f is not an XML namespace declaration: <f:table> is an
        # unknown HTML element, and <tr>/<td> outside a real HTML <table> are
        # ignored by the HTML5 tree builder while <p> remains a paragraph.
        for foreign_uri in ('urn:foreign', 'http://example.org/'):
            with self.subTest(foreign_uri=foreign_uri):
                _clips_foreign, root_foreign = self._export(
                    f'<f:table xmlns:f="{foreign_uri}"><TR xmlns="http://www.w3.org/1999/xhtml">'
                    '<TD>North</TD><TD>South</TD></TR>'
                    '<P xmlns="http://www.w3.org/1999/xhtml">Other</P></f:table>',
                    ['NorthSouth', 'Other'], media='text/html')
                self.assertEqual(
                    [XHTML + 'fU00003Atable', XHTML + 'p'],
                    [el.tag for el in list(root_foreign.find(XHTML + 'body').iter())[1:]])

    def test_html_siblings_and_ancestors_round_trip(self):
        group = '<OL><Li>Alder</Li><LI>Birch</LI></OL>'
        for body, tags in (
            (group + '<P>Cedar</P><P>Elm</P>', ['ol', 'p', 'p']),
            (group + '<UL><LI>Cedar</LI><LI>Elm</LI></UL>', ['ol', 'li', 'li']),
            ('<UL><LI><DIV>' + group + '<P>Cedar</P><P>Elm</P></DIV></LI></UL>', ['ol', 'p', 'p']),
        ):
            with self.subTest(body=body):
                chunks = ['Alder Birch', 'Cedar', 'Elm']
                output = self._export_archive(body, chunks, media='text/html')
                clips, root = _clips(output)
                self.assertEqual(tags, [clip[0] for clip in clips])
                self.assertEqual([el.tag.lower() for el in ET.fromstring(_chapter(body)).iter()],
                                 [el.tag for el in root.iter()])
                segments = get_xhtml_segments(output, 'OEBPS/ch1.xhtml')[1]
                self.assertEqual(['Alder', 'Birch', 'Cedar', 'Elm'], [s['text'] for s in segments])
                self.assertEqual(clips, _clips(_build(output, chunks)[0])[0])

    def test_html_last_id_and_first_class_win_before_navigation_and_smil(self):
        # HTML5 duplicate attributes always keep the first occurrence (matching
        # Firefox / WHATWG spec) for id, class, href, and every attribute.
        for attributes, classes in (
            ('ID="nav:grove" id="other"', 'CLASS="Voice" class="other"'),
            ('id="nav:grove" ID="other"', 'class="Voice" CLASS="other"'),
            ('ID="nav:grove"', 'CLASS="Voice"'),
        ):
            with self.subTest(attributes=attributes, classes=classes):
                body = (f'<OL {attributes} {classes}><LI>Alder</LI>'
                        '<LI><A HREF="#nav:grove">Birch</A></LI></OL>')
                raw = _make_epub(_chapter(body), media_type='TEXT/HTML; charset=UTF-8', toc_label='Alder')
                raw = _rewrite(raw, 'OEBPS/nav.xhtml', b'ch1.xhtml"', b'ch1.xhtml#nav%3Agrove"')
                root = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[0]
                target = root.find('.//' + XHTML + 'ol')
                self.assertIsNotNone(target)
                self.assertEqual({'id': 'nav:grove', 'class': 'Voice'}, target.attrib)
                for _ in range(2):
                    raw = _build(raw, ['Alder Birch'])[0]
                    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                        nav = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
                        page = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
                        smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
                    self.assertEqual('ch1.xhtml#nav:grove', unquote(nav.find('.//' + XHTML + 'a').get('href')))
                    self.assertEqual('ch1.xhtml#nav:grove', unquote(smil.find('.//' + SMIL + 'text').get('src')))
                    self.assertEqual({'id': 'nav:grove', 'class': 'Voice'}, page.find('.//' + XHTML + 'ol').attrib)
                    self.assertEqual({'href': '#nav:grove'}, page.find('.//' + XHTML + 'a').attrib)

    def test_html_links_keep_first_destination_and_data_on_reexport(self):
        for attributes in (
            'href="#Vale" HREF="#Rise" data-kind="x" DATA-KIND="y" id="First" ID="Last"',
            'HREF="#Vale" href="#Rise" DATA-KIND="x" data-kind="y" ID="First" id="Last"',
            'Href="#Vale" Data-Kind="x" Id="First"',
        ):
            with self.subTest(attributes=attributes):
                body = (f'<p><a {attributes}>Brook</a></p>'
                        '<p id="Vale">Fern</p><p id="Rise">Grove</p>')
                raw = _make_epub(_chapter(body), media_type='text/html', toc_label='Brook')
                for _ in range(2):
                    raw = _build(raw, ['Brook', 'Fern', 'Grove'])[0]
                    page = _clips(raw)[1]
                    link = page.find('.//' + XHTML + 'a')
                    self.assertEqual({'href': '#Vale', 'data-kind': 'x', 'id': 'First'}, link.attrib)
                    self.assertEqual('Fern', page.find(f".//*[@id='{link.get('href')[1:]}']").text)

    def test_html_mixed_case_id_collisions_match_extraction_and_toc(self):
        # HTML5 keeps the first attribute when names collide case-insensitively.
        cases = (
            ('ID="First" id="Last"', 'First'),
            ('id="First" ID="Last"', 'First'),
            ('ID="Last" id="First"', 'Last'),
            ('id="Last" ID="First"', 'Last'),
            ('ID="" id="Last"', ''),
            ('id="" ID="Last"', ''),
            ('ID="First" id=""', 'First'),
            ('id="First" ID=""', 'First'),
        )
        for attributes, winner in cases:
            for target in ('First', 'Last'):
                with self.subTest(attributes=attributes, target=target):
                    body = f'<p>Alder</p><p {attributes}>Birch</p>'
                    raw = _make_epub(_chapter(body), media_type='text/html', toc_label='Canopy')
                    raw = _rewrite(raw, 'OEBPS/nav.xhtml', b'ch1.xhtml"', f'ch1.xhtml#{target}"'.encode())
                    extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
                    expected = 'Alder\n\nCanopy\n\nBirch' if target == winner else 'Alder\n\nBirch'
                    chunks = ['Alder', 'Canopy Birch'] if target == winner else ['Alder', 'Birch']
                    self.assertEqual(expected, extracted)
                    built = _build(raw, chunks)[0]
                    validate_epub_readaloud(built)
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        page = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
                    paragraphs = page.findall('.//' + XHTML + 'p')
                    if winner:
                        self.assertEqual({'id': winner}, paragraphs[1].attrib)
                    else:
                        self.assertTrue(paragraphs[1].get('id', '').startswith('aa2-p-'))
                    self.assertEqual(expected, extract_epub_text('synthetic.epub', archive_bytes=built))
                    self.assertEqual(['Alder', 'Birch'],
                                     [s['text'] for s in get_xhtml_segments(built, 'OEBPS/ch1.xhtml')[1]])
                    _build(built, chunks)

    def test_html_mixed_case_aria_hidden_collisions_match_extraction_and_load(self):
        def _load_words(archive_bytes):
            with tempfile.NamedTemporaryFile(suffix='.epub', delete=False) as handle:
                handle.write(archive_bytes)
                temp_path = handle.name
            try:
                return load_epub(temp_path).split()
            finally:
                os.unlink(temp_path)

        # HTML5 keeps the first duplicate attribute across all three readers.
        cases = (
            ('ARIA-HIDDEN="false" aria-hidden="true"', ['Alder', 'Quiet', 'Birch'], {'aria-hidden': 'false'}),
            ('ARIA-HIDDEN="true" aria-hidden="false"', ['Alder', 'Birch'], {'aria-hidden': 'true'}),
            ('aria-hidden="false" ARIA-HIDDEN="true"', ['Alder', 'Quiet', 'Birch'], {'aria-hidden': 'false'}),
            ('aria-hidden="true" ARIA-HIDDEN="false"', ['Alder', 'Birch'], {'aria-hidden': 'true'}),
            ('aria-hidden="false" Aria-Hidden="true"', ['Alder', 'Quiet', 'Birch'], {'aria-hidden': 'false'}),
            ('Aria-Hidden="true" aria-hidden="false"', ['Alder', 'Birch'], {'aria-hidden': 'true'}),
            ('ARIA-HIDDEN=" TRUE " aria-hidden="false"', ['Alder', 'Birch'], {'aria-hidden': ' TRUE '}),
            ('ARIA-HIDDEN="false" Aria-Hidden="true" aria-hidden="false"',
             ['Alder', 'Quiet', 'Birch'], {'aria-hidden': 'false'}),
            ('ARIA-HIDDEN="true" aria-hidden="false" ACCESSKEY="x" CLASS="Voice"',
             ['Alder', 'Birch'], {'aria-hidden': 'true', 'accesskey': 'x', 'class': 'Voice'}),
            ('ARIA-HIDDEN="false" aria-hidden="false"',
             ['Alder', 'Quiet', 'Birch'], {'aria-hidden': 'false'}),
        )
        for attributes, expected, expected_attrib in cases:
            with self.subTest(attributes=attributes):
                body = f'<p>Alder</p><p {attributes}>Quiet</p><p>Birch</p>'
                raw = _make_epub(_chapter(body), media_type='text/html', toc_label='Alder')
                self.assertEqual(expected, extract_epub_text('synthetic.epub', archive_bytes=raw).split())
                self.assertEqual(expected, _load_words(raw))
                self.assertEqual(expected, [s['text'] for s in get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[1]])
                built = _build(raw, expected)[0]
                validate_epub_readaloud(built)
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    page = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
                middle = page.findall('.//' + XHTML + 'p')[1]
                observed = {k: v for k, v in middle.attrib.items() if k != 'id'}
                self.assertEqual(expected_attrib, observed)
                self.assertEqual(expected, extract_epub_text('synthetic.epub', archive_bytes=built).split())
                self.assertEqual(expected, _load_words(built))
                self.assertEqual(expected, [s['text'] for s in get_xhtml_segments(built, 'OEBPS/ch1.xhtml')[1]])
                _build(built, expected)

    def test_html_ids_are_reserved_and_checked_before_grouping(self):
        raw = _make_epub(_chapter('<P ID="same">Alder</P><P id="same">Birch</P>'), media_type='text/html')
        with self.assertRaisesRegex(ValueError, 'Duplicate element id in spine document: same'):
            get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        try:
            _, root = self._export(
                '<OL ID="" id="later"><LI>Alder</LI><LI>Birch</LI></OL><P ID="aa2-g-0001">Elm</P>',
                ['Alder Birch', 'Elm'], media='text/html')
        except ValueError as error:
            self.fail(f'The generated ID must avoid existing HTML IDs: {error}')
        ol = root.find('.//' + XHTML + 'ol')
        p = root.find('.//' + XHTML + 'p')
        self.assertIsNotNone(ol)
        self.assertIsNotNone(p)
        self.assertEqual('aa2-g-0002', ol.get('id'))
        self.assertEqual('aa2-g-0001', p.get('id'))
        _, root_earlier = self._export(
            '<OL ID="earlier" id=""><LI>Alder</LI><LI>Birch</LI></OL><P ID="aa2-g-0001">Elm</P>',
            ['Alder Birch', 'Elm'], media='text/html')
        ol_earlier = root_earlier.find('.//' + XHTML + 'ol')
        self.assertIsNotNone(ol_earlier)
        self.assertEqual('earlier', ol_earlier.get('id'))

    def test_html_table_attributes_preserve_reading_order(self):
        body = ('<TABLE SUMMARY="Schedule"><TR VALIGN="top"><TD COLSPAN="2">North</TD><TD>South</TD></TR>'
                '<TR ARIA-HIDDEN="true"><TD>Quiet</TD><TD>Secret</TD></TR>'
                '<TR HIDDEN=""><TD>Unseen</TD></TR></TABLE>')
        raw = _make_epub(_chapter(body), media_type='text/html', toc_label='North')
        segments = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[1]
        self.assertEqual(['North', 'South'], [s['text'] for s in segments])
        aligned = _build(raw, ['North South'], qwen=True)[0]
        segments = get_xhtml_segments(aligned, 'OEBPS/ch1.xhtml')[1]
        self.assertEqual(['North', 'South'], [s['text'] for s in segments])
        for _ in range(2):
            self.assertEqual(['North', 'South'], extract_epub_text('synthetic.epub', archive_bytes=raw).split())
            segments = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[1]
            self.assertEqual(['North', 'South'], [s['text'] for s in segments])
            raw = _build(raw, ['North South'])[0]
            clips, root = _clips(raw)
            self.assertEqual([('tr', 'North South', '00:00:00.000', '00:00:00.550')], clips)
            table = root.find('.//' + XHTML + 'table')
            self.assertEqual({'summary': 'Schedule'}, table.attrib)
            tbody = table[0]
            self.assertEqual(XHTML + 'tbody', tbody.tag)
            self.assertEqual({'colspan': '2'}, tbody[0][0].attrib)
            self.assertEqual('top', tbody[0].get('valign'))
            self.assertEqual({'aria-hidden': 'true'}, tbody[1].attrib)
            self.assertEqual({'hidden': ''}, tbody[2].attrib)

    def test_html_qualified_attributes_and_foreign_names(self):
        # Under HTML5, SVG and MathML get their real namespaces with
        # spec-adjusted camelCase names (viewBox, linearGradient), while
        # prefixed HTML names and attributes are ASCII-lowercased.
        body = ('<P xmlns:f="urn:foreign" xmlns:h="http://www.w3.org/1999/xhtml" '
                'ID="Real" h:id="Qualified" f:MixedCase="Value" f:hidden="Yes">Alder'
                '<svg viewBox="0 0 1 1"><linearGradient/></svg>'
                '<math><mrow MixedCase="Keep"/></math>'
                '<f:MixedCase UpperAttr="Keep" f:hidden="Yes"/></P>')
        try:
            clips, root = self._export(body, ['Alder'], media='text/html')
        except ValueError as error:
            self.fail(f'Qualified attributes must survive serialization: {error}')
        self.assertEqual('p', clips[0][0])
        result = root.find('.//' + XHTML + 'p')
        self.assertEqual('Real', result.get('id'))
        self.assertEqual('Qualified', result.get(XHTML + 'id'))
        self.assertEqual('Value', result.get('{urn:foreign}mixedcase'))
        self.assertEqual('Yes', result.get('{urn:foreign}hidden'))
        svg = result.find('{http://www.w3.org/2000/svg}svg')
        self.assertIsNotNone(svg)
        self.assertEqual({'viewBox': '0 0 1 1'}, svg.attrib)
        self.assertIsNotNone(svg.find('{http://www.w3.org/2000/svg}linearGradient'))
        math = result.find('{http://www.w3.org/1998/Math/MathML}math')
        self.assertIsNotNone(math)

    def test_only_html_media_folds_names(self):
        body = '<p ID="Upper" id="Lower" CLASS="Voice" ARIA-HIDDEN="true"><Custom>Alder</Custom></p>'
        for media in ('application/xhtml+xml', 'text/plain'):
            with self.subTest(media=media):
                raw = _make_epub(_chapter(body), media_type=media)
                root = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml', media_type=media)[0]
                self.assertEqual(ET.fromstring(body).attrib, root.find('.//' + XHTML + 'p').attrib)
                self.assertIsNotNone(root.find('.//' + XHTML + 'Custom'))
        # Non-XHTML HTML media types (application/other-html) also parse as HTML5.
        raw = _make_epub(_chapter('<p HIDDEN="yes">Alder</p>'), media_type='application/other-html')
        root, segments, _ = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml', media_type='application/other-html')
        self.assertEqual({'hidden': 'yes'}, root.find('.//' + XHTML + 'p').attrib)
        self.assertEqual([], segments)

    def test_html_case_folding_is_ascii_only(self):
        # HTML name folding applies only to ASCII A-Z, so Kelvin sign and
        # Turkish dotted/dotless I stay distinct and never collapse or decompose.
        for extra, expected_extra in (('', {}), (' CLASS="Voice"', {'class': 'Voice'})):
            with self.subTest(extra=extra):
                body = f'<p data-Kind="one" data-kind="two" data-İ="three" data-ı="four"{extra}>Alder</p>'
                expected_attrs = {'data-Kind': 'one', 'data-kind': 'two',
                                  'data-İ': 'three', 'data-ı': 'four', **expected_extra}
                raw = _make_epub(_chapter(body), media_type='text/html', toc_label='Alder')
                root, segments, _ = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(['Alder'], [segment['text'] for segment in segments])
                self.assertEqual(expected_attrs, root.find('.//' + XHTML + 'p').attrib)
                built = _build(raw, ['Alder'])[0]
                validate_epub_readaloud(built)
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    page = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
                observed = {k: v for k, v in page.find('.//' + XHTML + 'p').attrib.items() if k != 'id'}
                self.assertEqual(expected_attrs, observed)
                _build(built, ['Alder'])

        # HTML5 tag names must start with ASCII [A-Za-z], so a custom tag like
        # <x-Key> tests ASCII-only folding on non-ASCII tag characters.
        for tag, attr_prefix in (('x-Key', 'data-'), ('X-KEY', 'DATA-')):
            with self.subTest(tag=tag):
                body = (f'<p><{tag} {attr_prefix}Key="Unicode" {attr_prefix}key="ASCII" '
                        f'{attr_prefix}İ="Dotted" {attr_prefix}ı="Dotless">Alder</{tag}></p>')
                raw = _make_epub(_chapter(body), media_type='text/html')
                root, segments, _ = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(['Alder'], [segment['text'] for segment in segments])
                child = root.find('.//' + XHTML + 'p')[0]
                self.assertEqual(XHTML + 'x-Key', child.tag)
                self.assertEqual({'data-Key': 'Unicode', 'data-key': 'ASCII',
                                  'data-İ': 'Dotted', 'data-ı': 'Dotless'}, child.attrib)

    def test_group_target_honors_html_case_on_an_in_memory_tree(self):
        root = ET.fromstring(_chapter('<OL id="grove"><li>Alder</li><li>Birch</li></OL>'))
        items = root.findall('.//' + XHTML + 'li')
        segments = [dict(element=item, text=item.text, fragment=None) for item in items]
        mapping, _, _ = map_spine_to_chunks(segments, _script_entries(['Alder Birch']), allow_span=True)
        with self.assertRaisesRegex(ValueError, 'cannot hold a wrapper'):
            _apply_span_group_wrappers(root, segments, mapping, set())
        try:
            rows = _apply_span_group_wrappers(root, segments, mapping, set(), _EXCLUDE_METADATA)
        except ValueError as error:
            self.fail(f'HTML grouping must recognize the uppercase list: {error}')
        self.assertEqual(['grove'], [row['fragment'] for row in rows])

    def test_html_grouping_never_rewrites_the_table(self):
        writes = []

        class TrackedElement(ET.Element):
            def __setattr__(self, name, value):
                if name in ('tag', 'attrib'):
                    writes.append((name, value))
                super().__setattr__(name, value)

        body = ('<table xmlns:f="urn:foreign" f:MixedCase="City">'
                + '<TR><td class="City">North</td><TD>South</TD></TR>' * 8 + '</table>')
        raw = _make_epub(_chapter(body), media_type='text/html')
        parser = ET.XMLParser(target=ET.TreeBuilder(element_factory=TrackedElement))
        root = ET.fromstring(_chapter(body), parser)
        import epub_html5
        with patch.object(epub_html5, 'SELECTOLAX_AVAILABLE', False), \
                patch('epub_readaloud.parse_epub_xhtml_chapter', return_value=root):
            _, segments, _ = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        self.assertEqual([('tag', XHTML + name) for name in ('tr', 'td') * 8], writes)
        mapping, _, _ = map_spine_to_chunks(segments, _script_entries(['North South'] * 8), allow_span=True)
        writes.clear()
        rows = _apply_span_group_wrappers(root, segments, mapping, set(), _EXCLUDE_METADATA)
        self.assertEqual(8, len(rows))
        self.assertEqual([], writes)

    def test_mismatch_names_the_audio_chunk_and_only_relevant_structures(self):
        table = ' Split the chunk between table cells.'
        items = ' Split the chunk between list items.'
        for markup, suffix in (
                (None, ''),
                ('<p>A</p>', ''),
                ('<td>A</td>', table),
                ('<li>A</li>', items),
                ('<li><table><tr><td>A</td></tr></table></li>', table + items),
                ('<ul xmlns="">A</ul>', ''),
                ('<table xmlns="urn:foreign">A</table>', '')):
            with self.subTest(markup=markup):
                segments = _spine('First', 'Second', 'Third', 'A')
                if markup is not None:
                    segments[-1]['element'] = ET.fromstring(_chapter(markup)).find(XHTML + 'body')[0]
                entries = _script_entries(['First', 'Second', 'Third', 'Wrong'])
                with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization') as caught:
                    map_spine_to_chunks(segments, entries, allow_span=True)
                message = str(caught.exception)
                self.assertTrue(message.endswith('at audio chunk 4 in book order)' + suffix), message)

    def test_combined_row_preserves_chunk_range_text_and_reserved_fragment(self):
        raw = _make_epub(_chapter('<p>Intro</p><ul><li>A</li><li>B C</li></ul>'), toc_label='Intro')
        root, segments, _ = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        entries = _script_entries(['Intro', 'A B', 'C'])
        mapping, _, _ = map_spine_to_chunks(segments, entries, allow_span=True)
        assigned = set()
        rows = _apply_span_group_wrappers(root, segments, mapping, assigned)
        self.assertEqual([mapping[0], {
            'fragment': 'aa2-g-0001', 'text': 'A B C', 'segment_index': 1,
            'chunk_indexes': [1, 2], 'span_group': 1,
            'start_frame': entries[1]['start_frame'], 'end_frame': entries[2]['end_frame'],
        }], rows)
        self.assertEqual({'aa2-g-0001'}, assigned)
        self.assertEqual(rows[1]['fragment'], root.find('.//' + XHTML + 'ul').get('id'))

    def test_mismatched_audio_still_refuses_before_grouping(self):
        with self.assertRaisesRegex(ValueError, 'spans multiple spine segments.*list items'):
            self._export('<ul><li>A</li><li>B</li></ul>', ['A Wrong'])

    def test_qwen_keeps_individual_item_times(self):
        clips, _ = self._export('<ul><li>A</li><li>B</li></ul>', ['A B'], qwen=True)
        self.assertEqual([('li', 'A', '00:00:00.000', '00:00:00.250'),
                          ('li', 'B', '00:00:00.250', '00:00:00.500')], clips)


class SpanMappingTests(unittest.TestCase):
    def test_span_still_refused_without_opt_in(self):
        with self.assertRaisesRegex(ValueError, "spans multiple spine segments"):
            map_spine_to_chunks(_spine("Chapter 3: River Survey (2)", "The test began at dawn."),
                                SPANNING)

    def test_span_group_rows_carry_word_windows(self):
        mapping, cursor, _consumed = map_spine_to_chunks(
            _spine("Chapter 3: River Survey (2)", "The test began at dawn."),
            SPANNING, allow_span=True, require_full_coverage=True)
        self.assertEqual(1, cursor)
        self.assertEqual([0, 1], [row["segment_index"] for row in mapping])
        self.assertEqual([(0, 5), (5, 10)], [row["span_words"] for row in mapping])
        self.assertEqual({0}, {row["span_group"] for row in mapping})
        self.assertEqual([(0, 96000)] * 2, [(r["start_frame"], r["end_frame"]) for r in mapping])

    def test_span_group_spanning_a_later_chunk_boundary(self):
        # Heading + first half of a paragraph in chunk 0, rest in chunk 1.
        entries = [{"index": 0, "prepared_text": "Title. Alpha beta", "start_frame": 0,
                    "end_frame": 1000, "sample_rate": 1000},
                   {"index": 1, "prepared_text": "gamma delta.", "start_frame": 1000,
                    "end_frame": 2000, "sample_rate": 1000}]
        mapping, cursor, _consumed = map_spine_to_chunks(_spine("Title", "Alpha beta gamma delta."),
                                                         entries, allow_span=True)
        self.assertEqual(2, cursor)
        self.assertEqual([[0, 1], [0, 1]], [row["chunk_indexes"] for row in mapping])
        self.assertEqual([(0, 1), (1, 5)], [row["span_words"] for row in mapping])

    def test_changed_word_inside_group_still_refuses(self):
        with self.assertRaises(ValueError):
            map_spine_to_chunks(_spine("Chapter 3: River Survey (2)", "The test began at dusk."),
                                SPANNING, allow_span=True)

    def test_group_that_never_reaches_a_chunk_boundary_refuses(self):
        # The chunk continues past the last block of this spine document.
        with self.assertRaisesRegex(ValueError, "spans multiple spine segments"):
            map_spine_to_chunks(_spine("Chapter 3: River Survey (2)", "The test began"),
                                SPANNING, allow_span=True)


class SpanBuildTests(unittest.TestCase):
    def test_cpu_mode_highlights_group_as_one_block(self):
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(BODY), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=SPANNING)
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            document = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        wrappers = [div for div in document.iter(XHTML + "div") if div.get("id", "").startswith("aa2-g-")]
        self.assertEqual(1, len(wrappers))
        self.assertEqual(["h2", "p"], [child.tag.split("}")[1] for child in wrappers[0]])
        clips = _par_clips(smil)
        self.assertEqual(1, len(clips))
        self.assertTrue(clips[0][0].endswith("#" + wrappers[0].get("id")), clips)

    def _cpu_wrappers(self, body, entries=SPANNING):
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(body), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=entries)
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            document = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        wrappers = [div for div in document.iter(XHTML + "div") if div.get("id", "").startswith("aa2-g-")]
        self.document = document
        return wrappers, _par_clips(smil)

    def test_cpu_mode_groups_heading_nested_in_its_own_container(self):
        # Reported layout shape (#1844): the heading sits in a wrapper of
        # its own, so heading and paragraph are cousins, not siblings.
        for wrap in ("header", "div"):
            with self.subTest(wrap=wrap):
                body = (f'<{wrap} class="t"><h2>Chapter 3: River Survey (2)</h2></{wrap}>'
                        '<p>The test began at dawn.</p>')
                wrappers, clips = self._cpu_wrappers(body)
                self.assertEqual(1, len(wrappers))
                self.assertEqual([wrap, "p"], [child.tag.split("}")[1] for child in wrappers[0]])
                self.assertEqual(1, len(clips))
                self.assertTrue(clips[0][0].endswith("#" + wrappers[0].get("id")), clips)

    def test_cpu_mode_splits_a_container_holding_the_whole_chapter(self):
        # Common web-novel layout: the heading, then one div holding every
        # paragraph. The chunk is heading + first paragraph, so the div is
        # split: its copy keeps the class but not the id.
        body = ('<h2>Chapter 3: River Survey (2)</h2>'
                '<div class="text" id="body-text"><p>The test began at dawn.</p>'
                '<p>Then it rained.</p><p>Nobody minded.</p></div>')
        entries = [dict(SPANNING[0]),
                   {"index": 1, "prepared_text": "Then it rained.",
                    "start_frame": 96000, "end_frame": 120000, "sample_rate": 24000},
                   {"index": 2, "prepared_text": "Nobody minded.",
                    "start_frame": 120000, "end_frame": 144000, "sample_rate": 24000}]
        wrappers, clips = self._cpu_wrappers(body, entries)
        self.assertEqual(1, len(wrappers))
        heading, copy = list(wrappers[0])
        self.assertEqual(["h2", "div"], [heading.tag.split("}")[1], copy.tag.split("}")[1]])
        self.assertEqual("text", copy.get("class"))
        self.assertIsNone(copy.get("id"))
        self.assertEqual(["The test began at dawn."], [p.text for p in copy])
        rest = [div for div in self.document.iter(XHTML + "div") if div.get("id") == "body-text"]
        self.assertEqual(["Then it rained.", "Nobody minded."], [p.text for p in rest[0]])
        self.assertEqual(3, len(clips), clips)
        self.assertTrue(clips[0][0].endswith("#" + wrappers[0].get("id")), clips)

    def test_cpu_mode_splits_a_container_whose_last_block_opens_the_chunk(self):
        # The heading ends a div that also holds the previous chunk's text.
        body = ('<div><p>Before it all.</p><h2>Chapter 3: River Survey (2)</h2></div>'
                '<p>The test began at dawn.</p>')
        entries = [{"index": 0, "prepared_text": "Before it all.", "start_frame": 0,
                    "end_frame": 24000, "sample_rate": 24000},
                   dict(SPANNING[0], index=1, start_frame=24000, end_frame=120000)]
        wrappers, clips = self._cpu_wrappers(body, entries)
        self.assertEqual(["div", "p"], [child.tag.split("}")[1] for child in wrappers[0]])
        self.assertEqual(["h2"], [child.tag.split("}")[1] for child in wrappers[0][0]])
        self.assertEqual(2, len(clips), clips)

    def test_cpu_mode_refusal_names_the_rule_and_the_tag_outline(self):
        # The heading is nested one level deeper inside a div that also holds
        # the previous chunk's text: no split applies, so it still refuses,
        # and the message gives the layout without any book text beyond the
        # first block it already names.
        body = ('<div class="chapter"><p>Before it all.</p>'
                '<div class="title"><h2>Chapter 3: River Survey (2)</h2></div></div>'
                '<p>The test began at dawn.</p>')
        entries = [{"index": 0, "prepared_text": "Before it all.", "start_frame": 0,
                    "end_frame": 24000, "sample_rate": 24000},
                   dict(SPANNING[0], index=1, start_frame=24000, end_frame=120000)]
        with self.assertRaises(ValueError) as caught:
            self._cpu_wrappers(body, entries)
        message = str(caught.exception)
        self.assertIn("a wrapper would also take text from outside this chunk", message)
        self.assertIn("Layout inside body: div.chapter > h2 (holds 2 text blocks, 1 in this chunk) + p",
                      message)
        self.assertNotIn("Before it all", message)
        self.assertNotIn("The test began", message)
        # The foreign block is named by its tag, so the next report pinpoints it.
        self.assertIn("outside this chunk (p)", message)

    def test_cpu_mode_wraps_unspoken_dividers_inside_the_chunk(self):
        # Reported layout (#1844), synthetic text: narration paragraphs, a
        # status box (title + paragraph) and a divider with no spoken words,
        # all in one chunk inside the chapter container. The divider never
        # maps to a chunk, so it is not another chunk's text.
        for divider in ("* * *", "———", "◇◇◇"):
            with self.subTest(divider=divider):
                body = ('<div class="novel-content">'
                        '<p class="narration">Alpha one.</p>'
                        f'<p class="separator">{divider}</p>'
                        '<div class="blue-box"><div class="blue-title">Status</div>'
                        '<p>Level two.</p></div>'
                        '<p class="narration">Beta three.</p>'
                        '<p class="narration">Gamma four.</p></div>')
                entries = [{"index": 0,
                            "prepared_text": "Alpha one. Status. Level two. Beta three.",
                            "start_frame": 0, "end_frame": 96000, "sample_rate": 24000},
                           {"index": 1, "prepared_text": "Gamma four.", "start_frame": 96000,
                            "end_frame": 120000, "sample_rate": 24000}]
                wrappers, clips = self._cpu_wrappers(body, entries)
                self.assertEqual(1, len(wrappers))
                self.assertEqual(["p", "p", "div", "p"],
                                 [child.tag.split("}")[1] for child in wrappers[0]])
                self.assertEqual(divider, wrappers[0][1].text)
                self.assertEqual(2, len(clips), clips)
                self.assertTrue(clips[0][0].endswith("#" + wrappers[0].get("id")), clips)

    def test_cpu_mode_targets_complete_list(self):
        body = '<ul><li>Chapter 3: River Survey (2)</li><li>The test began at dawn.</li></ul>'
        wrappers, clips = self._cpu_wrappers(body)
        self.assertEqual([], wrappers)
        target = self.document.find(XHTML + "body/" + XHTML + "ul")
        self.assertEqual([("ch1.xhtml#" + target.get("id"), "00:00:00.000", "00:00:04.000")], clips)

    def test_qwen_mode_times_each_block_from_its_own_tokens(self):
        words = ["Chapter", "3", "River", "Survey", "2", "The", "test", "began", "at", "dawn"]
        tokens = [{"text": w, "start_time": i * 0.4, "end_time": (i + 1) * 0.4}
                  for i, w in enumerate(words)]
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(BODY), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=SPANNING,
            aligned_rows=[{"tokens": tokens}])
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        clips = _par_clips(smil)
        self.assertEqual(2, len(clips), clips)
        # Heading ends at token 5 (2.0 s); paragraph starts there.
        self.assertNotEqual(clips[0][0], clips[1][0])
        self.assertEqual(clips[0][2], clips[1][1], clips)

    def test_qwen_mode_book_and_script_apostrophe_styles_may_differ(self):
        # EPUB uses a curly apostrophe, the script an ASCII one; the aligner
        # keeps the ASCII one. Both blocks still time from their tokens.
        body = '<h2>Chapter 3</h2><p>It was one’s turn.</p>'
        entries = [{"index": 0, "prepared_text": "Chapter 3. It was one's turn.",
                    "start_frame": 0, "end_frame": 72000, "sample_rate": 24000}]
        words = ["Chapter", "3", "It", "was", "one's", "turn"]
        tokens = [{"text": w, "start_time": i * 0.5, "end_time": (i + 1) * 0.5}
                  for i, w in enumerate(words)]
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(body), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=entries,
            aligned_rows=[{"tokens": tokens}])
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        clips = _par_clips(smil)
        self.assertEqual(2, len(clips), clips)
        self.assertEqual(clips[0][2], clips[1][1], clips)

    def test_qwen_mode_underscore_word_keeps_block_windows(self):
        # The aligner drops "_" ("Lv_3" -> "Lv3"); if the block windows
        # counted it, the heading would claim the paragraph's first token.
        body = '<h2>Skill Lv_3</h2><p>The test began.</p>'
        entries = [{"index": 0, "prepared_text": "Skill Lv_3. The test began.",
                    "start_frame": 0, "end_frame": 72000, "sample_rate": 24000}]
        words = ["Skill", "Lv3", "The", "test", "began"]
        tokens = [{"text": w, "start_time": i * 0.5, "end_time": (i + 1) * 0.5}
                  for i, w in enumerate(words)]
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(body), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=entries,
            aligned_rows=[{"tokens": tokens}])
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        clips = _par_clips(smil)
        self.assertEqual(2, len(clips), clips)
        # Heading is tokens 0-1 (ends 1.0 s); paragraph starts there.
        self.assertEqual(clips[0][2], clips[1][1], clips)
        self.assertNotEqual(clips[0][1], clips[1][1], clips)


if __name__ == "__main__":
    unittest.main()
