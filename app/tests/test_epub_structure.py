"""Synthetic EPUB navigation, chapter text and exported timing agree."""
import importlib.util
import io
import re
import unittest
import warnings
import zipfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import alexandria_alignment as alignment
from epub_package import _get_epub3_toc_entries
from epub_readaloud import (_read_archive_member_bounded, get_epub_language_from_path,
                            get_spine_documents, get_xhtml_segments, validate_epub_readaloud)
from routers.script import extract_epub_text
from tests.test_epub_head_metadata import _export, _make_epub_to, _report_rows
from tests.test_epub_hidden_attribute import _load_bytes, make_epub
from tests.test_epub_navigation_document import navigation_epub
from tests.test_epub_readaloud import _put_member
from tests.test_epub_readaloud_multibody import XHTML_NS as X
from tests.test_epub_readaloud_title_prefix import _build, _clips, get_export_book
from tests.test_epub_readaloud_uri import make_epub2, make_epub3
from tests.test_support import keep_html5_helper

setUpModule = keep_html5_helper  # hundreds of books


def _load_fuzz_common():
    """Load tools/fuzz/_common.py without leaving it on sys.path."""
    path = Path(__file__).resolve().parents[2] / 'tools' / 'fuzz' / '_common.py'
    spec = importlib.util.spec_from_file_location('epub_structure_fuzz_common', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_aligned_text(raw):
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / 'book.epub'
        source.write_bytes(raw)
        return alignment.load_epub(str(source))


class EpubStructureTests(unittest.TestCase):
    def _check_spine_flow(self, body, paragraphs, media='application/xhtml+xml'):
        raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', paragraphs[0].split()[0])])
        text = extract_epub_text('test.epub', archive_bytes=raw)
        self.assertEqual(paragraphs, [' '.join(p.split()) for p in text.strip().split('\n\n')])
        expected = ' '.join(text.split())
        self.assertEqual(expected, ' '.join(_load_aligned_text(raw).split()))
        _, segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        self.assertEqual(expected, ' '.join(full.split()))
        self.assertEqual(len(paragraphs), len(segments))
        chapters = []
        for aligned in (False, True):
            with self.subTest(aligned=aligned):
                rows, chapter = _clips(_build(raw, paragraphs, qwen=aligned)[0])
                self.assertEqual(len(paragraphs), len(rows))
                self.assertTrue(all(start < end for _, _, start, end in rows))
                chapters.append(chapter)
        return chapters

    def test_html_flow_names_follow_import_case_rules(self):
        for body, paragraphs, tag in (
                ('<p>A <SCRIPT>secret</SCRIPT>B.</p>', ['A B.'], 'SCRIPT'),
                ('<p>A <STYLE>secret</STYLE>B.</p>', ['A B.'], 'STYLE'),
                ('<p>Line one<BR/>Line two.</p>', ['Line one Line two.'], 'BR'),
                ('<p><RUBY>Base<RT>read</RT></RUBY> end.</p>', ['Base end.'], 'RT'),
                ('<DIV><P>First.</P><P>Second.</P></DIV>', ['First.', 'Second.'], 'DIV')):
            with self.subTest(body=body):
                for chapter in self._check_spine_flow(body, paragraphs, 'text/html'):
                    self.assertIsNotNone(chapter.find('.//{*}' + tag.lower()))

    def test_html_block_case_keeps_clip_targets_and_refusals(self):
        for body, chunks, counts in (
                ('<HEAD><TITLE>T</TITLE></HEAD><p>Para.</p>', ['Para.'], (1, 1)),
                ('<BLOCKQUOTE><P>One.</P><P>Two.</P></BLOCKQUOTE>', ['One. Two.'], (1, 2)),
                ('<DIV>Loose text.<P>Para.</P></DIV>', ['Loose text.', 'Para.'], (2, 2)),
                ('<DIV><P>One.</P><P>Two.</P></DIV><P>Three.</P>', ['One. Two.', 'Three.'], (2, 3)),
                ('<SECTION><P>Zero.</P><P>One.</P><P>Two.</P></SECTION>', ['Zero.', 'One. Two.'], (2, 3)),
                ('<DIV><P>Zero.</P><P>One.</P></DIV><P>Two.</P>', ['Zero.', 'One. Two.'], (2, 3)),
                ('<DIV><SPAN><P>Inner.</P></SPAN>Loose.</DIV>', ['Inner.', 'Loose.'],
                 (1, 'Sentence spans are unsupported inside a coarsened container')),
                ('<FIGURE><FIGCAPTION><P>One.</P></FIGCAPTION><P>Two.</P></FIGURE>', ['One. Two.'],
                 ('a block is a list item or table part', 2))):
            lower = re.sub(r'</?[A-Z]+>', lambda match: match.group().lower(), body)
            for aligned, expected in zip((False, True), counts, strict=True):
                with self.subTest(body=body, aligned=aligned):
                    clips = []
                    for markup in (lower, body):
                        raw = make_epub(markup, media_type='text/html', toc_links=[('ch1.xhtml', 'Zq')])
                        if isinstance(expected, str):
                            with self.assertRaisesRegex(ValueError, expected):
                                _build(raw, chunks, qwen=aligned)
                            continue
                        rows, _ = _clips(_build(raw, chunks, qwen=aligned)[0])
                        self.assertEqual(expected, len(rows))
                        clips.append([(tag.lower(), text, start, end) for tag, text, start, end in rows])
                    if clips:
                        self.assertEqual(clips[0], clips[1])

    def test_html_body_case_targets_paragraphs_without_metadata(self):
        chunks = ['Para one.', 'Para two.']
        for body in ('body', 'BODY'):
            doc = (f'<html xmlns="{X}"><head><title>T</title></head>'
                   f'<{body}><P>Para one.</P><P>Para two.</P></{body}></html>')
            raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Zq')])
            for aligned in (False, True):
                with self.subTest(body=body, aligned=aligned):
                    rows, _ = _clips(_build(raw, chunks, qwen=aligned)[0])
                    self.assertEqual([('p', chunk) for chunk in chunks], [row[:2] for row in rows])

    def test_html_head_case_keeps_nested_body_targets_without_metadata(self):
        raw = navigation_epub(chapter_media_type='text/html')
        for content in ('<body><p>Para one.</p><p>Para two.</p></body>',
                        '<BODY/><body>Para one.<P>Para two.</P></body>'):
            # Only a literal body inside head can supply the chapter. Its loose lead needs a target too.
            for aligned in (False, True):
                with self.subTest(content=content, aligned=aligned):
                    targets = []
                    for head in ('head', 'HEAD'):
                        doc = f'<html xmlns="{X}"><{head}><title>Metadata</title>{content}</{head}></html>'
                        book = _put_member(raw, 'one.xhtml', doc.encode())
                        chunks = extract_epub_text('test.epub', archive_bytes=book).split('\n\n')
                        self.assertEqual(['A Cold Morning', 'Para one.', 'Para two.', 'The Bridge', 'Story ends.'],
                                         chunks)
                        built, _ = _build(book, chunks, qwen=aligned)
                        first, _ = _clips(built, 'one.smil', 'one.xhtml')
                        second, _ = _clips(built, 'two.smil', 'two.xhtml')
                        self.assertEqual([('p', 'Para one.'), ('p', 'Para two.')],
                                         [(tag.lower(), text) for tag, text, _, _ in first])
                        self.assertEqual([('p', 'Story ends.')], [row[:2] for row in second])
                        targets.append((first, second))
                    self.assertEqual(targets[0], targets[1])

    def test_html_two_bodies_in_head_exports_both_in_html_and_refuses_in_xhtml(self):
        # #3581: text/html narrates every visible body inside head in document order,
        # while application/xhtml+xml still maps only the first head-nested body.
        for head in ('head', 'HEAD', 'Head'):
            doc = (f'<html xmlns="{X}"><{head}><title>T</title><body><p>Para one.</p></body>'
                   f'<body><p>Para two.</p></body></{head}></html>')
            raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Zq')])
            chunks = extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
            self.assertEqual(['Zq', 'Para one.', 'Para two.'], chunks)
            for aligned in (False, True):
                with self.subTest(head=head, aligned=aligned):
                    built, _ = _build(raw, chunks[1:], qwen=aligned)
                    rows, _ = _clips(built)
                    self.assertEqual([('p', 'Para one.'), ('p', 'Para two.')],
                                     [(tag.lower(), text) for tag, text, _, _ in rows])
        xhtml_doc = (f'<html xmlns="{X}"><head><title>T</title><body><p>Para one.</p></body>'
                     '<body><p>Para two.</p></body></head></html>')
        xhtml_raw = make_epub('', media_type='application/xhtml+xml', raw_document=xhtml_doc,
                              toc_links=[('ch1.xhtml', 'Zq')])
        for aligned in (False, True):
            with self.subTest(media='xhtml', aligned=aligned):
                with self.assertRaisesRegex(ValueError, (
                        r'Script entries outside spine coverage .*mapped of 2.*'
                        r"audio chunk 2 in book order: 'Para two\.'\.$")):
                    _build(xhtml_raw, ['Para one.', 'Para two.'], qwen=aligned)
                # The name is a hint, not the whole entry (#3313).
                with self.assertRaisesRegex(ValueError, "audio chunk 3 in book order: '(word ){16}'\\.$"):
                    _build(make_epub('<p>Para one.</p><p>Para two.</p>', toc_links=[('ch1.xhtml', 'Zq')]),
                           ['Para one.', 'Para two.', 'word ' * 20], qwen=aligned)

    def test_html_block_inside_body_head_refuses_missing_text(self):
        # Under HTML5 (selectolax), <head> inside <body> is ignored so <p>Meta.</p>
        # is a real visible paragraph in all three readers and exports cleanly.
        # Without selectolax, the legacy XML path still treats <head> as metadata
        # and refuses.
        for head in ('head', 'HEAD', 'Head'):
            meta = f'<{head}><p>Meta.</p></{head}>'
            for block, text in ((f'<h1>{meta}<div>Text.</div></h1>', 'Text.'),
                                (f'<blockquote>{meta}<span>Q.</span></blockquote>', 'Q.')):
                raw = make_epub(block + '<p>Para.</p>', media_type='text/html', toc_links=[('ch1.xhtml', 'Zq')])
                chunks = extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
                self.assertEqual(['Zq', 'Meta.', text, 'Para.'], chunks)
                for aligned in (False, True):
                    with self.subTest(block=block, aligned=aligned):
                        _build(raw, chunks[1:], qwen=aligned)
                        with patch('epub_html5._Helper', side_effect=ImportError('selectolax is not installed')):
                            with self.assertRaisesRegex(ValueError, "No unambiguous synchronization .*spoken 'meta'"):
                                _build(raw, chunks[1:], qwen=aligned)

    def test_empty_block_in_head_preserves_heading_target_by_media_type(self):
        for head in ('head', 'HEAD', 'Head'):
            body = f'<h1><{head}><p/></{head}><div>Text.</div></h1><p>Para.</p>'
            for media in ('text/html', 'application/xhtml+xml'):
                raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Zq')])
                # In HTML5, <head> inside <body> is ignored so <p/> and <div>
                # are real children of <h1> (target is 'div'); in XHTML, only
                # lowercase <head> is metadata (target is 'h1').
                target = 'h1' if media == 'application/xhtml+xml' and head == 'head' else 'div'
                for aligned in (False, True):
                    with self.subTest(head=head, media=media, aligned=aligned):
                        rows, _ = _clips(_build(raw, ['Text.', 'Para.'], qwen=aligned)[0])
                        self.assertEqual([(target, 'Text.'), ('p', 'Para.')], [row[:2] for row in rows])

    def test_html_loose_text_before_either_body_case_exports_in_both_modes(self):
        for body in ('body', 'BODY'):
            doc = (f'<html xmlns="{X}"><head><title>T</title></head>Loose.'
                   f'<{body}><p>Para.</p></{body}></html>')
            raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Zq')])
            self.assertEqual('Zq\n\nLoose.\n\nPara.', extract_epub_text('test.epub', archive_bytes=raw))
            for aligned in (False, True):
                with self.subTest(body=body, aligned=aligned):
                    built, _ = _build(raw, ['Loose.', 'Para.'], qwen=aligned)
                    rows, _ = _clips(built)
                    # HTML5 moves Loose. into <body> before <p>Para.</p>, so both
                    # modes target each sentence cleanly without coarsening to <html>.
                    self.assertEqual(['Loose.', 'Para.'], [text for _, text, _, _ in rows])

    def test_html_ruby_fallback_label_uses_base_instead_of_spoken_reading(self):
        raw = make_epub('<p><RUBY>山<RT>やま</RT></RUBY> path.</p>', media_type='text/html',
                        toc_links=[('gone.xhtml', 'Lost')])
        text = extract_epub_text('test.epub', archive_bytes=raw)
        self.assertEqual('やま path.', text)
        for aligned in (False, True):
            with self.subTest(aligned=aligned):
                nav = self._export_nav(raw, text, aligned, 'OEBPS/nav.xhtml')
                self.assertEqual('山 path.', nav.findtext('.//{*}a'))

    def test_html_svg_cdata_is_visible_literal_text(self):
        for tag in ('svg', 'SVG'):
            for label in ('A', 'A & B < C'):
                with self.subTest(tag=tag, label=label):
                    body = f'<p>See <{tag}><text><![CDATA[{label}]]></text><text>B</text></{tag}>.</p>'
                    for chapter in self._check_spine_flow(body, [f'See {label} B.'], 'text/html'):
                        self.assertEqual(label, chapter.findtext('.//{*}text'))

    def test_html_svg_cdata_keeps_a_joined_navigation_title(self):
        body = '<p>See <SVG><text><![CDATA[A]]></text><text>B</text></SVG>.</p>'
        raw = make_epub(body, media_type='text/html', toc_links=[('ch1.xhtml', 'Intro')])
        text = extract_epub_text('test.epub', archive_bytes=raw)
        self.assertEqual('Intro\n\nSee A B.', text)
        for aligned in (False, True):
            with self.subTest(aligned=aligned):
                rows, _ = _clips(_build(raw, [' '.join(text.split())], qwen=aligned)[0])
                self.assertEqual(['See A B .'], [row[1] for row in rows])
                self.assertEqual('00:00:00.250' if aligned else '00:00:00.000', rows[0][2])

        # Title offsets count SVG text, then ignore ordinary HTML CDATA again.
        markup = '<p><svg><![CDATA[Inside]]></svg><![CDATA[Outside]]></p>'
        cut = alignment.cut_xml_subtrees(markup, omit_hidden=False, empty_cdata=True)
        self.assertEqual('Inside', ''.join(ET.fromstring(cut.visible).itertext()))

    def test_standalone_html_svg_stays_one_graphic(self):
        svg = 'http://www.w3.org/2000/svg'
        for para, tag in (('p', 'svg'), ('P', 'SVG')):
            with self.subTest(tag=tag):
                body = f'<{para}><{tag}><text>One.</text><text>Two.</text></{tag}></{para}>'
                for chapter in self._check_spine_flow(body, ['One. Two.'], 'text/html'):
                    # #3703: HTML5 places <svg> and its children in the SVG namespace.
                    self.assertEqual(1, len(chapter.findall(f'.//{{{svg}}}svg')))
                    self.assertEqual(['One.', 'Two.'], [el.text for el in chapter.iter(f'{{{svg}}}text')])

    def test_standalone_svg_namespace_child_stays_one_graphic(self):
        svg = 'http://www.w3.org/2000/svg'
        for tag in ('svg', 'SVG', 'g'):
            with self.subTest(tag=tag):
                body = f'<p><{tag} xmlns="{svg}"><text>One.</text><text>Two.</text></{tag}></p>'
                for chapter in self._check_spine_flow(body, ['One. Two.']):
                    self.assertEqual(1, len(chapter.findall(f'.//{{{svg}}}{tag}')))
                    self.assertEqual(['One.', 'Two.'], [el.text for el in chapter.iter(f'{{{svg}}}text')])

    def test_xhtml_leading_body_text_survives_alignment(self):
        for lead in ('Lead more.', 'Lead <script>x</script> more.', '<![CDATA[Lead]]> more.',
                     '<span hidden="">secret</span>Lead more.'):
            with self.subTest(lead=lead):
                for chapter in self._check_spine_flow(lead + '<p>Para.</p>', ['Lead more.', 'Para.']):
                    self.assertEqual(1, ''.join(chapter.itertext()).count('Lead'))

    def test_alignment_only_inserts_a_span_for_visible_xhtml_body_leads(self):
        # Only this markup check catches the lead_ignored, lead_body_end and lead_ns mutations.
        for content, expected in (
                ('<body>Lead</body>', '<body><span></span>Lead</body>'),
                ('<body><span hidden="">secret</span><p>Para.</p></body>', '<body><p>Para.</p></body>'),
                ('<body></body>Outside.', '<body></body>Outside.'),
                ('<body xmlns="urn:other">Foreign.</body>', '<body xmlns="urn:other">Foreign.</body>')):
            with self.subTest(content=content):
                doc = f'<html xmlns="{X}">{content}</html>'
                cut = alignment.strip_hidden_xml(doc)
                self.assertEqual(f'<html xmlns="{X}">{expected}</html>', cut.visible)

    def test_toc_items_start_with_labels_before_and_after_ncx_fallback(self):
        sub = '<ol><li><span>Sub</span><ol><li><a href="gone.xhtml">H</a></li></ol></li></ol>'
        dead = '<a href="gone.xhtml">G</a>'
        live = '<a href="one.xhtml">One</a>'
        for content, ncx, words in (
                (f'<li></li><li>{live}</li>', False, ['One']),
                (f'<li></li><li>{dead}</li>', True, []),
                (f'<li>{dead} Note<span>After</span></li>', False, ['Note', 'After', 'Story begins.', 'Story ends.']),
                ('<li>L1<a href="two.xhtml">T2</a></li>', False, ['L1', 'T2']),
                ('<li>L1<ol><li><a href="two.xhtml">T2</a> Z3 </li></ol></li>', False, ['L1', 'T2', 'Z3']),
                (f'<li>{dead} Note{sub}</li>', True, ['Note', 'Sub']),
                (f'<li>{dead}{sub}<span>After</span></li>', True, ['Sub', 'After'])):
            book = self._toc_book(f'<ol>{content}</ol>', include_ncx=ncx)
            text = extract_epub_text('test.epub', archive_bytes=book)
            expected = words + (['A Cold Morning', 'The Bridge'] if ncx else [])
            for aligned in (False, True):
                with self.subTest(content=content, aligned=aligned):
                    toc = self._export_nav(book, text, aligned).find('.//{*}nav')
                    self.assertEqual(expected, [part.strip() for part in toc.itertext() if part.strip()])
                    for li in toc.iter(f'{{{X}}}li'):
                        self.assertFalse((li.text or '').strip())
                        self.assertGreater(len(li), 0)
                        self.assertIn(li[0].tag, (f'{{{X}}}a', f'{{{X}}}span'))

    def test_script_copy_recovers_from_package_navigation_refusal(self):
        # CI can import the package before the CLI tests load their own copy.
        # After splitting out nanahoshi_epub_text_decode, a script load of
        # alexandria_alignment reuses the single EpubMarkupRefusal class.
        from tests.test_alignment_regressions import load_script
        script = load_script('alexandria_alignment')
        self.assertIs(script.EpubMarkupRefusal, alignment.EpubMarkupRefusal)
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
        unlabeled = _put_member(fallback, 'OEBPS/nav.xhtml', nav.replace(
            '<ol/>', '<ol id="contents"><li><a href="ch1.xhtml"></a></li></ol>'))
        direct = _put_member(fallback, 'OEBPS/nav.xhtml', nav.replace('<ol/>', '<a href="ch1.xhtml"/>'))
        old = '<li><a href="ch1.xhtml"/></li>'
        variants = {'original': raw, 'empty': fallback, 'unlabeled': unlabeled, 'direct': direct}
        for name, content in (('two lists', f'<ol>{old}</ol><ol>{old}</ol>'),
                              ('wrapped', f'<div><ol>{old}</ol></div>'),
                              ('text', '<div>Contents<ol/></div>'),
                              ('nested', f'<div> <section><ul>{old}</ul></section> </div>'),
                              ('unordered', f'<ul><li><span>Part</span></li>{old}</ul>')):
            variants[name] = _put_member(fallback, 'OEBPS/nav.xhtml', nav.replace('<ol/>', content))
        for name, book in variants.items():
            with self.subTest(nav=name):
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertNotIn('readaloud_warning', report)
                self.assertEqual('Chapter One\n\nAlpha.', text)
                self.assertEqual(['Chapter One'], [link.title for link in alignment.read_epub_book(io.BytesIO(book)).toc])
                self.assertEqual(['Chapter One'], [row['label'] for row in get_spine_documents(book)[-1]['toc']])
                for qwen in (False, True):
                    for chunks in ([text], text.split('\n\n')):
                        try:
                            built, _ = _build(book, chunks, qwen=qwen)
                        except ValueError as error:
                            self.fail(f'NCX title should synchronize and publish: {error}')
                        self.assertEqual(['Alpha.'], [clip[1] for clip in _clips(built)[0]])
                        with zipfile.ZipFile(io.BytesIO(built)) as archive:
                            output_nav = archive.read('OEBPS/nav.xhtml')
                            self.assertIn(b'Chapter One', output_nav)
                            if book is not raw:
                                self.assertIn(b'Keep me.', output_nav)
                                self.assertIn(f'<html xmlns="{X}"'.encode(), output_nav)
                                toc = ET.fromstring(output_nav).find(f'.//{{{X}}}nav')
                                self.assertEqual(1, len(toc.findall(f'{{{X}}}ol')))
                                self.assertEqual(2 if name == 'text' else 1, len(list(toc.iter(f'{{{X}}}ol'))))
                                self.assertIsNone(toc.find(f'.//{{{X}}}ul'))
                                self.assertEqual([f'{{{X}}}ol'], [child.tag for child in toc])
                                if name == 'text':
                                    self.assertEqual('Contents', toc.findtext(f'{{{X}}}ol/{{{X}}}li/{{{X}}}span'))
                                expected_links = ['Part', 'Chapter One'] if name == 'unordered' else ['Chapter One']
                                self.assertEqual(expected_links, [a.text for a in toc.iter(f'{{{X}}}a')])
                                if book is unlabeled:
                                    self.assertEqual('contents', toc.find(f'{{{X}}}ol').get('id'))
                with self.assertRaisesRegex(ValueError, 'synchronization'):
                    _build(book, ['Wrong title Alpha.'])
        external = _put_member(fallback, 'OEBPS/nav.xhtml', nav.replace(
            '<ol/>', '<ol><li><a href="https://example.org/">External</a></li></ol>'))
        text, report = extract_epub_text('test.epub', archive_bytes=external, include_report=True)
        self.assertEqual('Chapter One\n\nAlpha.', text)
        self.assertIn('nav link is external', report.get('readaloud_warning', ''))
        with self.assertRaisesRegex(ValueError, 'nav link is external'):
            _build(external, [text])

    def test_spine_selects_the_second_ncx_for_every_reader(self):
        raw = make_epub2(body='<p>Alpha.</p>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('OEBPS/content.opf')
            ncx = archive.read('OEBPS/toc.ncx')
        first = b'<item id="other" href="other.ncx" media-type="application/x-dtbncx+xml"/>'
        raw = _put_member(raw, 'OEBPS/content.opf', package.replace(b'<manifest>', b'<manifest>' + first))
        raw = _put_member(raw, 'OEBPS/other.ncx', ncx.replace(b'Chapter One', b'Wrong title'))
        text = extract_epub_text('test.epub', archive_bytes=raw)
        self.assertEqual('Chapter One\n\nAlpha.', text)
        self.assertEqual(['Chapter One'], [link.title for link in alignment.read_epub_book(io.BytesIO(raw)).toc])
        self.assertEqual(['Chapter One'], [row['label'] for row in get_spine_documents(raw)[-1]['toc']])
        built, _ = _build(raw, [text])
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            nav = archive.read('OEBPS/nav.xhtml')
            self.assertIn(b'Chapter One', nav)
            self.assertNotIn(b'Wrong title', nav)

    def test_missing_spine_toc_id_falls_back_to_first_ncx(self):
        raw = make_epub2(body='<p>Alpha.</p>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('OEBPS/content.opf')
        for invalid in (b'gone', b'c1'):
            with self.subTest(toc=invalid):
                opf = package.replace(b'toc="ncx"', b'toc="' + invalid + b'"')
                book = _put_member(raw, 'OEBPS/content.opf', opf)
                text = extract_epub_text('test.epub', archive_bytes=book)
                self.assertEqual('Chapter One\n\nAlpha.', text)
                self.assertIn('Alpha.', _load_aligned_text(book))
                self.assertEqual(['Chapter One'], [link.title for link in alignment.read_epub_book(io.BytesIO(book)).toc])
                built, _ = _build(book, [text])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertIn(b'toc="ncx"', archive.read('OEBPS/content.opf'))
                    self.assertIn(b'Chapter One', archive.read('OEBPS/nav.xhtml'))

    def test_unlabeled_ncx_parent_keeps_its_child_without_borrowing_its_label(self):
        raw = make_epub2(zip_path='OEBPS/ch1.xhtml', href='ch1.xhtml', body='<p>Alpha.</p>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            ncx = archive.read('OEBPS/toc.ncx')
        for parent in (b'<navLabel><text> </text></navLabel><content src="gone.xhtml"/>',
                       b'<content src="ch1.xhtml"/>', b'<navLabel><text>Part</text></navLabel>'):
            with self.subTest(parent=parent):
                outer = b'<navPoint id="outer">' + parent
                nested = ncx.replace(b'<navMap>', b'<navMap>' + outer).replace(b'</navMap>', b'</navPoint></navMap>')
                book = _put_member(raw, 'OEBPS/toc.ncx', nested)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual('Chapter One\n\nAlpha.', text)
                self.assertNotIn('readaloud_warning', report)
                self.assertEqual([('ch1.xhtml', 'Chapter One')],
                                 [(link.href, link.title) for link in alignment.read_epub_book(io.BytesIO(book)).toc])
                for qwen in (False, True):
                    built, _ = _build(book, [text], qwen=qwen)
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        nav = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
                        self.assertEqual([('ch1.xhtml', 'Chapter One')],
                                         [(a.get('href'), a.text) for a in nav.iter(f'{{{X}}}a')])
                        self.assertNotIn('Part', ''.join(nav.itertext()))

    def test_literal_unsafe_nav_is_replaced_only_with_a_usable_ncx(self):
        raw = make_epub2(body='<p>Alpha.</p>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('OEBPS/content.opf').replace(b'version="2.0"', b'version="3.0"')
        for href, member in (('./nav.xhtml', 'OEBPS/./nav.xhtml'), ('/nav.xhtml', '/nav.xhtml'),
                             ('%2E/nav.xhtml', 'OEBPS/./nav.xhtml')):
            with self.subTest(href=href):
                item = f'<item id="bad" properties="nav" href="{href}" media-type="application/xhtml+xml"/>'
                opf = package.replace(b'<manifest>', b'<manifest>' + item.encode())
                book = _put_member(_put_member(raw, 'OEBPS/content.opf', opf), member, b'never parse this')
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual('Chapter One\n\nAlpha.', text)
                self.assertIn(member, report['readaloud_warning'])
                self.assertNotIn('unavailable', report['readaloud_warning'])
                self.assertIn('Alpha.', _load_aligned_text(book))
                self.assertEqual(['Chapter One'], [link.title for link in alignment.read_epub_book(io.BytesIO(book)).toc])
                built, _ = _build(book, [text])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertNotIn(member, archive.namelist())
                    self.assertNotIn(b'id="bad"', archive.read('OEBPS/content.opf'))
                    self.assertIn(b'Chapter One', archive.read('OEBPS/nav.xhtml'))
                empty = _put_member(book, 'OEBPS/toc.ncx', b'<ncx><navMap/></ncx>')
                imported, report = extract_epub_text('test.epub', archive_bytes=empty, include_report=True)
                self.assertEqual('Alpha.', imported)
                self.assertEqual('script.upload.readaloud-warning', report['readaloud_warning_key'])
                self.assertIn(member, report['readaloud_warning'])
                self.assertIn('Alpha.', _load_aligned_text(empty))
                self.assertFalse(alignment.read_epub_book(io.BytesIO(empty)).toc)
                for qwen in (False, True):
                    with self.assertRaisesRegex(ValueError, 'no navigation document') as caught:
                        _build(empty, ['Alpha.'], qwen=qwen)
                    self.assertIn(member, str(caught.exception))

    def test_unsafe_package_refused_with_and_without_report(self):
        raw = make_epub3(opf_path='OEBPS/./content.opf')
        for report in (False, True):
            with self.subTest(report=report), self.assertRaisesRegex(ValueError, 'Unsafe EPUB package member'):
                extract_epub_text('test.epub', archive_bytes=raw, include_report=report)
        with self.assertRaisesRegex(ValueError, 'Unsafe EPUB package member'):
            alignment.read_epub_book(io.BytesIO(raw))

    def test_unsafe_nav_requires_a_usable_ncx_and_is_never_retained(self):
        odd = r'n\nav.xhtml'
        control = navigation_epub(include_ncx=True)
        with zipfile.ZipFile(io.BytesIO(control)) as archive:
            ncx = archive.read('toc.ncx').replace(b'A Cold Morning', b'NCX title')
        control = _put_member(control, 'toc.ncx', ncx)
        self.assertTrue(extract_epub_text('test.epub', archive_bytes=control).startswith('A Cold Morning'))
        self.assertEqual('A Cold Morning', alignment.read_epub_book(io.BytesIO(control)).toc[0].title)
        self.assertFalse(get_spine_documents(control)[-1]['ncx_selected'])
        raw = navigation_epub(include_ncx=True, omit_nav_member=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('book.opf').replace(b'nav.xhtml', odd.encode())
        raw = _put_member(_put_member(raw, 'book.opf', package), odd, b'never parse this')
        usable = _put_member(raw, 'toc.ncx', ncx)
        aside = b'<item id="aside" href="aside.xhtml" media-type="application/xhtml+xml"/>'
        off_spine = _put_member(usable, 'book.opf', package.replace(b'</manifest>', aside + b'</manifest>'))
        off_spine = _put_member(off_spine, 'aside.xhtml', f'<html xmlns="{X}"><body>Aside.</body></html>')
        empty = _put_member(raw, 'toc.ncx', b'<ncx><navMap/></ncx>')
        missing = _put_member(raw, 'book.opf', package.replace(b'toc.ncx', b'missing.ncx'))
        other = b'<item id="other" href="other.ncx" media-type="application/x-dtbncx+xml"/>'
        multiple = _put_member(empty, 'book.opf', package.replace(b'<manifest>', b'<manifest>' + other))
        cases = {'empty': empty, 'missing': missing, 'malformed': _put_member(raw, 'toc.ncx', b'<ncx><navMap>'),
                 'selected empty': _put_member(multiple, 'other.ncx', ncx)}
        # Omission records the declared name. A second scan could recover
        # the actual spelling and report a label in a discarded NCX.
        mixed = ncx.replace(b'NCX title', 'Café Noël'.encode() + b'\x92')
        mixed = mixed.replace(b'?>', b' encoding="windows-1252"?>', 1)
        cases['mixed'] = _put_member(_put_member(raw, 'toc.ncx', mixed), 'book.opf',
                                     package.replace(b'toc.ncx', b'TOC.ncx'))
        for target in (b'aside.xhtml', b'gone.xhtml'):
            invalid = ncx.replace(b'one.xhtml', target).replace(b'two.xhtml', target)
            cases[target.decode()] = _put_member(off_spine, 'toc.ncx', invalid)
        for case, book in cases.items():
            with self.subTest(ncx=case):
                member = {'missing': 'missing.ncx', 'mixed': 'TOC.ncx'}.get(case, 'toc.ncx')
                imported, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual('Story begins.\n\nStory ends.', imported)
                self.assertEqual(imported, extract_epub_text('test.epub', archive_bytes=book))
                self.assertEqual('script.upload.readaloud-warning', report['readaloud_warning_key'])
                rows = [(row['resource'], row['reason']) for row in report['rows']
                        if row['kind'] == 'navigation_source']
                self.assertIn((odd, 'unsafe_navigation_skipped'), rows)
                if case == 'mixed':
                    self.assertFalse([r for r in report['rows'] if r['kind'] == 'encoding_warning'])
                self.assertIn((member, 'unusable_ncx_skipped'), rows)
                self.assertIn('Story begins.', _load_aligned_text(book))
                self.assertFalse(alignment.read_epub_book(io.BytesIO(book)).toc)
                self.assertFalse(get_spine_documents(book)[-1]['toc'])
                for qwen in (False, True):
                    with self.assertRaisesRegex(ValueError, 'no navigation document') as caught:
                        _build(book, imported.split('\n\n'), qwen=qwen)
                    self.assertIn(odd, str(caught.exception))
                    self.assertIn(member, str(caught.exception))
                    self.assertIn(str(caught.exception), report['readaloud_warning'])
        # A direct TOC read cannot bypass the unsafe member check.
        with zipfile.ZipFile(io.BytesIO(usable)) as archive:
            with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
                _get_epub3_toc_entries(archive, {'nav': {'path': odd, 'properties': 'nav'}})
        # A second declaration alone cannot supply the safe alternative.
        second = b'<item id="next" href="next.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        multiple = _put_member(usable, 'book.opf', package.replace(b'</manifest>', second + b'</manifest>'))
        with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
            try:
                extract_epub_text('test.epub', archive_bytes=multiple)
            except ValueError as error:
                self.assertTrue(_load_fuzz_common().is_expected_epub_extract_value_error(error))
                raise
        with zipfile.ZipFile(io.BytesIO(control)) as archive:
            safe = archive.read('nav.xhtml')
        multiple = _put_member(multiple, 'next.xhtml', safe)
        text, report = extract_epub_text('test.epub', archive_bytes=multiple, include_report=True)
        self.assertEqual('A Cold Morning\n\nStory begins.\n\nThe Bridge\n\nStory ends.', text)
        self.assertIn(odd, report['readaloud_warning'])
        self.assertEqual('script.upload.skipped-navigation', report['readaloud_warning_key'])
        self.assertEqual('A Cold Morning', alignment.read_epub_book(io.BytesIO(multiple)).toc[0].title)
        self.assertIn('Story begins.', _load_aligned_text(multiple))
        built, _ = _build(multiple, text.split('\n\n'))
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            self.assertNotIn(odd, archive.namelist())
            self.assertNotIn(odd.encode(), archive.read('book.opf'))
            self.assertIn(b'A Cold Morning', archive.read('next.xhtml'))
        # Even with an omitted file, a retained empty nav needs its NCX fill.
        empty_nav = safe[:safe.index(b'<a ')] + b'<ol/>' + safe[safe.index(b'</nav>'):]
        fallback = _put_member(multiple, 'next.xhtml', empty_nav)
        text = extract_epub_text('test.epub', archive_bytes=fallback)
        self.assertTrue(text.startswith('NCX title'))
        built, _ = _build(fallback, text.split('\n\n'))
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            self.assertIn(b'NCX title', archive.read('next.xhtml'))
        aligned = _load_aligned_text(usable)
        self.assertIn('Story begins.', aligned)
        self.assertIn('Story ends.', aligned)
        text, report = extract_epub_text('test.epub', archive_bytes=usable, include_report=True)
        self.assertEqual('NCX title\n\nStory begins.\n\nThe Bridge\n\nStory ends.', text)
        self.assertIn((odd, 'unsafe_navigation_replaced_by_ncx'),
                      [(row['resource'], row['reason']) for row in report['rows']
                       if row['kind'] == 'navigation_source'])
        self.assertIn(odd, report.get('readaloud_warning', ''))
        self.assertNotIn('unavailable', report['readaloud_warning'])
        self.assertEqual('NCX title', alignment.read_epub_book(io.BytesIO(usable)).toc[0].title)
        self.assertEqual('en', get_epub_language_from_path(io.BytesIO(usable)))
        self.assertIn('Story begins.', get_xhtml_segments(usable, 'one.xhtml')[2])
        for qwen in (False, True):
            built, _ = _build(usable, text.split('\n\n'), qwen=qwen)
            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                self.assertNotIn(odd, archive.namelist())
                self.assertNotIn(odd.encode(), archive.read('book.opf'))
                self.assertIn(b'NCX title', archive.read('nav.xhtml'))
        for case, opf in (
                ('repeated', package.replace(b'</spine>', b'<itemref idref="nav"/></spine>')),
                ('second', package.replace(b'</manifest>', second.replace(b'next.xhtml', b'./next.xhtml') + b'</manifest>'))):
            with self.subTest(case=case):
                book = _put_member(usable, 'book.opf', opf)
                if case == 'second':
                    book = _put_member(book, './next.xhtml', b'never parse this')
                imported, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual(text, imported)
                if case == 'second':
                    self.assertEqual('script.upload.skipped-navigation', report['readaloud_warning_key'])
                    self.assertEqual({'members': odd + ', ./next.xhtml'}, report['readaloud_warning_values'])
                    self.assertIn('./next.xhtml', report['readaloud_warning'])
                else:
                    self.assertEqual('script.upload.replaced-nav', report['readaloud_warning_key'])
                _build(book, text.split('\n\n'))
        duplicate = b'<item id="nav" href="other.xhtml" media-type="application/xhtml+xml"/>'
        conflict = _put_member(usable, 'book.opf', package.replace(b'<manifest>', b'<manifest>' + duplicate))
        with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
            get_spine_documents(conflict)
        extra = _put_member(usable, 'extra/./style.css', b'')
        with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
            get_spine_documents(extra)
        self.assertIn('unavailable', extract_epub_text('test.epub', archive_bytes=extra,
                                                       include_report=True)[1]['readaloud_warning'])
        with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
            _build(extra, text.split('\n\n'))

    def test_structure_refusals_warn_without_changing_extraction(self):
        raw = make_epub3()
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('OEBPS/content.opf')
            page = archive.read('OEBPS/nav.xhtml')
        repeated = _put_member(raw, 'OEBPS/content.opf', package.replace(
            b'</spine>', b'<itemref idref="c1"/></spine>'))
        second = b'<item id="extra" href="more.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        two = _put_member(raw, 'OEBPS/content.opf', package.replace(b'</manifest>', second + b'</manifest>'))
        two = _put_member(two, 'OEBPS/more.xhtml', page)
        normal = 'Chapter One\n\nHello synthetic world.'
        for book, reason, expected in (
                (repeated, 'duplicate itemrefs', normal + '\n\n' + normal),
                (two, 'exactly one nav item', normal),
                (make_epub2(ncx_src='gone.xhtml'), 'nav link is unresolved', normal),
                (make_epub3(nav_href='https://example.org/'), 'nav link is external', normal)):
            with self.subTest(reason=reason):
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual(expected, text)
                self.assertIn(reason, report.get('readaloud_warning', ''))
                captured = extract_epub_text('test.epub', archive_bytes=book, include_navigation_only=True)
                self.assertEqual(report['readaloud_warning'], (captured[1] or {}).get('readaloud_warning'))
                with self.assertRaisesRegex(ValueError, reason):
                    _build(book, text.split('\n\n'))

        recovered = make_epub3(zip_path='OEBPS/ch1.xhtml', href='CH1.xhtml')
        ncx_book = make_epub2()
        with zipfile.ZipFile(io.BytesIO(ncx_book)) as archive:
            ncx = archive.read('OEBPS/toc.ncx')
        empty = b'<navPoint><navLabel><text/></navLabel><content src="gone.xhtml"/></navPoint>'
        unlabeled = _put_member(ncx_book, 'OEBPS/toc.ncx', ncx.replace(b'</navMap>', empty + b'</navMap>'))
        for name, book in (('case recovery', recovered), ('unlabeled NCX point', unlabeled)):
            with self.subTest(control=name):
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual(normal, text)
                self.assertNotIn('readaloud_warning', report)
                _build(book, text.split('\n\n'))

    def test_case_recovery_uses_container_identity_even_with_declared_paths(self):
        raw = make_epub3(opf_path='OEBPS/package.xml', zip_path='OEBPS/story.opf', href='STORY.OPF')
        options = dict(media_type='application/xhtml+xml', declared_paths=['OEBPS/STORY.OPF'])
        with self.assertRaisesRegex(ValueError, 'Spine document is missing'):
            get_xhtml_segments(raw, 'OEBPS/PACKAGE.XML', **options)
        for chapter in ('OEBPS/story.opf', 'OEBPS/STORY.OPF'):
            try:
                prose = get_xhtml_segments(raw, chapter, **options)[2]
            except ValueError as error:
                self.fail(f'Chapter {chapter} should resolve: {error}')
            self.assertIn('Hello synthetic world.', prose)
        self.assertEqual('OEBPS/story.opf', get_spine_documents(raw)[4][0]['path'])
        try:
            book = alignment.read_epub_book(io.BytesIO(raw))
        except KeyError as error:
            self.fail(f'Alignment should recover the chapter name: {error}')
        self.assertIn(b'Hello synthetic world.', book.get_item_with_id('c1').content)
        self.assertIn('Hello synthetic world.', extract_epub_text('test.epub', archive_bytes=raw))
        _build(raw, ['Chapter One Hello synthetic world.'])

    def test_unsafe_nav_without_ncx_imports_without_titles_and_refuses_export(self):
        raw = navigation_epub(nav_in_spine=False, omit_nav_member=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('book.opf')
        original_open = zipfile.ZipFile.open

        def checked_open(archive, name, *args, **kwargs):
            if isinstance(name, str):
                self.assertNotEqual(member, name)
            return original_open(archive, name, *args, **kwargs)

        for member in ('.', '..', './nav.xhtml', r'n\nav.xhtml'):
            with self.subTest(member=member):
                changed = package.replace(b'nav.xhtml', member.encode())
                book = _put_member(_put_member(raw, 'book.opf', changed), member, b'never parse this')
                with patch.object(zipfile.ZipFile, 'open', checked_open), \
                        patch.object(zipfile.ZipFile, 'extract', side_effect=AssertionError), \
                        patch.object(zipfile.ZipFile, 'extractall', side_effect=AssertionError):
                    text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                    self.assertEqual('Story begins.\n\nStory ends.', text)
                    self.assertEqual('script.upload.readaloud-warning', report['readaloud_warning_key'])
                    self.assertIn((member, 'unsafe_navigation_skipped'), [(row['resource'], row['reason'])
                                  for row in report['rows'] if row['kind'] == 'navigation_source'])
                    self.assertFalse(alignment.read_epub_book(io.BytesIO(book)).toc)
                    for qwen in (False, True):
                        with self.assertRaisesRegex(ValueError, 'no navigation document') as caught:
                            _build(book, text.split('\n\n'), qwen=qwen)
                        self.assertIn(member, str(caught.exception))

    def test_malformed_nav_warns_and_only_a_usable_ncx_can_replace_it(self):
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops">'
                '<body><h1>Contents&nbsp;</h1><nav epub:type="toc"><ol/></nav></body></html>')
        label = page.replace('&nbsp;', '').replace('<ol/>', '<ol><li><a href="one.xhtml">One&nbsp;A</a></li></ol>')
        landmarks = ('<nav epub:type="landmarks"><ol><li><a href="one.xhtml">Start&mdash;</a></li></ol></nav>')
        for case, payload in (
                ('heading', page), ('doctype', '<!DOCTYPE html>' + page),
                ('landmarks', page.replace('&nbsp;', '').replace('</body>', landmarks + '</body>')),
                ('unclosed', page.replace('&nbsp;', '<br>')), ('truncated', '<html><body><nav'),
                ('label', label), ('invalid byte', label.encode().replace(b'&nbsp;', b'\xff'))):
            for ncx in (False, True):
                book = navigation_epub(nav_body=payload, include_ncx=ncx, nav_in_spine=False)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                titles = ['A Cold Morning', 'The Bridge'] if ncx else []
                with self.subTest(case=case, ncx=ncx, reader='import'):
                    self.assertEqual('A Cold Morning\n\nStory begins.\n\nThe Bridge\n\nStory ends.' if ncx
                                     else 'Story begins.\n\nStory ends.', text)
                    key = 'rebuilt-nav' if ncx else 'readaloud-warning'
                    self.assertEqual('script.upload.' + key, report.get('readaloud_warning_key'))
                    self.assertIn('nav.xhtml', report['readaloud_warning'])
                    self.assertEqual(not ncx, 'unavailable' in report['readaloud_warning'])
                    if ncx:
                        self.assertEqual({'members': 'nav.xhtml'}, report['readaloud_warning_values'])
                        self.assertIn('NCX', report['readaloud_warning'])
                    plain, warning, _ = extract_epub_text('test.epub', archive_bytes=book, include_navigation_only=True)
                    self.assertEqual(text, plain)
                    self.assertEqual(report['readaloud_warning'], warning['readaloud_warning'])
                with self.subTest(case=case, ncx=ncx, reader='alignment'):
                    self.assertIn('Story ends.', _load_aligned_text(book))
                    self.assertEqual(titles, [a.title for a in alignment.read_epub_book(io.BytesIO(book)).toc])
                for qwen in (False, True):
                    with self.subTest(case=case, ncx=ncx, qwen=qwen):
                        if not ncx:
                            with self.assertRaises(ValueError) as caught:
                                _build(book, text.split('\n\n'), qwen=qwen)
                            self.assertIn(str(caught.exception), report.get('readaloud_warning', ''))
                            continue
                        built, _ = _build(book, text.split('\n\n'), qwen=qwen)
                        validate_epub_readaloud(built)
                        with zipfile.ZipFile(io.BytesIO(built)) as archive:
                            self.assertEqual(1, archive.namelist().count('nav.xhtml'))
                            root = ET.fromstring(archive.read('nav.xhtml'))
                            self.assertEqual([('one.xhtml', titles[0]), ('two.xhtml', titles[1])],
                                             [(a.get('href'), a.text) for a in root.iter(f'{{{X}}}a')])

    def test_rebuilt_nav_warning_names_every_unused_navigation_file(self):
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
                '<ol><li><a href="one.xhtml">One&nbsp;A</a></li></ol></nav></body></html>')
        raw = navigation_epub(nav_body=page, include_ncx=True, nav_in_spine=False)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package, ncx = archive.read('book.opf'), archive.read('toc.ncx')
        unsafe = b'<item id="bad" href="/x.ncx" media-type="application/x-dtbncx+xml"/>'
        book = _put_member(_put_member(raw, 'book.opf', package.replace(b'<manifest>', b'<manifest>' + unsafe)),
                           '/x.ncx', ncx)
        _, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
        self.assertEqual('script.upload.rebuilt-nav', report.get('readaloud_warning_key'))
        members = report['readaloud_warning_values']['members']
        self.assertIn('nav.xhtml', members)
        self.assertIn('/x.ncx', members)

    def test_another_nav_declaration_prevents_unsafe_nav_omission_without_ncx(self):
        book = navigation_epub(omit_nav_member=True, nav_in_spine=False)
        with zipfile.ZipFile(io.BytesIO(book)) as archive:
            package = archive.read('book.opf').replace(b'nav.xhtml', b'./nav.xhtml')
        image = b'<item id="img" href="a.png" media-type="image/png" properties="nav"/>'
        book = _put_member(book, 'book.opf', package.replace(b'</manifest>', image + b'</manifest>'))
        book = _put_member(_put_member(book, './nav.xhtml', 'never parse this'), 'a.png', b'PNG')
        with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
            extract_epub_text('test.epub', archive_bytes=book, include_report=True)

    def test_ncx_conversion_checks_nesting_empty_points_and_recovered_case(self):
        raw = make_epub2(body='<p>Alpha.</p>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            opf = archive.read('OEBPS/content.opf')
            ncx = archive.read('OEBPS/toc.ncx')
        recovered = _put_member(raw, 'OEBPS/content.opf', opf.replace(b'toc.ncx', b'Toc.ncx'))
        text, report = extract_epub_text('test.epub', archive_bytes=recovered, include_report=True)
        self.assertNotIn('readaloud_warning', report)
        self.assertEqual('Chapter One\n\nAlpha.', text)
        for qwen in (False, True):
            built, _ = _build(recovered, text.split('\n\n'), qwen=qwen)
            validate_epub_readaloud(built)
        nested = ncx.replace(b'<navMap>', b'<navMap>' + b'<navPoint>' * 1100).replace(
            b'</navMap>', b'</navPoint>' * 1100 + b'</navMap>')
        for payload, reason in ((nested, 'nesting is too deep'), (b'<ncx><navMap/></ncx>', 'no NCX to convert')):
            with self.subTest(reason=reason):
                book = _put_member(raw, 'OEBPS/toc.ncx', payload)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertIn(reason, report.get('readaloud_warning', ''))
                for qwen in (False, True):
                    with self.assertRaisesRegex(ValueError, reason):
                        _build(book, text.split('\n\n'), qwen=qwen)

    def test_mixed_ncx_prose_warns_for_selected_and_retained_navigation(self):
        legacy = 'Un été à la plage où l’on dîne '.encode('cp1252') * 3
        extra = (b'<docTitle><text>' + legacy + b'</text></docTitle><navInfo><text>'
                 + 'Café Noël'.encode() + b'\x92</text></navInfo>')
        for nav in ('broken', 'absent', 'good'):
            raw = navigation_epub(nav_in_spine=False, include_ncx=True,
                                  nav_properties=None if nav == 'absent' else 'nav',
                                  nav_body=b'%PDF' if nav == 'broken' else None,
                                  ncx_declaration='<?xml version="1.0" encoding="windows-1252"?>')
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                ncx = archive.read('toc.ncx').replace(b'<navMap>', extra + b'<navMap>')
            raw = _put_member(raw, 'toc.ncx', ncx)
            text, report = extract_epub_text('test.epub', archive_bytes=raw, include_report=True)
            self.assertEqual(text, extract_epub_text('test.epub', archive_bytes=raw))
            self.assertTrue(text.startswith('A Cold Morning'))
            _, warning, _ = extract_epub_text('test.epub', archive_bytes=raw, include_navigation_only=True)
            source = 'selected_epub3_navigation' if nav == 'good' else 'selected_epub2_navigation'
            self.assertIn(source, [r['reason'] for r in report['rows'] if r['kind'] == 'navigation_source'])
            for qwen in (False, True):
                with self.subTest(nav=nav, qwen=qwen):
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, r'mixed encoding.*toc\.ncx') as caught:
                        _build(raw, text.split('\n\n'), qwen=qwen)
                    self.assertIn(str(caught.exception), report.get('readaloud_warning', ''))
                    self.assertIn(str(caught.exception), (warning or {}).get('readaloud_warning', ''))

    def test_readable_nav_warns_when_export_replaces_its_internal_doctype(self):
        raw = navigation_epub(nav_in_spine=False, include_ncx=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            nav = archive.read('nav.xhtml').replace(b'A Cold Morning', b'A&nb;Cold Morning')
        nav = b'<?xml version="1.0"?><!DOCTYPE html [<!ENTITY nb "&#160;">]>' + nav
        raw = _put_member(raw, 'nav.xhtml', nav)
        text, report = extract_epub_text('test.epub', archive_bytes=raw, include_report=True)
        self.assertTrue(text.startswith('A Cold Morning'))
        self.assertIn('selected_epub3_navigation', [r['reason'] for r in report['rows']
                                                    if r['kind'] == 'navigation_source'])
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed') as caught:
                    _build(raw, text.split('\n\n'), qwen=qwen)
                self.assertIn(str(caught.exception), report.get('readaloud_warning', ''))

        # Removing a broken landmark serializes the page without its DTD.
        landmark = b'<nav epub:type="landmarks"><ol><li><a href="gone.xhtml">Gone</a></li></ol></nav>'
        repaired = _put_member(raw, 'nav.xhtml', nav.replace(b'</body>', landmark + b'</body>'))
        imported, report = extract_epub_text('test.epub', archive_bytes=repaired, include_report=True)
        self.assertEqual(text, imported)
        self.assertNotIn('readaloud_warning', report)
        for qwen in (False, True):
            built, _ = _build(repaired, imported.split('\n\n'), qwen=qwen)
            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                self.assertNotIn(b'gone.xhtml', archive.read('nav.xhtml'))

    def test_missing_or_empty_navigation_warns_before_export(self):
        empty = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops">'
                 '<body><nav epub:type="toc"><ol/></nav></body></html>')
        missing = navigation_epub(nav_in_spine=False, omit_nav_member=True)
        with zipfile.ZipFile(io.BytesIO(missing)) as archive:
            package = archive.read('book.opf')
        nav = b'<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        bare = package.replace(nav, b'')
        skipped = nav.replace(b'id="nav"', b'id="bad"').replace(b'nav.xhtml', b'./bad.xhtml')
        blank = navigation_epub(nav_in_spine=False, nav_body=empty)
        both = _put_member(blank, 'book.opf', package.replace(nav, skipped + nav))
        both = _put_member(both, './bad.xhtml', b'never parse this')
        latin = '<?xml version="1.0" encoding="iso-8859-1"?>'
        for case, book, reason in (
                ('epub2', _put_member(missing, 'book.opf', bare.replace(b'3.0', b'2.0')), 'no navigation document'),
                ('epub3', _put_member(missing, 'book.opf', bare), 'no navigation document'),
                ('empty', blank, 'no toc links'),
                ('landmarks', _put_member(blank, 'nav.xhtml', empty.replace('type="toc"', 'type="landmarks"')
                                          .replace('<ol/>', '<ol><li><a href="one.xhtml">Go</a></li></ol>')),
                 'no epub:type toc nav element'),
                ('no href', _put_member(blank, 'nav.xhtml', empty.replace('<ol/>', '<a>One</a>')), 'no toc links'),
                ('empty href', _put_member(blank, 'nav.xhtml', empty.replace('<ol/>', '<a href="">One</a>')),
                 'no toc links'),
                ('skipped', both, 'no toc links'),
                ('mislabelled empty', _put_member(blank, 'nav.xhtml', (latin + empty.replace(
                    '<body>', '<body><h1>Oné</h1>')).encode()), 'no toc links'),
                ('mislabelled landmarks', _put_member(blank, 'nav.xhtml', (latin + empty.replace(
                    'type="toc"', 'type="landmarks"').replace(
                    '<ol/>', '<ol><li><a href="one.xhtml">Go</a></li></ol>').replace(
                    '<body>', '<body><h1>Oné</h1>')).encode()), 'no epub:type toc nav element'),
                ('missing', missing, 'missing file'),
                ('missing with NCX', navigation_epub(nav_in_spine=False, omit_nav_member=True, include_ncx=True),
                 'missing file')):
            with self.subTest(case=case):
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertIn('Story begins.', text)
                self.assertEqual('script.upload.readaloud-warning', report.get('readaloud_warning_key'))
                self.assertIn(reason, report['readaloud_warning'])
                if case == 'skipped':
                    self.assertIn(('./bad.xhtml', 'unsafe_navigation_skipped'), [(row['resource'], row['reason'])
                                  for row in report['rows'] if row['kind'] == 'navigation_source'])
                if case.startswith('missing'):
                    self.assertIn('nav.xhtml', report['readaloud_warning'])
                for qwen in (False, True):
                    with self.assertRaisesRegex(ValueError, reason):
                        _build(book, text.split('\n\n'), qwen=qwen)
        unlabeled = _put_member(blank, 'nav.xhtml', empty.replace('<ol/>', '<a href="one.xhtml"/>'))
        text, report = extract_epub_text('test.epub', archive_bytes=unlabeled, include_report=True)
        self.assertNotIn('readaloud_warning', report)
        for qwen in (False, True):
            built, _ = _build(unlabeled, text.split('\n\n'), qwen=qwen)
            validate_epub_readaloud(built)
        missing_with_ncx = navigation_epub(nav_in_spine=False, omit_nav_member=True, include_ncx=True)
        alias = _put_member(missing_with_ncx, './nav.xhtml', empty)
        text, report = extract_epub_text('test.epub', archive_bytes=alias, include_report=True)
        self.assertIn('Read-along export is unavailable', report['readaloud_warning'])
        self.assertIn('./nav.xhtml', report['readaloud_warning'])
        with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
            _build(alias, text.split('\n\n'))

    def test_export_preflight_checks_readable_navigation_before_copy(self):
        from epub_readaloud import get_readaloud_navigation_points

        raw = make_epub3()
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            nav = archive.read('OEBPS/nav.xhtml')
        nav = nav[nav.index(b'<html'):]
        for label in (b'One', b'One&nb;Two'):
            with self.subTest(label=label):
                page = (b'<?xml version="1.0"?><!DOCTYPE html [<!ENTITY nb "&#160;">]>'
                        + nav.replace(b'Chapter One', label))
                book = _put_member(raw, 'OEBPS/nav.xhtml', page)
                path, package, ns, manifest, _, meta = get_spine_documents(book)
                self.assertEqual('links', meta['toc_status'])
                with zipfile.ZipFile(io.BytesIO(book)) as archive:
                    with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed'):
                        get_readaloud_navigation_points(
                            archive, manifest, path, package.find(ns + 'spine'),
                            toc_status=meta['toc_status'], ncx_selected=False, omitted=set())

    def test_alignment_skips_only_unavailable_navigation(self):
        raw = navigation_epub(include_ncx=True, nav_body='<html/>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('book.opf')
            ncx = archive.read('toc.ncx')
        absent = package.replace(b'toc.ncx', b'missing.ncx')
        extra = b'<item id="other" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
        for case, book, titles in (
                ('absent nav', navigation_epub(omit_nav_member=True), []),
                ('absent ncx', _put_member(raw, 'book.opf', absent), []),
                ('both missing', _put_member(navigation_epub(omit_nav_member=True), 'book.opf', absent), []),
                ('second ncx', _put_member(raw, 'book.opf', absent.replace(b'</manifest>', extra + b'</manifest>')), []),
                ('first ncx', _put_member(raw, 'book.opf', absent.replace(b'<manifest>', b'<manifest>' + extra)), []),
                ('directory', _put_member(_put_member(raw, 'book.opf', absent), 'missing.ncx/', b''), []),
                ('literal dot', _put_member(_put_member(raw, 'book.opf', absent), './missing.ncx', ncx), []),
                ('dot href', _put_member(raw, 'book.opf', package.replace(b'toc.ncx', b'./toc.ncx')),
                 ['A Cold Morning', 'The Bridge']),
                ('empty', navigation_epub(nav_body=b''), []),
                ('bom', navigation_epub(nav_body=b'\xef\xbb\xbf  '), []),
                ('spaces', navigation_epub(nav_body=b' \n\t'), []),
                ('empty with ncx', navigation_epub(nav_body=b'', include_ncx=True), ['A Cold Morning', 'The Bridge']),
                ('missing with ncx', navigation_epub(omit_nav_member=True, include_ncx=True),
                 ['A Cold Morning', 'The Bridge'])):
            with self.subTest(case=case):
                aligned = alignment.read_epub_book(io.BytesIO(book))
                self.assertEqual(titles, [link.title for link in aligned.toc])
                if case == 'literal dot':
                    with self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
                        get_spine_documents(book)
                else:
                    self.assertEqual(titles, [item['label'] for item in get_spine_documents(book)[-1]['toc']])
                self.assertIn('Story begins.', _load_aligned_text(book))
                self.assertIn('Story ends.', extract_epub_text('test.epub', archive_bytes=book))
        broken = _put_member(raw, 'book.opf', package.replace(b'one.xhtml', b'absent.xhtml'))
        with self.assertRaises(KeyError):
            alignment.read_epub_book(io.BytesIO(broken))

    def test_page_list_repairs_and_validates_retained_links(self):
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                '<nav epub:type="toc" id="start"><ol><li><a href="one.xhtml">One</a></li></ol></nav>'
                '<nav epub:type="other page-list"><ol><li><a href="gone.xhtml">1</a></li>'
                '<li><a href="TWO.xhtml#page2">2</a></li><li><a href="#start">3</a></li></ol></nav>'
                '<section><nav epub:type="page-list"><ol><li><a href="gone.xhtml">4</a></li></ol></nav></section>'
                '</body></html>')
        book = navigation_epub(nav_body=page)
        text = extract_epub_text('test.epub', archive_bytes=book)
        for qwen in (False, True):
            built, _ = _build(book, text.split('\n\n'), qwen=qwen)
            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                output = archive.read('nav.xhtml')
            root = ET.fromstring(output)
            self.assertIsNone(root.find(f'.//{{{X}}}section'))
            toc, pages = root.findall(f'.//{{{X}}}nav')
            self.assertEqual('One', toc.findtext(f'.//{{{X}}}a'))
            self.assertEqual(['two.xhtml#page2', '#start'], [a.get('href') for a in pages.iter(f'{{{X}}}a')])
            broken = output.replace(b'two.xhtml#page2', b'gone.xhtml')
            with self.assertRaisesRegex(ValueError, 'nav link is unresolved'):
                validate_epub_readaloud(_put_member(built, 'nav.xhtml', broken))

    def test_nested_toc_lists_attach_once_with_or_without_doctype(self):
        first = '<li><a href="one.xhtml">One</a></li>'
        second = '<li><a href="two.xhtml">Two</a></li>'
        dtd = ('<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
               '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">')
        for outer, inner in (('ol', 'ol'), ('ol', 'ul'), ('ul', 'ol'), ('ul', 'ul')):
            for prefix in ('', dtd):
                with self.subTest(outer=outer, inner=inner, doctype=bool(prefix)):
                    page = (f'{prefix}<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                            f'<nav epub:type="toc"><{outer}>{first}<{inner}>{second}</{inner}></{outer}>'
                            '</nav></body></html>')
                    book = navigation_epub(nav_body=page)
                    text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                    self.assertNotIn('readaloud_warning', report)
                    for qwen in (False, True):
                        toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                        self.assertEqual(['one.xhtml', 'two.xhtml'], [a.get('href') for a in toc.iter(f'{{{X}}}a')])
                        self.assertEqual('One', toc.findtext('{*}ol/{*}li/{*}a'))
                        self.assertEqual('Two', toc.findtext('{*}ol/{*}li/{*}ol/{*}li/{*}a'))

    def _export_nav(self, book, text, qwen, path='nav.xhtml'):
        built, _ = _build(book, text.split('\n\n'), qwen=qwen)
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            return ET.fromstring(archive.read(path))

    def _toc_book(self, body, extra='', **options):
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                f'<nav epub:type="toc">{body}</nav>{extra}</body></html>')
        return navigation_epub(nav_body=page, **options)

    def test_toc_labels_stay_with_their_groups_in_reading_order(self):
        one = '<li><a href="one.xhtml">One</a></li>'
        two = '<li><a href="two.xhtml">Two</a></li>'
        parts = [('Part I', 0), ('One', 1), ('Part II', 0), ('Two', 1)]
        for content, expected in (
                (f'<h2>Part I</h2><ol>{one}</ol><h2>Part II</h2><ol>{two}</ol>', parts),
                (f'<ol><div><span>Part I</span>{one}</div><div><span>Part II</span>{two}</div></ol>', parts),
                (f'<ol>{one}<h3>Appendix</h3>{two}</ol>', [('One', 0), ('Appendix', 0), ('Two', 1)]),
                (f'<ol><li><span>Part</span><ol><span>Sub</span>{one}</ol></li>{two}</ol>',
                 [('Part', 0), ('Sub', 1), ('One', 2), ('Two', 0)]),
                (f'<ol><section>Part I<div>{one}</div></section><div>Part II<ul>{two}</ul></div></ol>', parts),
                ('<ol><div>Part I<a href="one.xhtml">One</a></div>'
                 '<div>Part II<a href="two.xhtml">Two</a></div></ol>', parts),
                (f'<ol>{one} between <ol>{two}</ol> after <li><a href="#top">Three</a></li></ol>',
                 [('One', 0), ('between', 0), ('Two', 1), ('after', 0), ('Three', 1)])):
            with self.subTest(content=content):
                book = self._toc_book(content)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertNotIn('readaloud_warning', report)

                def rows(group, depth=0):
                    for li in group:
                        self.assertEqual(f'{{{X}}}li', li.tag)
                        self.assertIn(li[0].tag, (f'{{{X}}}a', f'{{{X}}}span'))
                        yield ''.join(li[0].itertext()).strip(), depth
                        if len(li) > 1:
                            self.assertEqual(2, len(li))
                            self.assertEqual(f'{{{X}}}ol', li[1].tag)
                            yield from rows(li[1], depth + 1)

                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual(expected, list(rows(toc.find('{*}ol'))))
                    self.assertEqual([label for label, _ in expected], [s.strip() for s in toc.itertext() if s.strip()])
                    self.assertEqual(['one.xhtml', 'two.xhtml'], [a.get('href') for a in toc.iter(f'{{{X}}}a')][:2])

    def test_repaired_list_text_appears_once_in_source_order(self):
        one = '<li><a href="one.xhtml">One</a></li>'
        two = '<li><a href="two.xhtml">Two</a></li>'
        for body, labels, nested in (
                (f'<ol>{one}<ul>Part{two}</ul></ol>', ['One', 'Part', 'Two'], 'Part'),
                (f'Contents<ol>{one}</ol><ol>{two}</ol>', ['Contents', 'One', 'Two'], 'Contents'),
                (f'<ol>Part{one}{two}</ol>', ['Part', 'One', 'Two'], 'Part'),
                (f'<ol>{one}Part{two}</ol>', ['One', 'Part', 'Two'], 'Part'),
                (f'<ol><li><span>Part</span><div><ol>{one}{two}</ol></div></li></ol>',
                 ['Part', 'One', 'Two'], 'Part')):
            with self.subTest(body=body):
                book = self._toc_book(body)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual(labels, [s.strip() for s in toc.itertext() if s.strip()])
                    self.assertEqual(['One', 'Two'], [a.text for a in toc.iter(f'{{{X}}}a')])
                    group = next(li for li in toc.iter(f'{{{X}}}li') if li.findtext('{*}span') == nested)
                    self.assertEqual(labels[labels.index(nested) + 1], group.findtext('{*}ol/{*}li/{*}a'))

    def test_repaired_toc_preserves_label_markup_and_visibility(self):
        one = '<li><a href="one.xhtml">One</a></li>'
        two = '<li hidden=""><a href="two.xhtml">Two</a></li>'
        for label in ('<img src="x.png" alt="Icon"/>', '<span><a href="#top">Part</a> after</span>'):
            with self.subTest(label=label):
                book = self._toc_book(f'<ol><li>{label}<ol>{one}</ol></li></ol><div><ol>{two}</ol></div>')
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    first, second = toc.findall('{*}ol/{*}li')
                    self.assertIn('hidden', second.attrib)
                    self.assertEqual('Two', second.findtext('{*}a'))
                    self.assertEqual('One', first.findtext('{*}ol/{*}li/{*}a'))
                    span = first.find('{*}span')
                    self.assertIsNotNone(span)
                    if label.startswith('<img'):
                        self.assertEqual({'src': 'x.png', 'alt': 'Icon'}, span.find('{*}img').attrib)
                    else:
                        self.assertEqual(''.join(ET.fromstring(label).itertext()), ''.join(span.itertext()))
        for label in ('<em><br/></em>', '<span>&#160;</span>', '<span> </span>', '<span></span>'):
            with self.subTest(empty_label=label):
                book = self._toc_book(f'<ol><li>{label}<ol>{one}</ol></li></ol><div><ol>{two}</ol></div>')
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    first, second = toc.findall('{*}ol/{*}li')
                    self.assertIn('hidden', second.attrib)
                    self.assertEqual('One', first.findtext('{*}a'))
                    self.assertEqual('Two', second.findtext('{*}a'))
                    self.assertIsNone(toc.find(f'.//{{{X}}}span'))

    def test_repaired_toc_heading_and_description_roles(self):
        one = '<li><a href="one.xhtml">One</a></li>'
        two = '<li><a href="two.xhtml">Two</a></li>'
        title = '<h1>Contents</h1>'
        wrapped = f'<div><ol>{one}{two}</ol></div>'
        for body, heading, rows in (
                (title + wrapped, 'Contents', [('One', []), ('Two', [])]),
                (f'{title}<ol>{one}</ol><ol>{two}</ol>', None, [('Contents', ['One']), ('Two', [])]),
                (title + wrapped + 'Trailer', None, [('Contents', ['One', 'Two']), ('Trailer', [])]),
                (f'<ol><li><a href="one.xhtml">One</a><p>About one</p></li>{two}</ol>'
                 '<ol><li><a href="one.xhtml#b">Three</a></li></ol>',
                 None, [('One', []), ('About one', []), ('Two', []), ('Three', [])]),
                (f'<ol><div><a href="#top">Part</a>{one}{two}</div></ol>', None, [('Part', ['One', 'Two'])])):
            with self.subTest(body=body):
                book = self._toc_book(body)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual(heading, toc.findtext('{*}h1'))
                    self.assertEqual(rows, [(li[0].text, [a.text for a in li.findall('{*}ol/{*}li/{*}a')])
                                            for li in toc.findall('{*}ol/{*}li')])

    def test_dead_links_keep_independent_text_in_order(self):
        dead = '<a href="gone.xhtml">Gone</a>'
        one = '<a href="one.xhtml">One</a>'
        two = '<a href="two.xhtml">Two</a>'
        for body, labels in (
                (f'{two}{dead}Part<p>{one}</p>', ['Two', 'Part', 'One']),
                (f'<ol><li>{two}</li>Part<li>{dead}</li></ol><ol><li>{one}</li></ol>', ['Two', 'Part', 'One']),
                (f'<ol><li><span>Part</span><ol><li>{dead}</li></ol></li><li>{one}</li></ol>', ['Part', 'One']),
                (f'<ol><li>{dead}After</li><li>{one}</li></ol>', ['After', 'One'])):
            with self.subTest(body=body):
                book = self._toc_book(body)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual('script.upload.missing-nav-target', report.get('readaloud_warning_key'))
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual(labels, [s.strip() for s in toc.itertext() if s.strip()])
                    if '<ol>' in body:
                        self.assertEqual(labels, [a.text for a in toc.iter(f'{{{X}}}a')])
                        self.assertIsNone(toc.find(f'.//{{{X}}}span'))
                        self.assertEqual(['two.xhtml' if s == 'Two' else 'one.xhtml' for s in labels],
                                         [a.get('href') for a in toc.iter(f'{{{X}}}a')])
                    else:
                        self.assertEqual([s for s in labels if s in ('One', 'Two')],
                                         [a.text for a in toc.iter(f'{{{X}}}a')])

    def test_dead_group_keeps_its_label_before_fallback_links(self):
        for body, expected_prefix in (
                ('<ul><span>Part</span><li><a href="gone.xhtml">Gone</a>After</li></ul>', ['Part', 'After']),
                ('<ol><li><a href="gone.xhtml">Gone</a>After</li></ol>', ['After'])):
            for ncx in (False, True):
                with self.subTest(body=body, ncx=ncx):
                    book = self._toc_book(body, include_ncx=ncx)
                    text = extract_epub_text('test.epub', archive_bytes=book)
                    for qwen in (False, True):
                        toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                        labels = [s.strip() for s in toc.itertext() if s.strip()]
                        titles = ['A Cold Morning', 'The Bridge'] if ncx else ['Story begins.', 'Story ends.']
                        self.assertEqual([*expected_prefix, *titles], labels)
                        self.assertEqual(['one.xhtml', 'one.xhtml', 'two.xhtml'],
                                         [a.get('href') for a in toc.iter(f'{{{X}}}a')])
                        for li in toc.findall('{*}ol/{*}li'):
                            self.assertFalse((li.text or '').strip())
                            if li[0].tag == f'{{{X}}}span':
                                self.assertEqual(2, len(li))
                                self.assertEqual(f'{{{X}}}ol', li[1].tag)
                            else:
                                self.assertEqual(f'{{{X}}}a', li[0].tag)

    def test_missing_declaration_blocks_a_third_spelling_in_nav_and_ncx(self):
        for ncx in (False, True):
            with self.subTest(ncx=ncx):
                if ncx:
                    book = navigation_epub(version='2.0', nav_properties=None, nav_in_spine=False, include_ncx=True)
                    point = (b'<navPoint id="n0"><navLabel><text>Notes</text></navLabel>'
                             b'<content src="TWO.xhtml"/></navPoint>')
                    with zipfile.ZipFile(io.BytesIO(book)) as archive:
                        ncx_bytes = archive.read('toc.ncx')
                    book = _put_member(book, 'toc.ncx', ncx_bytes.replace(b'<navMap>', b'<navMap>' + point))
                else:
                    book = self._toc_book('<a href="TWO.xhtml">Notes</a><a href="one.xhtml">A Cold Morning</a>'
                                          '<a href="two.xhtml">The Bridge</a>')
                with zipfile.ZipFile(io.BytesIO(book)) as archive:
                    opf = archive.read('book.opf')
                item = b'<item id="notes" href="Two.xhtml" media-type="application/xhtml+xml"/>'
                book = _put_member(book, 'book.opf', opf.replace(b'</manifest>', item + b'</manifest>'))
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual('A Cold Morning\n\nStory begins.\n\nThe Bridge\n\nStory ends.', text)
                self.assertEqual('script.upload.readaloud-warning', report.get('readaloud_warning_key'))
                for qwen in (False, True):
                    with self.assertRaisesRegex(ValueError, 'missing file'):
                        self._export_nav(book, text, qwen)

    def test_fallback_chapter_labels_use_visible_ruby_text(self):
        dead = '<ol><li><a href="gone.xhtml">Gone</a></li></ol>'
        cases = (
            ('heading_no_rp', '<h1><ruby>第<rt>だい</rt></ruby>一章</h1><p>本文。</p>', '第一章'),
            ('heading_with_rp', '<h1><ruby>漢<rp>(</rp><rt>かん</rt><rp>)</rp></ruby>字の章</h1><p>本文。</p>', '漢字の章'),
            ('para_no_rp', '<p><ruby>漢<rt>かん</rt></ruby>字の本。</p>', '漢字の本。'),
            ('para_with_rp', '<p><ruby>漢<rp>(</rp><rt>かん</rt><rp>)</rp></ruby>字。</p>', '漢字。'),
            ('nested_and_tail', '<p><ruby>漢<rt>かん</rt>字<rt>じ</rt></ruby>と<ruby><ruby>東<rt>とう</rt></ruby>京<rt>きょう</rt></ruby>。</p>', '漢字と東京。'),
            ('hidden_ruby', '<p><title>Meta</title><ruby hidden="hidden">秘<rt>ひ</rt></ruby><ruby>漢<rt>かん</rt></ruby>字。</p>', '漢字。'),
            ('rt_only_first', '<p><ruby><rt>かん</rt></ruby></p><p>Visible start.</p>', 'Visible start.'),
            # Readings inside rtc are readings too, in a heading and in a paragraph.
            ('heading_rb_rtc', '<h1><ruby><rb>漢</rb><rb>字</rb><rtc><rt>かん</rt><rt>じ</rt></rtc></ruby>の章</h1>'
                               '<p>本文。</p>', '漢字の章'),
            ('para_rb_rtc', '<p><ruby><rb>漢</rb><rtc><rt>かん</rt></rtc></ruby>字の本。</p>', '漢字の本。'),
            # A heading with no visible text does not hide a later h2.
            ('reading_only_h1_then_h2', '<h1><ruby><rt>だい</rt></ruby></h1><p>Para.</p><h2>Title</h2>', 'Title'),
        )
        for name, body, expected in cases:
            with self.subTest(case=name):
                book = self._toc_book(dead)
                chapter = f'<html xmlns="{X}"><head><title>A</title></head><body>{body}</body></html>'
                book = _put_member(book, 'one.xhtml', chapter)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    built, _ = _build(book, text.split('\n\n'), qwen=qwen)
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        toc = ET.fromstring(archive.read('nav.xhtml')).find('.//{*}nav')
                        exported_chapter = archive.read('one.xhtml')
                    links = [(a.get('href'), a.text) for a in toc.iter(f'{{{X}}}a')]
                    self.assertEqual([('one.xhtml', expected), ('two.xhtml', 'Story ends.')], links)
                    self.assertIn(b'<rt>', exported_chapter)

        # Unreadable mixed-encoding nav labels use the same visible ruby chapter title.
        bad = 'Café Noël'.encode() + b'\x92'
        nav_bytes = (
            b'<?xml version="1.0" encoding="ISO-8859-1"?>'
            + f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
              '<nav epub:type="toc"><ol><li><a href="one.xhtml">'.encode()
            + bad
            + b'</a></li><li><a href="two.xhtml">Two</a></li></ol></nav></body></html>'
        )
        book = navigation_epub(nav_body=nav_bytes)
        chapter = (f'<html xmlns="{X}"><head><title>A</title></head><body>'
                   '<h1><ruby>第<rp>(</rp><rt>だい</rt><rp>)</rp></ruby>一章</h1><p>本文。</p></body></html>')
        book = _put_member(book, 'one.xhtml', chapter)
        text = extract_epub_text('test.epub', archive_bytes=book)
        for qwen in (False, True):
            toc = self._export_nav(book, text, qwen).find('.//{*}nav')
            links = [(a.get('href'), ''.join(a.itertext())) for a in toc.iter(f'{{{X}}}a')]
            self.assertEqual([('one.xhtml', '第一章'), ('two.xhtml', 'Two')], links)

    def test_fallback_excerpt_skips_replacement_char_and_respects_boundaries(self):
        from epub_readaloud import build_epub_readaloud
        from tests.test_epub_readaloud_title_prefix import _script_entries

        dead = '<ol><li><a href="gone.xhtml">Gone</a></li></ol>'
        cases = (
            ('fffd_heading', '<h1>Bad \ufffd title</h1><p>Story begins.</p>', 'Story begins.'),
            ('fffd_first_para', '<p>Bad \ufffd start.</p><p>Clean second paragraph.</p>', 'Clean second paragraph.'),
            ('fffd_only_para', '<p>Only \ufffd paragraph.</p>', 'Only \ufffd paragraph.'),
            ('word_mid', '<p>' + 'Word ' * 15 + 'Supercalifragilistic</p>', ('Word ' * 15).strip()),
            ('word_exact_80', '<p>' + 'Abcdefghi ' * 7 + 'Cafe\u0301 tail words continue here.</p>',
             'Abcdefghi ' * 7 + 'Cafe\u0301 tail'),
            ('trailing_space_79', '<p>' + 'Word ' * 20 + '</p>', ('Word ' * 16).strip()),
            ('combining_straddle_one', '<p>' + 'A' * 79 + 'e\u0301tail</p>', 'A' * 79),
            ('combining_straddle_two', '<p>' + 'A' * 78 + 'e\u0301\u0323tail</p>', 'A' * 78),
            ('combining_complete_80', '<p>' + 'A' * 78 + 'e\u0301tail</p>', 'A' * 78 + 'e\u0301'),
            # Spacing and zero-class vowel signs are marks too: the cut keeps them with their base.
            ('thai_vowel_at_80', '<p>' + '\u0e01' * 80 + '\u0e31tail</p>', '\u0e01' * 79),
            ('devanagari_vowel_at_80', '<p>' + '\u0915' * 80 + '\u093etail</p>', '\u0915' * 79),
            ('space_at_1', '<p>A ' + 'b' * 100 + '</p>', 'A'),
            # When every paragraph has U+FFFD, the first one is used, as visible text, cut at 80.
            ('fffd_every_para', '<p>One \ufffd a.</p><p>Two \ufffd b.</p>', 'One \ufffd a.'),
            ('fffd_every_para_ruby', '<p><ruby>漢<rt>かん</rt></ruby>字\ufffd。</p>', '漢字\ufffd。'),
            ('fffd_every_para_long', '<p>Bad \ufffd ' + 'word ' * 30 + '</p>', 'Bad \ufffd ' + ('word ' * 15).strip()),
            # A heading of up to 512 characters is the chapter title and is published whole,
            # as round 4 and main's chapter_titles did. A longer one falls back to an excerpt.
            ('heading_99', '<h1>' + 'Abcd ' * 19 + 'AbcdZ</h1><p>x.</p>', 'Abcd ' * 19 + 'AbcdZ'),
            ('heading_512', '<h1>' + 'Abcd ' * 102 + 'Ab</h1><p>x.</p>', 'Abcd ' * 102 + 'Ab'),
            ('heading_513', '<h1>' + 'Abcd ' * 102 + 'Abc</h1><p>x.</p>', ('Abcd ' * 16).strip()),
        )
        for name, body, expected in cases:
            with self.subTest(case=name):
                book = self._toc_book(dead)
                chapter = f'<html xmlns="{X}"><head><title>A</title></head><body>{body}</body></html>'
                book = _put_member(book, 'one.xhtml', chapter)
                text = extract_epub_text('test.epub', archive_bytes=book)
                chunks = text.split('\n\n')
                for qwen in (False, True):
                    aligned = ([{'tokens': [{'text': word, 'start_time': index * 0.25,
                                             'end_time': (index + 1) * 0.25}
                                            for index, word in enumerate(
                                                w for w in chunk.split() if any(ch.isalnum() for ch in w))]}
                                for chunk in chunks] if qwen else None)
                    built, _ = build_epub_readaloud(
                        retained_epub_bytes=book, audio_bytes=b'\xff\xfbmp3',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries(chunks),
                        aligned_rows=aligned)
                    validate_epub_readaloud(built)
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        toc = ET.fromstring(archive.read('nav.xhtml')).find('.//{*}nav')
                    links = [(a.get('href'), a.text) for a in toc.iter(f'{{{X}}}a')]
                    self.assertEqual([('one.xhtml', expected), ('two.xhtml', 'Story ends.')], links)

    def test_fallback_toc_preserves_markup_labels_drops_blank_href_and_picks_first_paragraph(self):
        dead = '<li><a href="gone.xhtml">Gone</a></li>'
        for kind, label in (
                ('img', '<span><img src="x.png" alt="Icon"/></span>'),
                ('br', '<span>A<br/>B</span>')):
            for ncx in (False, True):
                with self.subTest(kind=kind, ncx=ncx):
                    book = self._toc_book(f'<ol><li>{label}<ol>{dead}</ol></li></ol>', include_ncx=ncx)
                    text = extract_epub_text('test.epub', archive_bytes=book)
                    for qwen in (False, True):
                        toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                        first_li = toc.find('{*}ol/{*}li')
                        label_link = first_li.find('{*}a')
                        self.assertIsNotNone(label_link)
                        self.assertEqual('one.xhtml', label_link.get('href'))
                        if kind == 'img':
                            self.assertEqual({'src': 'x.png', 'alt': 'Icon'}, label_link.find('{*}img').attrib)
                        else:
                            self.assertIsNotNone(label_link.find('{*}br'))
                            self.assertEqual('AB', ''.join(label_link.itertext()))
                        self.assertEqual(['one.xhtml', 'one.xhtml', 'two.xhtml'],
                                         [a.get('href') for a in toc.iter(f'{{{X}}}a')])

        for ncx in (False, True):
            with self.subTest(blank_href_ncx=ncx):
                book = self._toc_book(f'<ol><li><a href="">Blank</a></li>{dead}</ol>', include_ncx=ncx)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    link = toc.find('{*}ol/{*}li/{*}a')
                    self.assertIsNotNone(link)
                    self.assertEqual('Blank', link.text)
                    self.assertEqual('one.xhtml', link.get('href'))
                    self.assertIsNone(toc.find(f'.//{{{X}}}span'))

        book = self._toc_book(f'<ol>{dead}</ol>')
        chapter = f'<html xmlns="{X}"><head><title>A</title></head><body><p>First words.</p><p>Second words.</p></body></html>'
        book = _put_member(book, 'one.xhtml', chapter)
        text = extract_epub_text('test.epub', archive_bytes=book)
        for qwen in (False, True):
            toc = self._export_nav(book, text, qwen).find('.//{*}nav')
            self.assertEqual([('one.xhtml', 'First words.'), ('two.xhtml', 'Story ends.')],
                             [(a.get('href'), a.text) for a in toc.iter(f'{{{X}}}a')])

    def test_navigation_cleanup_edge_cases_and_wrappers(self):
        dead = '<li><a href="gone.xhtml">Gone</a></li>'
        one_two = '<ol><li><a href="one.xhtml">One</a></li><li><a href="two.xhtml">Two</a></li></ol>'

        # Declared missing file with no archive match reports readaloud-warning and refuses export.
        book = self._toc_book(
            '<ol><li><a href="one.xhtml">One</a></li><li><a href="gone.xhtml">G</a></li>'
            '<li><a href="two.xhtml">Two</a></li></ol>')
        with zipfile.ZipFile(io.BytesIO(book)) as archive:
            opf = archive.read('book.opf')
        item = b'<item id="miss" href="gone.xhtml" media-type="application/xhtml+xml"/>'
        book = _put_member(book, 'book.opf', opf.replace(b'</manifest>', item + b'</manifest>'))
        text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
        self.assertEqual('script.upload.readaloud-warning', report.get('readaloud_warning_key'))
        for qwen in (False, True):
            with self.assertRaisesRegex(ValueError, 'missing file'):
                self._export_nav(book, text, qwen)

        # Page-list tail text survives dead-item removal; landmarks raw li text stays dropped.
        pagelist = ('<nav epub:type="page-list"><ol><li><a href="gone.xhtml#p1">1</a></li> mid '
                    '<li><a href="one.xhtml">2</a></li></ol></nav>')
        landmarks = ('<nav epub:type="landmarks"><ol><li>Start <a epub:type="bodymatter" href="gone.xhtml">Go</a></li>'
                     '<li><a epub:type="toc" href="nav.xhtml">Contents</a></li></ol></nav>')
        book = self._toc_book(one_two, pagelist + landmarks)
        text = extract_epub_text('test.epub', archive_bytes=book)
        for qwen in (False, True):
            root = self._export_nav(book, text, qwen)
            navs = root.findall(f'.//{{{X}}}nav')
            self.assertEqual(3, len(navs))
            self.assertIn('mid', ''.join(navs[1].itertext()))
            self.assertEqual(['one.xhtml'], [a.get('href') for a in navs[1].iter(f'{{{X}}}a')])
            self.assertNotIn('Start', ''.join(navs[2].itertext()))
            self.assertIsNone(navs[2].find(f'.//{{{X}}}span'))
            self.assertEqual(['nav.xhtml'], [a.get('href') for a in navs[2].iter(f'{{{X}}}a')])

        # An empty inline tag adds no group label.
        book = self._toc_book('<ol><li><a href="one.xhtml">One</a></li><b></b><li><a href="two.xhtml">Two</a></li></ol>')
        text = extract_epub_text('test.epub', archive_bytes=book)
        for qwen in (False, True):
            toc = self._export_nav(book, text, qwen).find('.//{*}nav')
            self.assertIsNone(toc.find(f'.//{{{X}}}span'))
            self.assertEqual(['One', 'Two'], [li.findtext('{*}a') for li in toc.findall('{*}ol/{*}li')])

        # First-nested-ol fallback (fuzz seed 196) keeps NCX links as siblings of the source label.
        book = self._toc_book('<div><ol>L1</ol></div>', include_ncx=True)
        text = extract_epub_text('test.epub', archive_bytes=book)
        for qwen in (False, True):
            toc = self._export_nav(book, text, qwen).find('.//{*}nav')
            self.assertEqual(1, len(list(toc.iter(f'{{{X}}}ol'))))
            items = toc.findall('{*}ol/{*}li')
            self.assertEqual(3, len(items))
            self.assertEqual('L1', items[0].findtext('{*}a'))
            self.assertEqual('one.xhtml', items[0].find('{*}a').get('href'))
            self.assertEqual(['A Cold Morning', 'The Bridge'], [li.findtext('{*}a') for li in items[1:]])

        # Wrapped dead list with trailing label drops the wrapper in both NCX and chapter fallback (N14).
        for group, ncx in ((group, ncx) for group in ('ol', 'ul') for ncx in (False, True)):
            with self.subTest(wrapped_tail_ncx=ncx, group=group):
                book = self._toc_book(f'<div><{group}>{dead}</{group}><span>Tail</span></div>', include_ncx=ncx)
                text = extract_epub_text('test.epub', archive_bytes=book)
                titles = ['A Cold Morning', 'The Bridge'] if ncx else ['Story begins.', 'Story ends.']
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertIsNone(toc.find(f'.//{{{X}}}div'))
                    self.assertEqual([f'{{{X}}}ol'], [child.tag for child in toc])
                    items = toc.findall('{*}ol/{*}li')
                    self.assertEqual('Tail', items[0].findtext('{*}a'))
                    self.assertEqual('one.xhtml', items[0].find('{*}a').get('href'))
                    self.assertEqual(titles, [li.findtext('{*}a') for li in items[1:]])

        # #3239 (decided 2026-12-15): a label whose children are all dead links to the first surviving entry after it.
        for case, body, ncx in (
                ('live_sibling', f'<ol><li><span>Part</span><ol>{dead}</ol></li><li><a href="one.xhtml">One</a></li></ol>', False),
                ('all_dead_ncx', f'<ol><li><span>Part</span><ol>{dead}</ol></li></ol>', True),
                ('all_dead_chapters', f'<ol><li><span>Part</span><ol>{dead}</ol></li></ol>', False)):
            with self.subTest(dead_group_link=case):
                book = self._toc_book(body, include_ncx=ncx)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    first_li = toc.find('{*}ol/{*}li')
                    self.assertEqual('Part', first_li.findtext('{*}a'))
                    self.assertEqual('one.xhtml', first_li.find('{*}a').get('href'))
                    self.assertIsNone(first_li.find('{*}span'))
                    self.assertIsNone(first_li.find('{*}ol'))

    def test_ncx_fallback_lifts_a_group_whose_label_link_was_dead(self):
        # N15: a loose dead link ahead of a wrapped dead group must not leave an li that
        # starts with its sublist. The output matches the same TOC without that link.
        dead = '<li><a href="gone.xhtml">G</a></li>'
        section = f'<section><h2>Part</h2><ol>{dead}</ol></section>'
        second = f'<section><h2>Part 2</h2><ol>{dead}</ol></section>'
        for case, body, labels in (
                ('loose_link_first', f'<a href="gone.xhtml#x">G0</a>{section}', ['Part']),
                ('section_only', section, ['Part']),
                ('loose_link_two_groups', f'<a href="gone.xhtml#x">G0</a>{section}{second}', ['Part', 'Part 2']),
                ('two_groups', f'{section}{second}', ['Part', 'Part 2'])):
            with self.subTest(case=case):
                book = self._toc_book(body, include_ncx=True)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual([f'{{{X}}}ol'], [child.tag for child in toc])
                    items = toc.findall('{*}ol/{*}li')
                    self.assertEqual([[f'{{{X}}}a']] * (len(labels) + 2),
                                     [[child.tag for child in li] for li in items])
                    self.assertEqual(['one.xhtml'] * (len(labels) + 1) + ['two.xhtml'],
                                     [li.find('{*}a').get('href') for li in items])
                    self.assertEqual([*labels, 'A Cold Morning', 'The Bridge'],
                                     [''.join(li.itertext()) for li in items])

        # Repair may lift subitems, but every independent label stays in source order.
        sub = f'<ol><li><span>Sub</span><ol>{dead}</ol></li></ol>'
        for case, body, words in (
                ('tail_text', f'<ol><li><a href="gone.xhtml">G</a> Note{sub}</li></ol>', ['Note', 'Sub']),
                ('label_after_sublist', f'<ol><li><a href="gone.xhtml">G</a>{sub}<span>After</span></li></ol>',
                 ['Sub', 'After'])):
            with self.subTest(case=case):
                book = self._toc_book(body, include_ncx=True)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual([*words, 'A Cold Morning', 'The Bridge'],
                                     [part.strip() for part in toc.itertext() if part.strip()])

    def _fallback_links(self, chapter_body, chapter=None):
        """Publish chapter one under a TOC whose only link is dead; return each export's links."""
        book = self._toc_book('<ol><li><a href="gone.xhtml">Gone</a></li></ol>')
        chapter = chapter or f'<html xmlns="{X}"><head><title>A</title></head><body>{chapter_body}</body></html>'
        book = _put_member(book, 'one.xhtml', chapter)
        text = extract_epub_text('test.epub', archive_bytes=book)
        return [[(a.get('href'), ''.join(a.itertext()))
                 for a in self._export_nav(book, text, qwen).find('.//{*}nav').iter(f'{{{X}}}a')]
                for qwen in (False, True)]

    def test_fallback_label_keeps_text_the_narration_speaks_but_the_page_hides(self):
        # N16, pinned: the label follows the narration and main's replacement_title. An SVG
        # title and CSS-hidden text are in the source, so they stay. Changing this is a
        # separate decision (leftover issue), not a fix.
        ruby = '<ruby>第<rt>だい</rt></ruby>'
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"><title>Icon</title></svg>'
        for heading, expected in ((f'<h1>{ruby}一章{svg}</h1>', '第一章Icon'),
                                  (f'<h1><span style="display:none">Secret</span>{ruby}一章</h1>', 'Secret第一章')):
            with self.subTest(expected=expected):
                for links in self._fallback_links(f'{heading}<p>本文。</p>'):
                    self.assertEqual([('one.xhtml', expected), ('two.xhtml', 'Story ends.')], links)

    def test_fallback_excerpt_prefers_a_space_even_when_it_keeps_only_the_first_token(self):
        # N17, pinned: N13 asked for a word-boundary cut, and the label is source text.
        # A minimum length before preferring the space would keep more of an unspaced excerpt.
        for links in self._fallback_links('<p>ＡＢ ' + '本' * 120 + '</p>'):
            self.assertEqual([('one.xhtml', 'ＡＢ'), ('two.xhtml', 'Story ends.')], links)

    def test_fallback_label_uses_the_narration_when_nothing_is_visible(self):
        # N18, pinned: a chapter whose only text is a ruby reading has no visible text to
        # publish. The narration is the only source text left; the alternative is a generic label.
        for links in self._fallback_links('<p><ruby><rt>かん</rt></ruby></p>'):
            self.assertEqual([('one.xhtml', 'かん'), ('two.xhtml', 'Story ends.')], links)

    def test_bodyless_chapter_fallback_labels_follow_each_export_segmentation(self):
        # N19, pinned: in a chapter with no body element the two exports segment the
        # document differently, so their excerpts differ. Both are source text, and neither
        # includes the head title or the inline title element.
        chapter = (f'<html xmlns="{X}"><head><title>A</title></head>'
                   '<h1><ruby>第<rt>だい</rt></ruby>一章<title>Meta</title></h1><p>本文。</p></html>')
        chunk_links, qwen_links = self._fallback_links('', chapter=chapter)
        self.assertEqual([('one.xhtml', '第一章 本文。'), ('two.xhtml', 'Story ends.')], chunk_links)
        self.assertEqual([('one.xhtml', '第一章'), ('two.xhtml', 'Story ends.')], qwen_links)

    def test_linked_headings_keep_inline_text_and_group_links(self):
        title = '<h2><span><a href="one.xhtml">Contents</a> after</span></h2>'
        part = '<h2><a href="one.xhtml">Part</a></h2>'
        entries = '<ul><li><a href="two.xhtml">Two</a></li></ul>'
        for content, labels in ((title + entries, ['Contents', 'after', 'Two']),
                                ((part + entries) * 3, ['Part', 'Two'] * 3)):
            with self.subTest(content=content):
                book = self._toc_book(content)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual(labels, [s.strip() for s in toc.itertext() if s.strip()])
                    if content.startswith(part):
                        groups = toc.findall('{*}ol/{*}li')
                        self.assertEqual(3, len(groups))
                        for li in groups:
                            self.assertEqual('Part', li.findtext('{*}a'))
                            self.assertEqual('Two', li.findtext('{*}ol/{*}li/{*}a'))

    def test_nested_lists_keep_one_label_and_at_most_one_sublist(self):
        one = '<li><a href="one.xhtml">One</a></li>'
        two = '<li><a href="two.xhtml">Two</a></li>'
        for content, labels in (
                (f'<ol>{one}<ol><span>x</span></ol></ol>', ['One', 'x']),
                (f'<ol>{one}<ol/>{two}</ol>', ['One', 'Two']),
                (f'<ol><li><a href="one.xhtml">One</a><ol/></li>{two}</ol>', ['One', 'Two']),
                (f'<ol><ol aria-label="Part">{one}</ol>{two}</ol>', ['One', 'Two']),
                (f'<ol><ol title="Part">{one}</ol>{two}</ol>', ['One', 'Two']),
                (f'<ol><ol>{one}</ol>{two}</ol>', ['One', 'Two']),
                (f'<ol>{one}<ol>{two}</ol><ol>{one}</ol></ol>', ['One', 'Two', 'One']),
                (f'<ol><li><span>Part</span><ol>{one}</ol><ol>{two}</ol></li></ol>', ['Part', 'One', 'Two']),
                ('<a href="one.xhtml">One</a><ol/><ul/>', ['One'])):
            with self.subTest(content=content):
                book = self._toc_book(content)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertNotIn('readaloud_warning', report)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual(labels, [s.strip() for s in toc.itertext() if s.strip()])
                    for group in toc.iter(f'{{{X}}}ol'):
                        self.assertTrue(len(group))
                        for li in group:
                            self.assertEqual(f'{{{X}}}li', li.tag)
                            self.assertIn(li[0].tag, (f'{{{X}}}a', f'{{{X}}}span'))
                            self.assertLessEqual(len(li), 2)
                            if len(li) == 2:
                                self.assertEqual(f'{{{X}}}ol', li[1].tag)
                    if '<ol/><ul/>' in content:
                        self.assertIsNone(toc.find('{*}ol'))

    def test_only_nested_toc_links_belong_to_the_selected_toc(self):
        first = '<ol><li><a href="one.xhtml">One</a></li></ol>'
        second = '<nav epub:type="toc"><ol><li><a href="two.xhtml">Two</a></li></ol></nav>'
        list_free = '<a href="one.xhtml">One</a><nav epub:type="toc"><a href="two.xhtml">Two</a></nav>'
        ops_type = '{http://www.idpf.org/2007/ops}type'
        for body, extra, labels in ((first + second, '', ['One', 'Two']),
                                    (list_free, '', ['One', 'Two']),
                                    (first, f'<section>{second}</section>', ['One'])):
            with self.subTest(body=body):
                book = self._toc_book(body, extra)
                text = extract_epub_text('test.epub', archive_bytes=book)
                self.assertEqual('Two' in labels, 'Two' in text)
                self.assertEqual(labels, [link.title for link in alignment.read_epub_book(io.BytesIO(book)).toc])
                for qwen in (False, True):
                    root = self._export_nav(book, text, qwen)
                    self.assertEqual(1, len(root.findall('.//{*}nav')))
                    self.assertEqual(1, sum(1 for el in root.iter() if el.get(ops_type) == 'toc'))
                    self.assertEqual(labels, [a.text for a in root.iter(f'{{{X}}}a')])

    def test_case_recovery_respects_the_declared_target(self):
        for declared, href, missing in (('Two.xhtml', 'Two.xhtml', True), ('notes.xhtml', 'NOTES.xhtml', False)):
            with self.subTest(href=href):
                book = self._toc_book(f'<ol><li><a href="{href}">Notes</a></li>'
                                      '<li><a href="one.xhtml">One</a></li><li><a href="two.xhtml">Two</a></li></ol>')
                with zipfile.ZipFile(io.BytesIO(book)) as archive:
                    opf = archive.read('book.opf')
                    if not missing:
                        book = _put_member(book, declared, archive.read('one.xhtml'))
                item = f'<item id="notes" href="{declared}" media-type="application/xhtml+xml"/>'
                book = _put_member(book, 'book.opf', opf.replace(b'</manifest>', item.encode() + b'</manifest>'))
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual('One\n\nStory begins.\n\nTwo\n\nStory ends.', text)
                if missing:
                    self.assertEqual('script.upload.readaloud-warning', report.get('readaloud_warning_key'))
                    for qwen in (False, True):
                        with self.assertRaisesRegex(ValueError, 'missing file'):
                            self._export_nav(book, text, qwen)
                else:
                    self.assertNotIn('readaloud_warning', report)
                    expected = ['notes.xhtml', 'one.xhtml', 'two.xhtml']
                    self.assertEqual(expected, [a.href for a in alignment.read_epub_book(io.BytesIO(book)).toc])
                    for qwen in (False, True):
                        root = self._export_nav(book, text, qwen)
                        self.assertEqual(expected, [a.get('href') for a in root.iter(f'{{{X}}}a')])

    def test_dead_child_in_fallback_ncx_uses_chapter_links(self):
        book = self._toc_book('<ol><li><a href="gone.xhtml">Gone</a></li></ol>', include_ncx=True)
        with zipfile.ZipFile(io.BytesIO(book)) as archive:
            ncx = archive.read('toc.ncx').replace(b'</navPoint><navPoint', b'<navPoint')
            ncx = ncx.replace(b'</navMap>', b'</navPoint></navMap>').replace(b'two.xhtml', b'missing.xhtml')
        book = _put_member(book, 'toc.ncx', ncx)
        text = extract_epub_text('test.epub', archive_bytes=book)
        for qwen in (False, True):
            root = self._export_nav(book, text, qwen)
            self.assertEqual([('one.xhtml', 'Story begins.'), ('two.xhtml', 'Story ends.')],
                             [(a.get('href'), a.text) for a in root.iter(f'{{{X}}}a')])

    def test_stray_children_keep_toc_groups_and_order(self):
        first = '<li><a href="one.xhtml">One</a></li>'
        second = '<li><a href="two.xhtml">Two</a></li>'
        for content, label in (
                (f'<li><span>Part</span><ol>{first}</ol></li><span>x</span>{second}', 'Part'),
                (f'<li><span>Part</span><ul>{first}</ul></li>{second}', 'Part'),
                (f'<ul>{first}</ul><div>{second}</div>', None)):
            with self.subTest(content=content):
                page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                        f'<nav epub:type="toc"><ol>{content}</ol>After</nav></body></html>')
                book = navigation_epub(nav_body=page)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertNotIn('readaloud_warning', report)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual(1, ''.join(toc.itertext()).count('After'))
                    first_item = toc.find('{*}ol/{*}li')
                    self.assertEqual(label, first_item.findtext('{*}span'))
                    if label:
                        first_item = first_item.find('{*}ol/{*}li')
                    self.assertEqual('One', first_item.findtext('{*}a'))
                    second_item = toc.find('{*}ol/{*}li[2]')
                    if '<span>x</span>' in content:
                        self.assertEqual('x', second_item.findtext('{*}span'))
                        second_item = second_item.find('{*}ol/{*}li')
                    self.assertEqual('Two', second_item.findtext('{*}a'))
                    self.assertEqual(['One', 'Two', 'After'], [a.text for a in toc.iter(f'{{{X}}}a')])
                    self.assertEqual(['one.xhtml', 'two.xhtml', 'two.xhtml'], [a.get('href') for a in toc.iter(f'{{{X}}}a')])

    def test_dead_toc_falls_back_to_ncx_then_relative_chapter_links(self):
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                '<nav epub:type="toc"><h2>Contents</h2><ol id="links"><li><a>Label</a></li>'
                '<li><a href="">Blank</a></li><li><a href="gone.xhtml">Gone</a></li></ol></nav></body></html>')
        for source in ('ncx', 'none', 'dead', 'external'):
            with self.subTest(source=source):
                book = navigation_epub(nav_body=page, omit_nav_member=True, include_ncx=source != 'none')
                with zipfile.ZipFile(io.BytesIO(book)) as archive:
                    opf = archive.read('book.opf').replace(b'nav.xhtml', b'nav/index.xhtml')
                    chapter = archive.read('one.xhtml').replace(b'</body>', b'<h1>Heading</h1></body>')
                    if source == 'none':
                        chapter_two = archive.read('two.xhtml').replace(b'Story ends.', b'S' * 120)
                    else:
                        chapter_two = None
                    if source in ('dead', 'external'):
                        bad = b'gone.xhtml' if source == 'dead' else b'https://example.org/'
                        book = _put_member(book, 'toc.ncx', archive.read('toc.ncx').replace(b'one.xhtml', bad))
                nav = page
                if source == 'ncx':
                    nav = page.replace('<li><a>Label</a></li><li><a href="">Blank</a></li>', '')
                elif source == 'dead':
                    nav = page.replace('<li><a href="">Blank</a></li>', '')
                book = _put_member(_put_member(book, 'book.opf', opf), 'nav/index.xhtml', nav)
                book = _put_member(book, 'one.xhtml', chapter)
                if chapter_two is not None:
                    book = _put_member(book, 'two.xhtml', chapter_two)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertEqual('script.upload.missing-nav-target', report.get('readaloud_warning_key'))
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen, 'nav/index.xhtml').find('.//{*}nav')
                    self.assertEqual('Contents', toc.findtext('{*}h2'))
                    self.assertEqual(1, len(toc.findall('{*}ol')))
                    links = list(toc.iter(f'{{{X}}}a'))
                    if source == 'ncx':
                        expected = ['A Cold Morning', 'The Bridge']
                        expected_hrefs = ['../one.xhtml', '../two.xhtml']
                    elif source == 'none':
                        expected = ['Label', 'Blank', 'Heading', 'S' * 80]
                        expected_hrefs = ['../one.xhtml', '../one.xhtml', '../one.xhtml', '../two.xhtml']
                    elif source == 'dead':
                        expected = ['Label', 'Heading', 'Story ends.']
                        expected_hrefs = ['../one.xhtml', '../one.xhtml', '../two.xhtml']
                    else:
                        expected = ['Label', 'Blank', 'Heading', 'Story ends.']
                        expected_hrefs = ['../one.xhtml', '../one.xhtml', '../one.xhtml', '../two.xhtml']
                    self.assertEqual(expected_hrefs, [a.get('href') for a in links])
                    self.assertEqual(expected, [a.text for a in links])
                    self.assertIsNone(toc.find(f'.//{{{X}}}span'))

    def test_empty_list_and_ncx_preflight(self):
        from epub_readaloud import get_readaloud_navigation_points

        book = navigation_epub(include_ncx=True)
        text = extract_epub_text('test.epub', archive_bytes=book)
        built, _ = _build(book, text.split('\n\n'))
        with zipfile.ZipFile(io.BytesIO(book)) as archive:
            page = archive.read('nav.xhtml')
        empty = page.replace(b'</nav>', b'<ol/></nav>')
        with self.assertRaisesRegex(ValueError, 'ordered list'):
            validate_epub_readaloud(_put_member(built, 'nav.xhtml', empty))
        path, package, ns, manifest, _, _ = get_spine_documents(book)

        def preflight(raw, *, selected=False, omitted=()):
            raw_book = _put_member(book, 'nav.xhtml', raw)
            with zipfile.ZipFile(io.BytesIO(raw_book)) as archive:
                return get_readaloud_navigation_points(
                    archive, manifest, path, package.find(ns + 'spine'),
                    toc_status='empty' if selected else 'links', ncx_selected=selected, omitted=set(omitted))

        with self.assertRaisesRegex(ValueError, 'malformed'):
            preflight(b'<html>', selected=True)
        with self.assertRaisesRegex(ValueError, 'nav link is external'):
            preflight(page.replace(b'one.xhtml', b'https://example.org/'))
        # Removing the omitted target serializes the page before the DTD is replaced.
        dtd = b'<?xml version="1.0"?><!DOCTYPE html [<!ENTITY nb "&#160;">]>'
        linked = dtd + page.replace(b'one.xhtml', b'toc.ncx')
        with self.assertRaisesRegex(ValueError, 'malformed'):
            preflight(linked)
        self.assertEqual(([], None), preflight(linked, omitted={'toc.ncx'}))
        cased = page.replace(b'one.xhtml', b'TOC.NCX')
        self.assertEqual(([], None), preflight(cased, omitted={'toc.ncx'}))
        # The omitted spelling must not make a retained case match ambiguous.
        book = _put_member(book, 'Toc.ncx', b'other')
        self.assertEqual(([], None), preflight(cased, omitted={'toc.ncx'}))

    def test_first_dead_link_warning_precedes_skipped_navigation(self):
        raw = navigation_epub(include_ncx=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive, io.BytesIO() as buf:
            with zipfile.ZipFile(buf, 'w') as target:
                for name in archive.namelist():
                    data = archive.read(name)
                    if name == 'nav.xhtml':
                        data = data.replace(b'one.xhtml', b'first.xhtml').replace(b'two.xhtml', b'last.xhtml')
                    if name == 'book.opf':
                        data = data.replace(b'toc.ncx', b'./toc.ncx')
                    target.writestr('./toc.ncx' if name == 'toc.ncx' else name, data)
            book = buf.getvalue()
        for options in ({'include_report': True}, {'include_navigation_only': True}):
            report = extract_epub_text('test.epub', archive_bytes=book, **options)[1]
            self.assertEqual('script.upload.missing-nav-target', report.get('readaloud_warning_key'))
            self.assertEqual({'href': 'first.xhtml'}, report['readaloud_warning_values'])

    def test_case_and_invalid_auxiliary_links_use_retained_names(self):
        bad = ''.join(f'<li><a href="{href}">Bad</a></li>' for href in ('https://example.org/', '#', 'gone.xhtml'))
        extra = ''.join(f'<nav epub:type="{kind}"><ol>{bad}<li><a href="TWO.xhtml">Two</a></li></ol></nav>'
                        for kind in ('page-list', 'landmarks'))
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                '<nav epub:type="toc"><ol><li><a href="">Label</a></li>'
                '<li><a href="ONE.xhtml">First</a></li></ol></nav>'
                f'{extra}</body></html>')
        book = navigation_epub(nav_body=page)
        text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
        self.assertNotIn('readaloud_warning', report)
        self.assertEqual('First', text.split('\n\n')[0])
        self.assertEqual([('First', 'one.xhtml')],
                         [(a.title, a.href) for a in alignment.read_epub_book(io.BytesIO(book)).toc])
        for qwen in (False, True):
            root = self._export_nav(book, text, qwen)
            self.assertEqual([['one.xhtml', 'one.xhtml'], ['two.xhtml'], ['two.xhtml']],
                             [[a.get('href') for a in n.iter(f'{{{X}}}a')] for n in root.findall('.//{*}nav')])

    def test_extra_toc_cannot_publish_a_missing_target(self):
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                '<nav epub:type="toc"><ol><li><a href="one.xhtml">One</a></li></ol></nav>'
                '<nav epub:type="toc"><ol><li><a href="gone.xhtml">Gone</a></li></ol></nav>End</body></html>')
        book = navigation_epub(nav_body=page)
        text = extract_epub_text('test.epub', archive_bytes=book)
        for qwen in (False, True):
            built, _ = _build(book, text.split('\n\n'), qwen=qwen)
            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                root = ET.fromstring(archive.read('nav.xhtml'))
            self.assertEqual(1, len(root.findall('.//{*}nav')))
            with self.assertRaisesRegex(ValueError, 'multiple toc'):
                validate_epub_readaloud(_put_member(built, 'nav.xhtml', page))
            self.assertEqual(['one.xhtml'], [a.get('href') for a in root.iter(f'{{{X}}}a')])
            self.assertIn('End', ''.join(root.itertext()))

    def test_retained_unordered_toc_keeps_nav_titles_and_hierarchy(self):
        items = ('<ul id="list"><li><a href="one.xhtml">First</a>'
                 '<ul><li><a href="two.xhtml">Second</a></li></ul></li></ul>')
        ordered = items.replace('ul', 'ol')
        loose = '<ul id="list"><a href="one.xhtml">First</a><a href="two.xhtml">Second</a></ul>'
        for prefix, wrapped in (('', loose), ('', f'<div>{items}</div>'), ('<ol/>', items), ('', items),
                                ('<ol/>', ordered), ('', f'<div>{ordered}</div>')):
            with self.subTest(prefix=prefix, wrapped=wrapped):
                page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                        '<nav epub:type="toc"><h2><a href="nav.xhtml#contents">Contents</a></h2>'
                        f'{prefix}{wrapped}</nav><p id="contents">Keep</p></body></html>')
                book = navigation_epub(nav_body=page, include_ncx=True)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                self.assertNotIn('readaloud_warning', report)
                self.assertEqual(['Contents', 'First', 'Second'],
                                 [a.title for a in alignment.read_epub_book(io.BytesIO(book)).toc])
                for qwen in (False, True):
                    built, _ = _build(book, text.split('\n\n'), qwen=qwen)
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        output = archive.read('nav.xhtml')
                    root = ET.fromstring(output)
                    toc = root.find(f'.//{{{X}}}nav')
                    self.assertEqual([f'{{{X}}}h2', f'{{{X}}}ol'], [el.tag for el in toc])
                    self.assertEqual('list', toc[1].get('id'))
                    if wrapped == loose:
                        self.assertEqual(2, len(toc[1].findall('{*}li')))
                    else:
                        self.assertEqual('Second', toc[1].findtext('{*}li/{*}ol/{*}li/{*}a'))
                    self.assertEqual('Contents', toc[0].findtext('{*}a'))
                    self.assertEqual(['First', 'Second'], [a.text for a in toc[1].iter(f'{{{X}}}a')])
                    self.assertEqual('Keep', root.findtext('.//{*}p'))
                    with self.assertRaisesRegex(ValueError, 'ordered list'):
                        validate_epub_readaloud(_put_member(built, 'nav.xhtml', page))

    def test_dead_toc_targets_are_dropped_with_an_upload_warning(self):
        gone = '<li><a href="gone.xhtml">Intro</a></li>'
        keep = '<li><a href="two.xhtml#end">End</a></li>'
        for case, entries, expected in (
                ('last', gone, ['one.xhtml', 'two.xhtml']),
                ('mixed', gone + keep, ['two.xhtml#end']),
                ('local', gone + '<li><a href="#top">Start</a></li>', ['#top']),
                ('group', '<li><a href="gone.xhtml">Part</a><ol>' + keep + '</ol></li>', ['two.xhtml#end'])):
            with self.subTest(case=case):
                page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                        f'<nav epub:type="toc" id="top"><ol>{entries}</ol></nav></body></html>')
                book = navigation_epub(nav_body=page)
                text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                plain = extract_epub_text('test.epub', archive_bytes=book, include_navigation_only=True)
                self.assertEqual('script.upload.missing-nav-target', report.get('readaloud_warning_key'))
                self.assertEqual(report['readaloud_warning'], plain[1]['readaloud_warning'])
                self.assertIn('gone.xhtml', report['readaloud_warning'])
                self.assertNotIn('Intro', text)
                for qwen in (False, True):
                    built, _ = _build(book, text.split('\n\n'), qwen=qwen)
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        root = ET.fromstring(archive.read('nav.xhtml'))
                    toc = root.find('.//{*}nav')
                    self.assertEqual(expected, [a.get('href') for a in toc.iter(f'{{{X}}}a')])
                    self.assertTrue(all(len(el) for el in toc.iter(f'{{{X}}}ol')))
                    if case == 'group':
                        self.assertEqual('Part', toc.findtext('.//{*}span'))

    def test_missing_toc_link_never_hides_a_blocker_or_rewrites_the_ncx(self):
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                '<nav epub:type="toc"><ol><li><a href="gone.xhtml">Intro</a></li>'
                '<li><a href="https://example.org/">Site</a></li></ol></nav></body></html>')
        external = navigation_epub(nav_body=page)
        ncx = navigation_epub(nav_body=page.replace('Intro', '').replace('https://example.org/', 'one.xhtml')
                              .replace('Site', ''), include_ncx=True)
        with zipfile.ZipFile(io.BytesIO(ncx)) as archive:
            dead = _put_member(ncx, 'toc.ncx', archive.read('toc.ncx').replace(b'one.xhtml', b'gone.xhtml'))
        for book, reason in ((external, 'nav link is external'), (dead, 'nav link is unresolved')):
            text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
            self.assertEqual('script.upload.readaloud-warning', report['readaloud_warning_key'])
            self.assertIn(reason, report['readaloud_warning'])
            with self.assertRaisesRegex(ValueError, reason):
                _build(book, text.split('\n\n'))
        text, report = extract_epub_text('test.epub', archive_bytes=ncx, include_report=True)
        self.assertEqual('script.upload.missing-nav-target', report['readaloud_warning_key'])
        built, _ = _build(ncx, text.split('\n\n'))
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            self.assertNotIn(b'gone.xhtml', archive.read('nav.xhtml'))
            self.assertIn(b'A Cold Morning', archive.read('nav.xhtml'))

    def test_landmark_cleanup_preserves_valid_groups_and_removes_empty_wrappers(self):
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                '<nav epub:type="toc" id="here"><ol><li><a href="one.xhtml">One</a></li></ol></nav>'
                '<section><nav epub:type="landmarks"><ol>{}</ol></nav></section></body></html>')
        gone = '<li><a href="gone.xhtml">Gone</a></li>'
        keep = '<li><a href="two.xhtml">Keep</a></li>'
        group = '<li><span>Group</span><ol>{}</ol></li>'
        for case, items, expected in (
                ('all', gone, []), ('nested', group.format(gone) + keep, ['two.xhtml']),
                ('partial', group.format(gone + keep), ['two.xhtml']),
                ('parent', '<li><a href="gone.xhtml">Group</a><ol>' + keep + '</ol></li>', ['two.xhtml']),
                ('links', gone + '<li><a href="#here">Chapters</a></li><li><a href="toc.ncx">NCX</a></li>'
                 '<li><a href="cover.png">Cover</a></li>', ['#here', 'toc.ncx', 'cover.png']),
                ('case', '<li><a href="ONE.xhtml#start">Start</a></li>' + keep, ['one.xhtml#start', 'two.xhtml'])):
            book = navigation_epub(nav_in_spine=False, nav_body=page.format(items), include_ncx=True,
                                   cover=case == 'links')
            text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
            self.assertNotIn('readaloud_warning', report)
            for qwen in (False, True):
                with self.subTest(case=case, qwen=qwen):
                    built, _ = _build(book, text.split('\n\n'), qwen=qwen)
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        root = ET.fromstring(archive.read('nav.xhtml'))
                    navs = root.findall(f'.//{{{X}}}nav')
                    self.assertEqual(2 if expected else 1, len(navs))
                    self.assertEqual(bool(expected), root.find(f'.//{{{X}}}section') is not None)
                    if expected:
                        self.assertEqual(expected, [a.get('href') for a in navs[1].iter(f'{{{X}}}a')])
                        self.assertEqual(case in ('partial', 'parent'), 'Group' in ''.join(navs[1].itertext()))
                        if case == 'parent':
                            self.assertEqual('Group', navs[1].findtext(f'.//{{{X}}}span'))
                            self.assertIsNone(navs[1].find(f'.//{{{X}}}span').get('href'))
                        self.assertTrue(all(len(ol) for ol in navs[1].iter(f'{{{X}}}ol')))

    def test_removing_a_broken_landmarks_nav_keeps_wrapper_content(self):
        nav = '<nav epub:type="landmarks"><ol><li><a href="gone.xhtml">Gone</a></li></ol></nav>'
        page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                '<nav epub:type="toc"><ol><li><a href="one.xhtml">One</a></li></ol></nav>{}</body></html>')
        for case, body, section, text in (
                ('nested wrappers', '<div><section>' + nav + '</section></div>', False, ''),
                ('heading', '<section><h2>Guide</h2>' + nav + '</section>', True, 'Guide'),
                ('tail text', '<section>' + nav + 'tail words</section>', True, 'tail words')):
            book = navigation_epub(nav_in_spine=False, nav_body=page.format(body), include_ncx=True)
            text_out = extract_epub_text('test.epub', archive_bytes=book)
            for qwen in (False, True):
                with self.subTest(case=case, qwen=qwen):
                    built, _ = _build(book, text_out.split('\n\n'), qwen=qwen)
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        root = ET.fromstring(archive.read('nav.xhtml'))
                    self.assertEqual(1, len(root.findall(f'.//{{{X}}}nav')))
                    self.assertIsNone(root.find(f'.//{{{X}}}div'))
                    found = root.find(f'.//{{{X}}}section')
                    self.assertEqual(section, found is not None)
                    if section:
                        self.assertEqual(text, ''.join(found.itertext()).strip())

    def test_landmarks_only_link_to_retained_files(self):
        for href in ('gone.xhtml', 'n%5Cnav.xhtml'):
            with self.subTest(href=href):
                page = (f'<html xmlns="{X}" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                        '<nav epub:type="toc"><ol><li><a href="one.xhtml">One</a></li></ol></nav>'
                        '<nav epub:type="landmarks"><ol><li><a href="one.xhtml">Start</a></li>'
                        f'<li><a href="{href}">Missing</a></li></ol></nav></body></html>')
                book = navigation_epub(nav_in_spine=False, nav_body=page)
                if href.startswith('n%'):
                    with zipfile.ZipFile(io.BytesIO(book)) as archive:
                        package = archive.read('book.opf')
                    bad = br'<item id="bad" href="n\nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                    book = _put_member(book, 'book.opf', package.replace(b'<manifest>', b'<manifest>' + bad))
                    book = _put_member(book, r'n\nav.xhtml', b'never parse this')
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    built, _ = _build(book, text.split('\n\n'), qwen=qwen)
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        output = archive.read('nav.xhtml')
                        root = ET.fromstring(output)
                        landmarks = root.findall(f'.//{{{X}}}nav')[1]
                        self.assertEqual(['one.xhtml'], [a.get('href') for a in landmarks.iter(f'{{{X}}}a')])
                        self.assertEqual(1, len(list(landmarks.iter(f'{{{X}}}li'))))
                    broken = output.replace(b'href="one.xhtml">Start', b'href="gone.xhtml">Start')
                    with self.assertRaisesRegex(ValueError, 'nav link is unresolved'):
                        validate_epub_readaloud(_put_member(built, 'nav.xhtml', broken))

    def test_unsafe_ncx_is_never_opened_by_name_or_retained(self):
        raw = navigation_epub(include_ncx=True, nav_in_spine=False)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('book.opf')
            safe = archive.read('nav.xhtml')
        empty = safe.replace(b'<a href="one.xhtml">A Cold Morning</a><a href="two.xhtml">The Bridge</a>', b'<ol/>')
        bad_nav = r'n\nav.xhtml'
        bad_ncx = r't\oc.ncx'
        original_open = zipfile.ZipFile.open

        def checked_open(archive, name, *args, **kwargs):
            # Archive admission streams ZipInfo objects to enforce expansion limits.
            if isinstance(name, str):
                self.assertNotIn(name, (bad_nav, ncx))
            return original_open(archive, name, *args, **kwargs)

        for nav, ncx in (('safe', bad_ncx), ('empty', bad_ncx), ('unsafe', bad_ncx), ('none', bad_ncx),
                         ('safe', './toc.ncx'), ('safe', '/toc.ncx'), ('none', '.'), ('none', '..')):
            with self.subTest(nav=nav, ncx=ncx):
                opf = package.replace(b'toc.ncx', ncx.encode())
                if nav == 'none':
                    opf = opf.replace(b'version="3.0"', b'version="2.0"')
                    opf = opf.replace(b'<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>', b'')
                elif nav == 'unsafe':
                    opf = opf.replace(b'nav.xhtml', bad_nav.encode())
                buf = io.BytesIO()
                with zipfile.ZipFile(io.BytesIO(raw)) as source, zipfile.ZipFile(buf, 'w') as target:
                    for name in source.namelist():
                        if name not in ('nav.xhtml', 'toc.ncx', 'book.opf'):
                            target.writestr(name, source.read(name))
                    target.writestr('book.opf', opf)
                    target.writestr(ncx, source.read('toc.ncx').replace(b'A Cold Morning', b'Never read'))
                    if nav != 'none':
                        target.writestr(bad_nav if nav == 'unsafe' else 'nav.xhtml', empty if nav == 'empty' else safe)
                book = buf.getvalue()
                with patch.object(zipfile.ZipFile, 'open', checked_open), \
                        patch.object(zipfile.ZipFile, 'extract', side_effect=AssertionError), \
                        patch.object(zipfile.ZipFile, 'extractall', side_effect=AssertionError):
                    text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
                    self.assertIn(ncx, report['readaloud_warning'])
                    self.assertIn((ncx, 'unsafe_ncx_skipped'), [(row['resource'], row['reason'])
                                  for row in report['rows'] if row['kind'] == 'navigation_source'])
                    key = 'skipped-navigation' if nav == 'safe' else 'readaloud-warning'
                    self.assertEqual('script.upload.' + key, report['readaloud_warning_key'])
                    if nav == 'unsafe':
                        self.assertIn((bad_nav, 'unsafe_navigation_skipped'), [(row['resource'], row['reason'])
                                      for row in report['rows'] if row['kind'] == 'navigation_source'])
                    captured = extract_epub_text('test.epub', archive_bytes=book, include_navigation_only=True)
                    self.assertEqual(report['readaloud_warning'], captured[1]['readaloud_warning'])
                    expected = ['A Cold Morning', 'The Bridge'] if nav == 'safe' else []
                    self.assertEqual(expected, [link.title for link in alignment.read_epub_book(io.BytesIO(book)).toc])
                    self.assertIn('Story begins.', _load_aligned_text(book))
                    self.assertEqual(expected, [row['label'] for row in get_spine_documents(book)[-1]['toc']])
                    if nav != 'safe':
                        self.assertEqual('Story begins.\n\nStory ends.', text)
                        for qwen in (False, True):
                            with self.assertRaisesRegex(ValueError, 'no navigation document|no toc links') as caught:
                                _build(book, text.split('\n\n'), qwen=qwen)
                            self.assertIn(ncx, str(caught.exception))
                            if nav == 'unsafe':
                                self.assertIn(bad_nav, str(caught.exception))
                        continue
                    self.assertEqual('A Cold Morning\n\nStory begins.\n\nThe Bridge\n\nStory ends.', text)
                    built, _ = _build(book, text.split('\n\n'))
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        self.assertNotIn(ncx, archive.namelist())
                        self.assertNotIn(b'id="ncx"', archive.read('book.opf'))
                        self.assertNotIn(b'toc="ncx"', archive.read('book.opf'))
                        self.assertIn(b'A Cold Morning', archive.read('nav.xhtml'))

    def test_unused_member_names_match_publication_rules(self):
        raw = make_epub3()
        for member in ('.', '..', '/', '//', './', 'OEBPS/..', '/abs.txt', 'C:/x',
                       'OEBPS/./x', 'a//b', r'OEBPS\img\a.png'):
            with self.subTest(member=member):
                book = _put_member(raw, member, b'')
                self.assert_export_warning(book, 'Unsafe EPUB archive member')
                with tempfile.TemporaryDirectory() as tmp:
                    source = Path(tmp) / 'unused.epub'
                    source.write_bytes(book)
                    self.assertIn('Hello synthetic world.', alignment.load_epub(str(source)))
        book = _put_member(raw, 'OEBPS/', b'')
        text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
        self.assertNotIn('readaloud_warning', report)
        self.assertEqual('Chapter One\n\nHello synthetic world.', text)
        _build(book, [text])

    def assert_export_warning(self, book, reason):
        try:
            text, report = extract_epub_text('test.epub', archive_bytes=book, include_report=True)
        except ValueError as error:
            self.fail(f'Unused member should warn and allow extraction: {error}')
        self.assertEqual('Chapter One\n\nHello synthetic world.', text)
        self.assertEqual(text, extract_epub_text('test.epub', archive_bytes=book))
        self.assertIn(reason, report.get('readaloud_warning', ''))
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

    def test_import_accepts_an_unused_link_and_refuses_a_needed_one(self):
        # #4215: the archive check refuses each link, except for the import, which has its own rule.
        from calibre_import import _validate_epub_bytes
        from epub_publication import get_epub_publication_candidate
        with zipfile.ZipFile(io.BytesIO(make_epub3())) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
            chapter = next(name for name, data in members.items() if b'Hello synthetic world.' in data)
        members['OEBPS/asset.css'] = b'target'

        def link(linked):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, 'w') as archive:
                for name, data in members.items():
                    info = zipfile.ZipInfo(name)
                    info.external_attr = (0o120777 if name == linked else 0o100644) << 16
                    archive.writestr(info, data)
            return buffer.getvalue()

        for linked in ('OEBPS/asset.css', chapter):
            raw = link(linked)
            with self.subTest(linked=linked), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'linked.epub'
                path.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, f'symbolic link: {linked!r}'):
                    alignment.load_epub(str(path))
                _validate_epub_bytes(raw)
                candidate = get_epub_publication_candidate(raw, filename='linked.epub', text_sha256='a' * 64)
                self.assertEqual('available', candidate['metadata_status'])
                for options in ({}, {'archive_bytes': raw}):
                    if linked == chapter:
                        with self.assertRaisesRegex(ValueError, f'symbolic link: {linked!r}'):
                            try:
                                extract_epub_text(str(path), **options)
                            except ValueError as error:
                                self.assertTrue(_load_fuzz_common().is_expected_epub_extract_value_error(error))
                                raise
                    else:
                        self.assertEqual('Chapter One\n\nHello synthetic world.',
                                         extract_epub_text(str(path), **options))

    def test_import_refuses_symlinked_package_and_never_reads_symlink_evidence_or_unused_ncx(self):
        fuzz_common = _load_fuzz_common()
        with zipfile.ZipFile(io.BytesIO(make_epub3())) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        opf_key = next(name for name in members if name.endswith('.opf'))
        nav_key = next(name for name in members if 'nav' in name)
        prefix = opf_key.rsplit('/', 1)[0] + '/' if '/' in opf_key else ''

        for target in ('META-INF/container.xml', opf_key, nav_key):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w') as archive:
                for name, data in members.items():
                    info = zipfile.ZipInfo(name)
                    info.external_attr = (0o120777 if name == target else 0o100644) << 16
                    archive.writestr(info, data)
            with self.subTest(symlink=target), self.assertRaisesRegex(ValueError, 'symlink'):
                try:
                    extract_epub_text('linked.epub', archive_bytes=buf.getvalue())
                except ValueError as error:
                    self.assertTrue(fuzz_common.is_expected_epub_extract_value_error(error))
                    raise

        # Symlinked non-linear spine item and unused secondary NCX must never be read via zf.read.
        gbk_nav = (
            '<?xml version="1.0" encoding="GBK"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            '<body><nav epub:type="toc"><ol><li><a href="ch2.xhtml">尴尬</a></li></ol></nav></body></html>'
        ).encode('utf-8')
        opf_ext = members[opf_key].decode('utf-8').replace(
            '</manifest>',
            '<item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/></manifest>',
        ).replace('</spine>', '<itemref idref="ch2" linear="no"/></spine>')
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as archive:
            for name, data in members.items():
                info = zipfile.ZipInfo(name)
                info.external_attr = 0o100644 << 16
                if name == opf_key:
                    archive.writestr(info, opf_ext.encode('utf-8'))
                elif name == nav_key:
                    archive.writestr(info, gbk_nav)
                else:
                    archive.writestr(info, data)
            for sym_name, sym_data in (
                (prefix + 'ch2.xhtml', '<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>尴尬</h2></body></html>'.encode('utf-8')),
                (prefix + 'toc.ncx', b'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap/></ncx>'),
            ):
                info = zipfile.ZipInfo(sym_name)
                info.external_attr = 0o120777 << 16
                archive.writestr(info, sym_data)
        read_members = []
        orig_read = zipfile.ZipFile.read

        def tracking_read(self_zf, name, *args, **kwargs):
            read_members.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
            return orig_read(self_zf, name, *args, **kwargs)

        with patch.object(zipfile.ZipFile, 'read', tracking_read):
            text, report = extract_epub_text('linked.epub', archive_bytes=buf.getvalue(), include_report=True)
        self.assertEqual('Chapter One\n\nHello synthetic world.', text)
        self.assertIn('symlink', report.get('readaloud_warning', ''))
        self.assertNotIn(prefix + 'ch2.xhtml', read_members)
        self.assertNotIn(prefix + 'toc.ncx', read_members)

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
        for href, member in ((r'sub\ch1.xhtml', r'OEBPS/sub\ch1.xhtml'),
                             ('../.', '.'), ('..', '.'), ('.', '.'), ('/', '.'), ('/.', '.'),
                             ('../..', '..'), ('/..', '..'), ('%2e%2e/%2e', '.')):
            opf = 'content.opf' if href == '.' else 'OEBPS/content.opf'
            raw = make_epub3(zip_path=member, href=href, opf_path=opf)
            with self.subTest(href=href, reader='import'), self.assertRaisesRegex(ValueError, 'Unsafe EPUB'):
                try:
                    extract_epub_text('test.epub', archive_bytes=raw)
                except ValueError as error:
                    self.assertTrue(_load_fuzz_common().is_expected_epub_extract_value_error(error))
                    raise
            with self.subTest(href=href, reader='alignment'), self.assertRaisesRegex(ValueError, 'Unsafe EPUB'):
                alignment.read_epub_book(io.BytesIO(raw))
            with self.subTest(href=href, reader='export'), self.assertRaisesRegex(ValueError, 'Unsafe EPUB|escapes'):
                _build(raw, ['Chapter One Hello synthetic world.'])
        raw = make_epub3(zip_path='chapter.xhtml', href='../chapter.xhtml')
        self.assertIn('Hello synthetic world.', extract_epub_text('test.epub', archive_bytes=raw))
        book = alignment.read_epub_book(io.BytesIO(raw))
        self.assertIn(b'Hello synthetic world.', book.get_item_with_id('c1').content)
        _build(raw, ['Chapter One Hello synthetic world.'])

    def test_html_uppercase_body_inside_head_exports_without_title(self):
        # #3309: HTMLParser folds BODY inside head in text/html; XHTML stays exact.
        from epub_readaloud import get_xhtml_segments
        for head, body in (('head', 'BODY'), ('HEAD', 'BODY'), ('head', 'Body')):
            doc = f'<html xmlns="{X}"><{head}><title>Silent Title</title><{body}><p>Para one.</p><p>Para two.</p></{body}></{head}></html>'
            raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Ch1')])
            chunks = extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
            self.assertEqual(['Ch1', 'Para one.', 'Para two.'], chunks)
            for aligned in (False, True):
                with self.subTest(head=head, body=body, aligned=aligned):
                    built, _ = _build(raw, chunks[1:], qwen=aligned)
                    rows, _ = _clips(built)
                    self.assertEqual([('p', 'Para one.'), ('p', 'Para two.')],
                                     [(tag.lower(), text) for tag, text, _, _ in rows])
                    self.assertNotIn('Silent Title', ' '.join(row[1] for row in rows))
        xhtml_doc = f'<html xmlns="{X}"><head><title>Silent</title><BODY><p>Para one.</p></BODY></head></html>'
        xhtml_raw = make_epub('', media_type='application/xhtml+xml', raw_document=xhtml_doc, toc_links=[('ch1.xhtml', 'Ch1')])
        xhtml_path = get_spine_documents(xhtml_raw)[4][0]['path']
        self.assertEqual([], get_xhtml_segments(xhtml_raw, xhtml_path)[1])
        # An empty or title-only BODY before a second non-empty body still narrates the second body.
        for first_body in ('<BODY/>', '<BODY><title>Meta</title></BODY>', '<body/>'):
            twin_doc = f'<html xmlns="{X}"><head><title>Silent</title>{first_body}<BODY><p>Second.</p></BODY></head></html>'
            twin_raw = make_epub('', media_type='text/html', raw_document=twin_doc, toc_links=[('ch1.xhtml', 'Ch1')])
            for aligned in (False, True):
                with self.subTest(first_body=first_body, aligned=aligned):
                    built, _ = _build(twin_raw, ['Second.'], qwen=aligned)
                    rows, _ = _clips(built)
                    self.assertEqual([('p', 'Second.')], [(tag.lower(), text) for tag, text, _, _ in rows])
        # Direct text, child tail, nested text, and script skipping inside folded BODY.
        from epub_readaloud import (_EXCLUDE_METADATA, _XHTML_EXCLUDE, _first_visible_body,
                                    _is_title_element, _repair_leaf_toc_spans, _visible_pieces, _visible_text)
        # text/html shows a <title> only as the label of a graphic (#3300).
        title_node = ET.fromstring(f'<p xmlns="{X}"><title>Label.</title>Prose.</p>')
        for in_svg, spoken in ((False, 'Prose.'), (True, 'Label.Prose.')):
            self.assertEqual(spoken, ''.join(_visible_pieces(title_node, _EXCLUDE_METADATA, in_svg=in_svg)))
            self.assertEqual(spoken, _visible_text(title_node, _EXCLUDE_METADATA, in_svg=in_svg))
        # In text/html, non-XHTML <title> inside folded BODY is skipped like HTMLParser;
        # XHTML policies keep the XHTML namespace requirement.
        svg = 'http://www.w3.org/2000/svg'
        foreign_title = ET.fromstring(f'<html xmlns="{X}"><head><title>T</title><BODY><title xmlns="urn:other">Other</title></BODY></head></html>')
        self.assertEqual((True, None, False), _first_visible_body(foreign_title, _EXCLUDE_METADATA))
        svg_title = ET.fromstring(f'<html xmlns="{X}"><head><title>T</title><BODY><svg xmlns="{svg}"><title>SvgT</title></svg></BODY></head></html>')
        self.assertEqual((True, None, False), _first_visible_body(svg_title, _EXCLUDE_METADATA))
        self.assertTrue(_is_title_element(f'{{{svg}}}title', _EXCLUDE_METADATA))
        self.assertFalse(_is_title_element(f'{{{svg}}}title', _XHTML_EXCLUDE))
        self.assertTrue(_is_title_element('{urn:other}title', _EXCLUDE_METADATA))
        self.assertFalse(_is_title_element('{urn:other}title', _XHTML_EXCLUDE))
        self.assertTrue(_is_title_element(f'{{{X}}}title', _XHTML_EXCLUDE))
        self.assertFalse(_is_title_element(f'{{{X}}}TITLE', _XHTML_EXCLUDE))
        self.assertFalse(_is_title_element(f'{{{X}}}p', _XHTML_EXCLUDE))
        self.assertFalse(_is_title_element(f'{{{X}}}ul', _XHTML_EXCLUDE))
        # text/html parity across get_xhtml_segments, extract_epub_text, load_epub, and export.
        import os
        import tempfile
        from alexandria_alignment import load_epub
        from epub_readaloud import _has_mixed_flow, get_xhtml_segments
        # <BODY> ends the head. So a graphic there has a label, as in every other body.
        for body_inner, spoken in (
                (f'<svg xmlns="{svg}"><title>SvgT</title><text>Real.</text></svg>', 'SvgT Real.'),
                ('<title xmlns="urn:other">Other</title><p>Real.</p>', 'Real.'),
                ('<title><p>Meta</p></title><p>Real.</p>', 'Real.'),
                ('<TITLE><p>Meta</p></TITLE><p>Real.</p>', 'Real.')):
            with self.subTest(body_inner=body_inner):
                doc = f'<html xmlns="{X}"><head><title>T</title><BODY>{body_inner}</BODY></head></html>'
                raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Ch1')])
                path = get_spine_documents(raw)[4][0]['path']
                segs = [s['text'] for s in get_xhtml_segments(raw, path)[1]]
                self.assertEqual(['Real.'], segs)
                self.assertEqual([spoken], [s['text'] for s in get_xhtml_segments(get_export_book(raw), path)[1]])
                extracted = extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
                self.assertEqual(['Ch1', spoken], [part.strip() for part in extracted])
                with tempfile.NamedTemporaryFile(suffix='.epub', delete=False) as tf:
                    tf.write(raw)
                    tmp_path = tf.name
                try:
                    self.assertEqual(spoken, load_epub(tmp_path).strip())
                finally:
                    os.unlink(tmp_path)
                for aligned in (False, True):
                    built, _ = _build(raw, [spoken], qwen=aligned)
                    validate_epub_readaloud(built)
        # Folded BODY keeps direct <title>/<TITLE> (and inline wrappers holding only <title>)
        # outside <p>, and excludes nested <title>/<TITLE> from aligned sentence spans.
        for title_tag in ('title', 'TITLE'):
            direct_title_doc = (
                f'<html xmlns="{X}"><head><title>T</title>'
                f'<BODY><{title_tag}>Meta</{title_tag}><span id="empty"/><p>Real.</p></BODY></head></html>')
            direct_title_raw = make_epub('', media_type='text/html', raw_document=direct_title_doc, toc_links=[('ch1.xhtml', 'Ch1')])
            direct_title_path = get_spine_documents(direct_title_raw)[4][0]['path']
            dt_root, dt_segs, _ = get_xhtml_segments(direct_title_raw, direct_title_path)
            self.assertEqual(['Real.'], [s['text'] for s in dt_segs])
            dt_body = dt_root.find(f'.//{{{X}}}body')
            self.assertEqual([f'{{{X}}}title', f'{{{X}}}span', f'{{{X}}}p'], [child.tag for child in dt_body])
            self.assertFalse(_has_mixed_flow(dt_body, _EXCLUDE_METADATA, skip_titles=True))
            # Direct <title>/<TITLE> beside inline prose and a block stays outside <p> while inline prose wraps.
            loose_title_doc = (
                f'<html xmlns="{X}"><head><title>T</title>'
                f'<BODY><{title_tag}>Meta</{title_tag}><span>Inline</span>Loose.<p>Real.</p></BODY></head></html>')
            loose_title_raw = make_epub('', media_type='text/html', raw_document=loose_title_doc, toc_links=[('ch1.xhtml', 'Ch1')])
            loose_title_path = get_spine_documents(loose_title_raw)[4][0]['path']
            lt_root, lt_segs, _ = get_xhtml_segments(loose_title_raw, loose_title_path)
            self.assertEqual(['InlineLoose.', 'Real.'], [s['text'] for s in lt_segs])
            lt_body = lt_root.find(f'.//{{{X}}}body')
            self.assertEqual([f'{{{X}}}title', f'{{{X}}}p', f'{{{X}}}p'], [child.tag for child in lt_body])
            self.assertEqual(f'{{{X}}}span', lt_body[1][0].tag)
            # Nested <title>/<TITLE> inside <p> in folded BODY does not coarsen aligned sentence spans.
            p_title_doc = (
                f'<html xmlns="{X}"><head><title>T</title>'
                f'<BODY><p><{title_tag}>Meta</{title_tag}>One. Two.</p></BODY></head></html>')
            p_title_raw = make_epub('', media_type='text/html', raw_document=p_title_doc, toc_links=[('ch1.xhtml', 'Ch1')])
            p_title_built, _ = _build(p_title_raw, ['One. Two.'], qwen=True)
            validate_epub_readaloud(p_title_built)
            with zipfile.ZipFile(io.BytesIO(p_title_built)) as archive:
                smil_name = [n for n in archive.namelist() if n.endswith('.smil')][0]
                smil = ET.fromstring(archive.read(smil_name))
            self.assertEqual(2, len(smil.findall('.//{http://www.w3.org/ns/SMIL}par')))
        # Nested <title> inside an inline wrapper under folded BODY is ignored during mixed-flow detection.
        nested_title_doc = f'<html xmlns="{X}"><head><title>T</title><BODY><span><title>Meta</title></span><p>Real.</p></BODY></head></html>'
        nested_title_raw = make_epub('', media_type='text/html', raw_document=nested_title_doc, toc_links=[('ch1.xhtml', 'Ch1')])
        nt_path = get_spine_documents(nested_title_raw)[4][0]['path']
        nt_root, nt_segs, _ = get_xhtml_segments(nested_title_raw, nt_path)
        self.assertEqual(['Real.'], [s['text'] for s in nt_segs])
        self.assertEqual([f'{{{X}}}span', f'{{{X}}}p'], [child.tag for child in nt_root.find(f'.//{{{X}}}body')])
        # A <title> in an ordinary <body> also stays outside the <p> made for the loose words (#3300).
        for body_tag in ('body', 'BODY'):
            ordinary_doc = (
                f'<html xmlns="{X}"><head><title>T</title></head>'
                f'<{body_tag}><title>Skip</title>Loose.<p>Real.</p></{body_tag}></html>')
            ordinary_raw = make_epub('', media_type='text/html', raw_document=ordinary_doc, toc_links=[('ch1.xhtml', 'Ch1')])
            ob_path = get_spine_documents(ordinary_raw)[4][0]['path']
            ob_root, ob_segs, _ = get_xhtml_segments(ordinary_raw, ob_path)
            self.assertEqual(['Loose.', 'Real.'], [s['text'] for s in ob_segs])
            ob_el = ob_root.find(f'.//{{{X}}}body')
            self.assertEqual([f'{{{X}}}title', f'{{{X}}}p', f'{{{X}}}p'], [child.tag for child in ob_el])
        # #3582: lowercase <body> inside <head> also skips <title> during mixed-flow wrapping.
        in_head_lc_doc = (
            f'<html xmlns="{X}"><head><title>T</title>'
            '<body><title>Keep</title>Loose.<p>Real.</p></body></head></html>')
        in_head_lc_raw = make_epub('', media_type='text/html', raw_document=in_head_lc_doc, toc_links=[('ch1.xhtml', 'Ch1')])
        ihl_path = get_spine_documents(in_head_lc_raw)[4][0]['path']
        ihl_root, ihl_segs, _ = get_xhtml_segments(in_head_lc_raw, ihl_path)
        self.assertEqual(['Loose.', 'Real.'], [s['text'] for s in ihl_segs])
        ihl_body = ihl_root.find(f'.//{{{X}}}body')
        self.assertEqual([f'{{{X}}}title', f'{{{X}}}p', f'{{{X}}}p'], [child.tag for child in ihl_body])
        # Textless SVG containing <title> inside folded BODY emits <title> as an atom,
        # and an empty <g><title/></g> between SVG <text> runs does not insert a label space.
        svg_title_inline = (
            f'<html xmlns="{X}"><head><title>T</title>'
            f'<BODY><p>One.<svg xmlns="{svg}"><title>Meta</title></svg>Two.</p></BODY></head></html>')
        sti_raw = make_epub('', media_type='text/html', raw_document=svg_title_inline, toc_links=[('ch1.xhtml', 'Ch1')])
        sti_path = get_spine_documents(sti_raw)[4][0]['path']
        _sti_root, sti_segs, _ = get_xhtml_segments(sti_raw, sti_path)
        self.assertEqual(['One.Two.'], [s['text'] for s in sti_segs])
        from epub_readaloud import _inline_events
        sti_svg = sti_segs[0]['element'][0]
        sti_events = _inline_events(sti_segs[0]['element'], _EXCLUDE_METADATA, skip_titles=True)
        self.assertEqual([('text', 'One.'), ('open', sti_svg), ('atom', sti_svg[0]), ('close', sti_svg), ('text', 'Two.')],
                         sti_events)
        svg_empty_title = (
            f'<html xmlns="{X}"><head><title>T</title>'
            f'<BODY><p><svg xmlns="{svg}"><text>One.<tspan><title/></tspan>Two.</text></svg></p></BODY></head></html>')
        set_raw = make_epub('', media_type='text/html', raw_document=svg_empty_title, toc_links=[('ch1.xhtml', 'Ch1')])
        set_path = get_spine_documents(set_raw)[4][0]['path']
        _set_root, set_segs, _ = get_xhtml_segments(set_raw, set_path)
        self.assertEqual(['One.Two.'], [s['text'] for s in set_segs])
        set_events = _inline_events(set_segs[0]['element'], _EXCLUDE_METADATA, skip_titles=True)
        self.assertNotIn(('space', None), set_events)
        # Script-only folded BODY is skipped (kills or -> and on skip guard).
        script_body = ET.fromstring(f'<html xmlns="{X}"><head><title>T</title><BODY><script>Skip</script></BODY></head></html>')
        self.assertEqual((True, None, False), _first_visible_body(script_body, _EXCLUDE_METADATA))
        # XHTML keeps exact-case empty body inside head without skipping ahead.
        xhtml_empty = ET.fromstring(f'<html xmlns="{X}"><head><body/><body><p>Second.</p></body></head></html>')
        self.assertEqual((True, xhtml_empty[0][0], True), _first_visible_body(xhtml_empty, _XHTML_EXCLUDE))
        for inner, expected in (
                ('Direct.', 'Direct.'),
                ('<title>Meta</title>Tail.', 'Tail.'),
                ('<div><p>Deep.</p></div>', 'Deep.'),
                ('<div><span/>After.</div>', 'After.'),
                ('<script>Skip</script><p>Real.</p>', 'Real.')):
            doc = f'<html xmlns="{X}"><head><title>T</title><BODY>{inner}</BODY></head></html>'
            raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Ch1')])
            built, _ = _build(raw, [expected], qwen=True)
            if '<title>' in inner:
                # _clips includes skipped <title> text on the <BODY> element itself; verify segment text directly.
                from epub_readaloud import get_xhtml_segments
                p = get_spine_documents(raw)[4][0]['path']
                self.assertEqual([expected], [s['text'] for s in get_xhtml_segments(raw, p)[1]])
            else:
                self.assertEqual([expected], [row[1] for row in _clips(built)[0]])
        script_only = f'<html xmlns="{X}"><head><title>T</title><BODY><p>Real.</p><script>Skip</script></BODY></head></html>'
        script_raw = make_epub('', media_type='text/html', raw_document=script_only, toc_links=[('ch1.xhtml', 'Ch1')])
        self.assertEqual(['Real.'], [row[1] for row in _clips(_build(script_raw, ['Real.'], qwen=True)[0])[0]])
        # Lowercase empty body returns (True, body, True); folded title-only BODY is skipped;
        # lowercase empty body outside head returns immediately without skipping ahead.
        empty_lc = ET.fromstring(f'<html xmlns="{X}"><head><title>T</title><body/></head></html>')
        saw, found, in_head = _first_visible_body(empty_lc, _EXCLUDE_METADATA)
        self.assertEqual((True, True), (saw, in_head))
        self.assertIs(empty_lc[0][1], found)
        lc_title = ET.fromstring(f'<html xmlns="{X}"><head><title>T</title><body><title>Meta</title></body></head></html>')
        self.assertEqual((True, lc_title[0][1], True), _first_visible_body(lc_title, _EXCLUDE_METADATA))
        uc_title = ET.fromstring(f'<html xmlns="{X}"><head><title>T</title><BODY><title>Meta</title></BODY></head></html>')
        self.assertEqual((True, None, False), _first_visible_body(uc_title, _EXCLUDE_METADATA))
        outside_empty = ET.fromstring(f'<html xmlns="{X}"><body/><body><p>Second.</p></body></html>')
        self.assertEqual((True, outside_empty[0], False), _first_visible_body(outside_empty, _EXCLUDE_METADATA))
        two_lc_in_head = ET.fromstring(f'<html xmlns="{X}"><head><title>T</title><body><p>First.</p></body><BODY><p>Second.</p></BODY></head></html>')
        self.assertEqual((True, two_lc_in_head[0][1], True), _first_visible_body(two_lc_in_head, _EXCLUDE_METADATA))
        # Direct _repair_leaf_toc_spans guards: empty leaf span stays span even beside live link;
        # pass 1 promotes leaf spans carrying a live nested link so pass 2 binds adjacent leaf spans to them.
        empty_nav = ET.fromstring(
            f'<nav xmlns="{X}"><ol><li><span></span></li><li><a href="two.xhtml">Two</a></li></ol></nav>')
        _repair_leaf_toc_spans(empty_nav)
        self.assertEqual(f'{{{X}}}span', empty_nav.findall(f'{{{X}}}ol/{{{X}}}li')[0][0].tag)
        direct_nav = ET.fromstring(
            f'<nav xmlns="{X}"><ol><li><span>NoLink</span></li>'
            '<li><span><a href="one.xhtml#a">Inner</a></span></li></ol></nav>')
        _repair_leaf_toc_spans(direct_nav)
        items = direct_nav.findall(f'{{{X}}}ol/{{{X}}}li')
        self.assertEqual(f'{{{X}}}a', items[0][0].tag)
        self.assertEqual('one.xhtml#a', items[0][0].get('href'))
        self.assertEqual(f'{{{X}}}a', items[1][0].tag)
        self.assertEqual('one.xhtml#a', items[1][0].get('href'))
        self.assertEqual(f'{{{X}}}span', items[1][0][0].tag)
        self.assertNotIn('href', items[1][0][0].attrib)
        prev_nav = ET.fromstring(
            f'<nav xmlns="{X}"><ol><li><a href="one.xhtml">One</a></li>'
            '<li><span><a href="two.xhtml#top">Part</a> after</span></li>'
            '<li><span>After</span></li></ol></nav>')
        _repair_leaf_toc_spans(prev_nav)
        prev_items = prev_nav.findall(f'{{{X}}}ol/{{{X}}}li')
        self.assertEqual('two.xhtml#top', prev_items[2][0].get('href'))
        # Empty leaf span holding an unlabelled nested anchor is skipped by both prev_href and next_href.
        empty_nested_prev = ET.fromstring(
            f'<nav xmlns="{X}"><ol><li><a href="good.xhtml">Good</a></li>'
            '<li><span><a href="bad.xhtml"></a></span></li>'
            '<li><span>After</span></li></ol></nav>')
        _repair_leaf_toc_spans(empty_nested_prev)
        self.assertEqual('good.xhtml', empty_nested_prev.findall(f'{{{X}}}ol/{{{X}}}li')[2][0].get('href'))
        empty_nested_next = ET.fromstring(
            f'<nav xmlns="{X}"><ol><li><span>Before</span></li>'
            '<li><span><a href="bad.xhtml"></a></span></li>'
            '<li><a href="good.xhtml">Good</a></li></ol></nav>')
        _repair_leaf_toc_spans(empty_nested_next)
        self.assertEqual('good.xhtml', empty_nested_next.findall(f'{{{X}}}ol/{{{X}}}li')[0][0].get('href'))

    def test_html_loose_text_after_and_around_body_exports(self):
        # #3308: loose text before, between, and after body/BODY in text/html.
        # A browser puts it in the body, so each sentence has its own target.
        for body in ('body', 'BODY'):
            for doc, expected_chunks, expected_rows, expected_aligned in (
                    (f'<html xmlns="{X}"><head><title>T</title></head><{body}><p>Para.</p></{body}>Tail.</html>',
                     ['Para.', 'Tail.'], *[[('p', 'Para.'), ('p', 'Tail.')]] * 2),
                    (f'<html xmlns="{X}"><head><title>T</title></head>Loose.<{body}><p>Para.</p></{body}>Tail.</html>',
                     ['Loose.', 'Para.', 'Tail.'], *[[('p', 'Loose.'), ('p', 'Para.'), ('p', 'Tail.')]] * 2),
                    (f'<html xmlns="{X}"><HEAD><title>T</title></HEAD>Loose. <{body}>Para.</{body}></html>',
                     ['Loose.', 'Para.'], [('body', 'Loose. Para.')], [('span', 'Loose.'), ('span', 'Para.')])):
                raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Zq')])
                extracted = extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
                expected_extracted = ['Zq', 'Loose. Para.'] if 'Loose. <' in doc else ['Zq', *expected_chunks]
                self.assertEqual(expected_extracted, extracted)
                for aligned in (False, True):
                    with self.subTest(body=body, aligned=aligned, doc=doc):
                        built, _ = _build(raw, expected_chunks, qwen=aligned)
                        rows, _ = _clips(built)
                        self.assertEqual(expected_aligned if aligned else expected_rows,
                                         [(tag.lower(), text) for tag, text, _, _ in rows])
        # Two bodies with loose text in CPU mode must not coarsen across both bodies.
        two_body = f'<html xmlns="{X}"><head><title>T</title></head>Loose.<BODY><p>One.</p></BODY><BODY><p>Two.</p></BODY></html>'
        two_raw = make_epub('', media_type='text/html', raw_document=two_body, toc_links=[('ch1.xhtml', 'Zq')])
        two_built, _ = _build(two_raw, ['Loose.', 'One.', 'Two.'], qwen=False)
        self.assertEqual([('p', 'Loose.'), ('p', 'One.'), ('p', 'Two.')],
                         [(tag.lower(), text) for tag, text, _, _ in _clips(two_built)[0]])
        # Non-html root with direct text and a body does not enter html loose-flow coarsening.
        from epub_readaloud import get_xhtml_segments
        non_html = f'<div xmlns="{X}"><head><title>T</title></head>Loose.<body><p>One.</p></body></div>'
        non_html_raw = make_epub('', media_type='text/html', raw_document=non_html, toc_links=[('ch1.xhtml', 'Zq')])
        nh_path = get_spine_documents(non_html_raw)[4][0]['path']
        _nh_root, nh_segs, _ = get_xhtml_segments(non_html_raw, nh_path, legacy_bodyless_root=True)
        self.assertEqual(['Loose.', 'One.'], [s['text'] for s in nh_segs])
        # Uppercase <HTML> root folds for loose-flow wrapping, and a direct <title> child
        # beside <body> stays outside the <p> made for the loose words.
        upper_html = f'<HTML xmlns="{X}"><HEAD><TITLE>T</TITLE></HEAD>Loose.<BODY><p>Body.</p></BODY></HTML>'
        upper_html_raw = make_epub('', media_type='text/html', raw_document=upper_html, toc_links=[('ch1.xhtml', 'Zq')])
        uh_path = get_spine_documents(upper_html_raw)[4][0]['path']
        uh_root, uh_segs, _ = get_xhtml_segments(upper_html_raw, uh_path)
        self.assertEqual(['Loose.', 'Body.'], [s['text'] for s in uh_segs])
        self.assertEqual([f'{{{X}}}head', f'{{{X}}}p', f'{{{X}}}body'], [child.tag for child in uh_root])
        direct_html_title = f'<html xmlns="{X}"><title>Keep</title>Loose.<body><p>Body.</p></body></html>'
        dht_raw = make_epub('', media_type='text/html', raw_document=direct_html_title, toc_links=[('ch1.xhtml', 'Zq')])
        dht_path = get_spine_documents(dht_raw)[4][0]['path']
        dht_root, dht_segs, _ = get_xhtml_segments(dht_raw, dht_path)
        self.assertEqual(['Loose.', 'Body.'], [s['text'] for s in dht_segs])
        self.assertEqual([f'{{{X}}}title', f'{{{X}}}p', f'{{{X}}}body'], [child.tag for child in dht_root])

    def test_svg_beside_text_is_written_once_in_aligned_export(self):
        # #3301: an SVG sitting next to prose must not be duplicated across sentence spans,
        # while adjacent prose and distinct SVGs keep their own sentence targets.
        svg = 'http://www.w3.org/2000/svg'
        cases = (
            ('application/xhtml+xml', f'<p>Intro. <svg xmlns="{svg}"><text>One.</text><text>Two.</text></svg></p>',
             svg, 'svg', ['Intro. One. Two.'], ['Intro.', 'One. Two.'], ['One.', 'Two.']),
            ('text/html', f'<p>Intro. <svg xmlns="{svg}"><text>One.</text><text>Two.</text></svg></p>',
             svg, 'svg', ['Intro. One. Two.'], ['Intro.', 'One. Two.'], ['One.', 'Two.']),
            ('text/html', '<p>Intro. <svg><text>One.</text><text>Two.</text></svg></p>',
             svg, 'svg', ['Intro. One. Two.'], ['Intro.', 'One. Two.'], ['One.', 'Two.']),
            ('text/html', '<P>Intro. <SVG><text>One.</text><text>Two.</text></SVG></P>',
             svg, 'svg', ['Intro. One. Two.'], ['Intro.', 'One. Two.'], ['One.', 'Two.']),
            ('application/xhtml+xml', f'<p>Intro. <em><svg xmlns="{svg}"><text>One.</text><text>Two.</text></svg></em> Outro.</p>',
             svg, 'svg', ['Intro. One. Two. Outro.'], ['Intro.', 'One. Two.', 'Outro.'], ['One.', 'Two.']),
            ('application/xhtml+xml', f'<p>Intro. <g xmlns="{svg}"><text>One.</text><text>Two.</text></g></p>',
             svg, 'g', ['Intro. One. Two.'], ['Intro.', 'One. Two.'], ['One.', 'Two.']),
            ('application/xhtml+xml', f'<p>Intro. <SVG xmlns="{svg}"><text>One.</text><text>Two.</text></SVG></p>',
             svg, 'SVG', ['Intro. One. Two.'], ['Intro.', 'One. Two.'], ['One.', 'Two.']),
            ('application/xhtml+xml', f'<p>Intro. <svg xmlns="{svg}"><text>One.</text><text>Two</text></svg> tail.</p>',
             svg, 'svg', ['Intro. One. Two tail.'], ['Intro.', 'One. Two tail.'], ['One.', 'Two']),
            ('application/xhtml+xml', f'<p>Intro. <em>Alpha. <svg xmlns="{svg}"><text>One.</text></svg> Beta.</em></p>',
             svg, 'svg', ['Intro. Alpha. One. Beta.'], ['Intro.', 'Alpha.', 'One.', 'Beta.'], ['One.']),
            ('application/xhtml+xml', f'<p>Intro. <svg xmlns="{svg}"><text>One. Two.</text></svg> Tail.</p>',
             svg, 'svg', ['Intro. One. Two. Tail.'], ['Intro.', 'One. Two.', 'Tail.'], ['One. Two.']),
        )
        for media, body, ns, tag, chunks, expected_targets, expected_texts in cases:
            with self.subTest(media=media, body=body):
                raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Ch1')])
                built, _ = _build(raw, chunks, qwen=True)
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    chapter_name = [n for n in archive.namelist() if n.endswith('ch1.xhtml')][0]
                    chapter = ET.fromstring(archive.read(chapter_name))
                self.assertEqual(1, len(chapter.findall(f'.//{{{ns}}}{tag}')))
                self.assertEqual(expected_texts, [el.text for el in chapter.iter(f'{{{ns}}}text')])
                rows, _ = _clips(built)
                self.assertEqual(expected_targets, [row[1] for row in rows])
        # Two distinct SVGs beside each other each stay once with separate targets.
        pair_raw = make_epub(
            f'<p><svg xmlns="{svg}"><text>One.</text></svg> <svg xmlns="{svg}"><text>Two.</text></svg></p>',
            media_type='application/xhtml+xml', toc_links=[('ch1.xhtml', 'Ch1')])
        pair_built, _ = _build(pair_raw, ['One. Two.'], qwen=True)
        with zipfile.ZipFile(io.BytesIO(pair_built)) as archive:
            pair_name = [n for n in archive.namelist() if n.endswith('ch1.xhtml')][0]
            pair_chapter = ET.fromstring(archive.read(pair_name))
        self.assertEqual(2, len(pair_chapter.findall(f'.//{{{svg}}}svg')))
        self.assertEqual(['One.', 'Two.'], [row[1] for row in _clips(pair_built)[0]])
        # Overlapping SVG intervals merge transitively while keeping trailing prose separate.
        overlap_raw = make_epub(
            f'<p><svg xmlns="{svg}"><text>One.</text><text>Two</text></svg> '
            f'<svg xmlns="{svg}"><text>three.</text><text>Four.</text></svg> End.</p>',
            media_type='application/xhtml+xml', toc_links=[('ch1.xhtml', 'Ch1')])
        overlap_built, _ = _build(overlap_raw, ['One. Two three. Four. End.'], qwen=True)
        with zipfile.ZipFile(io.BytesIO(overlap_built)) as archive:
            ov_name = [n for n in archive.namelist() if n.endswith('ch1.xhtml')][0]
            ov_chapter = ET.fromstring(archive.read(ov_name))
        self.assertEqual(2, len(ov_chapter.findall(f'.//{{{svg}}}svg')))
        self.assertEqual(['One. Two three. Four.', 'End.'], [row[1] for row in _clips(overlap_built)[0]])
        # Non-overlapping multi-sentence SVGs stay separate while each SVG emits once.
        disjoint_raw = make_epub(
            f'<p>Intro. <svg xmlns="{svg}"><text>One.</text><text>Two.</text></svg> Mid. '
            f'<svg xmlns="{svg}"><text>Three.</text><text>Four.</text></svg> End.</p>',
            media_type='application/xhtml+xml', toc_links=[('ch1.xhtml', 'Ch1')])
        disjoint_built, _ = _build(disjoint_raw, ['Intro. One. Two. Mid. Three. Four. End.'], qwen=True)
        with zipfile.ZipFile(io.BytesIO(disjoint_built)) as archive:
            dj_name = [n for n in archive.namelist() if n.endswith('ch1.xhtml')][0]
            dj_chapter = ET.fromstring(archive.read(dj_name))
        self.assertEqual(2, len(dj_chapter.findall(f'.//{{{svg}}}svg')))
        self.assertEqual(['Intro.', 'One. Two.', 'Mid.', 'Three. Four.', 'End.'],
                         [row[1] for row in _clips(disjoint_built)[0]])
        # Exact frame bounds on merged SVG target (kills index 2/3 swap in interval merge).
        disjoint_clips = _clips(disjoint_built)[0]
        self.assertEqual(('00:00:00.250', '00:00:00.750'), (disjoint_clips[1][2], disjoint_clips[1][3]))
        # Three intervals where the first is disjoint and the last two overlap (kills merged[-1] -> merged[0]).
        three_raw = make_epub(
            f'<p><svg xmlns="{svg}"><text>One.</text><text>Two.</text></svg> Mid. '
            f'<svg xmlns="{svg}"><text>Three.</text><text>Four</text></svg> '
            f'<svg xmlns="{svg}"><text>five.</text><text>Six.</text></svg></p>',
            media_type='application/xhtml+xml', toc_links=[('ch1.xhtml', 'Ch1')])
        three_built, _ = _build(three_raw, ['One. Two. Mid. Three. Four five. Six.'], qwen=True)
        self.assertEqual(['One. Two.', 'Mid.', 'Three. Four five. Six.'], [row[1] for row in _clips(three_built)[0]])
        # All spans merged into one keeps the enclosing <p> instead of wrapping in <span>.
        wrap_raw = make_epub(
            f'<p><em><svg xmlns="{svg}"><text>One.</text><text>Two.</text></svg></em></p>',
            media_type='application/xhtml+xml', toc_links=[('ch1.xhtml', 'Ch1')])
        wrap_built, _ = _build(wrap_raw, ['One. Two.'], qwen=True)
        self.assertEqual([('p', 'One. Two.')], [(tag.lower(), text) for tag, text, _, _ in _clips(wrap_built)[0]])
        # A textless SVG icon beside multiple sentences still splits into sentence spans.
        icon_raw = make_epub(f'<p>First sentence. <svg xmlns="{svg}" width="10" height="10"/> Second sentence.</p>',
                             media_type='application/xhtml+xml', toc_links=[('ch1.xhtml', 'Ch1')])
        icon_built, _ = _build(icon_raw, ['First sentence. Second sentence.'], qwen=True)
        icon_rows, _ = _clips(icon_built)
        self.assertEqual(2, len(icon_rows))
        # A hidden SVG with text in XHTML does not block sentence splitting either.
        hid_raw = make_epub(f'<p>First sentence. <span hidden=""><svg xmlns="{svg}"><text>Secret.</text></svg></span> Second sentence.</p>',
                            media_type='application/xhtml+xml', toc_links=[('ch1.xhtml', 'Ch1')])
        hid_built, _ = _build(hid_raw, ['First sentence. Second sentence.'], qwen=True)
        hid_rows, _ = _clips(hid_built)
        self.assertEqual(2, len(hid_rows))
        # An SVG containing a graphic primitive (<rect/>) or break (<br/>) after <text> stays written once.
        for media, inner_tail in (
                ('application/xhtml+xml', '<rect width="5" height="5"/>'),
                ('text/html', '<br/>')):
            with self.subTest(media=media, inner_tail=inner_tail):
                atom_raw = make_epub(
                    f'<p>Intro. <svg xmlns="{svg}"><text>One.</text>{inner_tail}</svg> Two. Three.</p>',
                    media_type=media, toc_links=[('ch1.xhtml', 'Ch1')])
                atom_built, _ = _build(atom_raw, ['Intro. One. Two. Three.'], qwen=True)
                validate_epub_readaloud(atom_built)
                with zipfile.ZipFile(io.BytesIO(atom_built)) as archive:
                    atom_name = [n for n in archive.namelist() if n.endswith('ch1.xhtml')][0]
                    atom_chapter = ET.fromstring(archive.read(atom_name))
                self.assertEqual(1, sum(1 for el in atom_chapter.iter() if el.tag.rsplit('}', 1)[-1].lower() == 'svg'))

    def test_toc_repairs_and_validates_empty_labels_and_trailing_sublist_text(self):
        # #3302: empty labels and trailing text after a sublist are repaired on export
        # and refused by validate_epub_readaloud.
        cases = (
            ('<ol><li><a href="one.xhtml"></a></li><li><a href="two.xhtml">Two</a></li></ol>',
             [('two.xhtml', 'Two')]),
            ('<ol><li><a href="one.xhtml">   </a></li><li><a href="two.xhtml">Two</a></li></ol>',
             [('two.xhtml', 'Two')]),
            ('<ol><li><div><a href="one.xhtml"></a></div></li><li><a href="two.xhtml">Two</a></li></ol>',
             [('two.xhtml', 'Two')]),
            ('<ol><li><span></span><ol><li><a href="one.xhtml">One</a></li></ol></li></ol>',
             [('one.xhtml', 'One')]),
            ('<ol><li><span>   </span><ol><li><a href="one.xhtml">One</a></li></ol></li></ol>',
             [('one.xhtml', 'One')]),
            ('<ol><li><em><a href="one.xhtml">One</a></em></li>'
             '<li><em><a href="two.xhtml"></a></em></li></ol>',
             [('one.xhtml', 'One')]),
            ('<ol><li><a href="one.xhtml">One</a><ol><li><a href="two.xhtml">Two</a></li></ol>Tail</li></ol>',
             [('one.xhtml', 'One'), ('two.xhtml', 'Two'), ('two.xhtml', 'Tail')]),
            ('<ol><li><a href="one.xhtml">One</a><ol><li><a href="two.xhtml">Two</a></li></ol>Tail</li>'
             '<li><a href="one.xhtml#b">Three</a></li></ol>',
             [('one.xhtml', 'One'), ('two.xhtml', 'Two'), ('one.xhtml#b', 'Tail'), ('one.xhtml#b', 'Three')]),
        )
        for body, expected_links in cases:
            with self.subTest(body=body):
                book = self._toc_book(body)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual(expected_links,
                                     [(a.get('href'), ''.join(a.itertext())) for a in toc.iter(f'{{{X}}}a')])
                    self.assertIsNone(toc.find(f'.//{{{X}}}span'))
                    for li in toc.iter(f'{{{X}}}li'):
                        self.assertFalse((li.text or '').strip())
                        self.assertTrue(all(not (child.tail or '').strip() for child in li))

        # Only an empty link with no NCX fallback refuses export.
        empty_only = self._toc_book('<ol><li><a href="one.xhtml"></a></li></ol>')
        empty_text = extract_epub_text('test.epub', archive_bytes=empty_only)
        with self.assertRaisesRegex(ValueError, 'ordered list'):
            self._export_nav(empty_only, empty_text, False)

        # Direct validator checks reject every invalid nav shape, and SVG/img-alt rules hold.
        valid_book = self._toc_book('<ol><li><a href="one.xhtml">One</a></li></ol>')
        valid_text = extract_epub_text('test.epub', archive_bytes=valid_book)
        valid_built, _ = _build(valid_book, valid_text.split('\n\n'))
        with zipfile.ZipFile(io.BytesIO(valid_built)) as archive:
            good_nav = archive.read('nav.xhtml')
        for bad_ol, pattern in (
                (b'<ol><li><a href="one.xhtml"></a></li></ol>', 'empty label'),
                (b'<ol><li><a href="one.xhtml"><img src="x.png"/></a></li></ol>', 'empty label'),
                (b'<ol><li><span></span><ol><li><a href="one.xhtml">One</a></li></ol></li></ol>', 'empty label'),
                (b'<ol><li><a href="one.xhtml">One</a><ol><li><a href="two.xhtml">Two</a></li></ol>Tail</li></ol>',
                 'text after'),
                (b'<ol><li><a href="one.xhtml">One</a><span>Extra</span></li></ol>', 'ordered list'),
                (b'<ol><li><a href="one.xhtml">One</a><ol><li><a href="two.xhtml">Two</a></li></ol>'
                 b'<span>Extra</span></li></ol>', 'ordered list'),
                (b'<ol><li>BareText</li></ol>', 'ordered list'),
                (b'<ol><li></li></ol>', 'ordered list'),
                (b'<ol><li><div>X</div></li></ol>', 'ordered list'),
                (b'<ol><li><a href="one.xhtml">One</a></li></ol>'
                 b'<div><ol><li><a href="two.xhtml">Two</a></li></ol></div>', 'ordered list'),
                (b'<ol><li><span>Part</span></li><li><a href="one.xhtml">One</a></li></ol>', 'leaf span')):
            with self.subTest(bad_ol=bad_ol):
                bad_nav = good_nav.replace(b'<ol><li><a href="one.xhtml">One</a></li></ol>', bad_ol)
                self.assertNotEqual(good_nav, bad_nav)
                tampered = _put_member(valid_built, 'nav.xhtml', bad_nav)
                with self.assertRaisesRegex(ValueError, pattern):
                    validate_epub_readaloud(tampered)
        for ok_ol in (
                b'<ol><li><a href="one.xhtml"><svg/></a></li></ol>',
                b'<ol><li><a href="one.xhtml"><img src="x.png" alt="Icon"/></a></li></ol>'):
            with self.subTest(ok_ol=ok_ol):
                ok_nav = good_nav.replace(b'<ol><li><a href="one.xhtml">One</a></li></ol>', ok_ol)
                validate_epub_readaloud(_put_member(valid_built, 'nav.xhtml', ok_nav))
        # Empty ul with no non-list parts leaves an empty toc; headings inside li become spans.
        ul_only = self._toc_book('<ul><li><a href="one.xhtml"></a></li></ul>')
        with self.assertRaisesRegex(ValueError, 'ordered list'):
            self._export_nav(ul_only, extract_epub_text('test.epub', archive_bytes=ul_only), False)
        li_heading = self._toc_book('<ol><li><h2>Note</h2></li><li><a href="one.xhtml">One</a></li></ol>')
        lh_toc = self._export_nav(li_heading, extract_epub_text('test.epub', archive_bytes=li_heading), False).find('.//{*}nav')
        self.assertEqual([('one.xhtml', 'Note'), ('one.xhtml', 'One')],
                         [(a.get('href'), ''.join(a.itertext())) for a in lh_toc.iter(f'{{{X}}}a')])
        # Direct heading above a repaired ul stays an h2 element (not turned into span);
        # direct p above a repaired ul is turned into a span label (not kept as p).
        h2_toc = self._toc_book('<h2>Contents</h2><ul><li><a href="one.xhtml">One</a></li></ul>')
        h2_nav = self._export_nav(h2_toc, extract_epub_text('test.epub', archive_bytes=h2_toc), False).find('.//{*}nav')
        self.assertEqual('Contents', h2_nav.findtext(f'{{{X}}}h2'))
        p_toc = self._toc_book('<p>Intro</p><ul><li><a href="one.xhtml">One</a></li></ul>')
        p_nav = self._export_nav(p_toc, extract_epub_text('test.epub', archive_bytes=p_toc), False).find('.//{*}nav')
        self.assertIsNone(p_nav.find(f'.//{{{X}}}p'))
        self.assertEqual('Intro', p_nav.findtext(f'{{{X}}}ol/{{{X}}}li/{{{X}}}span'))
        # Heading before an emptied <ol id="..."> preserves the <ol id> on NCX fallback,
        # while a list-free <a> beside an emptied <ol id="..."> drops the empty <ol>.
        from epub_readaloud import _get_toc_list_error, _repair_toc_list
        ops = 'http://www.idpf.org/2007/ops'
        keep_book = self._toc_book('<h2>Contents</h2><ol id="keep-me"><li><a href="gone.xhtml"></a></li></ol>', include_ncx=True)
        keep_nav = self._export_nav(keep_book, extract_epub_text('test.epub', archive_bytes=keep_book), False).find('.//{*}nav')
        self.assertEqual('keep-me', keep_nav.find(f'{{{X}}}ol').get('id'))
        self.assertEqual('Contents', keep_nav.findtext(f'{{{X}}}h2'))
        drop_nav = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
                               '<h2>Contents</h2><a href="one.xhtml">One</a><ol id="drop-me"></ol></nav>')
        self.assertTrue(_repair_toc_list(drop_nav))
        self.assertIsNone(drop_nav.find(f'{{{X}}}ol'))
        self.assertEqual('one.xhtml', drop_nav.find(f'{{{X}}}a').get('href'))
        # Labelled links inside headings or wrappers beside an empty/emptied <ol> preserve
        # the list-free TOC without NCX fallback, while NCX fallback and unlabelled heading
        # links keep the <ol id="...">.
        ncx_links = [('one.xhtml', 'A Cold Morning'), ('two.xhtml', 'The Bridge')]
        for body, ncx, expected_ol_id, expected_links in (
                ('<h2><a href="one.xhtml">One</a></h2><ol id="keep-me"></ol>', False, None, [('one.xhtml', 'One')]),
                ('<h2><a href="one.xhtml">One</a></h2><ol id="keep-me"><li><a href="gone.xhtml"></a></li></ol>',
                 False, None, [('one.xhtml', 'One')]),
                ('<h2><a href="one.xhtml">One</a> text</h2><ol id="keep-me"></ol>', False, None, [('one.xhtml', 'One')]),
                ('<span><a href="one.xhtml">One</a> text</span><ol id="keep-me"></ol>', False, None, [('one.xhtml', 'One')]),
                ('<div><em><a href="one.xhtml">One</a></em></div><ol id="keep-me"></ol>', False, None, [('one.xhtml', 'One')]),
                ('<h2><a href="one.xhtml">One</a></h2><ol id="keep-me"></ol>', True, None, [('one.xhtml', 'One')]),
                ('<h2><a href="one.xhtml">One</a></h2><ol id="keep-me"><li><a href="gone.xhtml"></a></li></ol>',
                 True, None, [('one.xhtml', 'One')]),
                ('<h2><a href="one.xhtml"><img src="x.png" alt="One"/></a></h2><ol id="keep-me"></ol>',
                 False, None, [('one.xhtml', '')]),
                ('<p><a href="one.xhtml">One</a></p><ol id="keep-me"></ol>', False, None, [('one.xhtml', 'One')]),
                ('<em><a href="one.xhtml">One</a></em><ol id="keep-me"></ol>', False, None, [('one.xhtml', 'One')]),
                ('<h2><a href="gone.xhtml">Gone</a></h2><ol id="keep-me"><li><a href="gone2.xhtml"></a></li></ol>',
                 True, 'keep-me', ncx_links),
                ('<h2><a href="gone.xhtml">Gone</a></h2><ol id="keep-me"><li><a href="gone2.xhtml"></a></li></ol>',
                 False, None, [('one.xhtml', 'Story begins.'), ('two.xhtml', 'Story ends.')]),
                ('<h2><a href="one.xhtml"></a></h2><ol id="keep-me"></ol>', True, 'keep-me', ncx_links),
                ('<h2><a href="one.xhtml"></a></h2><ol id="keep-me"><li><a href="gone2.xhtml"></a></li></ol>',
                 True, 'keep-me', ncx_links)):
            with self.subTest(empty_ol_body=body, include_ncx=ncx):
                book = self._toc_book(body, include_ncx=ncx)
                nav = self._export_nav(book, extract_epub_text('test.epub', archive_bytes=book), False).find('.//{*}nav')
                ol = nav.find(f'{{{X}}}ol')
                self.assertEqual(expected_ol_id, ol.get('id') if ol is not None else None)
                self.assertEqual(expected_links, [(a.get('href'), ''.join(a.itertext())) for a in nav.iter(f'{{{X}}}a')])
        unlabelled_h2 = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
                                      '<h2><a href="one.xhtml"></a></h2><ol id="keep-me"></ol></nav>')
        self.assertTrue(_repair_toc_list(unlabelled_h2))
        self.assertIsNotNone(unlabelled_h2.find(f'{{{X}}}ol'))
        self.assertEqual('keep-me', unlabelled_h2.find(f'{{{X}}}ol').get('id'))
        heading_only_ol = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
                                        '<h2>Contents</h2><ol id="keep-me"></ol></nav>')
        self.assertTrue(_repair_toc_list(heading_only_ol))
        self.assertIsNotNone(heading_only_ol.find(f'{{{X}}}ol'))
        self.assertEqual('keep-me', heading_only_ol.find(f'{{{X}}}ol').get('id'))
        keep_h2 = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
                                '<h2><a href="one.xhtml">One</a></h2><ol id="keep-me"></ol></nav>')
        self.assertTrue(_repair_toc_list(keep_h2, keep_empty_list=True))
        self.assertIsNotNone(keep_h2.find(f'{{{X}}}ol'))
        self.assertEqual('keep-me', keep_h2.find(f'{{{X}}}ol').get('id'))
        # Single-pass _repair_toc_list drops empty direct headings while keeping all links,
        # converts direct non-heading <p> to <span>, and wraps img labels in exact <span>.
        p_single = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<p>Intro</p><ul><li><a href="one.xhtml">One</a></li></ul></nav>')
        self.assertTrue(_repair_toc_list(p_single))
        self.assertIsNone(_get_toc_list_error(p_single))
        self.assertIsNone(p_single.find(f'.//{{{X}}}p'))
        self.assertEqual('Intro', p_single.findtext(f'{{{X}}}ol/{{{X}}}li/{{{X}}}span'))
        for body, expected_links in (
                ('<h2></h2><ul><li><a href="one.xhtml">One</a></li></ul><ol><li><a href="two.xhtml">Two</a></li></ol>',
                 [('one.xhtml', 'One'), ('two.xhtml', 'Two')]),
                ('<ul><li><a href="one.xhtml">One</a></li></ul><h2></h2>',
                 [('one.xhtml', 'One')]),
                ('<h2><a href="one.xhtml"></a></h2><ul><li><a href="one.xhtml">One</a></li></ul><ol><li><a href="two.xhtml">Two</a></li></ol>',
                 [('one.xhtml', 'One'), ('two.xhtml', 'Two')]),
                ('<ul><li><a href="one.xhtml">One</a></li></ul><h2><a href="one.xhtml"></a></h2>',
                 [('one.xhtml', 'One')])):
            with self.subTest(single_pass_body=body):
                nav = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">{body}</nav>')
                self.assertTrue(_repair_toc_list(nav))
                self.assertIsNone(_get_toc_list_error(nav))
                self.assertEqual(expected_links,
                                 [(a.get('href'), ''.join(a.itertext())) for a in nav.iter(f'{{{X}}}a')])
        img_nav = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<ol><li><img src="x.png" alt="Icon"/><ol><li><a href="one.xhtml">One</a></li></ol></li></ol></nav>')
        self.assertTrue(_repair_toc_list(img_nav))
        self.assertIsNone(_get_toc_list_error(img_nav))
        self.assertEqual(f'{{{X}}}span', img_nav.find(f'{{{X}}}ol/{{{X}}}li')[0].tag)

    def test_dead_toc_leaf_spans_link_without_binding_to_dead_links(self):
        # #3239 (decided 2026-12-15): leaf spans survive and link to the first live entry after them.
        dead = '<li><a href="gone.xhtml">Gone</a></li>'
        cases = (
            (f'<ol><li><span>Part</span></li>{dead}<li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'Part'), ('one.xhtml', 'One')], None),
            (f'<ol><li><span>Part</span><ol><li><span>Sub</span><ol>{dead}</ol></li></ol></li>'
             '<li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'Sub'), ('one.xhtml', 'One')], 'Part'),
            ('<ol><li><span>Before</span></li>'
             '<li><span><a href="one.xhtml#top">Part</a> after</span></li></ol>',
             [('one.xhtml#top', 'Before'), ('one.xhtml#top', 'Part after')], None),
            ('<ol><li><span><a href="one.xhtml#top">Part</a> after</span></li>'
             '<li><span>After</span></li></ol>',
             [('one.xhtml#top', 'Part after'), ('one.xhtml#top', 'After')], None),
            (f'<ol><li><span>Part</span><ol>{dead}</ol></li>'
             '<li><span><a href="one.xhtml#top">Ch1</a> after</span></li></ol>',
             [('one.xhtml#top', 'Part'), ('one.xhtml#top', 'Ch1 after')], None),
            ('<ol><li><span>Before</span></li>'
             '<li><span><a href="one.xhtml#top">Part</a> after</span></li>'
             '<li><span>After</span></li>'
             '<li><a href="two.xhtml">Two</a></li></ol>',
             [('one.xhtml#top', 'Before'), ('one.xhtml#top', 'Part after'),
              ('two.xhtml', 'After'), ('two.xhtml', 'Two')], None),
            ('<ol><li><span><a href="">Empty</a> after</span></li>'
             '<li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'Empty after'), ('one.xhtml', 'One')], None),
        )
        for body, expected_links, expected_span in cases:
            with self.subTest(body=body):
                book = self._toc_book(body)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertEqual(expected_links,
                                     [(a.get('href'), ''.join(a.itertext())) for a in toc.iter(f'{{{X}}}a')])
                    for a in toc.iter(f'{{{X}}}a'):
                        self.assertFalse(any(d.tag == f'{{{X}}}a' for d in list(a.iter())[1:]))
                        if 'Part after' in ''.join(a.itertext()) or 'Empty after' in ''.join(a.itertext()) or 'Ch1 after' in ''.join(a.itertext()):
                            self.assertEqual(f'{{{X}}}span', a[0].tag)
                    li_spans = [li.find('{*}span').text for li in toc.iter(f'{{{X}}}li')
                                if li.find('{*}span') is not None]
                    self.assertEqual([expected_span] if expected_span else [], li_spans)
                    for li in toc.iter(f'{{{X}}}li'):
                        if li.find('{*}span') is not None:
                            self.assertEqual(2, len(li))
                            self.assertEqual(f'{{{X}}}ol', li[1].tag)

    def test_html_head_body_with_outside_content_exports_in_both_modes(self):
        # #3581: text/html chapters with body/BODY inside head alongside outside
        # body or loose text narrate both parts in document order and export cleanly.
        cases = (
            (f'<html xmlns="{X}"><head><title>T</title><BODY><p>InHead.</p></BODY></head>'
             '<body><p>Outside.</p></body></html>',
             ['InHead.', 'Outside.']),
            (f'<html xmlns="{X}"><head><title>T</title><BODY><p>InHead.</p></BODY></head>Loose.</html>',
             ['InHead.', 'Loose.']),
            (f'<html xmlns="{X}"><head><title>T</title><body><p>InHead.</p></body></head>'
             '<body><p>Outside.</p></body></html>',
             ['InHead.', 'Outside.']),
            (f'<html xmlns="{X}"><head><title>T</title><body><p>InHead.</p></body></head>Loose.</html>',
             ['InHead.', 'Loose.']),
            (f'<html xmlns="{X}"><HEAD><TITLE>T</TITLE><Body><p>InHead.</p></Body></HEAD>'
             '<BODY><p>Outside.</p></BODY></html>',
             ['InHead.', 'Outside.']),
            (f'<html xmlns="{X}">Lead.<head><title>T</title><BODY><p>InHead.</p></BODY></head>Trail.</html>',
             ['Lead.', 'InHead.', 'Trail.']),
            (f'<html xmlns="{X}"><head><title>T</title><BODY><p>One.</p></BODY>'
             '<Body><p>Two.</p></Body></head><body><p>Three.</p></body></html>',
             ['One.', 'Two.', 'Three.']),
            (f'<html xmlns="{X}"><head><title>T</title><BODY><p>Outer.</p>'
             '<body><p>Inner.</p></body></BODY></head><body><p>After.</p></body></html>',
             ['Outer.', 'Inner.', 'After.']),
            (f'<html xmlns="{X}"><head><title>T</title><div><BODY><p>Wrapped.</p></BODY></div></head>'
             '<body><p>Outside.</p></body></html>',
             ['Wrapped.', 'Outside.']),
            (f'<html xmlns="{X}"><head><title>T</title><BODY aria-hidden="true"><p>Hidden.</p></BODY></head>'
             '<body><p>Outside.</p></body></html>',
             ['Outside.']),
            # <BODY> ends the hidden head, so a page shows what follows.
            (f'<html xmlns="{X}"><head aria-hidden="true"><title>T</title><BODY><p>Shown.</p></BODY></head>'
             '<body><p>Outside.</p></body></html>',
             ['Shown.', 'Outside.']),
            (f'<html xmlns="{X}"><head><title>T</title><div aria-hidden="true"><BODY><p>Hidden.</p></BODY></div></head>'
             '<body><p>Outside.</p></body></html>',
             ['Outside.']),
            (f'<html xmlns="{X}"><head><title>T</title><BODY><title>Only</title></BODY></head>'
             '<body><p>Outside.</p></body></html>',
             ['Outside.']),
            (f'<html xmlns="{X}"><head><title>T</title><script><BODY><p>No.</p></BODY></script>'
             '<title><BODY><p>No2.</p></BODY></title><BODY><p>Yes.</p></BODY></head>'
             '<body><p>Outside.</p></body></html>',
             ['Yes.', 'Outside.']),
        )
        for doc, expected in cases:
            with self.subTest(doc=doc):
                raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Zq')])
                chunks = extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
                self.assertEqual(['Zq', *expected], chunks)
                self.assertEqual(' '.join(expected), ' '.join(_load_bytes(raw).split()))
                path = get_spine_documents(raw)[4][0]['path']
                for legacy in (False, True):
                    _, segs, _ = get_xhtml_segments(get_export_book(raw), path, legacy_bodyless_root=legacy)
                    self.assertEqual(expected, [s['text'] for s in segs])
                for aligned in (False, True):
                    built, _ = _build(raw, expected, qwen=aligned)
                    rows, _ = _clips(built)
                    self.assertEqual(expected, [row[1] for row in rows])
        # XHTML control: head is omitted when outside body exists.
        xhtml_doc = (f'<html xmlns="{X}"><head><title>T</title><body><p>InHead.</p></body></head>'
                     '<body><p>Outside.</p></body></html>')
        xhtml_raw = make_epub('', media_type='application/xhtml+xml', raw_document=xhtml_doc,
                              toc_links=[('ch1.xhtml', 'Zq')])
        self.assertEqual(['Zq', 'Outside.'], extract_epub_text('test.epub', archive_bytes=xhtml_raw).split('\n\n'))
        xhtml_path = get_spine_documents(xhtml_raw)[4][0]['path']
        self.assertEqual(['Outside.'], [s['text'] for s in get_xhtml_segments(xhtml_raw, xhtml_path)[1]])

    def test_html_title_outside_folded_body_is_skipped_in_both_modes(self):
        # #3582: text/html skips <title> inside any head-nested body (any case)
        # and directly under <html> alongside loose text and <body>.
        cases = (
            (f'<html xmlns="{X}"><head><title>T</title><body><title>Keep</title><p>Lower.</p></body></head></html>',
             ['Lower.']),
            (f'<html xmlns="{X}"><head><title>T</title><body><TITLE>Keep</TITLE><p>Lower.</p></body></head></html>',
             ['Lower.']),
            (f'<html xmlns="{X}"><head><title>T</title><body><title>Keep</title>Loose.<p>Lower.</p></body></head></html>',
             ['Loose.', 'Lower.']),
            (f'<html xmlns="{X}"><head><title>T</title><Body><title>Keep</title><p>Mixed.</p></Body></head></html>',
             ['Mixed.']),
            (f'<html xmlns="{X}"><title>Keep</title>Loose.<body><p>Body.</p></body></html>',
             ['Loose.', 'Body.']),
            (f'<html xmlns="{X}"><TITLE>Keep</TITLE>Loose.<BODY><p>Body.</p></BODY></html>',
             ['Loose.', 'Body.']),
            (f'<html xmlns="{X}"><title hidden="">Keep</title>Loose.<body><p>Body.</p></body></html>',
             ['Loose.', 'Body.']),
            (f'<html xmlns="{X}"><title>Keep</title><body><p>Body.</p></body></html>',
             ['Body.']),
            (f'<html xmlns="{X}"><head><title>T</title><body><p><ruby><title>No</title>山<rt>やま</rt></ruby> path.</p></body></head></html>',
             ['やま path.']),
            (f'<html xmlns="{X}"><head><title>T</title><body><p><ruby><title>No</title>山</ruby> path.</p></body></head></html>',
             ['山 path.']),
            (f'<html xmlns="{X}"><title><p>No.</p></title><body><p>Body.</p></body></html>',
             ['Body.']),
        )
        for doc, expected in cases:
            with self.subTest(doc=doc):
                raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Zq')])
                chunks = extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
                self.assertEqual(['Zq', *expected], chunks)
                self.assertEqual(' '.join(expected), ' '.join(_load_bytes(raw).split()))
                path = get_spine_documents(raw)[4][0]['path']
                for legacy in (False, True):
                    _, segs, _ = get_xhtml_segments(raw, path, legacy_bodyless_root=legacy)
                    if legacy:
                        self.assertEqual(' '.join(expected), ' '.join(s['text'] for s in segs))
                    else:
                        self.assertEqual(expected, [s['text'] for s in segs])
                    self.assertNotIn('No', ' '.join(s['text'] for s in segs))
                    self.assertNotIn('Keep', ' '.join(s['text'] for s in segs))
                for aligned in (False, True):
                    built, _ = _build(raw, expected, qwen=aligned)
                    rows, _ = _clips(built)
                    self.assertTrue(rows)
        # Bodyless html with direct <title> and loose text skips <title> in both modes.
        bodyless = f'<html xmlns="{X}"><title>Keep</title>First sentence. Second sentence.</html>'
        raw_b = make_epub('', media_type='text/html', raw_document=bodyless, toc_links=[('ch1.xhtml', 'Zq')])
        path_b = get_spine_documents(raw_b)[4][0]['path']
        self.assertEqual(['First sentence. Second sentence.'], [s['text'] for s in get_xhtml_segments(raw_b, path_b)[1]])
        self.assertEqual('Zq\n\nFirst sentence. Second sentence.', extract_epub_text('test.epub', archive_bytes=raw_b))
        self.assertEqual('First sentence. Second sentence.', ' '.join(_load_bytes(raw_b).split()))
        for aligned in (False, True):
            built_b, _ = _build(raw_b, ['First sentence. Second sentence.'], qwen=aligned)
            self.assertTrue(_clips(built_b)[0])
        # Direct <title> before <body> with no loose text does not trigger html loose-flow wrapping.
        title_only = f'<html xmlns="{X}"><title>Keep</title><body><p>Body.</p></body></html>'
        raw_to = make_epub('', media_type='text/html', raw_document=title_only, toc_links=[('ch1.xhtml', 'Zq')])
        path_to = get_spine_documents(raw_to)[4][0]['path']
        root_to, segs_to, _ = get_xhtml_segments(raw_to, path_to, legacy_bodyless_root=True)
        self.assertEqual([f'{{{X}}}title', f'{{{X}}}body'], [c.tag for c in root_to])
        self.assertEqual(['Body.'], [s['text'] for s in segs_to])
        self.assertEqual(f'{{{X}}}p', segs_to[0]['element'].tag)
        # A <title> inside <body> is as silent as one beside it (#3300).
        from epub_readaloud import _EXCLUDE_METADATA, _visible_text
        body_title_root = ET.fromstring(f'<html xmlns="{X}">Loose.<body><title>Skip</title></body></html>')
        self.assertEqual('Loose.', _visible_text(body_title_root, _EXCLUDE_METADATA))

    def test_three_way_html_xhtml_differential_parity_matrix(self):
        # >= 40 synthetic text/html and application/xhtml+xml edge shapes verifying
        # 3-way word parity across extract_epub_text, load_epub, and get_xhtml_segments.
        from epub_readaloud import get_normalized_words
        svg = 'http://www.w3.org/2000/svg'
        matrix = [
            # text/html: #3581 head-nested bodies + outside content
            ('text/html', f'<html xmlns="{X}"><head><title>T</title><BODY><p>InHead.</p></BODY></head><body><p>Out.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title><BODY><p>InHead.</p></BODY></head>Loose.</html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title><body><p>InHead.</p></body></head><body><p>Out.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title><body><p>InHead.</p></body></head>Loose.</html>'),
            ('text/html', f'<html xmlns="{X}"><HEAD><TITLE>T</TITLE><Body><p>A.</p></Body></HEAD><BODY><p>B.</p></BODY></html>'),
            ('text/html', f'<html xmlns="{X}"><HEAD><Body><p>A.</p></Body><BODY><p>B.</p></BODY></HEAD></html>'),
            ('text/html', f'<html xmlns="{X}">Pre.<head><BODY><p>Mid.</p></BODY></head>Post.</html>'),
            ('text/html', f'<html xmlns="{X}"><body><p>First.</p></body><head><BODY><p>Second.</p></BODY></head></html>'),
            ('text/html', f'<html xmlns="{X}"><head><BODY>LooseIn.<p>BlockIn.</p></BODY></head><body><p>Out.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><BODY><p>Outer.</p><body><p>Inner.</p></body></BODY></head></html>'),
            ('text/html', f'<html xmlns="{X}"><head><div><BODY><p>Deep.</p></BODY></div></head>Loose.</html>'),
            ('text/html', f'<html xmlns="{X}"><head><BODY/></head><body><p>Only.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><body/></head>Loose.</html>'),
            ('text/html', f'<html xmlns="{X}"><head><BODY aria-hidden="true"><p>No.</p></BODY></head><body><p>Yes.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head aria-hidden="true"><BODY><p>No.</p></BODY></head><body><p>Yes.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><BODY hidden=""><p>No.</p></BODY></head><body><p>Out.</p></body></html>'),
            # text/html: #3582 title elements in various positions
            ('text/html', f'<html xmlns="{X}"><head><title>T</title><body><title>Keep</title><p>Lower.</p></body></head></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title><BODY><TITLE>Keep</TITLE><p>Upper.</p></BODY></head></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title><Body><Title>Keep</Title>Loose.<p>Mix.</p></Body></head></html>'),
            ('text/html', f'<html xmlns="{X}"><title>Keep</title>Loose.<body><p>Body.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><TITLE>Keep</TITLE>Loose.<BODY><p>Body.</p></BODY></html>'),
            ('text/html', f'<html xmlns="{X}"><title>Keep</title><body><p>Body.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><title>Keep</title>Loose.</html>'),
            ('text/html', f'<html xmlns="{X}">Pre.<title>Keep</title>Mid.<body><p>End.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><title hidden="">Keep</title>Loose.<body><p>Body.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><title aria-hidden="true">Keep</title>Loose.<body><p>Body.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title><body><p>InHead.</p><title>Skip</title></body></head><body><p>Out.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title><body><svg xmlns="{svg}"><title>No</title><text>Yes</text></svg></body></head></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title></head><body><svg xmlns="{svg}"><title>Chart</title><text>Label</text></svg><p>Body.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title></head><body><p>Normal.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title></head>Loose.<body><p>Body.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title></head><body><p>Body.</p></body>Loose.</html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title></head><BODY><P>One.</P><P>Two.</P></BODY></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title></head><body><p hidden="">Hidden.</p><p>Shown.</p></body></html>'),
            ('text/html', f'<html xmlns="{X}"><head><title>T</title></head><body><p aria-hidden="true">Hidden.</p><p>Shown.</p></body></html>'),
            # application/xhtml+xml variants
            ('application/xhtml+xml', f'<html xmlns="{X}"><head><title>T</title></head><body><p>One.</p><p>Two.</p></body></html>'),
            ('application/xhtml+xml', f'<html xmlns="{X}"><head><title>T</title></head><body><p hidden="">Hide.</p><p>Show.</p></body></html>'),
            ('application/xhtml+xml', f'<html xmlns="{X}"><head><title>T</title></head><body><p aria-hidden="true">Hide.</p><p>Show.</p></body></html>'),
            ('application/xhtml+xml', f'<html xmlns="{X}"><head><title>T</title><body><p>OnlyHeadBody.</p></body></head></html>'),
            ('application/xhtml+xml', f'<html xmlns="{X}"><head><title>T</title></head><body><div>Loose.<p>Body.</p></div></body></html>'),
            ('application/xhtml+xml', f'<html xmlns="{X}"><head><title>T</title></head><body><svg xmlns="{svg}"><title>Chart</title><text>Label</text></svg><p>Body.</p></body></html>'),
            ('application/xhtml+xml', f'<html xmlns="{X}"><head><title>T</title></head><body><p><ruby>山<rt>やま</rt></ruby> path.</p></body></html>'),
        ]
        self.assertGreaterEqual(len(matrix), 40)
        for idx, (media_type, doc) in enumerate(matrix):
            with self.subTest(idx=idx, media_type=media_type, doc=doc):
                raw = make_epub('', media_type=media_type, raw_document=doc, toc_links=[])
                ext_words = get_normalized_words(extract_epub_text('test.epub', archive_bytes=raw))
                load_words = get_normalized_words(_load_bytes(raw))
                path = get_spine_documents(raw)[4][0]['path']
                for legacy in (False, True):
                    _, _, seg_full = get_xhtml_segments(get_export_book(raw), path, legacy_bodyless_root=legacy)
                    seg_words = get_normalized_words(seg_full)
                    self.assertEqual(ext_words, seg_words)
                    self.assertEqual(load_words, seg_words)

    def test_toc_validator_and_repair_reject_non_heading_siblings_and_empty_hrefs(self):
        # #3583: EPUB 3 allows only an optional single heading (h1-h6) before <ol>
        # inside <nav epub:type="toc">, and requires <a> entries to carry a non-empty href.
        from epub_readaloud import _get_toc_list_error, _repair_toc_list
        ops = 'http://www.idpf.org/2007/ops'
        valid_book = self._toc_book('<ol><li><a href="one.xhtml">One</a></li></ol>')
        valid_built, _ = _build(valid_book, extract_epub_text('test.epub', archive_bytes=valid_book).split('\n\n'))
        with zipfile.ZipFile(io.BytesIO(valid_built)) as archive:
            good_nav = archive.read('nav.xhtml')
        good_toc = b'<ol><li><a href="one.xhtml">One</a></li></ol>'

        # 1. validate_epub_readaloud directly refuses all malformed TOC shapes.
        bad_shapes = (
            (b'<p>Intro</p><ol><li><a href="one.xhtml">One</a></li></ol>', 'ordered list'),
            (b'<div>Note</div><ol><li><a href="one.xhtml">One</a></li></ol>', 'ordered list'),
            (b'<span>Text</span><ol><li><a href="one.xhtml">One</a></li></ol>', 'ordered list'),
            (b'<h1>A</h1><h2>B</h2><ol><li><a href="one.xhtml">One</a></li></ol>', 'ordered list'),
            (b'<ol><li><a href="one.xhtml">One</a></li></ol><p>After</p>', 'ordered list'),
            (b'<ol><li><a href="one.xhtml">One</a></li></ol><h1>After</h1>', 'ordered list'),
            (b'Lead<ol><li><a href="one.xhtml">One</a></li></ol>', 'ordered list'),
            (b'<ol><li><a href="one.xhtml">One</a></li></ol>Trail', 'ordered list'),
            (b'<h1>Contents</h1>Trail<ol><li><a href="one.xhtml">One</a></li></ol>', 'ordered list'),
            (b'<ol><li><a href="">NoHref</a></li><li><a href="one.xhtml">One</a></li></ol>', 'empty href'),
            (b'<ol><li><a href="   ">SpaceHref</a></li><li><a href="one.xhtml">One</a></li></ol>', 'empty href'),
            (b'<ol><li><a>MissingHref</a></li><li><a href="one.xhtml">One</a></li></ol>', 'empty href'),
            (b'<h2><a href="">EmptyHeadLink</a></h2><ol><li><a href="one.xhtml">One</a></li></ol>', 'empty href'),
            (b'<a href="">ListFreeEmpty</a><a href="one.xhtml">One</a>', 'empty href'),
            (b'<a href="   ">ListFreeSpace</a><a href="one.xhtml">One</a>', 'empty href'),
        )
        for bad_toc, pattern in bad_shapes:
            with self.subTest(bad_toc=bad_toc):
                tampered = _put_member(valid_built, 'nav.xhtml', good_nav.replace(good_toc, bad_toc))
                with self.assertRaisesRegex(ValueError, pattern):
                    validate_epub_readaloud(tampered)

        # 2. Valid EPUB 3 shapes remain accepted by validate_epub_readaloud.
        valid_shapes = (
            b'<h1>Contents</h1><ol><li><a href="one.xhtml">One</a></li></ol>',
            b'<h6>Contents</h6><ol><li><a href="one.xhtml#ch1">One</a></li></ol>',
            b'<h1></h1><ol><li><a href="one.xhtml">One</a></li></ol>',
            b'<h2>   </h2><ol><li><a href="one.xhtml">One</a></li></ol>',
            b'<ol><li><span>Part</span><ol><li><a href="one.xhtml">One</a></li></ol></li></ol>',
        )
        for ok_toc in valid_shapes:
            with self.subTest(ok_toc=ok_toc):
                ok_epub = _put_member(valid_built, 'nav.xhtml', good_nav.replace(good_toc, ok_toc))
                validate_epub_readaloud(ok_epub)

        # 3. End-to-end read-along export repairs malformed TOC shapes into conforming EPUB 3.
        repair_cases = (
            ('<p>Intro</p><ol><li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'One')], 'Intro'),
            ('<div>Note</div><ol><li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'One')], 'Note'),
            ('<span>Text</span><ol><li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'One')], 'Text'),
            ('<h1>A</h1><h2>B</h2><ol><li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'A'), ('one.xhtml', 'One')], 'B'),
            ('<ol><li><a href="one.xhtml">One</a></li></ol><p>After</p>',
             [('one.xhtml', 'One'), ('one.xhtml', 'After')], None),
            ('<ol><li><a href="">NoHref</a></li><li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'NoHref'), ('one.xhtml', 'One')], None),
            ('<ol><li><a>MissingHref</a></li><li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'MissingHref'), ('one.xhtml', 'One')], None),
            ('<ol><li><a href="">Part</a><ol><li><a href="one.xhtml">One</a></li></ol></li></ol>',
             [('one.xhtml', 'One')], 'Part'),
            ('<ol><li><a href=""></a></li><li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'One')], None),
            ('<h2><a href="">Title</a></h2><ol><li><a href="one.xhtml">One</a></li></ol>',
             [('one.xhtml', 'One')], None),
        )
        for body, expected_links, expected_span in repair_cases:
            with self.subTest(repair_body=body):
                book = self._toc_book(body)
                text = extract_epub_text('test.epub', archive_bytes=book)
                for qwen in (False, True):
                    toc = self._export_nav(book, text, qwen).find('.//{*}nav')
                    self.assertIsNone(_get_toc_list_error(toc))
                    self.assertEqual(expected_links,
                                     [(a.get('href'), ''.join(a.itertext())) for a in toc.iter(f'{{{X}}}a')])
                    for a in toc.iter(f'{{{X}}}a'):
                        self.assertTrue((a.get('href') or '').strip())
                    if expected_span is not None:
                        spans = [s.text for s in toc.iter(f'{{{X}}}span')]
                        self.assertIn(expected_span, spans)

        # Whitespace-only href is refused cleanly at export (raw URI check).
        space_book = self._toc_book('<ol><li><a href="   ">SpaceHref</a></li><li><a href="one.xhtml">One</a></li></ol>')
        space_text = extract_epub_text('test.epub', archive_bytes=space_book)
        for qwen in (False, True):
            with self.assertRaisesRegex(ValueError, 'Invalid URI in nav href'):
                self._export_nav(space_book, space_text, qwen)

        # List-free nav with empty-href <a> converts labelled empty-href to <span> and drops unlabelled.
        for lf_body, lf_span in (('<a href="">NoHref</a><a href="one.xhtml">One</a>', 'NoHref'),
                                 ('<a href=""></a><a href="one.xhtml">One</a>', None)):
            lf_book = self._toc_book(lf_body)
            lf_text = extract_epub_text('test.epub', archive_bytes=lf_book)
            lf_toc = self._export_nav(lf_book, lf_text, False).find('.//{*}nav')
            self.assertEqual([('one.xhtml', 'One')],
                             [(a.get('href'), ''.join(a.itertext())) for a in lf_toc.iter(f'{{{X}}}a')])
            if lf_span is not None:
                self.assertEqual(lf_span, lf_toc.findtext(f'{{{X}}}span'))
            else:
                self.assertIsNone(lf_toc.find(f'{{{X}}}span'))

        # 4. Direct _repair_toc_list handles empty-href anchors (in li, wrapper, heading, and empty-ol).
        for snippet in (
                '<ol><li><a href="">NoHref</a></li><li><a href="one.xhtml">One</a></li></ol>',
                '<ol><li><a href="   ">Space</a></li><li><a href="one.xhtml">One</a></li></ol>',
                '<div><a href="">Wrapped</a></div><ol><li><a href="one.xhtml">One</a></li></ol>',
                '<h2><a href="">HeadLink</a></h2><ol><li><a href="one.xhtml">One</a></li></ol>',
                '<h1><a href="">H1Link</a></h1><h2>H2</h2><ol><li><a href="one.xhtml">One</a></li></ol>'):
            with self.subTest(direct_repair=snippet):
                node = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">{snippet}</nav>')
                self.assertIsNotNone(_get_toc_list_error(node))
                self.assertTrue(_repair_toc_list(node))
                self.assertIsNone(_get_toc_list_error(node))
        # Empty-href anchor inside heading beside empty <ol id="keep-me"> keeps <ol id> for NCX fallback.
        keep_empty_href = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<h2><a href="">Blank</a></h2><ol id="keep-me"></ol></nav>')
        self.assertTrue(_repair_toc_list(keep_empty_href))
        self.assertIsNotNone(keep_empty_href.find(f'{{{X}}}ol'))
        self.assertEqual('keep-me', keep_empty_href.find(f'{{{X}}}ol').get('id'))

    def test_readalong_edge_mutation_hardening(self):
        # Test-only hardening covering every non-equivalent fermut & Cosmic Ray survivor
        # on #3581, #3582, and #3583 changed lines in app/epub_readaloud.py.
        from epub_readaloud import (
            _EXCLUDE_METADATA, _XHTML_EXCLUDE, _collect_ruby_element, _direct_pieces,
            _get_flow_segments, _get_loose_flow_root, _get_toc_list_error,
            _get_visible_label_text, _has_direct_text, _prepare_fallback_toc_list,
            _repair_toc_list, _visible_text,
        )
        ops = 'http://www.idpf.org/2007/ops'

        # 1. _visible_text: a <title> is silent in any case and under any HTML parent.
        self.assertEqual('Loose.', _visible_text(
            ET.fromstring(f'<HTML xmlns="{X}"><TITLE>Keep</TITLE>Loose.</HTML>'), _EXCLUDE_METADATA))
        self.assertEqual('Loose.', _visible_text(
            ET.fromstring(f'<html xmlns="{X}"><article><title>No1</title></article>'
                          '<div><title>No2</title></div>Loose.</html>'), _EXCLUDE_METADATA))

        # 2. _collect_ruby_element: the title rule, uppercase TITLE, script, hidden.
        ruby_title = ET.fromstring(f'<ruby xmlns="{X}"><title>Label</title>Base</ruby>')
        self.assertEqual('Base', _collect_ruby_element(ruby_title, _EXCLUDE_METADATA).get_spoken_text())
        self.assertEqual('LabelBase', _collect_ruby_element(
            ruby_title, _EXCLUDE_METADATA, in_svg=True).get_spoken_text())
        self.assertEqual('Base', _collect_ruby_element(
            ruby=ET.fromstring(f'<ruby xmlns="{X}"><TITLE>No</TITLE>Base</ruby>'),
            excluded_tags=_EXCLUDE_METADATA, skip_titles=True, in_svg=True).get_spoken_text())
        self.assertEqual('Base', _collect_ruby_element(
            ET.fromstring(f'<ruby xmlns="{X}"><script>No</script>Base</ruby>'),
            _EXCLUDE_METADATA).get_spoken_text())
        for policy in (_XHTML_EXCLUDE, _EXCLUDE_METADATA):
            self.assertEqual('Base', _collect_ruby_element(
                ET.fromstring(f'<ruby xmlns="{X}"><span hidden="">No</span>Base</ruby>'),
                policy).get_spoken_text())

        # 3. _get_visible_label_text: propagates segment skip_titles and in_svg for ruby fallback labels.
        rb_el = ET.fromstring(f'<p xmlns="{X}"><ruby><title>Label</title>山<rt>やま</rt></ruby> path.</p>')
        for flags, label in (({}, '山 path.'), ({'in_svg': True}, 'Label山 path.'),
                             ({'in_svg': True, 'skip_titles': True}, '山 path.')):
            self.assertEqual(label, _get_visible_label_text(
                {'element': rb_el, 'text': 'やま path.', **flags}, 'text/html'))

        # 4. _direct_pieces & _has_direct_text: defaults, uppercase HTML, is_root=False, tag comparisons, whitespace.
        for in_svg, spoken in ((False, ''), (True, 'Label')):
            self.assertEqual(spoken, _direct_pieces(
                ET.fromstring(f'<p xmlns="{X}"><title>Label</title></p>'),
                excluded_tags=_EXCLUDE_METADATA, in_svg=in_svg))
        self.assertEqual('Yes', _direct_pieces(
            ET.fromstring(f'<p xmlns="{X}"><script>No</script>Yes</p>')))
        self.assertEqual('Yes', _direct_pieces(
            ET.fromstring(f'<HTML xmlns="{X}"><TITLE>No</TITLE>Yes</HTML>'), excluded_tags=_EXCLUDE_METADATA))
        self.assertEqual('', _direct_pieces(
            ET.fromstring(f'<p xmlns="{X}">Yes</p>'), is_root=False, excluded_tags=_EXCLUDE_METADATA))
        self.assertEqual('Yes', _direct_pieces(
            ET.fromstring(f'<html xmlns="{X}"><a><title>No1</title></a>'
                          '<span><title>No2</title></span>Yes</html>'), excluded_tags=_EXCLUDE_METADATA))
        self.assertEqual('', _direct_pieces(
            ET.fromstring(f'<body xmlns="{X}"><title>No</title></body>'), excluded_tags=_EXCLUDE_METADATA))
        self.assertFalse(_has_direct_text(ET.fromstring(f'<p xmlns="{X}">   </p>')))

        # 5. _get_flow_segments: hidden attr in head div, nested <HEAD>, uppercase <TITLE>, < 'body' & > 'body',
        #    body<title><p>, block-only <p><title>, non-block wrapper <span>, direct skip_titles=True.
        hb_cases = (
            (f'<html xmlns="{X}"><head><div hidden=""><BODY><p>No.</p></BODY></div>'
             '<BODY><p>Yes.</p></BODY></head></html>', ['Yes.']),
            (f'<html xmlns="{X}"><head><article><p>No1.</p></article><div><p>No2.</p></div>'
             '<BODY><p>Yes.</p></BODY></head></html>', ['Yes.']),
            (f'<html xmlns="{X}"><head><TITLE><BODY><p>No.</p></BODY></TITLE>'
             '<BODY><p>Yes.</p></BODY></head></html>', ['Yes.']),
            (f'<html xmlns="{X}"><head><HEAD><BODY><p>Yes.</p></BODY></HEAD></head></html>', ['Yes.']),
            (f'<html xmlns="{X}"><head><BODY><p><title>No</title></p><p>Yes.</p></BODY></head></html>', ['Yes.']),
            (f'<html xmlns="{X}"><head><BODY><span><p><title>No</title>Yes.</p></span></BODY></head></html>', ['Yes.']),
            (f'<html xmlns="{X}"><body><title><p>No.</p></title><p>Yes.</p></body></html>', ['Yes.']),
            (f'<html xmlns="{X}"><body><section><title><p>No.</p></title></section><p>Yes.</p></body></html>',
             ['Yes.']),
            (f'<html xmlns="{X}"><article><title><p>No1.</p></title></article>'
             '<section><title><p>No2.</p></title></section>'
             '<div><title><p>No3.</p></title></div>'
             '<span><title><p>No4.</p></title></span><body><p>Yes.</p></body></html>', ['Yes.']),
        )
        for doc, expected in hb_cases:
            with self.subTest(hb_doc=doc):
                raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Zq')])
                path = get_spine_documents(raw)[4][0]['path']
                self.assertEqual(expected, [s['text'] for s in get_xhtml_segments(raw, path)[1]])

        # The start element of a walk follows the same rules as its descendants.
        for markup, expected in (
                (f'<p xmlns="{X}"><title>No</title></p>', []),
                (f'<p xmlns="{X}" hidden="">No.</p>', []),
                (f'<html xmlns="{X}"><head><div hidden=""><BODY><p>No.</p></BODY></div></head></html>', []),
                (f'<title xmlns="{X}"><p>No.</p></title>', []),
                (f'<body xmlns="{X}"><p><title>No</title>Yes.</p></body>', ['Yes.'])):
            start = ET.fromstring(markup)
            with self.subTest(start=markup):
                self.assertEqual(expected, [s['text'] for s in _get_flow_segments(
                    start, start, True, False, _EXCLUDE_METADATA)])

        # 6. _get_loose_flow_root: <section> keeps <script> and a graphic's <title> in <p>, and a page
        #    <title> outside it; html wraps <span>.
        sec_title = ET.fromstring(f'<section xmlns="{X}"><title>Label</title>Loose.<p>Block.</p></section>')
        proj_sec = _get_loose_flow_root(sec_title, _EXCLUDE_METADATA)
        self.assertEqual([f'{{{X}}}title', f'{{{X}}}p', f'{{{X}}}p'], [c.tag for c in proj_sec])
        proj_label = _get_loose_flow_root(sec_title, _EXCLUDE_METADATA, in_svg=True)
        self.assertEqual([f'{{{X}}}p', f'{{{X}}}p'], [c.tag for c in proj_label])
        self.assertEqual(f'{{{X}}}title', proj_label[0][0].tag)
        sec_script = ET.fromstring(f'<section xmlns="{X}"><script>s</script>Loose.<p>Block.</p></section>')
        proj_scr = _get_loose_flow_root(sec_script, _EXCLUDE_METADATA)
        self.assertEqual([f'{{{X}}}p', f'{{{X}}}p'], [c.tag for c in proj_scr])
        self.assertEqual(f'{{{X}}}script', proj_scr[0][0].tag)
        html_span = ET.fromstring(f'<html xmlns="{X}"><span>Inline.</span><body><p>B.</p></body></html>')
        proj_hs = _get_loose_flow_root(html_span, _EXCLUDE_METADATA)
        self.assertEqual([f'{{{X}}}p', f'{{{X}}}body'], [c.tag for c in proj_hs])

        # 7. get_xhtml_segments line 1133 & 1157: XHTML head-body+loose, bodyless+loose, head+loose+body,
        #    and non-body mixed-flow inside <head> (article < 'body', div > 'body').
        xh_hb_loose = f'<html xmlns="{X}"><head><title>T</title><body><p>InHead.</p></body></head>Loose.</html>'
        raw_xhl = make_epub('', media_type='application/xhtml+xml', raw_document=xh_hb_loose, toc_links=[('ch1.xhtml', 'Zq')])
        xhl_root, xhl_segs, _ = get_xhtml_segments(raw_xhl, get_spine_documents(raw_xhl)[4][0]['path'])
        self.assertEqual(['InHead.'], [s['text'] for s in xhl_segs])
        self.assertEqual([f'{{{X}}}head'], [c.tag for c in xhl_root])
        xh_bodyless = f'<html xmlns="{X}"><head><title>T</title></head>Loose.</html>'
        raw_xbl = make_epub('', media_type='application/xhtml+xml', raw_document=xh_bodyless, toc_links=[('ch1.xhtml', 'Zq')])
        xbl_root, xbl_segs, _ = get_xhtml_segments(raw_xbl, get_spine_documents(raw_xbl)[4][0]['path'])
        self.assertEqual(['Loose.'], [s['text'] for s in xbl_segs])
        self.assertEqual([f'{{{X}}}head'], [c.tag for c in xbl_root])
        xh_loose_body = f'<html xmlns="{X}"><head><title>T</title></head>Loose.<body><p>Out.</p></body></html>'
        raw_xlb = make_epub('', media_type='application/xhtml+xml', raw_document=xh_loose_body, toc_links=[('ch1.xhtml', 'Zq')])
        xlb_root, xlb_segs, _ = get_xhtml_segments(raw_xlb, get_spine_documents(raw_xlb)[4][0]['path'])
        self.assertEqual(['Loose.', 'Out.'], [s['text'] for s in xlb_segs])
        self.assertEqual([f'{{{X}}}head', f'{{{X}}}p', f'{{{X}}}body'], [c.tag for c in xlb_root])
        for wrap in ('article', 'div'):
            hd_wrap = f'<html xmlns="{X}"><head><{wrap}><title>Skip</title>Loose.<p>B.</p></{wrap}></head><body><p>Out.</p></body></html>'
            raw_hw = make_epub('', media_type='text/html', raw_document=hd_wrap, toc_links=[('ch1.xhtml', 'Zq')])
            hw_root, _, _ = get_xhtml_segments(raw_hw, get_spine_documents(raw_hw)[4][0]['path'])
            hw_el = hw_root.find(f'.//{{{X}}}{wrap}')
            self.assertEqual([f'{{{X}}}title', f'{{{X}}}p', f'{{{X}}}p'], [c.tag for c in hw_el])
            bd_wrap = f'<html xmlns="{X}"><body><{wrap}><title>Skip</title>Loose.<p>B.</p></{wrap}></body></html>'
            raw_bw = make_epub('', media_type='text/html', raw_document=bd_wrap, toc_links=[('ch1.xhtml', 'Zq')])
            bw_root, bw_segs, _ = get_xhtml_segments(raw_bw, get_spine_documents(raw_bw)[4][0]['path'])
            bw_el = bw_root.find(f'.//{{{X}}}{wrap}')
            self.assertEqual([f'{{{X}}}title', f'{{{X}}}p', f'{{{X}}}p'], [c.tag for c in bw_el])
            self.assertEqual(['Loose.', 'B.'], [s['text'] for s in bw_segs])

        # 8. _inline_events ruby skip_titles=True in aligned multi-sentence export & SVG ruby label spacing.
        from epub_readaloud import _inline_events
        svg = 'http://www.w3.org/2000/svg'
        ruby_ms = f'<html xmlns="{X}"><head><title>T</title><body><p><ruby><title>No</title>山</ruby> First sentence. Second sentence.</p></body></head></html>'
        raw_rms = make_epub('', media_type='text/html', raw_document=ruby_ms, toc_links=[('ch1.xhtml', 'Zq')])
        built_rms, _ = _build(raw_rms, ['山 First sentence. Second sentence.'], qwen=True)
        self.assertEqual(2, len(_clips(built_rms)[0]))
        svg_rb = ET.fromstring(f'<p xmlns="{X}"><svg xmlns="{svg}"><text>A</text><ruby><title>No</title></ruby><text>B</text></svg></p>')
        ev_skip = _inline_events(svg_rb, _EXCLUDE_METADATA, skip_titles=True)
        ev_keep = _inline_events(svg_rb, _EXCLUDE_METADATA, skip_titles=False)
        self.assertEqual(1, sum(1 for k, _ in ev_skip if k == 'space'))
        self.assertEqual(2, sum(1 for k, _ in ev_keep if k == 'space'))

        # 9. TOC validation & repair hardening: exact messages, h5, uppercase <A/>,
        #    href popped on spans, is_single_link(<em>), empty-ol non-a tags,
        #    _prepare_fallback_toc_list whitespace href, and auxiliary nav empty href.
        valid_book = self._toc_book('<ol><li><a href="one.xhtml">One</a></li></ol>')
        valid_built, _ = _build(valid_book, extract_epub_text('test.epub', archive_bytes=valid_book).split('\n\n'))
        with zipfile.ZipFile(io.BytesIO(valid_built)) as archive:
            good_nav = archive.read('nav.xhtml')
        good_toc = b'<ol><li><a href="one.xhtml">One</a></li></ol>'
        for ok_toc in (
                b'<h5>Contents</h5><ol><li><a href="one.xhtml">One</a></li></ol>',
                b'<ol><li><a href="one.xhtml"><A/>One</a></li></ol>'):
            validate_epub_readaloud(_put_member(valid_built, 'nav.xhtml', good_nav.replace(good_toc, ok_toc)))
        empty_href_nav = _put_member(
            valid_built, 'nav.xhtml',
            good_nav.replace(good_toc, b'<a href="">NoHref</a><a href="one.xhtml">One</a>'))
        with self.assertRaises(ValueError) as ctx:
            validate_epub_readaloud(empty_href_nav)
        self.assertEqual("Built EPUB toc link has an empty href.", str(ctx.exception))
        err_node = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<ol><li><a href="">NoHref</a></li><li><a href="one.xhtml">One</a></li></ol></nav>')
        self.assertEqual("Built EPUB toc link has an empty href.", _get_toc_list_error(err_node))
        # Group empty-href, is_single_link(<em>), heading empty-href, multi-heading empty-href: href popped & exact span.
        for snippet in (
                '<ol><li><a href="">Part</a><ol><li><a href="one.xhtml">One</a></li></ol></li></ol>',
                '<ol><li><em><a href="">Part</a></em><ol><li><a href="one.xhtml">One</a></li></ol></li></ol>',
                '<h2><a href="">Head</a></h2><ol><li><a href="one.xhtml">One</a></li></ol>',
                '<h1><a href="">H1</a></h1><h2>H2</h2><ol><li><a href="one.xhtml">One</a></li></ol>'):
            node = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">{snippet}</nav>')
            self.assertTrue(_repair_toc_list(node, repair_leaf_spans=False))
            spans = list(node.iter(f'{{{X}}}span'))
            self.assertTrue(spans)
            for sp in spans:
                self.assertNotIn('href', sp.attrib)
        # Empty <ol> beside non-<a> tags with href ('span' > 'a', 'A' < 'a') keeps <ol id="keep-me">.
        for non_a in ('<h2><span href="one.xhtml">S</span></h2>', '<h2><A href="one.xhtml">S</A></h2>'):
            node = ET.fromstring(
                f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">{non_a}<ol id="keep-me"></ol></nav>')
            self.assertTrue(_repair_toc_list(node))
            self.assertIsNotNone(node.find(f'{{{X}}}ol'))
        # Uppercase <A> inside kept heading is NOT converted to <span>.
        keep_A = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<h2><A>Head</A></h2><ul><li><a href="one.xhtml">One</a></li></ul></nav>')
        self.assertTrue(_repair_toc_list(keep_A))
        self.assertIsNotNone(keep_A.find(f'.//{{{X}}}A'))
        # _prepare_fallback_toc_list converts whitespace-only href <a> to <span> without touching <A>.
        fb_node = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<ol><li><a href="   ">Blank</a></li><li><A>Keep</A></li></ol></nav>')
        _prepare_fallback_toc_list(fb_node)
        fb_span = fb_node.find(f'.//{{{X}}}span')
        self.assertIsNotNone(fb_span)
        self.assertEqual('Blank', fb_span.text)
        self.assertNotIn('href', fb_span.attrib)
        self.assertIsNotNone(fb_node.find(f'.//{{{X}}}A'))
        # List-free nav empty-href <a> pops href on converted <span>; auxiliary nav drops empty-href <a>.
        lf_book = self._toc_book('<a href="">NoHref</a><a href="one.xhtml">One</a>')
        lf_toc = self._export_nav(lf_book, extract_epub_text('test.epub', archive_bytes=lf_book), False).find('.//{*}nav')
        self.assertNotIn('href', lf_toc.find(f'{{{X}}}span').attrib)
        aux_page = (f'<html xmlns="{X}" xmlns:epub="{ops}"><body>'
                    '<nav epub:type="toc"><ol><li><a href="one.xhtml">One</a></li></ol></nav>'
                    '<nav epub:type="landmarks"><ol><li><a href="">Bad</a></li>'
                    '<li><a href="two.xhtml">Two</a></li></ol></nav></body></html>')
        aux_book = navigation_epub(nav_body=aux_page)
        aux_root = self._export_nav(aux_book, extract_epub_text('test.epub', archive_bytes=aux_book), False)
        landmarks = [n for n in aux_root.findall('.//{*}nav') if n.get(f'{{{ops}}}type') == 'landmarks'][0]
        self.assertIsNone(landmarks.find(f'.//{{{X}}}span'))
        self.assertEqual(['two.xhtml'], [a.get('href') for a in landmarks.iter(f'{{{X}}}a')])

    def test_readalong_edge_round2_regressions_and_hardening(self):
        """Cover round-2 SVG title, titles outside the body, nested TOC repair, nits, and mutant witnesses."""
        import epub_readaloud as _er
        from epub_readaloud import (
            _EXCLUDE_METADATA, _collect_ruby_element, _first_visible_body,
            _get_chapter_segments, _get_toc_list_error, _get_visible_label_text, _inline_events,
            _repair_toc_list, _visible_text, get_xhtml_segments,
        )
        from routers.script import extract_epub_text

        X = 'http://www.w3.org/1999/xhtml'
        svg = 'http://www.w3.org/2000/svg'
        ops = 'http://www.idpf.org/2007/ops'

        # 1. F1: text/html <svg><title> outside <body> narrates in both CPU and aligned modes,
        #    while <head><body><svg><title> stays skipped.
        svg_cases = [
            (
                'svg_title_before_body',
                f'<html xmlns="{X}"><svg xmlns="{svg}"><title>SvgTitle</title></svg>'
                '<body><p>Body.</p></body></html>',
                ['SvgTitle', 'Body.'],
            ),
            (
                'svg_title_bodyless',
                f'<html xmlns="{X}"><svg xmlns="{svg}"><title>SvgTitle</title></svg></html>',
                ['SvgTitle'],
            ),
            (
                'svg_title_after_body',
                f'<html xmlns="{X}"><body><p>Body.</p></body>'
                f'<svg xmlns="{svg}"><title>SvgTitle</title></svg></html>',
                ['Body.', 'SvgTitle'],
            ),
            (
                'svg_title_and_text_bodyless',
                f'<html xmlns="{X}"><svg xmlns="{svg}"><title>SvgTitle</title>'
                '<text>Graphic</text></svg> First.</html>',
                ['SvgTitle Graphic First.'],
            ),
            (
                'svg_title_and_text_before_body',
                f'<html xmlns="{X}"><svg xmlns="{svg}"><title>SvgTitle</title>'
                '<text>Graphic</text></svg><body><p>Body.</p></body></html>',
                ['SvgTitle Graphic', 'Body.'],
            ),
            (
                'svg_title_and_text_after_body',
                f'<html xmlns="{X}"><body><p>Body.</p></body>'
                f'<svg xmlns="{svg}"><title>SvgTitle</title><text>Graphic</text></svg></html>',
                ['Body.', 'SvgTitle Graphic'],
            ),
            (
                'svg_title_inside_p_before_body',
                f'<html xmlns="{X}"><p><svg xmlns="{svg}"><title>SvgTitle</title></svg> Out.</p>'
                '<body><p>Body.</p></body></html>',
                ['SvgTitle Out.', 'Body.'],
            ),
            (
                'svg_title_in_a_body_that_ends_the_head',
                f'<html xmlns="{X}"><head><title>HeadT</title><body>'
                f'<svg xmlns="{svg}"><title>SvgTitle</title><text>KeepGraphic</text></svg>'
                '<p>InHead.</p></body></head><body><p>Main.</p></body></html>',
                ['SvgTitle KeepGraphic', 'InHead.', 'Main.'],
            ),
        ]
        for label, markup, expected_chunks in svg_cases:
            with self.subTest(svg_case=label):
                raw = make_epub('', media_type='text/html', raw_document=markup, toc_links=[('ch1.xhtml', 'Zq')])
                extracted = [c.strip() for c in extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
                             if c.strip() and c.strip() != 'Zq']
                self.assertEqual(expected_chunks, extracted)
                for qwen in (False, True):
                    built, _ = _build(raw, ['Zq'] + expected_chunks, qwen=qwen)
                    self.assertTrue(_clips(built)[0])

        # 2. F2: a <title> outside <body> stays silent in _FLOW_BLOCKS, _get_loose_flow_root,
        #    and all downstream segment consumers (_inline_events, _get_visible_label_text,
        #    _collect_ruby_element).
        outside_cases = [
            (
                'span_title_before_body',
                f'<html xmlns="{X}"><span><title>Keep</title>SpanText.</span><body><p>Body.</p></body></html>',
                ['SpanText.', 'Body.'],
            ),
            (
                'loose_plus_span_title_before_body',
                f'<html xmlns="{X}">Loose. <span><title>Keep</title>SpanText.</span><body><p>Body.</p></body></html>',
                ['Loose. SpanText.', 'Body.'],
            ),
            (
                'span_title_after_body',
                f'<html xmlns="{X}"><body><p>Body.</p></body><span><title>AfterKeep</title>Trail.</span></html>',
                ['Body.', 'Trail.'],
            ),
            (
                'ruby_title_before_body',
                f'<html xmlns="{X}"><ruby><title>Keep</title>山</ruby><body><p>Body.</p></body></html>',
                ['山', 'Body.'],
            ),
            (
                'p_title_before_body',
                f'<html xmlns="{X}"><p><title>Keep</title>OutP.</p><body><p>Body.</p></body></html>',
                ['OutP.', 'Body.'],
            ),
            (
                'div_title_plus_p_before_body',
                f'<html xmlns="{X}"><div><title>Keep</title><p>InDiv.</p></div><body><p>Body.</p></body></html>',
                ['InDiv.', 'Body.'],
            ),
            (
                'div_title_direct_text_before_body',
                f'<html xmlns="{X}"><div><title>Keep</title>DivText.</div><body><p>Body.</p></body></html>',
                ['DivText.', 'Body.'],
            ),
            (
                'div_mixed_flow_title_before_body',
                f'<html xmlns="{X}"><div><title>Keep</title>DivLead.<p>InDiv.</p></div>'
                '<body><p>Body.</p></body></html>',
                ['DivLead.', 'InDiv.', 'Body.'],
            ),
            (
                'p_title_after_body',
                f'<html xmlns="{X}"><body><p>Body.</p></body><p><title>AfterKeep</title>Trail.</p></html>',
                ['Body.', 'Trail.'],
            ),
            (
                'bodyless_p_title_multisql',
                f'<html xmlns="{X}"><p><title>Keep</title>First sentence. Second sentence.</p></html>',
                ['First sentence. Second sentence.'],
            ),
        ]
        for label, markup, expected_chunks in outside_cases:
            with self.subTest(outside_case=label):
                raw = make_epub('', media_type='text/html', raw_document=markup, toc_links=[('ch1.xhtml', 'Zq')])
                extracted = [c.strip() for c in extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
                             if c.strip() and c.strip() != 'Zq']
                self.assertEqual(expected_chunks, extracted)
                for qwen in (False, True):
                    built, _ = _build(raw, ['Zq'] + expected_chunks, qwen=qwen)
                    self.assertTrue(_clips(built)[0])

        # Direct consumer checks for a title outside a graphic: segment text beside CDATA,
        # _get_visible_label_text (ruby), _collect_ruby_element (html vs svg title),
        # _inline_events (html/svg/empty).
        cdata_out_epub = make_epub(
            '', media_type='text/html',
            raw_document=f'<html xmlns="{X}"><p><title>Skip</title><![CDATA[Raw]]> After.</p>'
                         '<body><p>Body.</p></body></html>')
        _, segs_co, _ = get_xhtml_segments(cdata_out_epub, 'OEBPS/ch1.xhtml', media_type='text/html')
        self.assertEqual(['After.', 'Body.'], [s['text'] for s in segs_co])

        ruby_out_epub = make_epub(
            '', media_type='text/html',
            raw_document=f'<html xmlns="{X}"><p><ruby><title>Keep</title>山<rt>やま</rt></ruby></p>'
                         '<body><p>Body.</p></body></html>')
        _, segs_ro, _ = get_xhtml_segments(ruby_out_epub, 'OEBPS/ch1.xhtml', media_type='text/html')
        self.assertEqual('山', _get_visible_label_text(segs_ro[0], 'text/html'))

        ruby_svg = ET.fromstring(
            f'<ruby xmlns="{X}"><title>No</title><svg xmlns="{svg}"><title>Yes</title></svg>山</ruby>')
        self.assertEqual(
            'Yes山',
            _collect_ruby_element(ruby_svg, _EXCLUDE_METADATA).get_spoken_text())
        self.assertEqual(
            '山',
            _collect_ruby_element(ruby_svg, _EXCLUDE_METADATA, skip_titles=True).get_spoken_text())

        svg_out_p = ET.fromstring(
            f'<p xmlns="{X}"><title>No</title><svg xmlns="{svg}"><title>Yes</title>'
            '<g><title/></g><text>G</text></svg></p>')
        ev_out = _inline_events(svg_out_p, _EXCLUDE_METADATA)
        flat_out = ''.join(v if k == 'text' else ' ' for k, v in ev_out if k in ('text', 'break', 'space'))
        self.assertEqual('Yes G', ' '.join(flat_out.split()))
        html_direct = ET.fromstring(
            f'<html xmlns="{X}"><title>No</title><svg xmlns="{svg}"><title>Yes</title></svg> Hi.</html>')
        ev_html = _inline_events(html_direct, _EXCLUDE_METADATA)
        flat_html = ''.join(v if k == 'text' else ' ' for k, v in ev_html if k in ('text', 'break', 'space'))
        self.assertEqual('Yes Hi.', ' '.join(flat_html.split()))

        # A title in a graphic is a label for _process (M18) and get_xhtml_segments (M25). Elsewhere
        # it is silent for a block with no other text (M21), _has_mixed_flow (M22) and
        # _sentence_rows_for_segment (M31).
        m18_epub = make_epub(
            '', media_type='text/html',
            raw_document=f'<html xmlns="{X}"><svg xmlns="{svg}"><foreignObject>'
                         '<p><title>SvgPTitle</title>Hi.</p></foreignObject></svg>'
                         '<body><p>Body.</p></body></html>')
        _, m18_segs, _ = get_xhtml_segments(m18_epub, 'OEBPS/ch1.xhtml', media_type='text/html')
        self.assertEqual(['SvgPTitleHi.', 'Body.'], [s['text'] for s in m18_segs])

        m21_epub = make_epub(
            '', media_type='text/html',
            raw_document=f'<html xmlns="{X}"><p><title>OnlyTitle</title></p><body><p>Body.</p></body></html>')
        _, m21_segs, _ = get_xhtml_segments(m21_epub, 'OEBPS/ch1.xhtml', media_type='text/html')
        self.assertEqual(['Body.'], [s['text'] for s in m21_segs])

        m22_epub = make_epub(
            '', media_type='text/html',
            raw_document=f'<html xmlns="{X}"><div><span><title>Skip</title></span><p>InDiv.</p></div>'
                         '<body><p>Body.</p></body></html>')
        m22_root, _, _ = get_xhtml_segments(m22_epub, 'OEBPS/ch1.xhtml', media_type='text/html')
        m22_div = m22_root.find(f'.//{{{X}}}div')
        self.assertEqual([f'{{{X}}}span', f'{{{X}}}p'], [c.tag for c in m22_div])

        m25_epub = make_epub(
            '', media_type='text/html',
            raw_document=f'<html xmlns="{X}"><svg xmlns="{svg}"><foreignObject>'
                         f'<div xmlns="{X}"><title>SvgTitle</title><p>InDiv.</p></div></foreignObject></svg>'
                         '<body><p>Body.</p></body></html>')
        m25_root, m25_segs, _ = get_xhtml_segments(m25_epub, 'OEBPS/ch1.xhtml', media_type='text/html')
        m25_div = m25_root.find(f'.//{{{X}}}div')
        self.assertEqual([f'{{{X}}}p', f'{{{X}}}p'], [c.tag for c in m25_div])
        self.assertEqual(['SvgTitle', 'InDiv.', 'Body.'], [s['text'] for s in m25_segs])

        m31_markup = (
            f'<html xmlns="{X}"><p><title>SkipMe.</title> First sentence. Second sentence.</p>'
            '<body><p>Body.</p></body></html>')
        m31_epub = make_epub('', media_type='text/html', raw_document=m31_markup, toc_links=[('ch1.xhtml', 'Zq')])
        m31_built, _ = _build(m31_epub, ['Zq', 'First sentence. Second sentence.', 'Body.'], qwen=True)
        self.assertEqual(3, len(_clips(m31_built)[0]))

        # 3. F3 + N1: All 6 surviving mutant witnesses & _first_visible_body skip_titles=True.
        # M05: _visible_pieces ruby beside a silent title
        m05_root = ET.fromstring(f'<html xmlns="{X}"><ruby><title>Keep</title>山</ruby></html>')
        self.assertEqual('山', _visible_text(m05_root, _EXCLUDE_METADATA))

        # M07: a title and CDATA inside <head><body>
        m07_epub = make_epub(
            '', media_type='text/html',
            raw_document=f'<html xmlns="{X}"><head><title>T</title><body>'
                         '<p><title>Skip</title><![CDATA[Raw]]> After.</p></body></head></html>')
        _, m07_segs, _ = get_xhtml_segments(m07_epub, 'OEBPS/ch1.xhtml', media_type='text/html')
        self.assertEqual(['After.'], [s['text'] for s in m07_segs])

        # M23: _get_chapter_segments must not fall back to raw head-body in text/html
        m23_root = ET.fromstring(
            f'<html xmlns="{X}"><head><title>T</title><body><title>OnlyTitle</title></body></head></html>')
        self.assertEqual(([], False), _get_chapter_segments(m23_root, False, _EXCLUDE_METADATA))

        # N1: _first_visible_body skips <title>-only lowercase <body> inside <head> to find real <body>
        n1_root = ET.fromstring(
            f'<html xmlns="{X}"><head><title>T</title><body><title>HeadOnly</title></body></head>'
            '<body><p>RealBody.</p></body></html>')
        saw_b, chosen_b, in_head_b = _first_visible_body(n1_root, _EXCLUDE_METADATA)
        self.assertTrue(saw_b)
        self.assertFalse(in_head_b)
        self.assertEqual('RealBody.', _visible_text(chosen_b, _EXCLUDE_METADATA))

        # HF TOC validator witnesses (fermut L3575/L3578, cosmic-ray L3575/L3580) + N2 foreign heading NS
        for bad_toc_label, bad_toc in (
            ('ul_inside_h1', '<h1><ul><li><a href="one.xhtml">X</a></li></ul></h1><ol><li><a href="one.xhtml">One</a></li></ol>'),
            ('bare_li_single_child', '<li><a href="one.xhtml">One</a><ol><li><a href="one.xhtml">Sub</a></li></ol></li>'),
            ('h1_plus_bare_li', '<h1>T</h1><li><a href="one.xhtml">One</a><ol><li><a href="one.xhtml">Sub</a></li></ol></li>'),
            ('foreign_ns_h1_n2', '<h1 xmlns="urn:other">FakeH1</h1><ol><li><a href="one.xhtml">One</a></li></ol>'),
        ):
            with self.subTest(toc_validator=bad_toc_label):
                node = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">{bad_toc}</nav>')
                self.assertEqual("Built EPUB toc must use an ordered list.", _get_toc_list_error(node))

        # 4. F4 + N2: Direct _repair_toc_list repairs nested empty-href <a> (inside <span>, inside <a>,
        #    unlabelled with tail, empty-ol early return) and foreign-namespace <h1>.
        f4_cases = [
            (
                'nested_empty_a_in_span_group',
                '<ol><li><span>Pre <a href="">Bad</a></span>'
                '<ol><li><a href="one.xhtml">One</a></li></ol></li></ol>',
            ),
            (
                'nested_empty_a_in_span_leaf_with_valid',
                '<ol><li><span>Pre <a href="">Bad</a></span></li>'
                '<li><a href="one.xhtml">One</a></li></ol>',
            ),
            (
                'nested_empty_a_inside_valid_a',
                '<ol><li><a href="one.xhtml">One <a href="">Inner</a></a></li></ol>',
            ),
            (
                'unlabelled_nested_empty_a_preserves_tail',
                '<ol><li><a href="one.xhtml">One <a href=""></a>Tail</a></li></ol>',
            ),
            (
                'foreign_ns_h1_repaired_n2',
                '<h1 xmlns="urn:other">FakeH1</h1><ol><li><a href="one.xhtml">One</a></li></ol>',
            ),
        ]
        for label, snippet in f4_cases:
            with self.subTest(f4_repair=label):
                node = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">{snippet}</nav>')
                self.assertIsNotNone(_get_toc_list_error(node))
                self.assertTrue(_repair_toc_list(node))
                self.assertIsNone(_get_toc_list_error(node))
                if label == 'unlabelled_nested_empty_a_preserves_tail':
                    self.assertIn('Tail', ''.join(node.itertext()))
        # Empty-ol early return path also cleans nested empty-href <a>
        empty_ol_nested = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<span>Pre <a href="">Bad</a></span><a href="one.xhtml">One</a><ol></ol></nav>')
        self.assertTrue(_repair_toc_list(empty_ol_nested))
        self.assertEqual(
            ['one.xhtml'],
            [a.get('href') for a in empty_ol_nested.iter() if _er._local(a.tag) == 'a'])

    def test_readalong_edge_phase2_mutation_kills(self):
        """Kill all non-equivalent fermut and Cosmic Ray survivors from HF round-2 mutation run."""
        from epub_readaloud import (
            _EXCLUDE_METADATA, _XHTML_EXCLUDE, _collect_ruby_element, _get_flow_segments,
            _get_loose_flow_root, _get_toc_list_error, _has_direct_text, _has_mixed_flow,
            _inline_events, _repair_toc_list, _visible_pieces, _visible_text,
            get_xhtml_segments,
        )

        X = 'http://www.w3.org/1999/xhtml'
        svg = 'http://www.w3.org/2000/svg'
        ops = 'http://www.idpf.org/2007/ops'

        # L461, L686, L773, L960: default excluded_tags=_EXCLUDE / _XHTML_EXCLUDE
        script_p = ET.fromstring(f'<p xmlns="{X}"><script>No</script>Yes</p>')
        self.assertEqual(['Yes'], list(_visible_pieces(script_p)))
        self.assertEqual('Yes', _visible_text(script_p))
        self.assertFalse(_has_direct_text(ET.fromstring(f'<p xmlns="{X}"><script>No</script></p>')))
        loose_default = _get_loose_flow_root(
            ET.fromstring(f'<html xmlns="{X}"><script>No</script>Hi.<body><p>B</p></body></html>'))
        self.assertEqual([f'{{{X}}}script', f'{{{X}}}p', f'{{{X}}}body'], [c.tag for c in loose_default])

        # A script and the CDATA comment after it are both silent.
        cdata_meta_epub = make_epub(
            '', media_type='text/html',
            raw_document=f'<html xmlns="{X}"><body><p><script>No</script><![CDATA[Raw]]>Keep.</p></body></html>')
        _, cm_segs, _ = get_xhtml_segments(cdata_meta_epub, 'OEBPS/ch1.xhtml', media_type='text/html')
        self.assertEqual(['Keep.'], [s['text'] for s in cm_segs])

        # L670: _collect_ruby_element skips a <body> title, and XHTML skips an SVG title too
        ruby_body = ET.fromstring(f'<ruby xmlns="{X}"><body><title>No</title></body>山</ruby>')
        self.assertEqual('山', _collect_ruby_element(ruby_body, _EXCLUDE_METADATA).get_spoken_text())
        ruby_svg_xhtml = ET.fromstring(
            f'<ruby xmlns="{X}"><svg xmlns="{svg}"><title>XhtmlT</title></svg>山</ruby>')
        self.assertEqual('山', _collect_ruby_element(ruby_svg_xhtml, _XHTML_EXCLUDE).get_spoken_text())

        # L920, L921, L930: _get_flow_segments tag=='html' forwards el_skip_titles
        html_svg_p = ET.fromstring(f'<html xmlns="{X}"><svg xmlns="{svg}"><title>Skip</title></svg><p>After.</p></html>')
        segs_sp = _get_flow_segments(html_svg_p, html_svg_p, False, False, _EXCLUDE_METADATA, skip_titles=True)
        self.assertEqual(['After.'], [s['text'] for s in segs_sp])
        self.assertEqual(f'{{{X}}}p', segs_sp[0]['element'].tag)
        html_svg_t = ET.fromstring(f'<html xmlns="{X}"><svg xmlns="{svg}"><title>Skip</title></svg>Hi.</html>')
        segs_st = _get_flow_segments(html_svg_t, html_svg_t, False, False, _EXCLUDE_METADATA, skip_titles=True)
        self.assertEqual(['Hi.'], [s['text'] for s in segs_st])
        nested_html_hb = ET.fromstring(
            f'<html xmlns="{X}"><head><body><html><body><p><title>Skip</title>Hi.</p></body></html></body></head></html>')
        segs_nhb = _get_flow_segments(nested_html_hb, nested_html_hb, True, False, _EXCLUDE_METADATA)
        self.assertEqual(['Hi.'], [s['text'] for s in segs_nhb])

        # L949: only a graphic's title is prose for _has_mixed_flow
        title_div = ET.fromstring(f'<div xmlns="{X}"><title>T</title><p>P</p></div>')
        for in_svg in (False, True):
            self.assertIs(in_svg, _has_mixed_flow(title_div, _EXCLUDE_METADATA, in_svg=in_svg))

        # L1161: a <title> under a non-<html> XHTML root is silent as well
        div_root_epub = make_epub(
            '', media_type='text/html',
            raw_document=f'<div xmlns="{X}"><title>Skip</title><p>P</p></div>')
        dr_root, dr_segs, _ = get_xhtml_segments(div_root_epub, 'OEBPS/ch1.xhtml', media_type='text/html')
        self.assertEqual([f'{{{X}}}title', f'{{{X}}}p'], [c.tag for c in dr_root])
        self.assertEqual(['P'], [s['text'] for s in dr_segs])

        # L1179: get_xhtml_segments skip_titles requires el_tag == 'body' (not <head> or <article>)
        for tag_in_head in ('head', 'article'):
            inner = f'<svg xmlns="{svg}"><foreignObject><div xmlns="{X}"><title>T</title><p>P</p></div></foreignObject></svg>'
            doc = (
                f'<html xmlns="{X}"><head>{inner}</head><body><p>B.</p></body></html>'
                if tag_in_head == 'head'
                else f'<html xmlns="{X}"><head><article>{inner}</article></head><body><p>B.</p></body></html>'
            )
            ep = make_epub('', media_type='text/html', raw_document=doc)
            r_h, _, _ = get_xhtml_segments(ep, 'OEBPS/ch1.xhtml', media_type='text/html')
            d_h = r_h.find(f'.//{{{X}}}div')
            self.assertEqual([f'{{{X}}}p', f'{{{X}}}p'], [c.tag for c in d_h])

        # L2294, L2333, L2336, L2340, L2342, L2344, L2368, L2378, L2382: _inline_events hardening
        # Only a graphic's <title> is read
        title_p = ET.fromstring(f'<p xmlns="{X}"><title>Label</title>Hi.</p>')
        for in_svg, spoken in ((False, 'Hi.'), (True, 'LabelHi.')):
            ev_def = _inline_events(title_p, _EXCLUDE_METADATA, in_svg=in_svg)
            self.assertEqual(spoken, ''.join(v for k, v in ev_def if k == 'text'))
        # L2340: uppercase <HTML> lowercased via _flow_name(node.tag, excluded)
        ev_uc_html = _inline_events(ET.fromstring(f'<HTML xmlns="{X}"><title>No</title>Hi.</HTML>'), _EXCLUDE_METADATA)
        self.assertEqual('Hi.', ''.join(v for k, v in ev_uc_html if k == 'text'))
        # L2342, L2344, L2382: the root element and a nested <span> make no difference
        for markup in (f'<div xmlns="{X}"><title>No</title>Hi.</div>',
                       f'<body xmlns="{X}"><title>No</title>Hi.</body>',
                       f'<p xmlns="{X}"><span><title>No</title>Hi.</span></p>'):
            ev_root = _inline_events(ET.fromstring(markup), _EXCLUDE_METADATA)
            self.assertEqual('Hi.', ''.join(v for k, v in ev_root if k == 'text'))
        # L2333, L2336, L2368: mark_empty_boundaries depth+1 and skip_titles inside <svg><text>A<tspan><title/></tspan>B</text></svg>
        svg_empty_t = ET.fromstring(
            f'<p xmlns="{X}"><svg xmlns="{svg}"><text>A<tspan><title/></tspan>B</text></svg></p>')
        ev_em_keep = _inline_events(svg_empty_t, _EXCLUDE_METADATA, skip_titles=False)
        ev_em_skip = _inline_events(svg_empty_t, _EXCLUDE_METADATA, skip_titles=True)
        self.assertEqual(1, sum(1 for k, _ in ev_em_keep if k == 'space'))
        self.assertEqual(0, sum(1 for k, _ in ev_em_skip if k == 'space'))

        # L3619 CR #117, L3620 CR #118/#119, L3622 CR #120, L3807 CR #145: TOC validator & heading NS < XHTML_NS
        for bad_toc in (
            '<p><li><a href="one.xhtml">One</a><ol><li><a href="one.xhtml">Sub</a></li></ol></li></p>',
            '<h1><ol><li><a href="one.xhtml">One</a></li></ol></h1>',
            '<h1 xmlns="http://example.com">Fake</h1><ol><li><a href="one.xhtml">One</a></li></ol>',
            '<h1>T</h1><p><li><a href="one.xhtml">One</a><ol><li><a href="one.xhtml">Sub</a></li></ol></li></p>',
        ):
            nav = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">{bad_toc}</nav>')
            self.assertEqual("Built EPUB toc must use an ordered list.", _get_toc_list_error(nav))
        lt_ns_nav = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<h1 xmlns="http://example.com">Fake</h1><ol><li><a href="one.xhtml">One</a></li></ol></nav>')
        self.assertTrue(_repair_toc_list(lt_ns_nav))
        self.assertIsNone(_get_toc_list_error(lt_ns_nav))

    def test_svg_nested_html_title_preserved_and_title_rule_hardening(self):
        # F1 + N1: in text/html a nested <html> inside <svg> never suppresses <title>.
        from epub_readaloud import (
            _EXCLUDE_METADATA, _XHTML_EXCLUDE, _collect_ruby_element,
            _direct_pieces, _get_flow_segments, _get_loose_flow_root,
            _get_visible_label_text, _has_mixed_flow, _inline_events,
            _is_skipped_title, _visible_pieces, _visible_text, get_normalized_words,
        )
        from tests.test_epub_hidden_attribute import _load_bytes
        svg = 'http://www.w3.org/2000/svg'

        # 1. Direct table for _is_skipped_title. In XHTML the exclusion list decides instead.
        for tag, policy, skip_titles, in_svg, skipped in (
                (f'{{{X}}}title', _EXCLUDE_METADATA, False, False, True),
                (f'{{{X}}}title', _EXCLUDE_METADATA, False, True, False),
                (f'{{{X}}}title', _EXCLUDE_METADATA, True, True, True),
                (f'{{{svg}}}title', _EXCLUDE_METADATA, False, True, False),
                (f'{{{svg}}}title', _EXCLUDE_METADATA, True, True, True),
                (f'{{{X}}}div', _EXCLUDE_METADATA, True, False, False),
                (f'{{{X}}}title', _XHTML_EXCLUDE, False, False, False),
                (f'{{{X}}}title', _XHTML_EXCLUDE, True, True, True)):
            with self.subTest(tag=tag, skip_titles=skip_titles, in_svg=in_svg, xhtml=policy is _XHTML_EXCLUDE):
                self.assertIs(skipped, _is_skipped_title(
                    tag, policy, skip_titles=skip_titles, in_svg=in_svg))

        # 2. All 10 nested <svg><foreignObject><html><title> / <svg><html><title> shapes:
        # 3-way parity + unmocked CPU (and aligned where supported) export & validation.
        svg_html_cases = (
            ('in_body', True,
             f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject><html><title>FoHtmlTitle</title></html></foreignObject></svg><p>Body.</p></body></html>'),
            ('in_body_with_ns', True,
             f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject><html xmlns="{X}"><title>FoHtmlTitle</title></html></foreignObject></svg><p>Body.</p></body></html>'),
            ('before_body', True,
             f'<html xmlns="{X}"><svg xmlns="{svg}"><foreignObject><html><title>FoHtmlTitle</title></html></foreignObject></svg><body><p>Body.</p></body></html>'),
            ('after_body', True,
             f'<html xmlns="{X}"><body><p>Body.</p></body><svg xmlns="{svg}"><foreignObject><html><title>FoHtmlTitle</title></html></foreignObject></svg></html>'),
            ('bodyless', True,
             f'<html xmlns="{X}"><svg xmlns="{svg}"><foreignObject><html><title>FoHtmlTitle</title></html></foreignObject></svg></html>'),
            ('plus_p_in_body', False,
             f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject><html xmlns="{X}"><title>FoHtmlTitle</title><p>FoP.</p></html></foreignObject></svg><p>Body.</p></body></html>'),
            ('plus_p_before_body', False,
             f'<html xmlns="{X}"><svg xmlns="{svg}"><foreignObject><html xmlns="{X}"><title>FoHtmlTitle</title><p>FoP.</p></html></foreignObject></svg><body><p>Body.</p></body></html>'),
            ('with_text_in_body', True,
             f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject><html xmlns="{X}"><title>FoHtmlTitle</title>Text.</html></foreignObject></svg><p>Body.</p></body></html>'),
            ('direct_svg_html_in_body', True,
             f'<html xmlns="{X}"><body><svg xmlns="{svg}"><html><title>SvgHtmlTitle</title></html></svg><p>Body.</p></body></html>'),
            ('direct_svg_html_text_in_body', True,
             f'<html xmlns="{X}"><body><svg xmlns="{svg}"><html><title>SvgHtmlTitle</title><span>Hi</span></html></svg><p>Body.</p></body></html>'),
        )
        for name, check_aligned, doc in svg_html_cases:
            with self.subTest(svg_html_case=name):
                raw = make_epub('', media_type='text/html', raw_document=doc, toc_links=[('ch1.xhtml', 'Zq')])
                path = get_spine_documents(raw)[4][0]['path']
                ext_text = extract_epub_text('s.epub', archive_bytes=raw)
                chunks = [line for line in ext_text.splitlines() if line.strip()]
                script = chunks[1:] if chunks and chunks[0] == 'Zq' else chunks
                ext_w = get_normalized_words(' '.join(script))
                load_w = get_normalized_words(_load_bytes(raw))
                self.assertEqual(ext_w, load_w)
                mapped = get_export_book(raw)
                _, seg_t, _ = get_xhtml_segments(mapped, path, legacy_bodyless_root=True)
                self.assertEqual(ext_w, get_normalized_words(' '.join(s['text'] for s in seg_t)))
                if check_aligned:
                    _, seg_f, _ = get_xhtml_segments(mapped, path, legacy_bodyless_root=False)
                    self.assertEqual(ext_w, get_normalized_words(' '.join(s['text'] for s in seg_f)))
                for qwen in ((False, True) if check_aligned else (False,)):
                    built, _ = _build(raw, script, qwen=qwen)
                    validate_epub_readaloud(built)

        # 3. Head-nested <body> inside <head> still suppresses <title> inside <svg><foreignObject><html>.
        head_svg_html = (
            f'<html xmlns="{X}"><head><body><svg xmlns="{svg}"><foreignObject>'
            f'<html xmlns="{X}"><title>SkipMe</title></html></foreignObject></svg>'
            '<p>Spoken.</p></body></head></html>')
        raw_hsh = make_epub('', media_type='text/html', raw_document=head_svg_html, toc_links=[])
        path_hsh = get_spine_documents(raw_hsh)[4][0]['path']
        _, segs_hsh, _ = get_xhtml_segments(raw_hsh, path_hsh, legacy_bodyless_root=False)
        self.assertEqual(['spoken'], get_normalized_words(' '.join(s['text'] for s in segs_hsh)))

        # 4. Direct propagation of in_svg across walkers, ruby, mixed-flow, CDATA, label, and aligned E2E.
        nested_html_el = ET.fromstring(f'<html xmlns="{X}"><title>KeepInSvg</title>Hi.</html>')
        self.assertEqual('Hi.', _visible_text(nested_html_el, _EXCLUDE_METADATA, in_svg=False))
        self.assertEqual('KeepInSvgHi.', _visible_text(nested_html_el, _EXCLUDE_METADATA, in_svg=True))
        self.assertEqual('Hi.', ''.join(_visible_pieces(nested_html_el, _EXCLUDE_METADATA, in_svg=False)))
        self.assertEqual('KeepInSvgHi.', ''.join(_visible_pieces(nested_html_el, _EXCLUDE_METADATA, in_svg=True)))
        self.assertEqual('Hi.', _direct_pieces(nested_html_el, excluded_tags=_EXCLUDE_METADATA, in_svg=False))
        self.assertEqual('KeepInSvgHi.', _direct_pieces(nested_html_el, excluded_tags=_EXCLUDE_METADATA, in_svg=True))

        ruby_svg_html = ET.fromstring(
            f'<ruby xmlns="{X}"><svg xmlns="{svg}"><foreignObject>'
            f'<html xmlns="{X}"><title>RubySvgTitle</title></html>'
            '</foreignObject></svg>山</ruby>')
        self.assertEqual(
            'RubySvgTitle山',
            _collect_ruby_element(ruby_svg_html, _EXCLUDE_METADATA).get_spoken_text())
        self.assertEqual('RubySvgTitle山', _visible_text(ruby_svg_html, _EXCLUDE_METADATA))
        ruby_html_only = ET.fromstring(f'<ruby xmlns="{X}"><html xmlns="{X}"><title>Rt</title></html>山</ruby>')
        self.assertEqual('山', _collect_ruby_element(ruby_html_only, _EXCLUDE_METADATA, in_svg=False).get_spoken_text())
        self.assertEqual('Rt山', _collect_ruby_element(ruby_html_only, _EXCLUDE_METADATA, in_svg=True).get_spoken_text())
        p_ruby_html = ET.fromstring(f'<p xmlns="{X}"><ruby><html xmlns="{X}"><title>Rt</title></html>山</ruby></p>')
        self.assertEqual('山', _visible_text(p_ruby_html, _EXCLUDE_METADATA, in_svg=False))
        self.assertEqual('Rt山', _visible_text(p_ruby_html, _EXCLUDE_METADATA, in_svg=True))

        mixed_div = ET.fromstring(
            f'<div xmlns="{X}"><html xmlns="{X}"><title>KeepMix</title></html><p>P.</p></div>')
        self.assertFalse(_has_mixed_flow(mixed_div, _EXCLUDE_METADATA, in_svg=False))
        self.assertTrue(_has_mixed_flow(mixed_div, _EXCLUDE_METADATA, in_svg=True))
        proj_svg = _get_loose_flow_root(
            ET.fromstring(f'<html xmlns="{X}"><title>KeepRoot</title><p>P.</p></html>'),
            _EXCLUDE_METADATA, in_svg=True)
        self.assertEqual([f'{{{X}}}p', f'{{{X}}}p'], [c.tag for c in proj_svg])

        # Segment inside <svg><foreignObject><div id="d"> carries segment["in_svg"]=True into
        # _visible_text, _get_visible_label_text, and _sentence_rows_for_segment.
        svg_div_doc = (
            f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject>'
            f'<div id="d" xmlns="{X}"><html xmlns="{X}"><title>First sentence.</title></html>'
            '<ruby>Second<rt>reading</rt></ruby> sentence.</div>'
            '</foreignObject></svg><p>After.<![CDATA[x]]></p></body></html>')
        raw_sd = make_epub('', media_type='text/html', raw_document=svg_div_doc, toc_links=[])
        path_sd = get_spine_documents(raw_sd)[4][0]['path']
        _, segs_sd, _ = get_xhtml_segments(raw_sd, path_sd, legacy_bodyless_root=False)
        self.assertEqual(2, len(segs_sd))
        self.assertEqual('After.', segs_sd[1]['text'])
        self.assertTrue(segs_sd[0].get('in_svg'))
        self.assertIn('First sentence.', segs_sd[0]['text'])
        self.assertIn('First sentence.', _get_visible_label_text(segs_sd[0], 'text/html'))
        ev_in_svg = _inline_events(segs_sd[0]['element'], _EXCLUDE_METADATA, in_svg=True)
        self.assertIn('First sentence.', ''.join(v for k, v in ev_in_svg if k == 'text'))
        # Aligned E2E multi-sentence build. A page shows no title there, and main
        # reads it. So the export keeps the words in elements that a page shows.
        svg_div_e2e = (
            f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject>'
            f'<div id="d" xmlns="{X}"><html xmlns="{X}"><title>First sentence. Second sentence.</title></html>'
            ' Third sentence.</div>'
            '</foreignObject></svg><p>After.</p></body></html>')
        raw_sde = make_epub('', media_type='text/html', raw_document=svg_div_e2e, toc_links=[('ch1.xhtml', 'Zq')])
        chunks_sde = [line for line in extract_epub_text('s.epub', archive_bytes=raw_sde).splitlines() if line.strip()]
        script_sde = chunks_sde[1:] if chunks_sde and chunks_sde[0] == 'Zq' else chunks_sde
        for qwen in (False, True):
            built_sde, _ = _build(raw_sde, script_sde, qwen=qwen)
            validate_epub_readaloud(built_sde)
            if qwen:
                with zipfile.ZipFile(io.BytesIO(built_sde)) as archive:
                    ch1_out = archive.read('OEBPS/ch1.xhtml').decode('utf-8')
                self.assertIn('<span id="aa2-p-0001"><span>First sentence.</span></span>', ch1_out)
                self.assertIn('id="aa2-p-0003"', ch1_out)

        # 5. Phase-2 HF mutation kills (zero production changes):
        # L465 CR #10: tag == 'svg' (not >= 'svg' on tags like 'table').
        self.assertEqual('Hi.', _visible_text(ET.fromstring(
            f'<table xmlns="{X}"><title>No</title>Hi.</table>'), _EXCLUDE_METADATA))
        # L475, L675, L969: default in_svg=False when omitted.
        self.assertEqual('Hi.', ''.join(_visible_pieces(nested_html_el, _EXCLUDE_METADATA)))
        self.assertEqual('山', _collect_ruby_element(ruby_html_only, _EXCLUDE_METADATA).get_spoken_text())
        self.assertFalse(_has_mixed_flow(mixed_div, _EXCLUDE_METADATA))
        # L890: bodyless root <html> _emit defaults el_in_svg=False.
        bodyless_root = ET.fromstring(f'<html xmlns="{X}">Hi.</html>')
        segs_bl = _get_flow_segments(bodyless_root, bodyless_root, False, False, _EXCLUDE_METADATA)
        self.assertEqual(1, len(segs_bl))
        self.assertNotIn('in_svg', segs_bl[0])
        # L945: _process forwards in_svg across nested <html> children inside <svg>.
        doc_l945 = (
            f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject>'
            f'<html xmlns="{X}"><div><html xmlns="{X}"><title>DeepSvgTitle</title></html></div></html>'
            '</foreignObject></svg><p>Body.</p></body></html>')
        raw_l945 = make_epub('', media_type='text/html', raw_document=doc_l945, toc_links=[])
        _, segs_l945, _ = get_xhtml_segments(raw_l945, get_spine_documents(raw_l945)[4][0]['path'])
        self.assertEqual(['deepsvgtitle', 'body'], get_normalized_words(' '.join(s['text'] for s in segs_l945)))
        # L949: _process forwards in_svg to _has_direct_text on a non-span-wrapped block (<blockquote>).
        bq_root = ET.fromstring(
            f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject>'
            f'<blockquote xmlns="{X}"><html xmlns="{X}"><title>QuoteTitle</title></html><p>P.</p></blockquote>'
            '</foreignObject></svg></body></html>')
        segs_l949 = _get_flow_segments(bq_root, bq_root, True, False, _EXCLUDE_METADATA)
        self.assertEqual(1, len(segs_l949))
        self.assertEqual(f'{{{X}}}blockquote', segs_l949[0]['element'].tag)
        self.assertIn('QuoteTitle', segs_l949[0]['text'])
        # L955: _process forwards el_in_svg on _BLOCK without block descendants (container child <section>).
        sec_root = ET.fromstring(
            f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject>'
            f'<p xmlns="{X}"><section><html xmlns="{X}"><title>InContainer</title></html></section></p>'
            '</foreignObject></svg></body></html>')
        segs_l955 = _get_flow_segments(sec_root, sec_root, True, False, _EXCLUDE_METADATA)
        self.assertEqual(['InContainer'], [s['text'] for s in segs_l955])
        self.assertTrue(segs_l955[0].get('in_svg'))
        # L959: _process forwards in_svg when recursing through a block container with block descendants.
        doc_l959 = (
            f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject>'
            f'<div xmlns="{X}"><p><html xmlns="{X}"><title>InDivP</title></html></p></div>'
            '</foreignObject></svg></body></html>')
        raw_l959 = make_epub('', media_type='text/html', raw_document=doc_l959, toc_links=[])
        _, segs_l959, _ = get_xhtml_segments(raw_l959, get_spine_documents(raw_l959)[4][0]['path'])
        self.assertEqual(['indivp'], get_normalized_words(' '.join(s['text'] for s in segs_l959)))
        # L1193 & L1201: get_xhtml_segments propagates in_svg through <foreignObject> to _has_mixed_flow.
        doc_l1193 = (
            f'<html xmlns="{X}"><body><svg xmlns="{svg}"><foreignObject>'
            f'<div xmlns="{X}"><html xmlns="{X}"><title>MixSvgTitle</title></html><p>P.</p></div>'
            '</foreignObject></svg></body></html>')
        raw_l1193 = make_epub('', media_type='text/html', raw_document=doc_l1193, toc_links=[])
        root_l1193, segs_l1193, _ = get_xhtml_segments(raw_l1193, get_spine_documents(raw_l1193)[4][0]['path'])
        div_l1193 = root_l1193.find(f'.//{{{X}}}div')
        self.assertEqual([f'{{{X}}}p', f'{{{X}}}p'], [c.tag for c in div_l1193])
        self.assertEqual(['mixsvgtitle', 'p'], get_normalized_words(' '.join(s['text'] for s in segs_l1193)))

    def test_readalong_edge_round4_unicode_toc_href_and_h37(self):
        """Preserve live Unicode-only TOC hrefs (U+00A0/U+2003) while refusing ASCII-blank hrefs (F1 & H37)."""
        from urllib.parse import quote
        from epub_package import EpubResourceResolver, split_epub_navigation_href
        from epub_readaloud import (
            _get_toc_href_target, _get_toc_list_error, _prepare_fallback_toc_list,
            _repair_leaf_toc_spans, _repair_recovered_nav_links, _repair_toc_list,
            _resolve_uri_path, get_toc_navigation,
        )
        from routers.script import extract_epub_text
        from tests.test_epub_readaloud_title_prefix import _chapter, _make_epub

        X = 'http://www.w3.org/1999/xhtml'
        ops = 'http://www.idpf.org/2007/ops'

        # 1. Helper contract: empty/missing/ASCII-whitespace -> ''; Unicode whitespace & raw spaces preserved.
        for attrs in ({}, {'href': ''}, {'href': '   '}, {'href': '\t\n\f\r '}):
            self.assertEqual('', _get_toc_href_target(ET.Element('a', attrs)))
        self.assertEqual('\u00a0', _get_toc_href_target(ET.Element('a', {'href': '\u00a0'})))
        self.assertEqual('\u2003', _get_toc_href_target(ET.Element('a', {'href': '\u2003'})))
        self.assertEqual(' one.xhtml ', _get_toc_href_target(ET.Element('a', {'href': ' one.xhtml '})))

        # 2. Full E2E CPU & aligned export for literal/percent-encoded U+00A0, U+2003, and ordinary targets
        #    across ordered (<ol>) and list-free TOCs, asserting exact exported href and resolved path.
        for member in ('\u00a0', '\u2003', 'two.xhtml'):
            for style in ('literal', 'percent'):
                for nav_structure in ('ol', 'list_free'):
                    href = member if style == 'literal' else quote(member)
                    raw = _make_epub(
                        {'one.xhtml': _chapter('<p>Opening.</p>'), member: _chapter('<p>Second scene.</p>')},
                        [('one.xhtml', 'First'), (href, 'Second')],
                    )
                    if nav_structure == 'list_free':
                        buf = io.BytesIO()
                        with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(buf, 'w') as dst:
                            for info in src.infolist():
                                content = src.read(info)
                                if info.filename == 'OEBPS/nav.xhtml':
                                    for tag in (b'<ol>', b'<li>', b'</li>', b'</ol>'):
                                        content = content.replace(tag, b'')
                                dst.writestr(info, content)
                        raw = buf.getvalue()
                    script = extract_epub_text('synthetic.epub', archive_bytes=raw)
                    for qwen in (False, True):
                        with self.subTest(member=repr(member), style=style, nav=nav_structure, qwen=qwen):
                            built, _ = _build(raw, script.split('\n\n'), qwen=qwen)
                            summary = validate_epub_readaloud(built)
                            self.assertEqual(2, summary['toc_links'])
                            self.assertEqual(2, summary['labelled_toc_entries'])
                            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                                toc = get_toc_navigation(ET.fromstring(archive.read('OEBPS/nav.xhtml')))
                            links = [(a.get('href'), ''.join(a.itertext())) for a in toc.findall('.//{*}a')]
                            self.assertEqual([('one.xhtml', 'First'), (href, 'Second')], links)
                            resolved = [
                                _resolve_uri_path(split_epub_navigation_href(link_href).path, 'OEBPS', 'nav href')
                                for link_href, _ in links
                            ]
                            self.assertEqual(['OEBPS/one.xhtml', f'OEBPS/{member}'], resolved)

        # 3. Validator & _get_toc_list_error controls: ASCII-blank -> empty href, padded -> Invalid URI, NBSP -> OK.
        valid_book = _make_epub(
            {'one.xhtml': _chapter('<p>Opening.</p>'), '\u00a0': _chapter('<p>Second scene.</p>')},
            [('one.xhtml', 'First'), ('\u00a0', 'Second')],
        )
        valid_built, _ = _build(valid_book, extract_epub_text('u.epub', archive_bytes=valid_book).split('\n\n'))
        with zipfile.ZipFile(io.BytesIO(valid_built)) as archive:
            good_nav = archive.read('OEBPS/nav.xhtml')
        for bad_href, expected_msg in (
            (b'   ', 'Built EPUB toc link has an empty href.'),
            (b'\t\n', 'Built EPUB toc link has an empty href.'),
            (b' one.xhtml ', 'Invalid URI in nav href'),
        ):
            tampered = _put_member(
                valid_built, 'OEBPS/nav.xhtml',
                good_nav.replace(b'href="one.xhtml"', b'href="' + bad_href + b'"'),
            )
            with self.assertRaises(ValueError) as ctx:
                validate_epub_readaloud(tampered)
            self.assertIn(expected_msg, str(ctx.exception))
        nbsp_list = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<ol><li><a href="\u00a0">Nbsp</a></li></ol></nav>')
        self.assertIsNone(_get_toc_list_error(nbsp_list))
        ascii_blank_list = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<ol><li><a href=" \t ">Blank</a></li></ol></nav>')
        self.assertEqual('Built EPUB toc link has an empty href.', _get_toc_list_error(ascii_blank_list))

        # 4. _repair_leaf_toc_spans: nested, previous, and upcoming live Unicode hrefs bind; ASCII-blank does not.
        leaf_nested = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<ol><li><span><a href="   ">B</a><a href="\u00a0">N</a></span></li></ol></nav>')
        _repair_leaf_toc_spans(leaf_nested)
        self.assertEqual(['\u00a0'], [a.get('href') for a in leaf_nested.findall(f'.//{{{X}}}a')])

        leaf_prev_next = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<ol><li><span>Before</span></li><li><a href="\u2003">Mid</a></li>'
            '<li><span>After</span></li></ol></nav>')
        _repair_leaf_toc_spans(leaf_prev_next)
        self.assertEqual(['\u2003', '\u2003', '\u2003'], [a.get('href') for a in leaf_prev_next.findall(f'.//{{{X}}}a')])

        # 5. _repair_toc_list call sites preserve literal U+00A0 while converting ASCII-blank hrefs to <span>.
        for snippet in (
            '<h2><a href="\u00a0">Head</a><a href="   ">Blank</a></h2><ul><li><a href="one.xhtml">One</a></li></ul>',
            '<div><a href="\u00a0">Direct</a><a href="   ">Blank</a></div><ul><li><a href="one.xhtml">One</a></li></ul>',
            '<ul><li><em><a href="\u00a0">Wrap</a></em></li><li><em><a href="   ">Blank</a></em></li></ul>',
            '<h1><a href="\u00a0">H1</a></h1><h2><a href="   ">H2</a></h2><ul><li><a href="one.xhtml">One</a></li></ul>',
        ):
            node = ET.fromstring(f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">{snippet}</nav>')
            self.assertTrue(_repair_toc_list(node, repair_leaf_spans=False))
            hrefs = [a.get('href') for a in node.findall(f'.//{{{X}}}a')]
            self.assertIn('\u00a0', hrefs)
            self.assertNotIn('   ', hrefs)
        empty_ol_nbsp = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<a href="\u00a0">Nbsp</a><ol id="drop-me"></ol></nav>')
        self.assertTrue(_repair_toc_list(empty_ol_nbsp))
        self.assertIsNone(empty_ol_nbsp.find(f'{{{X}}}ol'))
        self.assertEqual(['\u00a0'], [a.get('href') for a in empty_ol_nbsp.findall(f'.//{{{X}}}a')])

        # 6. _prepare_fallback_toc_list removes live U+00A0 links (not turned into <span>) and keeps ASCII-blank as <span>.
        fb_unicode = ET.fromstring(
            f'<nav xmlns="{X}" xmlns:epub="{ops}" epub:type="toc">'
            '<ol><li><a href="\u00a0">Live</a></li><li><a href="   ">Blank</a></li></ol></nav>')
        _prepare_fallback_toc_list(fb_unicode)
        self.assertEqual(['Blank'], [sp.text for sp in fb_unicode.findall(f'.//{{{X}}}span')])

        # 7. _repair_recovered_nav_links direct H37 witness: ASCII-blank href in list-free TOC becomes <span>
        #    (raw truthiness mutant raises Invalid URI), while literal U+00A0 stays a live <a>.
        nav_xml = (
            f'<?xml version="1.0" encoding="UTF-8"?>'
            f'<html xmlns="{X}" xmlns:epub="{ops}"><body>'
            '<nav epub:type="toc"><a href="   ">Blank</a><a href="\u00a0">Nbsp</a>'
            '<a href="one.xhtml">One</a></nav></body></html>'
        ).encode('utf-8')
        retained = {'OEBPS/nav.xhtml', 'OEBPS/one.xhtml', 'OEBPS/\u00a0'}
        resolver = EpubResourceResolver(retained, {})
        repaired_bytes = _repair_recovered_nav_links(
            nav_xml, 'OEBPS/nav.xhtml', resolver, retained_names=retained, fallback_chapters=())
        repaired_toc = get_toc_navigation(ET.fromstring(repaired_bytes))
        self.assertEqual(['Blank'], [sp.text for sp in repaired_toc.findall(f'.//{{{X}}}span')])
        self.assertEqual(['\u00a0', 'one.xhtml'], [a.get('href') for a in repaired_toc.findall(f'.//{{{X}}}a')])
