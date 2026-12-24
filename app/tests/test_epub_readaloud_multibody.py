"""#2402: read-aloud segments every visible body and the flow beside it.

Read-aloud used to start at the first visible ``<body>``. A well-formed XHTML
document may carry another body, or flow elements before/after the first one;
extraction narrates them, so the read-aloud walk starts at the document root
instead, in document order. Metadata, hidden subtrees, scripts and styles
stay omitted, and a malformed XML document is still refused.

Synthetic CPU-only fixtures.
"""
import io
import re
import unittest
import zipfile
import xml.etree.ElementTree as ET

from epub_readaloud import (
    SMIL_NS,
    build_epub_readaloud,
    get_xhtml_segments,
    validate_epub_readaloud,
)
from routers.script import extract_epub_text
from tests.test_support import keep_html5_helper


setUpModule = keep_html5_helper  # hundreds of books
XHTML_NS = 'http://www.w3.org/1999/xhtml'
MULTI_BODY_IDS = ['flow-before', 'first-p', 'flow-between', 'second-p', 'flow-after']
MULTI_BODY_TEXTS = ['FLOW BEFORE', 'FIRST BODY', 'FLOW BETWEEN', 'SECOND BODY', 'FLOW AFTER']

MULTI_BODY_DOCUMENT = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    f'<html xmlns="{XHTML_NS}">'
    '<head><title>Document title</title><style id="head-style">'
    '.hidden-by-style { color: red; }</style></head>'
    '<p id="flow-before">FLOW BEFORE</p>'
    '<body id="first-body"><p id="first-p">FIRST BODY</p></body>'
    '<p id="flow-between">FLOW BETWEEN</p>'
    '<body id="second-body"><p id="second-p">SECOND BODY</p></body>'
    '<p id="flow-after">FLOW AFTER</p>'
    '<script id="script-block">SHOULD NOT NARRATE</script>'
    '<style id="style-block">.also-not { color: blue; }</style>'
    '</html>'
)


def _make_epub(document, *, media_type='application/xhtml+xml', toc_label='FLOW BEFORE'):
    """Build a minimal synthetic EPUB 3 with one spine document."""
    if isinstance(document, str):
        document = document.encode('utf-8')
    links = (f'<li><a href="ch1.xhtml">{toc_label}</a></li>' if toc_label is not None
             else '')
    nav_document = (
        '<?xml version="1.0" encoding="utf-8"?>'
        f'<html xmlns="{XHTML_NS}" xmlns:epub="http://www.idpf.org/2007/ops">'
        '<head><title>Nav</title></head><body><nav epub:type="toc">'
        f'<ol>{links}</ol></nav></body></html>'
    )
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
        'unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">urn:test:2402</dc:identifier>'
        '<dc:title>Synthetic</dc:title><dc:language>en</dc:language></metadata>'
        '<manifest>'
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" '
        'properties="nav"/>'
        f'<item id="c1" href="ch1.xhtml" media-type="{media_type}"/>'
        '</manifest><spine><itemref idref="c1"/></spine></package>'
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('mimetype', 'application/epub+zip',
                         compress_type=zipfile.ZIP_STORED)
        archive.writestr(
            'META-INF/container.xml',
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        archive.writestr('OEBPS/content.opf', opf)
        archive.writestr('OEBPS/nav.xhtml', nav_document)
        archive.writestr('OEBPS/ch1.xhtml', document)
    return buffer.getvalue()


def _script_entries(texts, rate=24000):
    entries = []
    frame = 0
    for index, text in enumerate(texts):
        words = re.findall(r"[\w']+", text)
        length = int((len(words) * 0.25 + 0.05) * rate)
        entries.append({'index': index, 'prepared_text': text,
                        'start_frame': frame, 'end_frame': frame + length,
                        'sample_rate': rate})
        frame += length + rate // 10
    return entries


def _aligned_rows(texts):
    rows = []
    for text in texts:
        words = re.findall(r"[\w']+", text)
        rows.append({'tokens': [
            {'text': word, 'start_time': index * 0.25,
             'end_time': (index + 1) * 0.25}
            for index, word in enumerate(words)]})
    return rows


def _build(raw, *, qwen):
    texts = MULTI_BODY_TEXTS
    result, _report = build_epub_readaloud(
        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
        audio_filename='audiobook.mp3', script_entries=_script_entries(texts),
        aligned_rows=_aligned_rows(texts) if qwen else None)
    validate_epub_readaloud(result)
    return result


class MultiBodySegmentationTests(unittest.TestCase):
    def test_visible_flow_and_every_visible_body_are_segmented_in_order(self):
        raw = _make_epub(MULTI_BODY_DOCUMENT)
        root, segments, full_text = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')

        self.assertEqual(MULTI_BODY_TEXTS, [segment['text'] for segment in segments])
        self.assertEqual(MULTI_BODY_IDS, [segment['fragment'] for segment in segments])
        self.assertEqual('\n'.join(MULTI_BODY_TEXTS), full_text)
        # The segment element is the visible block, in document order. Both
        # bodies and the flow paragraphs stay in the returned tree.
        self.assertEqual([f'{{{XHTML_NS}}}p'] * 5,
                         [segment['element'].tag for segment in segments])
        self.assertEqual(2, sum(element.tag == f'{{{XHTML_NS}}}body'
                                for element in root.iter()))
        self.assertEqual((3, 1, 1), (
            sum(element.tag == f'{{{XHTML_NS}}}p' and element.get('id') in
                ('flow-before', 'flow-between', 'flow-after') for element in root.iter()),
            sum(element.get('id') == 'first-p' for element in root.iter()),
            sum(element.get('id') == 'second-p' for element in root.iter())))

    def test_extraction_and_segments_agree_on_every_visible_body(self):
        raw = _make_epub(MULTI_BODY_DOCUMENT)
        extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
        self.assertEqual('\n\n'.join(MULTI_BODY_TEXTS), extracted)
        _root, segments, _full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        self.assertEqual(extracted.split('\n\n'),
                         [segment['text'] for segment in segments])

    def test_hidden_body_between_visible_bodies_is_never_segmented(self):
        document = (
            '<?xml version="1.0"?>'
            f'<html xmlns="{XHTML_NS}"><head><title>T</title></head>'
            '<p id="before">BEFORE</p>'
            '<body id="one"><p id="one-p">ONE</p><p hidden="" id="hidden-p">'
            'HIDDEN P</p></body>'
            '<body hidden="" id="hidden-body"><p>HIDDEN BODY</p></body>'
            '<p id="between">BETWEEN</p>'
            '<body id="two"><p id="two-p">TWO</p><div hidden="">'
            '<p>HIDDEN DIV</p></div></body>'
            '<p id="after">AFTER</p></html>'
        )
        raw = _make_epub(document)
        _root, segments, _full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        self.assertEqual(['BEFORE', 'ONE', 'BETWEEN', 'TWO', 'AFTER'],
                         [segment['text'] for segment in segments])
        self.assertEqual(['before', 'one-p', 'between', 'two-p', 'after'],
                         [segment['fragment'] for segment in segments])

    def test_single_body_document_text_and_anchors_are_unchanged(self):
        document = (
            '<?xml version="1.0"?>'
            f'<html xmlns="{XHTML_NS}"><head><title>T</title></head><body>'
            '<h1>Chapter</h1><p id="p1">One <em>two</em> three.</p>'
            '<div id="d1"><p id="p2">Nested.</p></div></body></html>'
        )
        raw = _make_epub(document)
        _root, segments, full_text = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        self.assertEqual(['Chapter', 'One two three.', 'Nested.'],
                         [segment['text'] for segment in segments])
        self.assertEqual([None, 'p1', 'p2'],
                         [segment['fragment'] for segment in segments])
        self.assertEqual('Chapter\nOne two three.\nNested.', full_text)

    def test_export_references_both_bodies_and_the_flow_around_them(self):
        raw = _make_epub(MULTI_BODY_DOCUMENT)
        for qwen in (False, True):
            with self.subTest(mode='qwen' if qwen else 'chunk-timed'):
                result = _build(raw, qwen=qwen)
                with zipfile.ZipFile(io.BytesIO(result)) as archive:
                    smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
                    xhtml = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
                fragments = [par.find(f'{{{SMIL_NS}}}text').get('src').split('#', 1)[1]
                             for par in smil.iter(f'{{{SMIL_NS}}}par')]
                self.assertEqual(MULTI_BODY_IDS, fragments)
                output_ids = {element.get('id') for element in xhtml.iter()
                              if element.get('id')}
                self.assertTrue(set(MULTI_BODY_IDS) <= output_ids)
                # The source structure is preserved: both bodies and the
                # non-narrated script/style/head content remain in place.
                self.assertEqual(2, sum(element.tag == f'{{{XHTML_NS}}}body'
                                        for element in xhtml.iter()))
                self.assertNotIn('script-block', fragments)
                self.assertNotIn('style-block', fragments)
                self.assertNotIn('head-style', fragments)
                self.assertIsNotNone(xhtml.find(f'.//{{{XHTML_NS}}}title'))

    def test_a_chunk_across_bodies_refuses_rather_than_wrapping_html(self):
        # A chunk that runs from one body into the next has no single valid
        # container for chunk-timed mode's one highlight wrapper. Refuse
        # loudly instead of wrapping <html> or dropping one body; Qwen mode
        # times each segment separately and still builds.
        raw = _make_epub(MULTI_BODY_DOCUMENT)
        text = ' '.join(MULTI_BODY_TEXTS)
        entries = _script_entries([text])
        with self.assertRaisesRegex(
                ValueError,
                r'One script chunk spans multiple spine segments.*'
                r'cannot be grouped under one wrapper'):
            build_epub_readaloud(
                retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                audio_filename='audiobook.mp3', script_entries=entries)
        result, _report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=entries,
            aligned_rows=_aligned_rows([text]))
        validate_epub_readaloud(result)

    def test_head_script_and_style_text_are_never_narrated(self):
        raw = _make_epub(MULTI_BODY_DOCUMENT)
        _root, segments, _full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        texts = [segment['text'] for segment in segments]
        self.assertNotIn('Document title', texts)
        self.assertNotIn('SHOULD NOT NARRATE', texts)
        for text in texts:
            self.assertNotIn('color', text)

    def test_nested_head_metadata_and_ornaments_keep_the_spoken_anchor(self):
        from generate_script import split_into_chunks

        title = '<title>Rail Notes</title>'
        body = '<body><p id="one">Rail arrives.</p></body>'
        cases = (
            ('wrapped-head', f'<div><head>{title}</head>{body}</div>'),
            ('inline-head', f'<body><p id="one">Rail <head>{title}</head>arrives.</p></body>'),
            ('ornament', f'<head>{title}{body}</head><p id="ornament">…</p>'),
        )
        for name, markup in cases:
            document = f'<html xmlns="{XHTML_NS}">{markup}</html>'
            raw = _make_epub(document, toc_label='Rail arrives.')
            extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
            chunks = split_into_chunks(extracted)
            for qwen, clip_end in ((False, '00:00:00.550'), (True, '00:00:00.500')):
                with self.subTest(case=name, qwen=qwen):
                    result, _report = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                        audio_filename='audiobook.mp3', script_entries=_script_entries(chunks),
                        aligned_rows=_aligned_rows(chunks) if qwen else None)
                    validate_epub_readaloud(result)
                    with zipfile.ZipFile(io.BytesIO(result)) as archive:
                        smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
                        xhtml = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
                    clips = [(par.find(f'{{{SMIL_NS}}}text').get('src'),
                              par.find(f'{{{SMIL_NS}}}audio').get('clipBegin'),
                              par.find(f'{{{SMIL_NS}}}audio').get('clipEnd'))
                             for par in smil.iter(f'{{{SMIL_NS}}}par')]
                    self.assertEqual([('ch1.xhtml#one', '00:00:00.000', clip_end)], clips)
                    self.assertEqual(ET.tostring(ET.fromstring(document)), ET.tostring(xhtml))

    def test_foreign_head_text_is_narrated_and_retained(self):
        from generate_script import split_into_chunks

        foreign = '<f:head xmlns:f="urn:fiction">rises</f:head>'
        raw = _make_epub(
            f'<html xmlns="{XHTML_NS}"><body>'
            f'<p id="one">Creek {foreign} now. Rail arrives.</p></body></html>',
            toc_label='Creek rises now.')
        extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
        self.assertEqual('Creek rises now. Rail arrives.', extracted)
        chunks = split_into_chunks(extracted)
        _root, segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        self.assertEqual(extracted, full)
        self.assertEqual(['one'], [segment['fragment'] for segment in segments])
        for qwen, expected in (
                (False, [('00:00:00.000', '00:00:01.300')]),
                (True, [('00:00:00.000', '00:00:00.750'),
                        ('00:00:00.750', '00:00:01.250')])):
            with self.subTest(qwen=qwen):
                result, _report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                    audio_filename='audiobook.mp3', script_entries=_script_entries(chunks),
                    aligned_rows=_aligned_rows(chunks) if qwen else None)
                validate_epub_readaloud(result)
                with zipfile.ZipFile(io.BytesIO(result)) as archive:
                    smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
                    xhtml = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
                self.assertEqual(expected, [(audio.get('clipBegin'), audio.get('clipEnd'))
                                            for audio in smil.iter(f'{{{SMIL_NS}}}audio')])
                self.assertEqual(['rises'],
                                 [el.text for el in xhtml.iter('{urn:fiction}head')])
                self.assertEqual(extracted, ''.join(xhtml.itertext()))

    def test_bodyless_loose_flow_and_head_nested_body_keep_legacy_export(self):
        for markup, text, anchor_tag in (
                ('<head/><p>Alpha.</p> Bare tail', 'Alpha. Bare tail', 'html'),
                ('<head/><p>Alpha.</p><span>Inline flow</span><p>Omega.</p>',
                 'Alpha. Inline flow Omega.', 'html'),
                ('<head><title>Metadata</title><body><p>HEAD BODY</p></body></head>',
                 'HEAD BODY', 'p'),
                ('<head><title>Metadata</title><div><body><p>HEAD BODY</p></body></div></head>',
                 'HEAD BODY', 'p')):
            raw = _make_epub(f'<html xmlns="{XHTML_NS}">{markup}</html>', toc_label=text)
            with self.subTest(anchor=anchor_tag, text=text):
                _root, segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(text, full)
                self.assertEqual([f'{{{XHTML_NS}}}{anchor_tag}'],
                                 [segment['element'].tag for segment in segments])
                # Qwen requires sentence anchors finer than a legacy root
                # fragment containing blocks.
                for qwen in ((False,) if anchor_tag == 'html' else (False, True)):
                    with self.subTest(qwen=qwen):
                        result, _report = build_epub_readaloud(
                            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                            audio_filename='audiobook.mp3', script_entries=_script_entries([text]),
                            aligned_rows=_aligned_rows([text]) if qwen else None)
                        validate_epub_readaloud(result)

    def test_bodyless_title_is_spoken_only_with_a_matching_navigation_label(self):
        prefix = f'<html xmlns="{XHTML_NS}"><head><title>Chapter One</title></head>'
        for loose, expected in (('', 'Alpha.'), (' Bare tail', 'Alpha. Bare tail')):
            doc = f'{prefix}<p>Alpha.</p>{loose}</html>'
            raw = _make_epub(doc, toc_label='Chapter One')
            with self.subTest(loose=bool(loose)):
                _root, segments, text = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual([expected], [segment['text'] for segment in segments])
                self.assertEqual(expected, text)
        for media, head, title in (
                ('application/xhtml+xml', 'head', 'title'),
                ('text/html', 'head', 'title'), ('text/html', 'HEAD', 'title'),
                ('text/html', 'Head', 'title'), ('text/html', 'HEAD', 'TITLE'),
                ('text/html', 'head', 'TITLE'), ('text/html', 'Head', 'Title')):
            with self.subTest(media=media, head=head, title=title):
                doc = (f'<html xmlns="{XHTML_NS}"><{head}><{title}>Chapter One</{title}></{head}>'
                       '<p>Alpha.</p> Bare tail</html>')
                self._check_bodyless_title(doc, media)
        for media in ('application/xhtml+xml', 'text/html'):
            with self.subTest(media=media, title='with a tag inside'):
                self._check_bodyless_title(
                    f'<html xmlns="{XHTML_NS}"><head><title>Chapter <b>One</b></title></head>'
                    '<p>Alpha.</p> Bare tail</html>', media)

        for media, metadata in (
                ('application/xhtml+xml', '<HEAD><title>Chapter One</title></HEAD>'),
                ('application/xhtml+xml', '<head><TITLE>Chapter One</TITLE></head>')):
            with self.subTest(media=media, metadata=metadata):
                doc = f'<html xmlns="{XHTML_NS}">{metadata}<p>Alpha.</p> Bare tail</html>'
                raw = _make_epub(doc, media_type=media, toc_label='Chapter One')
                with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization'):
                    build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries(['Chapter One Alpha. Bare tail']))

        # HTML has no namespaces, so this is the title of the page.
        self._check_bodyless_title(
            f'<html xmlns="{XHTML_NS}"><head><TITLE xmlns="urn:other">Chapter One</TITLE></head>'
            '<p>Alpha.</p> Bare tail</html>', 'text/html')

    def test_bodyless_title_in_a_later_visible_head(self):
        # #3313: a malformed chapter can hold its title in a second head.
        head = '<head><title>Chapter One</title></head>'
        for media, heads in (
                ('text/html', '<HEAD></HEAD>' + head),
                ('text/html', '<head></head>' + head),
                ('text/html', '<head><title hidden="">Other</title></head>' + head),
                ('text/html', '<head aria-hidden="true"><title>Other</title></head>' + head),
                ('application/xhtml+xml', '<head></head>' + head),
                ('application/xhtml+xml', '<head hidden=""><title>Other</title></head>' + head),
                # The first visible title wins.
                ('text/html', head + '<head><title>Other</title></head>'),
                ('application/xhtml+xml', head + '<head><title>Other</title></head>')):
            with self.subTest(media=media, heads=heads):
                doc = f'<html xmlns="{XHTML_NS}">{heads}<p>Alpha.</p> Bare tail</html>'
                raw = _make_epub(doc, media_type=media, toc_label='Chapter One')
                self.assertEqual('Chapter One Alpha. Bare tail',
                                 ' '.join(extract_epub_text('test.epub', archive_bytes=raw).split()))
                segment, = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[1]
                self.assertEqual('Chapter One', segment.get('bodyless_title'))
                self._check_bodyless_title(doc, media)

    def _check_bodyless_title(self, doc, media):
        raw = _make_epub(doc, media_type=media, toc_label='Chapter One')
        for texts, clip_begin in (
                (['Chapter One Alpha. Bare tail'], '00:00:00.000'),
                (['Chapter One Alpha.', 'Bare tail'], '00:00:00.000'),
                (['Chapter One', 'Alpha. Bare tail'], '00:00:00.650')):
            with self.subTest(texts=texts):
                entries = _script_entries(texts)
                exported, _report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                    audio_filename='audiobook.mp3', script_entries=entries)
                validate_epub_readaloud(exported)
                with zipfile.ZipFile(io.BytesIO(exported)) as archive:
                    smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
                # An HTML page always has a body, so its paragraph and its tail can have a clip each.
                clips = smil.findall(f'.//{{{SMIL_NS}}}audio')
                self.assertLessEqual(len(clips), 1 if media == 'application/xhtml+xml' else len(texts))
                self.assertEqual(clip_begin, clips[0].get('clipBegin'))
                duration_ms = entries[-1]['end_frame'] // 24
                self.assertEqual(f'00:00:{duration_ms // 1000:02d}.{duration_ms % 1000:03d}',
                                 clips[-1].get('clipEnd'))
        unconfirmed = _make_epub(doc, media_type=media, toc_label='Different title')
        for source, texts in (
                (unconfirmed, ['Chapter One Alpha.', 'Bare tail']),
                (raw, ['Chapter One Alpha. Bare tail EXTRA']),
                (raw, ['Chapter One Alpha.', 'Bare tail EXTRA']),
                (raw, ['Chapter One Alpha.'])):
            with self.subTest(texts=texts):
                with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization' + (
                        '|continues from one EPUB file into the next' if media == 'text/html' else '')):
                    build_epub_readaloud(
                        retained_epub_bytes=source, audio_bytes=b'\xff\xfbmp3',
                        audio_filename='audiobook.mp3', script_entries=_script_entries(texts))

    def test_bodyless_block_chapter_keeps_chunk_timed_root_and_qwen_paragraphs(self):
        doc = (f'<html xmlns="{XHTML_NS}"><head><title>Chapter One</title></head>'
               '<p id="first">Alpha.</p><p id="second">Bare tail.</p></html>')
        raw = _make_epub(doc, toc_label='Chapter One')
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                texts = ['Alpha.', 'Bare tail.'] if qwen else ['Chapter One Alpha. Bare tail.']
                output, _report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                    audio_filename='audiobook.mp3', script_entries=_script_entries(texts),
                    aligned_rows=_aligned_rows(texts) if qwen else None)
                validate_epub_readaloud(output)
                with zipfile.ZipFile(io.BytesIO(output)) as archive:
                    xhtml = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
                    smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
                targets = [item.get('src').split('#', 1)[1]
                           for item in smil.findall(f'.//{{{SMIL_NS}}}text')]
                if qwen:
                    self.assertEqual(2, len(targets))
                    for paragraph, target in zip(xhtml.findall(f'{{{XHTML_NS}}}p'), targets):
                        self.assertTrue(any(node.get('id') == target for node in paragraph.iter()))
                else:
                    self.assertEqual([xhtml.get('id')], targets)
                self.assertEqual('Chapter One', xhtml.findtext(
                    f'{{{XHTML_NS}}}head/{{{XHTML_NS}}}title'))

    def test_bodyless_title_does_not_join_for_qwen(self):
        doc = (f'<html xmlns="{XHTML_NS}"><head><title>Chapter One</title></head>'
               '<span>First sentence here.</span> Then a second sentence follows.</html>')
        raw = _make_epub(doc, toc_label='Chapter One')
        texts = ['Chapter One First sentence here. Then a second sentence follows.']
        with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization'):
            build_epub_readaloud(
                retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                audio_filename='audiobook.mp3', script_entries=_script_entries(texts),
                aligned_rows=_aligned_rows(texts))

    def test_bodyless_title_must_be_visible(self):
        for head in ('<head hidden=""><title>Chapter One</title></head>',
                     '<head><title hidden="">Chapter One</title></head>'):
            with self.subTest(head=head):
                doc = f'<html xmlns="{XHTML_NS}">{head}<p>Alpha.</p> Bare tail</html>'
                raw = _make_epub(doc, toc_label='Chapter One')
                _root, segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual('Alpha. Bare tail', full)
                segment, = segments
                self.assertNotIn('bodyless_title', segment)
                with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization'):
                    build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries(['Chapter One Alpha. Bare tail']))

    def test_body_inside_script_or_style_does_not_suppress_visible_flow(self):
        for excluded in ('script', 'style'):
            with self.subTest(excluded=excluded):
                doc = (f'<html xmlns="{XHTML_NS}"><head/><{excluded}>'
                       f'<body><p>Excluded text.</p></body></{excluded}>'
                       '<p>Flow.</p></html>')
                raw = _make_epub(doc, toc_label='Flow.')
                _root, segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(['Flow.'], [segment['text'] for segment in segments])
                self.assertEqual('Flow.', full)
                output, _report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                    audio_filename='audiobook.mp3', script_entries=_script_entries(['Flow.']))
                validate_epub_readaloud(output)

    def test_head_root_uses_visible_body_and_skips_script_bodies(self):
        for middle in (
                '<body><p>Flow.</p></body>',
                '<script><body><p>Script text.</p></body></script><body><p>Flow.</p></body>'):
            raw = _make_epub(f'<head xmlns="{XHTML_NS}">{middle}</head>', toc_label='Flow.')
            with self.subTest(middle=middle):
                _root, segments, text = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(['Flow.'], [segment['text'] for segment in segments])
                self.assertEqual('Flow.', text)
                for qwen in (False, True):
                    output, _report = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
                        audio_filename='audiobook.mp3', script_entries=_script_entries(['Flow.']),
                        aligned_rows=_aligned_rows(['Flow.']) if qwen else None)
                    validate_epub_readaloud(output)

    def test_the_root_walk_skips_a_hidden_body_in_both_media_types(self):
        document = (
            '<?xml version="1.0"?>'
            f'<html xmlns="{XHTML_NS}"><head><title>T</title></head>'
            '<p>BEFORE</p><body hidden=""><p>HIDDEN BODY</p></body>'
            '<body><p>VISIBLE BODY</p></body><p>AFTER</p></html>'
        )
        for media_type in ('application/xhtml+xml', 'text/html'):
            with self.subTest(media_type=media_type):
                raw = _make_epub(document, media_type=media_type)
                _root, segments, _full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(['BEFORE', 'VISIBLE BODY', 'AFTER'],
                                 [segment['text'] for segment in segments])

    def test_declared_encoding_still_decodes_every_body(self):
        document = (
            '<?xml version="1.0" encoding="iso-8859-1"?>'
            f'<html xmlns="{XHTML_NS}"><head><title>T</title></head>'
            '<p>café before</p><body><p>première</p></body>'
            '<body><p>deuxième</p></body><p>déjà after</p></html>'
        )
        raw = _make_epub(document.encode('iso-8859-1'), toc_label=None)
        _root, segments, _full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        self.assertEqual(['café before', 'première', 'deuxième', 'déjà after'],
                         [segment['text'] for segment in segments])

    def test_malformed_multibody_document_is_still_refused(self):
        document = (
            f'<html xmlns="{XHTML_NS}"><head></head>'
            '<body><p>FIRST BODY</body><body><p>SECOND BODY</p></body></html>'
        )
        raw = _make_epub(document, toc_label=None)
        with self.assertRaisesRegex(ValueError, r'Spine document is malformed'):
            get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')


if __name__ == '__main__':
    unittest.main()
