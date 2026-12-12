"""#2554: a spine member with a blank or missing ``media-type`` in read-along export.

Import (``extract_epub_text``) and alignment (``load_epub``) treat a blank,
whitespace-only or missing manifest ``media-type`` as "not an (X)HTML
declaration" and skip the member (#2528). Read-along export refused the whole
book instead, so a book that imported could not be synchronized. Export now
skips the member through the same ``is_html_document`` decision, omits it from the generated package, and names it in ``skipped_spine_items``. It never reads
the member's text: narration that includes that text still refuses.

Synthetic CPU-only fixtures.
"""
import io
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

import alexandria_alignment as alignment
from epub_package import EpubMissingSpineResourceError
from epub_readaloud import SMIL_NS, build_epub_readaloud, validate_epub_readaloud
from routers.script import extract_epub_text


XHTML_NS = 'http://www.w3.org/1999/xhtml'
OPF_NS = 'http://www.idpf.org/2007/opf'
XHTML = 'media-type="application/xhtml+xml"'
BLANK_DECLARATIONS = {
    'empty': 'media-type=""',
    'missing': '',
    'spaces': 'media-type="   "',
    'tab_newline': 'media-type="&#9;&#10; "',
}
# Text that lives only in the blank-typed member. No reader may narrate it.
BLANK_MEMBER = '<html><body><p>Hidden appendix words.</p></body></html>'


def _chapter(body, title='Doc'):
    return (f'<?xml version="1.0" encoding="UTF-8"?><html xmlns="{XHTML_NS}"><head>'
            f'<title>{title}</title></head><body>{body}</body></html>')


CHAPTER_A = _chapter('<h1>Chapter A</h1><p>Alpha walks home.</p>')
CHAPTER_C = _chapter('<h1>Chapter C</h1><p>Gamma ends here.</p>')


def _make_epub(items, spine, links, members, *, nav=True, container_metadata=''):
    """EPUB 3 from ``items`` [(id, href, media-type attribute text)] and ``spine`` ids."""
    manifest = ('<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" '
                'properties="nav"/>') if nav else ''
    manifest += ''.join(f'<item id="{item_id}" href="{href}" {declaration}/>'
                        for item_id, href, declaration in items)
    itemrefs = ''.join(f'<itemref idref="{item_id}"/>' for item_id in spine)
    nav_links = ''.join(f'<li><a href="{href}">{label}</a></li>' for href, label in links)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('mimetype', 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        archive.writestr(
            'META-INF/container.xml',
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles>' + container_metadata + '</container>')
        archive.writestr(
            'OEBPS/content.opf',
            f'<?xml version="1.0" encoding="UTF-8"?><package xmlns="{OPF_NS}" version="3.0" '
            'unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="id">urn:test:2554</dc:identifier><dc:title>Synthetic</dc:title>'
            f'<dc:language>en</dc:language></metadata><manifest>{manifest}</manifest>'
            f'<spine>{itemrefs}</spine></package>')
        if nav:
            archive.writestr(
                'OEBPS/nav.xhtml',
                f'<?xml version="1.0"?><html xmlns="{XHTML_NS}" '
                'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title></head>'
                f'<body><nav epub:type="toc"><ol>{nav_links}</ol></nav></body></html>')
        for name, data in members.items():
            archive.writestr(f'OEBPS/{name}', data)
    return buffer.getvalue()


def _blank_first(declaration, chapter=CHAPTER_A, label='Chapter A'):
    return _make_epub([('b', 'b.html', declaration), ('a', 'a.xhtml', XHTML)], ['b', 'a'],
                      [('a.xhtml', label)], {'b.html': BLANK_MEMBER, 'a.xhtml': chapter})


def _blank_between(declaration):
    return _make_epub(
        [('a', 'a.xhtml', XHTML), ('b', 'b.html', declaration), ('c', 'c.xhtml', XHTML)],
        ['a', 'b', 'c'], [('a.xhtml', 'Chapter A'), ('c.xhtml', 'Chapter C')],
        {'a.xhtml': CHAPTER_A, 'b.html': BLANK_MEMBER, 'c.xhtml': CHAPTER_C})


def _script_entries(texts, rate=24000):
    entries, frame = [], 0
    for index, text in enumerate(texts):
        length = int((len(re.findall(r"[\w']+", text)) * 0.25 + 0.05) * rate)
        entries.append({'index': index, 'prepared_text': text, 'start_frame': frame,
                        'end_frame': frame + length, 'sample_rate': rate})
        frame += length + rate // 10
    return entries


def _aligned_rows(texts):
    return [{'tokens': [{'text': word, 'start_time': index * 0.25,
                         'end_time': (index + 1) * 0.25}
                        for index, word in enumerate(re.findall(r"[\w']+", text))]}
            for text in texts]


def _build(raw, texts, *, qwen=False):
    output, report = build_epub_readaloud(
        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3', audio_filename='audiobook.mp3',
        script_entries=_script_entries(texts),
        aligned_rows=_aligned_rows(texts) if qwen else None)
    validate_epub_readaloud(output)
    return output, report


def _imported_chunks(raw):
    """The import's text, split at paragraph breaks into one chunk per paragraph."""
    extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'book.epub'
        path.write_bytes(raw)
        loaded = alignment.load_epub(str(path))
    return extracted, ' '.join(loaded.split()), [p for p in extracted.split('\n\n') if p]


def _clips(output):
    """[(document, target text, clipBegin, clipEnd)] across every SMIL, in name order."""
    rows = []
    with zipfile.ZipFile(io.BytesIO(output)) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith('.smil')):
            smil = ET.fromstring(archive.read(name))
            for par in smil.iter(f'{{{SMIL_NS}}}par'):
                document, fragment = par.find(f'{{{SMIL_NS}}}text').get('src').split('#', 1)
                xhtml = ET.fromstring(archive.read(f'OEBPS/{document}'))
                target = next(e for e in xhtml.iter() if e.get('id') == fragment)
                audio = par.find(f'{{{SMIL_NS}}}audio')
                rows.append((document, ' '.join(' '.join(target.itertext()).split()),
                             audio.get('clipBegin'), audio.get('clipEnd')))
    return rows


def _manifest_item(output, item_id):
    with zipfile.ZipFile(io.BytesIO(output)) as archive:
        opf = ET.fromstring(archive.read('OEBPS/content.opf'))
    return next(item for item in opf.iter(f'{{{OPF_NS}}}item') if item.get('id') == item_id)


def _member(output, name):
    with zipfile.ZipFile(io.BytesIO(output)) as archive:
        return archive.read(name)


def _clock(frame, rate=24000):
    return f'00:00:{frame / rate:06.3f}'


class BlankMediaTypeExportTests(unittest.TestCase):
    def test_issue_reproduction_imports_and_exports_the_readable_chapter(self):
        for name, declaration in BLANK_DECLARATIONS.items():
            raw = _blank_first(declaration, _chapter('<p>CHAPTER A</p>'), 'CHAPTER A')
            extracted, loaded, chunks = _imported_chunks(raw)
            self.assertEqual('CHAPTER A', extracted)
            self.assertEqual('CHAPTER A', loaded)
            entry, = _script_entries(chunks)
            for qwen in (False, True):
                with self.subTest(declaration=name, qwen=qwen):
                    output, report = _build(raw, chunks, qwen=qwen)
                    self.assertEqual(1, report['spine_documents'])
                    self.assertEqual(
                        [{'resource': 'OEBPS/b.html', 'reason': 'blank_media_type',
                          'message': 'Spine item declares no media type; it is not '
                                     'narrated, as in text extraction.'}],
                        report['skipped_spine_items'])
                    begin = _clock(entry['start_frame'])
                    end = '00:00:00.500' if qwen else _clock(entry['end_frame'])
                    self.assertEqual([('a.xhtml', 'CHAPTER A', begin, end)], _clips(output))
                    with zipfile.ZipFile(io.BytesIO(output)) as archive:
                        self.assertNotIn('OEBPS/b.html', archive.namelist())
                        package = ET.fromstring(archive.read('OEBPS/content.opf'))
                    items = package.findall(f'{{{OPF_NS}}}manifest/{{{OPF_NS}}}item')
                    self.assertTrue(all(item.get('media-type', '').strip() for item in items))
                    self.assertNotIn('b', [item.get('id') for item in items])
                    self.assertEqual(['a'], [item.get('idref') for item in
                                             package.iter(f'{{{OPF_NS}}}itemref')])
                    self.assertEqual('application/xhtml+xml',
                                     _manifest_item(output, 'a').get('media-type'))

    def test_readable_neighbours_sync_exactly_like_a_non_html_member(self):
        # The same book with the member declared image/png is the reference:
        # both are non-(X)HTML to import, so the overlays must be identical.
        reference_raw = _blank_between('media-type="image/png"')
        _extracted, _loaded, chunks = _imported_chunks(reference_raw)
        self.assertEqual(['Chapter A', 'Alpha walks home.', 'Chapter C', 'Gamma ends here.'],
                         chunks)
        entries = _script_entries(chunks)
        for qwen in (False, True):
            reference, reference_report = _build(reference_raw, chunks, qwen=qwen)
            self.assertEqual([], reference_report['skipped_spine_items'])
            for name, declaration in BLANK_DECLARATIONS.items():
                with self.subTest(declaration=name, qwen=qwen):
                    raw = _blank_between(declaration)
                    self.assertEqual(chunks, _imported_chunks(raw)[2])
                    output, report = _build(raw, chunks, qwen=qwen)
                    self.assertEqual(2, report['spine_documents'])
                    self.assertEqual(['blank_media_type'],
                                     [row['reason'] for row in report['skipped_spine_items']])
                    clips = _clips(output)
                    self.assertEqual(_clips(reference), clips)
                    self.assertEqual(['a.xhtml', 'a.xhtml', 'c.xhtml', 'c.xhtml'],
                                     [row[0] for row in clips])
                    self.assertEqual(['Chapter A', 'Alpha walks home.', 'Chapter C',
                                      'Gamma ends here.'], [row[1] for row in clips])
                    if not qwen:
                        self.assertEqual([(_clock(e['start_frame']), _clock(e['end_frame']))
                                          for e in entries], [row[2:] for row in clips])
                    for document in ('OEBPS/a.xhtml', 'OEBPS/c.xhtml', 'OEBPS/a.smil',
                                     'OEBPS/c.smil'):
                        self.assertEqual(_member(reference, document), _member(output, document))

    def test_container_metadata_must_resolve_to_a_retained_member(self):
        for target, namespace, allowed in [
            ('%4FEBPS/%61.xhtml', '', True), ('OEBPS/%63ontent.opf', '', True),
            ('OEBPS/%62.html', '', False), ('%63ontent.opf', '', False),
            ('OEBPS/content.opf#b', '', False), ('OEBPS/%63ontent.opf#%62', '', False),
            ('OEBPS/content.opf#id', '', False), ('OEBPS/content.opf#', '', False),
            ('OEBPS/a.xhtml?edition=1', '', False), ('OEBPS/a.xhtml?', '', False),
            ('OEBPS/a.xhtml', ' xmlns="urn:foreign"', False),
            ('OEBPS/a.xhtml', ' xml:base="elsewhere/"', False),
        ]:
            metadata = f'<links{namespace}><link href="{target}" rel="fixture"/></links>'
            raw = _make_epub([('b', 'b.html', ''), ('a', 'a.xhtml', XHTML)], ['b', 'a'],
                             [('a.xhtml', 'Chapter A')], {'b.html': BLANK_MEMBER,
                             'a.xhtml': _chapter('<p>Chapter <small>A</small></p>')},
                             container_metadata=metadata)
            for qwen in (False, True):
                with self.subTest(target=target, namespace=namespace, qwen=qwen):
                    if allowed:
                        output, _ = _build(raw, ['Chapter A'], qwen=qwen)
                        self.assertIn(target.encode(), _member(output, 'META-INF/container.xml'))
                        self.assertTrue(_member(output, 'OEBPS/content.opf'))
                    else:
                        with self.assertRaisesRegex(ValueError, 'container'):
                            _build(raw, ['Chapter A'], qwen=qwen)

    def test_navigation_and_content_links_prevent_omitting_the_blank_member(self):
        linking = _chapter('<h1>Chapter A</h1><p>Alpha reads <a href="b.html#x">the '
                           'appendix</a> now.</p>')
        raw = _make_epub(
            [('b', 'b.html', 'media-type=""'), ('a', 'a.xhtml', XHTML),
             ('c', 'c.xhtml', XHTML)], ['b', 'a', 'c'],
            [('b.html', 'Appendix'), ('a.xhtml', 'Chapter A'), ('b.html#x', 'Appendix note'),
             ('c.xhtml', 'Chapter C')],
            {'b.html': BLANK_MEMBER, 'a.xhtml': linking, 'c.xhtml': CHAPTER_C})
        extracted, loaded, chunks = _imported_chunks(raw)
        # The appendix labels target a member import never reads, so they
        # are not inserted anywhere, and the appendix text is not narrated.
        self.assertEqual('Chapter A\n\nAlpha reads the appendix now.\n\nChapter C\n\n'
                         'Gamma ends here.', extracted)
        self.assertEqual(' '.join(extracted.split()), loaded)
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                with self.assertRaisesRegex(ValueError, 'media type'):
                    _build(raw, chunks, qwen=qwen)
        for href in ('b.html', './%62.html#x', 'folder/../b.html#x'):
            raw = _blank_first('', _chapter(f'<p><a href="{href}">Chapter A</a></p>'))
            with self.subTest(href=href), self.assertRaisesRegex(ValueError, 'media type'):
                _build(raw, ['Chapter A'])

    def test_dependencies_outside_static_xhtml_require_a_source_repair(self):
        for name, media, data in (
            ('styles.css', 'text/css', 'body {background: url(./%62.html)}'),
            ('toc.ncx', 'application/x-dtbncx+xml',
             '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap><navPoint>'
             '<content src="b.html#x"/></navPoint></navMap></ncx>'),
        ):
            raw = _make_epub(
                [('b', 'b.html', ''), ('a', 'a.xhtml', XHTML),
                 ('extra', name, f'media-type="{media}"')], ['b', 'a'],
                [('a.xhtml', 'Chapter A')], {'b.html': BLANK_MEMBER, 'a.xhtml': CHAPTER_A,
                                             name: data})
            with self.subTest(media=media), self.assertRaisesRegex(ValueError, 'media type'):
                _build(raw, ['Chapter A', 'Alpha walks home.'])

    def test_title_prefix_and_cdata_behaviour_is_unchanged_after_a_blank_member(self):
        # #2637: an inserted TOC label joined to the chapter's first chunk.
        title = _chapter('<p>Alpha. Bare tail.</p>', 'Chapter One')
        raw = _blank_first('media-type=""', title, 'Chapter One')
        extracted, _loaded, _chunks = _imported_chunks(raw)
        self.assertEqual('Chapter One\n\nAlpha. Bare tail.', extracted)
        output, _report = _build(raw, [extracted])
        self.assertEqual([('a.xhtml', 'Alpha. Bare tail.', '00:00:00.000', '00:00:01.300')],
                         _clips(output))
        output, _report = _build(raw, [extracted], qwen=True)
        self.assertEqual([('a.xhtml', 'Alpha.', '00:00:00.500', '00:00:00.750'),
                          ('a.xhtml', 'Bare tail.', '00:00:00.750', '00:00:01.250')],
                         _clips(output))
        # Silent CDATA before the label's insertion point.
        cdata = _chapter('<p><![CDATA[… ]]>Rain falls.</p>', 'Chapter One')
        raw = _blank_first('', cdata, 'Northern Gate')
        extracted, _loaded, _chunks = _imported_chunks(raw)
        self.assertEqual('Northern Gate\n\n… Rain falls.', extracted)
        chunks = ['Northern Gate Rain falls.']
        entry, = _script_entries(chunks)
        for qwen, clip in ((False, (_clock(entry['start_frame']), _clock(entry['end_frame']))),
                           (True, ('00:00:00.500', '00:00:01.000'))):
            with self.subTest(cdata=True, qwen=qwen):
                output, _report = _build(raw, chunks, qwen=qwen)
                self.assertEqual([('a.xhtml', '… Rain falls.', *clip)], _clips(output))


class BlankMediaTypeRefusalTests(unittest.TestCase):
    def test_text_of_the_blank_member_is_never_narrated(self):
        for name in ('empty', 'missing'):
            raw = _blank_between(BLANK_DECLARATIONS[name])
            chunks = ['Chapter A', 'Alpha walks home.', 'Hidden appendix words.',
                      'Chapter C', 'Gamma ends here.']
            for qwen in (False, True):
                with self.subTest(declaration=name, qwen=qwen):
                    with self.assertRaisesRegex(ValueError, 'synchroniz|spine coverage'):
                        _build(raw, chunks, qwen=qwen)

    def test_a_book_with_only_a_blank_member_has_nothing_to_synchronize(self):
        raw = _make_epub([('b', 'b.html', 'media-type=""')], ['b'], [('b.html', 'B')],
                         {'b.html': BLANK_MEMBER})
        self.assertEqual('', extract_epub_text('synthetic.epub', archive_bytes=raw))
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                with self.assertRaisesRegex(ValueError,
                                            'No spine document could be synchronized'):
                    _build(raw, ['Hidden appendix words.'], qwen=qwen)

    def test_unrelated_spine_refusals_are_unchanged(self):
        chunks = ['Chapter A', 'Alpha walks home.']
        cases = {
            # A spine member absent from the archive still refuses, whatever
            # its declaration (the shared #2324 resolver rule).
            'blank_member_missing': (
                _make_epub([('b', 'b.html', 'media-type=""'), ('a', 'a.xhtml', XHTML)],
                           ['b', 'a'], [('a.xhtml', 'Chapter A')], {'a.xhtml': CHAPTER_A}),
                EpubMissingSpineResourceError, 'Missing EPUB spine resource'),
            # A navigation document still needs an XHTML declaration.
            'blank_navigation_document': (
                _make_epub([('n', 'toc.html', 'media-type="" properties="nav"'),
                            ('a', 'a.xhtml', XHTML)], ['a'], [],
                           {'a.xhtml': CHAPTER_A, 'toc.html': _chapter(
                               '<nav xmlns:epub="http://www.idpf.org/2007/ops" '
                               'epub:type="toc"><ol><li><a href="a.xhtml">Chapter A</a>'
                               '</li></ol></nav>')}, nav=False),
                ValueError, 'nav document is not an XHTML manifest item'),
            'malformed_text_html': (
                _make_epub([('a', 'a.xhtml', XHTML), ('m', 'm.html', 'media-type="text/html"')],
                           ['a', 'm'], [('a.xhtml', 'Chapter A')],
                           {'a.xhtml': CHAPTER_A,
                            'm.html': f'<html xmlns="{XHTML_NS}"><body><p>Unclosed'}),
                ValueError, 'Spine document is malformed'),
            'svg_with_text': (
                _make_epub([('s', 's.svg', 'media-type="image/svg+xml"'),
                            ('a', 'a.xhtml', XHTML)], ['s', 'a'], [('a.xhtml', 'Chapter A')],
                           {'a.xhtml': CHAPTER_A, 's.svg': '<svg xmlns="http://www.w3.org/'
                            '2000/svg"><text>Visible</text></svg>'}),
                ValueError, 'SVG spine documents with text are unsupported'),
        }
        for name, (raw, error, message) in cases.items():
            for qwen in (False, True):
                with self.subTest(case=name, qwen=qwen):
                    with self.assertRaisesRegex(error, message):
                        _build(raw, chunks, qwen=qwen)

    def test_declared_media_types_are_not_reported_as_blank(self):
        raw = _make_epub(
            [('p', 'p.png', 'media-type="image/png"'), ('a', 'a.xhtml', XHTML),
             ('t', 't.txt', 'media-type="text/plain"')], ['p', 'a', 't'],
            [('a.xhtml', 'Chapter A')],
            {'p.png': b'\x89PNG\r\n\x1a\nfake', 'a.xhtml': CHAPTER_A, 't.txt': 'plain words'})
        _extracted, _loaded, chunks = _imported_chunks(raw)
        output, report = _build(raw, chunks)
        self.assertEqual([], report['skipped_spine_items'])
        self.assertEqual(['Chapter A', 'Alpha walks home.'], [row[1] for row in _clips(output)])


if __name__ == '__main__':
    unittest.main()
