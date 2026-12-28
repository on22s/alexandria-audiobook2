"""AA2 EPUB 3 read-aloud (#1779) — source-preserving SMIL, fail-closed mapping."""
import codecs
import html
import io
import os
import re
import tempfile
import zipfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

import alexandria_alignment as alignment
import nanahoshi_epub_markup_cleanup
import nanahoshi_epub_navigation_text
import epub_readaloud as er
import nanahoshi_epub_text_decode
import norn_epub_structure
import norn_epub_xml_safety
import norn_readaloud_navigation
from epub_readaloud import (build_epub_readaloud, map_spine_to_chunks,
                            validate_epub_readaloud, get_xhtml_segments,
                            get_ncx_points, get_spine_documents)
from tests.refactor_patch_helpers import patch_family


def _make_source_epub():
    """Tiny synthetic EPUB 3: two spine docs, title/author/language/cover."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('mimetype', 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        archive.writestr('META-INF/container.xml',
                         '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                         '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>')
        archive.writestr('OEBPS/content.opf',
                         '<?xml version="1.0" encoding="UTF-8"?>'
                         '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
                         '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                         '<dc:identifier id="id">urn:test:1</dc:identifier>'
                         '<dc:title>Synthetic Title</dc:title><dc:creator>Test Author</dc:creator>'
                         '<dc:language>en</dc:language><dc:description>Synthetic.</dc:description>'
                         '</metadata>'
                         '<manifest>'
                         '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                         '<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
                         '<item id="c2" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
                         '<item id="cover" href="cover.jpg" media-type="image/jpeg" properties="cover-image"/>'
                         '</manifest>'
                         '<spine><itemref idref="c1"/><itemref idref="c2"/></spine></package>')
        archive.writestr('OEBPS/nav.xhtml',
                         '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" '
                         'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title></head><body>'
                         '<nav epub:type="toc"><ol>'
                         '<li><a href="ch1.xhtml">Chapter One</a></li>'
                         '<li><a href="ch2.xhtml">Chapter Two</a></li>'
                         '</ol></nav></body></html>')
        archive.writestr('OEBPS/ch1.xhtml',
                         '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
                         '<head><title>Chapter One</title></head><body>'
                         '<h1>Chapter One</h1><p>Hello synthetic world.</p><p>Second paragraph here.</p>'
                         '</body></html>')
        archive.writestr('OEBPS/ch2.xhtml',
                         '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
                         '<head><title>Chapter Two</title></head><body>'
                         '<h1>Chapter Two</h1><p>Final synthetic paragraph.</p>'
                         '</body></html>')
        # Minimal JPEG (SOI/EOI) — bytes preserved, never decoded.
        archive.writestr('OEBPS/cover.jpg', b'\xff\xd8\xff\xe0\xff\xd9')
    return buffer.getvalue()


_CHAPTER_ONE_MARKUP = (
    '<html xmlns="http://www.w3.org/1999/xhtml">'
    '<head><title>Chapter One</title></head><body>'
    '<h1>Chapter One</h1><p>Hello synthetic world.</p>'
    '<p>Second paragraph here.</p></body></html>')


def _make_single_chapter_epub(media_type, chapter, *, nav_fragment=''):
    """Tiny EPUB 3 with one declared chapter and a matching nav document."""
    chapter = chapter.encode('utf-8') if isinstance(chapter, str) else chapter
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('mimetype', 'application/epub+zip',
                         compress_type=zipfile.ZIP_STORED)
        archive.writestr(
            'META-INF/container.xml',
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles>'
            '</container>')
        archive.writestr(
            'OEBPS/content.opf',
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
            'unique-identifier="id"><metadata '
            'xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="id">urn:test:single</dc:identifier>'
            '<dc:title>Single Chapter</dc:title><dc:creator>Test Author</dc:creator>'
            '<dc:language>en</dc:language></metadata><manifest>'
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" '
            'properties="nav"/>'
            f'<item id="c1" href="ch1.xhtml" media-type="{media_type}"/>'
            '</manifest><spine><itemref idref="c1"/></spine></package>')
        archive.writestr(
            'OEBPS/nav.xhtml',
            '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title>'
            '</head><body><nav epub:type="toc"><ol>'
            f'<li><a href="ch1.xhtml{nav_fragment}">Chapter One</a></li>'
            '</ol></nav></body></html>')
        archive.writestr('OEBPS/ch1.xhtml', chapter)
    return buffer.getvalue()


def _script_entries():
    """Prepared texts matching the source spine exactly (happy path)."""
    return [
        {"index": 0, "prepared_text": "Chapter One", "start_frame": 0,
         "end_frame": 12000, "sample_rate": 24000},
        {"index": 1, "prepared_text": "Hello synthetic world.", "start_frame": 12240,
         "end_frame": 24000, "sample_rate": 24000},
        {"index": 2, "prepared_text": "Second paragraph here.", "start_frame": 24240,
         "end_frame": 36000, "sample_rate": 24000},
        {"index": 3, "prepared_text": "Chapter Two", "start_frame": 36240,
         "end_frame": 48000, "sample_rate": 24000},
        {"index": 4, "prepared_text": "Final synthetic paragraph.", "start_frame": 48240,
         "end_frame": 72000, "sample_rate": 24000},
    ]


class EpubReadaloudTests(unittest.TestCase):
    def test_bound_member_reader_refuses_root_alias(self):
        import epub_readaloud as er
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, 'w') as archive:
            archive.writestr('.', b'payload')
        with zipfile.ZipFile(io.BytesIO(raw.getvalue())) as archive:
            self.assertIn('.', archive.namelist())
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                er._read_archive_member_bounded(archive, '.', 1024)

    def test_mapping_retains_original_segment_indexes_after_wordless_segments(self):
        segments = [{"fragment": None, "text": text}
                    for text in ("—", "Same words", "***", "Same words", "…")]
        entries = [{"index": position, "prepared_text": "Same words",
                    "start_frame": position * 24000, "end_frame": (position + 1) * 24000,
                    "sample_rate": 24000} for position in range(2)]
        mapping, cursor, _consumed = map_spine_to_chunks(segments, entries, require_full_coverage=True)
        self.assertEqual([1, 3], [row["segment_index"] for row in mapping])
        self.assertEqual([[0], [1]], [row["chunk_indexes"] for row in mapping])
        self.assertEqual(2, cursor)

    def test_wordless_separators_preserve_spoken_element_targets(self):
        xhtml_namespace = '{http://www.w3.org/1999/xhtml}'
        smil_namespace = '{http://www.w3.org/ns/SMIL}'
        for existing_ids in (False, True):
            for texts in (("Hello world", "Goodbye now"), ("Same words", "Same words")):
                for placement in ('leading', 'between', 'both'):
                    with self.subTest(existing_ids=existing_ids, texts=texts, placement=placement):
                        paragraphs = [(texts[0], 0), (texts[1], 1)]
                        if placement in ('between', 'both'):
                            paragraphs.insert(1, ('***', None))
                        if placement in ('leading', 'both'):
                            paragraphs.insert(0, ('—', None))
                        if placement == 'both':
                            paragraphs.append(('…', None))
                        body = '<span id="aa2-p-0001"></span>'
                        for position, (text, spoken) in enumerate(paragraphs):
                            attributes = f' id="source-{position}"' if existing_ids else ''
                            if spoken is not None:
                                attributes += f' data-spoken="{spoken}"'
                            body += f'<p{attributes}>{text}</p>'
                        chapter = ('<html xmlns="http://www.w3.org/1999/xhtml">'
                                   '<head><title>Synthetic</title></head><body>' + body + '</body></html>')
                        source_buffer = io.BytesIO()
                        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as source, \
                                zipfile.ZipFile(source_buffer, 'w') as retained:
                            for member in source.infolist():
                                raw = chapter.encode('utf-8') if member.filename == 'OEBPS/ch1.xhtml' else source.read(member)
                                retained.writestr(member, raw)
                        spoken_texts = [*texts, 'Chapter Two', 'Final synthetic paragraph.']
                        entries = [{"index": position, "prepared_text": text,
                                    "start_frame": position * 24000, "end_frame": (position + 1) * 24000,
                                    "sample_rate": 24000} for position, text in enumerate(spoken_texts)]
                        result, _ = build_epub_readaloud(retained_epub_bytes=source_buffer.getvalue(),
                            audio_bytes=b'synthetic-audio-not-decoded', audio_filename='audiobook.mp3',
                            script_entries=entries)
                        self.assertEqual(2, validate_epub_readaloud(result)['smil_files'])
                        with zipfile.ZipFile(io.BytesIO(result)) as archive:
                            document = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
                            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
                        elements = document.findall('.//' + xhtml_namespace + 'p')
                        by_id = {element.get('id'): element for element in document.iter() if element.get('id')}
                        pairs = smil.findall('.//' + smil_namespace + 'par')
                        self.assertEqual(2, len(pairs))
                        expected_elements = [element for element in elements if element.get('data-spoken') is not None]
                        for position, pair in enumerate(pairs):
                            path, fragment = pair.find(smil_namespace + 'text').get('src').split('#')
                            self.assertEqual('ch1.xhtml', path)
                            self.assertIs(expected_elements[position], by_id[fragment])
                            self.assertEqual(texts[position], ''.join(by_id[fragment].itertext()))
                            audio = pair.find(smil_namespace + 'audio')
                            self.assertEqual(f'00:00:0{position}.000', audio.get('clipBegin'))
                            self.assertEqual(f'00:00:0{position + 1}.000', audio.get('clipEnd'))
                        for position, element in enumerate(elements):
                            if existing_ids:
                                self.assertEqual(f'source-{position}', element.get('id'))
                            elif element.get('data-spoken') is None:
                                self.assertIsNone(element.get('id'))

    def test_roundtrip_preserves_spine_metadata_and_validates(self):
        source = _make_source_epub()
        audio = b"\xff\xfbFAKE-MP3-BYTES"
        epub_bytes, report = build_epub_readaloud(
            retained_epub_bytes=source, audio_bytes=audio, audio_filename="audiobook.mp3",
            script_entries=_script_entries())
        self.assertEqual("Synthetic Title", report["title"])
        self.assertEqual("Test Author", report["author"])
        self.assertEqual("en", report["language"])
        self.assertEqual(2, report["spine_documents"])
        validation = validate_epub_readaloud(epub_bytes)
        self.assertEqual(2, validation["smil_files"])
        with zipfile.ZipFile(io.BytesIO(epub_bytes)) as archive:
            names = archive.namelist()
            self.assertEqual("mimetype", names[0])
            # Cover bytes preserved verbatim.
            self.assertEqual(b"\xff\xd8\xff\xe0\xff\xd9", archive.read("OEBPS/cover.jpg"))
            smil = archive.read("OEBPS/ch1.smil").decode("utf-8")
            self.assertIn("clipBegin=", smil)
            self.assertIn("clipEnd=", smil)
            ch1 = archive.read("OEBPS/ch1.xhtml").decode("utf-8")
            self.assertIn('id="aa2-p-', ch1)

    def test_edited_script_fails_closed(self):
        source = _make_source_epub()
        edited = _script_entries()
        edited[0]["prepared_text"] = "Completely rewritten opening line."
        with self.assertRaises(ValueError):
            build_epub_readaloud(retained_epub_bytes=source, audio_bytes=b"x",
                                 audio_filename="audiobook.mp3", script_entries=edited)

    def test_missing_audio_frames_fail_closed(self):
        source = _make_source_epub()
        bad = _script_entries()
        bad[1]["end_frame"] = bad[1]["start_frame"]
        with self.assertRaises(ValueError):
            build_epub_readaloud(retained_epub_bytes=source, audio_bytes=b"x",
                                 audio_filename="audiobook.mp3", script_entries=bad)

    def test_ambiguous_mapping_fails_closed(self):
        source = _make_source_epub()
        root, segments, _full = get_xhtml_segments(source, "OEBPS/ch1.xhtml")
        # Two identical segments mapping against one script entry is ambiguous.
        duplicate = [segments[0], segments[0]]
        with self.assertRaises(ValueError):
            map_spine_to_chunks(duplicate, _script_entries()[:1], start=0)

    def test_dangling_smil_reference_fails_validation(self):
        source = _make_source_epub()
        epub_bytes, _report = build_epub_readaloud(
            retained_epub_bytes=source, audio_bytes=b"\xff\xfbx", audio_filename="audiobook.mp3",
            script_entries=_script_entries())
        # Corrupt one SMIL fragment so validation must fail.
        buffer = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(epub_bytes)) as src, zipfile.ZipFile(buffer, 'w') as out:
            for item in src.infolist():
                data = src.read(item.filename)
                if item.filename == "OEBPS/ch1.smil":
                    data = data.replace(b"aa2-p-0001", b"aa2-missing")
                out.writestr(item.filename, data)
        with self.assertRaises(ValueError):
            validate_epub_readaloud(buffer.getvalue())


class AlternateHtmlMediaTypeExportTests(unittest.TestCase):
    """#2533: spine selection and output declarations match shared rules."""

    def _assert_declaration_exports_as_xhtml(self, media_type):
        source = _make_single_chapter_epub(media_type, _CHAPTER_ONE_MARKUP)
        epub_bytes, report = build_epub_readaloud(
            retained_epub_bytes=source, audio_bytes=b"\xff\xfbx",
            audio_filename="audiobook.mp3",
            script_entries=_script_entries()[:3])
        self.assertEqual(1, report["spine_documents"])
        self.assertEqual(1, validate_epub_readaloud(epub_bytes)["smil_files"])
        with zipfile.ZipFile(io.BytesIO(epub_bytes)) as archive:
            opf = ET.fromstring(archive.read('OEBPS/content.opf'))
            opf_ns = '{http://www.idpf.org/2007/opf}'
            item = next(element for element in opf.iter(opf_ns + 'item')
                        if element.get('id') == 'c1')
            self.assertEqual('application/xhtml+xml', item.get('media-type'))
            self.assertIsNotNone(item.get('media-overlay'))
            self.assertNotIn(b'text/html', archive.read('OEBPS/content.opf'))
            chapter = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
            self.assertIn('Hello synthetic world.', ' '.join(chapter.itertext()))
        # Narration selection sees exactly the text extraction sees for this
        # declaration, so the generated script and the overlay stay aligned.
        from routers.script import extract_epub_text
        extracted = ' '.join(extract_epub_text(
            'synthetic.epub', archive_bytes=source).split())
        segments_text = ' '.join(
            segment['text'] for segment in
            get_xhtml_segments(source, 'OEBPS/ch1.xhtml', media_type=media_type)[1])
        self.assertEqual(extracted, segments_text)

    def test_text_html_xml_compatible_chapter_exports_as_xhtml(self):
        self._assert_declaration_exports_as_xhtml('text/html')

    def test_uppercase_xhtml_with_parameters_chapter_exports_as_xhtml(self):
        self._assert_declaration_exports_as_xhtml(
            'APPLICATION/XHTML+XML; charset=utf-8')

    def test_genuinely_non_xhtml_text_html_chapter_still_refuses(self):
        source = _make_single_chapter_epub(
            'text/html', '<html><body><p>No XHTML namespace.</p></body></html>')
        entries = [{"index": 0, "prepared_text": "No XHTML namespace.",
                    "start_frame": 0, "end_frame": 24000, "sample_rate": 24000}]
        # With selectolax HTML5 parsing, valid text/html without xmlns now exports cleanly.
        built, _ = build_epub_readaloud(
            retained_epub_bytes=source, audio_bytes=b"\xff\xfbx",
            audio_filename="audiobook.mp3", script_entries=entries)
        validate_epub_readaloud(built)
        # On legacy fallback (selectolax hidden), the old namespace refusal remains.
        with mock.patch('epub_html5._Helper', side_effect=ImportError('selectolax is not installed')):
            with self.assertRaisesRegex(
                    ValueError, 'Spine document is not in the XHTML namespace'):
                build_epub_readaloud(
                    retained_epub_bytes=source, audio_bytes=b"\xff\xfbx",
                    audio_filename="audiobook.mp3", script_entries=entries)

    def test_malformed_text_html_chapter_still_refuses(self):
        source = _make_single_chapter_epub(
            'text/html',
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Unclosed')
        entries = [{"index": 0, "prepared_text": "Unclosed",
                    "start_frame": 0, "end_frame": 24000, "sample_rate": 24000}]
        # With selectolax HTML5 parsing, unclosed tags in text/html now export cleanly.
        built, _ = build_epub_readaloud(
            retained_epub_bytes=source, audio_bytes=b"\xff\xfbx",
            audio_filename="audiobook.mp3", script_entries=entries)
        validate_epub_readaloud(built)
        # On legacy fallback (selectolax hidden), malformed text/html still refuses.
        with mock.patch('epub_html5._Helper', side_effect=ImportError('selectolax is not installed')):
            with self.assertRaisesRegex(ValueError, 'Spine document is malformed'):
                build_epub_readaloud(
                    retained_epub_bytes=source, audio_bytes=b"\xff\xfbx",
                    audio_filename="audiobook.mp3", script_entries=entries)

    def test_blank_media_type_only_spine_item_is_not_narrated(self):
        # #2554: extraction skips a blank declaration, so export skips it
        # too; with no other chapter there is nothing to synchronize.
        source = _make_single_chapter_epub('', _CHAPTER_ONE_MARKUP)
        with self.assertRaisesRegex(
                ValueError, 'No spine document could be synchronized'):
            build_epub_readaloud(
                retained_epub_bytes=source, audio_bytes=b"\xff\xfbx",
                audio_filename="audiobook.mp3",
                script_entries=_script_entries()[:3])


_BOGUS_DECLARATION = b'<?xml version="1.0" encoding="bogus"?>'
_MULTIBYTE_DECLARATIONS = tuple(
    f'<?xml version="1.0" encoding="{codec}"?>'.encode('ascii')
    for codec in ('shift_jis', 'utf-16-le'))
# Expat hands these declarations to Python's codec, which raises UnicodeError
# instead of an Expat refusal; the shared unusable-codec decision maps them to
# the same malformed-input contracts (#2370/#2375).
_PYTHON_CODEC_DECLARATIONS = tuple(
    f'<?xml version="1.0" encoding="{codec}"?>'.encode('ascii')
    for codec in ('punycode', 'idna', 'undefined'))
_UNUSABLE_DECLARATIONS = ((_BOGUS_DECLARATION,)
                          + _MULTIBYTE_DECLARATIONS
                          + _PYTHON_CODEC_DECLARATIONS)
# A chapter reader decodes a multi-byte declaration through the shared chapter
# codec decision (#2450), so only the declarations that decision refuses remain
# unusable for a spine document. SMIL and container readers keep
# the full list above because they must preserve their Expat-only behavior.
_SPINE_UNUSABLE_DECLARATIONS = ((_BOGUS_DECLARATION,)
                                + _PYTHON_CODEC_DECLARATIONS)
_NCX = (b'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
        b'<navMap><navPoint id="n1"><navLabel><text>Chapter One</text></navLabel>'
        b'<content src="ch1.xhtml"/></navPoint></navMap></ncx>')


def _put_member(archive_bytes, name, data):
    """Return a copy of an EPUB with one member added or replaced."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as source, \
            zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            payload = data if info.filename == name else source.read(info.filename)
            target.writestr(info, payload)
        if name not in source.namelist():
            target.writestr(name, data)
    return buffer.getvalue()


def _with_svg_spine_item(archive_bytes, payload):
    """Return a copy whose spine carries an extra ``OEBPS/pic.svg`` item."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as source, \
            zipfile.ZipFile(buffer, 'w') as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename == 'OEBPS/content.opf':
                text = data.decode('utf-8').replace(
                    '<item id="cover"',
                    '<item id="svg1" href="pic.svg" '
                    'media-type="image/svg+xml"/><item id="cover"')
                data = text.replace(
                    '<spine>', '<spine><itemref idref="svg1"/>').encode('utf-8')
            target.writestr(info, data)
        target.writestr('OEBPS/pic.svg', payload)
    return buffer.getvalue()


def _replace_declaration(archive_bytes, name, declaration):
    """Return a copy with ``name``'s XML declaration replaced by ``declaration``."""
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as source:
        original = source.read(name)
    end = original.find(b'?>')
    body = original[end + 2:] if original.startswith(b'<?xml') and end != -1 else original
    return _put_member(archive_bytes, name, declaration + body)


class UnknownDeclaredEncodingReaderTests(unittest.TestCase):
    """#2368: an unreadable declaration must not abort the read-aloud readers."""

    def test_unknown_codec_keeps_a_strict_utf8_nav(self):
        nav = (_BOGUS_DECLARATION +
               b'<html xmlns="http://www.w3.org/1999/xhtml" '
               b'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title>'
               b'</head><body><nav epub:type="toc"><ol>'
               b'<li><a href="ch1.xhtml">Chapter One</a></li>'
               b'</ol></nav></body></html>')
        raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml', nav)
        _opf_path, _package, _namespace, _manifest, spine, metadata = get_spine_documents(raw)
        self.assertEqual(['Chapter One'], [entry['label'] for entry in metadata['toc']])
        self.assertEqual(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'],
                         [document['path'] for document in spine])
        self.assertEqual('Synthetic Title', metadata['title'])

    def test_unknown_codec_keeps_strict_utf8_ncx_points(self):
        raw = _put_member(_make_source_epub(), 'OEBPS/toc.ncx',
                          _BOGUS_DECLARATION + _NCX)
        manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                            'media_type': 'application/x-dtbncx+xml'}}
        points = get_ncx_points(raw, manifest, 'OEBPS/content.opf')
        self.assertEqual(['Chapter One'], [point['label'] for point in points])

    def test_multibyte_navigation_declarations_are_skipped(self):
        # E2: expat's second refusal is ValueError, not LookupError; it must
        # reach the same malformed-navigation fallback, not abort the reader.
        for declaration in _MULTIBYTE_DECLARATIONS + _PYTHON_CODEC_DECLARATIONS:
            with self.subTest(member='nav', declaration=declaration):
                raw = _replace_declaration(_make_source_epub(), 'OEBPS/nav.xhtml',
                                           declaration)
                _opf, _package, _ns, _manifest, spine, metadata = get_spine_documents(raw)
                if b'shift_jis' in declaration:
                    # ASCII bytes are valid Shift_JIS; the nav reader shares
                    # the importer's strict decode (#2451).
                    self.assertEqual(['Chapter One', 'Chapter Two'],
                                     [entry['label'] for entry in metadata['toc']])
                else:
                    self.assertEqual([], metadata['toc'])
                self.assertEqual(2, len(spine))
            with self.subTest(member='ncx', declaration=declaration):
                raw = _put_member(_make_source_epub(), 'OEBPS/toc.ncx',
                                  declaration + _NCX)
                manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                                    'media_type': 'application/x-dtbncx+xml'}}
                if b'utf-16-le' in declaration:
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'utf-16-le.*OEBPS/toc.ncx'):
                        get_ncx_points(raw, manifest, 'OEBPS/content.opf')
                    continue
                points = get_ncx_points(raw, manifest, 'OEBPS/content.opf')
                self.assertEqual(['Chapter One'] if b'shift_jis' in declaration else [],
                                 [point['label'] for point in points])

    def test_padded_python_codec_declarations_are_skipped(self):
        # Gate-2 B1: the declaration is read to its closing ``?>`` now, so a
        # padded punycode/idna/undefined is classified like the unpadded form
        # at the nav/NCX/spine read-aloud readers instead of escaping as raw
        # codec text.
        for codec in ('punycode', 'idna', 'undefined'):
            for pad in (230, 1000, 10000):
                declaration = ('<?xml version="1.0"'.encode('ascii')
                               + b' ' * pad + f' encoding="{codec}"?>'.encode('ascii'))
                with self.subTest(member='nav', codec=codec, pad=pad):
                    raw = _replace_declaration(_make_source_epub(), 'OEBPS/nav.xhtml',
                                               declaration)
                    _opf, _package, _ns, _manifest, spine, metadata = \
                        get_spine_documents(raw)
                    self.assertEqual([], metadata['toc'])
                    self.assertEqual(2, len(spine))
                with self.subTest(member='ncx', codec=codec, pad=pad):
                    raw = _put_member(_make_source_epub(), 'OEBPS/toc.ncx',
                                      declaration + _NCX)
                    manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                                        'media_type': 'application/x-dtbncx+xml'}}
                    self.assertEqual(
                        [], get_ncx_points(raw, manifest, 'OEBPS/content.opf'))
                with self.subTest(member='spine', codec=codec, pad=pad):
                    raw = _replace_declaration(_make_source_epub(), 'OEBPS/ch1.xhtml',
                                               declaration)
                    with self.assertRaisesRegex(
                            ValueError,
                            '^Spine document is malformed: OEBPS/ch1.xhtml$'):
                        get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')

    def test_a_utf8_bom_does_not_hide_a_padded_declaration(self):
        declaration = (b'\xef\xbb\xbf<?xml version="1.0"' + b' ' * 10000
                       + b' encoding="idna"?>')
        raw = _replace_declaration(_make_source_epub(), 'OEBPS/nav.xhtml',
                                   declaration)
        _opf, _package, _ns, _manifest, spine, metadata = get_spine_documents(raw)
        self.assertEqual(['Chapter One', 'Chapter Two'], [row['label'] for row in metadata['toc']])
        self.assertEqual(2, len(spine))
        raw = _put_member(_make_source_epub(), 'OEBPS/toc.ncx', declaration + _NCX)
        manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                            'media_type': 'application/x-dtbncx+xml'}}
        self.assertEqual(['Chapter One'], [row['label'] for row in get_ncx_points(
            raw, manifest, 'OEBPS/content.opf')])
        raw = _replace_declaration(_make_source_epub(), 'OEBPS/ch1.xhtml',
                                   declaration)
        self.assertIn('Hello synthetic world.', get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])

    def test_unreadable_spine_document_declarations_are_malformed(self):
        for declaration in _SPINE_UNUSABLE_DECLARATIONS:
            with self.subTest(declaration=declaration):
                raw = _replace_declaration(_make_source_epub(), 'OEBPS/ch1.xhtml',
                                           declaration)
                with self.assertRaisesRegex(
                        ValueError, '^Spine document is malformed: OEBPS/ch1.xhtml$'):
                    get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')

    def test_unreadable_built_xhtml_declarations_are_malformed(self):
        built, _report = build_epub_readaloud(
            retained_epub_bytes=_make_source_epub(), audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        for declaration in _UNUSABLE_DECLARATIONS:
            with self.subTest(declaration=declaration):
                raw = _replace_declaration(built, 'OEBPS/ch1.xhtml', declaration)
                with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed'):
                    validate_epub_readaloud(raw)

    def test_unreadable_built_smil_declarations_are_malformed(self):
        built, _report = build_epub_readaloud(
            retained_epub_bytes=_make_source_epub(), audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        for declaration in _UNUSABLE_DECLARATIONS:
            with self.subTest(declaration=declaration):
                raw = _replace_declaration(built, 'OEBPS/ch1.smil', declaration)
                with self.assertRaisesRegex(ValueError, 'Built EPUB SMIL is malformed'):
                    validate_epub_readaloud(raw)

    def test_unreadable_retained_container_declarations_are_malformed(self):
        # get_spine_documents normally parses container.xml first and refuses
        # it as a package (#2375), so bypass that read to exercise the build's
        # own retained-container handler.
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            opf_path, package = er.get_epub_package(archive)
        for declaration in _UNUSABLE_DECLARATIONS:
            with self.subTest(declaration=declaration):
                raw = _replace_declaration(
                    source, 'META-INF/container.xml', declaration)
                with patch_family((norn_epub_xml_safety, norn_readaloud_navigation),
                                  'get_epub_package',
                                  return_value=(opf_path, package)):
                    with self.assertRaisesRegex(
                            ValueError, 'Retained EPUB container is malformed'):
                        build_epub_readaloud(
                            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                            audio_filename='audiobook.mp3',
                            script_entries=_script_entries())


_LEGACY_CHAPTER_ENCODINGS = (
    ('shift_jis', 'shift_jis', '日本語'),
    ('euc-jp', 'euc-jp', '日本語'),
    ('gb18030', 'gb18030', '中文'),
    ('big5', 'big5', '中文'),
    ('utf-7', 'utf-7', 'Café'),
)
# Ordinary encodings stay the control group: they were already readable, so
# the fix must not change their segment text, ids or export output.
_CHAPTER_ENCODING_CONTROLS = (
    ('utf8', 'utf-8', 'Café'),
    ('utf16-bom-utf16-declaration', 'utf-16', 'Café'),
    ('utf16-le-no-bom', 'utf-16-le', 'Café'),
    ('utf16-be-no-bom', 'utf-16-be', 'Café'),
)


def _chapter_markup(*, encoding, word, hidden=False, namespace=True):
    """Synthetic XHTML chapter with a declared codec and known fragment ids."""
    hidden_p = ('<p id="hidden" hidden="">Hidden synthetic text.</p>'
                if hidden else '')
    xmlns = ' xmlns="http://www.w3.org/1999/xhtml"' if namespace else ''
    return (f'<?xml version="1.0" encoding="{encoding}"?>'
            f'<html{xmlns}><head><title>Chapter One</title></head><body>'
            f'<h1 id="h1">Chapter One</h1>'
            f'<p id="p1">Synthetic {word} line.</p>'
            f'{hidden_p}'
            f'<p id="p2">Second synthetic line.</p></body></html>')


class LegacyDeclaredChapterEncodingTests(unittest.TestCase):
    """#2450: read-aloud reads chapters in the codecs extraction already reads."""

    def _legacy_book(self, label, codec, word, *, hidden=False):
        encoding = 'utf_16' if label == 'utf16-bom-utf16-declaration' else codec
        markup = _chapter_markup(encoding=encoding, word=word, hidden=hidden)
        return _put_member(_make_source_epub(), 'OEBPS/ch1.xhtml',
                           markup.encode(codec))

    def test_declared_chapters_render_segments_and_fragment_ids(self):
        for label, codec, word in (_LEGACY_CHAPTER_ENCODINGS
                                   + _CHAPTER_ENCODING_CONTROLS):
            with self.subTest(case=label):
                raw = self._legacy_book(label, codec, word)
                root, segments, full_text = get_xhtml_segments(
                    raw, 'OEBPS/ch1.xhtml')
                self.assertEqual('{%s}html' % er.XHTML_NS, root.tag)
                self.assertEqual(['h1', 'p1', 'p2'],
                                 [segment['fragment'] for segment in segments])
                self.assertEqual(
                    ['Chapter One', f'Synthetic {word} line.',
                     'Second synthetic line.'],
                    [segment['text'] for segment in segments])
                self.assertEqual(
                    'Chapter One\nSynthetic %s line.\nSecond synthetic line.'
                    % word, full_text)
                self.assertNotIn('\ufffd', full_text)

    def test_declared_chapter_text_matches_the_utf8_control(self):
        from routers.script import extract_epub_text
        for label, codec, word in (_LEGACY_CHAPTER_ENCODINGS
                                   + _CHAPTER_ENCODING_CONTROLS):
            with self.subTest(case=label):
                control = _put_member(
                    _make_source_epub(), 'OEBPS/ch1.xhtml',
                    _chapter_markup(encoding='utf-8', word=word,
                                    hidden=True).encode('utf-8'))
                control_text = extract_epub_text(
                    'synthetic.epub', archive_bytes=control)
                control_segments = [
                    segment['text'] for segment in get_xhtml_segments(
                        control, 'OEBPS/ch1.xhtml')[1]]
                self.assertNotIn('Hidden synthetic text.', control_text)
                raw = self._legacy_book(label, codec, word, hidden=True)
                extracted = extract_epub_text(
                    'synthetic.epub', archive_bytes=raw)
                segments = [
                    segment['text'] for segment in get_xhtml_segments(
                        raw, 'OEBPS/ch1.xhtml')[1]]
                self.assertEqual(control_text, extracted)
                self.assertEqual(control_segments, segments)
                self.assertNotIn('Hidden synthetic text.', extracted)
                self.assertNotIn('Hidden synthetic text.', '\n'.join(segments))

    def test_declared_chapter_exports_and_validates(self):
        for label, codec, word in (_LEGACY_CHAPTER_ENCODINGS
                                   + _CHAPTER_ENCODING_CONTROLS):
            with self.subTest(case=label):
                raw = self._legacy_book(label, codec, word, hidden=True)
                entries = []
                frame = 0
                for path in ('OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'):
                    _root, segments, _full = get_xhtml_segments(raw, path)
                    for segment in segments:
                        entries.append({
                            'index': len(entries),
                            'prepared_text': segment['text'],
                            'start_frame': frame,
                            'end_frame': frame + 24000,
                            'sample_rate': 24000})
                        frame += 24240
                built, report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=entries)
                self.assertEqual(2, report['spine_documents'])
                self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    xhtml = archive.read('OEBPS/ch1.xhtml').decode('utf-8')
                    smil = archive.read('OEBPS/ch1.smil').decode('utf-8')
                self.assertTrue(xhtml.startswith(
                    '<?xml version="1.0" encoding="UTF-8"?>'))
                self.assertNotIn('encoding="%s"' % codec, xhtml)
                self.assertIn('Synthetic %s line.' % word, xhtml)
                for fragment in ('#h1', '#p1', '#p2'):
                    self.assertIn(fragment, smil)
                self.assertNotIn('#hidden', smil)

    def test_declared_chapter_keeps_malformed_and_unusable_refusals(self):
        body = _chapter_markup(encoding='shift_jis', word='日本語')
        malformed = body.replace('</p>', '</div>', 1).encode('shift_jis')
        wrong_utf16 = _chapter_markup(
            encoding='utf-16', word='Café').encode('cp1252')
        no_namespace = _chapter_markup(
            encoding='shift_jis', word='日本語', namespace=False).encode('shift_jis')
        lone_surrogate = (
            b'<?xml version="1.0" encoding="utf-7"?>'
            b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            b'<p>Synthetic +2AA- line.</p></body></html>')
        cases = (
            ('unknown-codec', body.replace('shift_jis', 'bogus').encode('shift_jis')),
            ('punycode', body.replace('shift_jis', 'punycode').encode('shift_jis')),
            ('malformed-xml', malformed),
            ('wrong-utf16-over-8bit', wrong_utf16),
            ('utf7-lone-surrogate', lone_surrogate),
        )
        for label, payload in cases:
            with self.subTest(case=label):
                raw = _put_member(_make_source_epub(), 'OEBPS/ch1.xhtml',
                                  payload)
                with self.assertRaisesRegex(
                        ValueError,
                        '^Spine document is malformed: OEBPS/ch1.xhtml$'):
                    get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        raw = _put_member(_make_source_epub(), 'OEBPS/ch1.xhtml',
                          no_namespace)
        with self.assertRaisesRegex(
                ValueError,
                '^Spine document is not in the XHTML namespace: OEBPS/ch1.xhtml$'):
            get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        raw = self._legacy_book(*_LEGACY_CHAPTER_ENCODINGS[0])
        with self.assertRaisesRegex(ValueError, 'exceeds 64-byte limit'):
            get_xhtml_segments(raw, 'OEBPS/ch1.xhtml', max_xml_bytes=64)


def _retained_page(*, encoding, title, body, with_ops=False):
    """Synthetic retained XHTML page encoded in ``encoding``."""
    ops = ' xmlns:epub="http://www.idpf.org/2007/ops"' if with_ops else ''
    markup = (f'<?xml version="1.0" encoding="{encoding}"?>'
              f'<html xmlns="http://www.w3.org/1999/xhtml"{ops}>'
              f'<head><title>{title}</title></head><body>{body}</body></html>')
    return markup.encode(encoding)


_COVER_PAGE_BODY = ('<div id="cover-page"><img src="cover.jpg" '
                    'alt="表紙"/></div>')
_AUX_PAGE_BODY = ('<p id="aux-p">補助ページ</p>'
                  '<p id="aux-hidden" hidden="">Hidden auxiliary note.</p>'
                  '<p><a href="ch2.xhtml">第二章</a></p>')
_LEGACY_NAV_BODY = ('<nav epub:type="toc"><ol>'
                    '<li><a href="ch1.xhtml">第一章</a></li>'
                    '<li><a href="ch2.xhtml">第二章</a></li>'
                    '</ol></nav>')


def _with_retained_pages(archive_bytes, encoding):
    """Copy with a spine image-only cover, an auxiliary page and matching nav."""
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as source:
        opf = source.read('OEBPS/content.opf').decode('utf-8')
    opf = opf.replace(
        '<item id="cover"',
        '<item id="coverpage" href="cover.xhtml" '
        'media-type="application/xhtml+xml"/>'
        '<item id="aux" href="aux.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="cover"')
    opf = opf.replace('<spine>', '<spine><itemref idref="coverpage"/>')
    raw = _put_member(archive_bytes, 'OEBPS/content.opf', opf.encode('utf-8'))
    raw = _put_member(raw, 'OEBPS/cover.xhtml', _retained_page(
        encoding=encoding, title='表紙', body=_COVER_PAGE_BODY))
    raw = _put_member(raw, 'OEBPS/aux.xhtml', _retained_page(
        encoding=encoding, title='補助', body=_AUX_PAGE_BODY))
    return _put_member(raw, 'OEBPS/nav.xhtml', _retained_page(
        encoding=encoding, title='目次', body=_LEGACY_NAV_BODY, with_ops=True))


class RetainedLegacyXhtmlExportTests(unittest.TestCase):
    """#2503: copied auxiliary/nav XHTML is UTF-8 before output validation."""

    def _build(self, raw):
        return build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_legacy_auxiliary_pages_export_like_the_utf8_control(self):
        cases = (
            ('shift_jis', _with_retained_pages(_make_source_epub(), 'shift_jis')),
            ('utf8-control', _with_retained_pages(_make_source_epub(), 'utf-8')),
        )
        outputs = {}
        for label, raw in cases:
            with self.subTest(case=label):
                built, report = self._build(raw)
                self.assertEqual(2, report['spine_documents'])
                self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])
                outputs[label] = built
        with zipfile.ZipFile(io.BytesIO(outputs['shift_jis'])) as legacy, \
                zipfile.ZipFile(io.BytesIO(outputs['utf8-control'])) as control:
            self.assertEqual(b'\xff\xd8\xff\xe0\xff\xd9',
                             legacy.read('OEBPS/cover.jpg'))
            self.assertEqual(['OEBPS/ch1.smil', 'OEBPS/ch2.smil'],
                             sorted(name for name in legacy.namelist()
                                    if name.endswith('.smil')))
            for name in ('OEBPS/cover.xhtml', 'OEBPS/aux.xhtml',
                         'OEBPS/nav.xhtml'):
                legacy_bytes = legacy.read(name)
                control_bytes = control.read(name)
                self.assertNotIn(b'shift_jis', legacy_bytes)
                self.assertIn(b'encoding="utf-8"', legacy_bytes)
                legacy_root = ET.fromstring(legacy_bytes)
                control_root = ET.fromstring(control_bytes)
                # Same namespace, ids, references, hidden attributes and text
                # as the already-valid UTF-8 control.
                self.assertEqual(control_root.tag, legacy_root.tag)
                self.assertEqual(''.join(control_root.itertext()),
                                 ''.join(legacy_root.itertext()))
            cover = ET.fromstring(legacy.read('OEBPS/cover.xhtml'))
            cover_div = next(el for el in cover.iter()
                             if el.get('id') == 'cover-page')
            image = next(el for el in cover_div.iter()
                         if er._local(el.tag) == 'img')
            self.assertEqual('cover.jpg', image.get('src'))
            self.assertEqual('表紙', image.get('alt'))
            aux = ET.fromstring(legacy.read('OEBPS/aux.xhtml'))
            aux_hidden = next(el for el in aux.iter()
                              if el.get('id') == 'aux-hidden')
            self.assertEqual('', aux_hidden.get('hidden'))
            nav = ET.fromstring(legacy.read('OEBPS/nav.xhtml'))
            nav_element = next(el for el in nav.iter()
                               if er._local(el.tag) == 'nav')
            self.assertEqual('toc', nav_element.get(
                '{http://www.idpf.org/2007/ops}type'))
            links = [(el.get('href'), ''.join(el.itertext()))
                     for el in nav.iter() if er._local(el.tag) == 'a']
            self.assertEqual([('ch1.xhtml', '第一章'),
                              ('ch2.xhtml', '第二章')], links)

    def test_legacy_navigation_document_exports_in_the_same_copy_path(self):
        nav = _retained_page(encoding='shift_jis', title='目次',
                             body=_LEGACY_NAV_BODY, with_ops=True)
        raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml', nav)
        built, report = self._build(raw)
        self.assertEqual(2, report['spine_documents'])
        self.assertEqual(2, report['toc_entries'])
        self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            output = archive.read('OEBPS/nav.xhtml')
        self.assertNotIn(b'shift_jis', output)
        self.assertIn('第一章'.encode('utf-8'), output)
        self.assertIn('第二章'.encode('utf-8'), output)
        root = ET.fromstring(output)
        self.assertEqual(['ch1.xhtml', 'ch2.xhtml'],
                         [el.get('href') for el in root.iter()
                          if er._local(el.tag) == 'a'])

    def test_unreadable_auxiliary_xhtml_keeps_the_output_refusal(self):
        # The shared decoder refuses an unusable declaration over non-UTF-8
        # bytes. Those bytes stay retained, so validation still names the
        # malformed built XHTML exactly as before #2503.
        payload = (b'<?xml version="1.0" encoding="bogus"?>'
                   b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
                   + '日本語'.encode('shift_jis') + b'</p></body></html>')
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as source:
            opf = source.read('OEBPS/content.opf').decode('utf-8')
        opf = opf.replace(
            '<item id="cover"',
            '<item id="aux" href="aux.xhtml" '
            'media-type="application/xhtml+xml"/><item id="cover"')
        raw = _put_member(_make_source_epub(), 'OEBPS/content.opf',
                          opf.encode('utf-8'))
        raw = _put_member(raw, 'OEBPS/aux.xhtml', payload)
        with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed'):
            self._build(raw)

    def test_generated_navigation_report_refuses_unlabelled_nested_points(self):
        # #3302: generated NCX entries must not publish an empty EPUB 3 TOC link.
        ncx = _NCX.replace(
            b'</navPoint></navMap>',
            b'<navPoint id="child"><content src="ch2.xhtml"/></navPoint>'
            b'</navPoint></navMap>')
        raw = _add_ncx(_make_source_epub(), ncx, keep_nav=False)
        with self.assertRaisesRegex(ValueError, 'empty label'):
            self._build(raw)

    def test_undecodable_auxiliary_bytes_are_not_replaced(self):
        raw = _with_retained_pages(_make_source_epub(), 'utf-8')
        for encoding, body in (('utf-8', b'caf\xe9'),
                               (None, b'caf\xe9'),
                               ('shift_jis', b'\x95\xe2\x82')):
            declaration = (f'<?xml version="1.0" encoding="{encoding}"?>'.encode()
                           if encoding else b'')
            payload = (declaration
                       + b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
                       + body + b'</p></body></html>')
            with self.subTest(encoding=encoding):
                damaged = _put_member(raw, 'OEBPS/aux.xhtml', payload)
                # #2449: refused by codec and member, not as "Built EPUB XHTML
                # is malformed.".
                codec = encoding or 'utf-8'
                with self.assertRaisesRegex(
                        alignment.EpubMarkupRefusal,
                        f"is not valid {codec}: .*'OEBPS/aux\\.xhtml'"):
                    self._build(damaged)

    def test_malformed_retained_declarations_are_not_normalized(self):
        raw = _with_retained_pages(_make_source_epub(), 'utf-8')
        body = (b'<!DOCTYPE html>\n'
                b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Appendix.'
                b'</p></body></html>')
        start = b'<?xml version="1.0" encoding="'
        oversized = start + b'X' * (
            alignment.EPUB_XML_DECL_MAX_BYTES + 1 - len(start) - 3) + b'"?>'
        declarations = (
            ('invalid encoding syntax', start + b'utf 8"?>' + body),
            ('NUL in encoding', start + b'utf\x00-8"?>' + body),
            ('missing version', b'<?xml encoding="bad\xff" standalone="yes"?>' + body),
            ('unrelated invalid byte', start + b'Unknown-Synthetic" extra="\xff"?>' + body),
            ('malformed declaration with UTF-8 BOM',
             b'\xef\xbb\xbf' + start + b'utf 8"?>' + body),
            ('over the byte limit', oversized + body),
        )
        for case, payload in declarations:
            with self.subTest(case=case):
                malformed = _put_member(raw, 'OEBPS/aux.xhtml', payload)
                with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed'):
                    self._build(malformed)
        nav_body = _retained_page(encoding='utf-8', title='目次',
                                  body=_LEGACY_NAV_BODY, with_ops=True).partition(b'?>')[2]
        utf16 = (start + b'utf 16"?>' + body).decode('ascii').encode('utf-16')
        with self.assertRaisesRegex(ValueError, 'EPUB resource is not well-formed'):
            self._build(_put_member(raw, 'OEBPS/aux.xhtml', utf16))

        for member, page_body in (('OEBPS/aux.xhtml', body),
                                  ('OEBPS/nav.xhtml', nav_body)):
            for case, declaration in (('invalid encoding', start + b'utf 8"?>'),
                                      ('oversized declaration', oversized)):
                with self.subTest(case=case, member=member, bom_count=2):
                    payload = codecs.BOM_UTF8 * 2 + declaration + page_body
                    malformed = _put_member(raw, member, payload)
                    with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed'):
                        self._build(malformed)
            malformed_text = (start + b'utf 8"?>' + page_body).decode('utf-8')
            for encoding, bom in (('utf-16-le', codecs.BOM_UTF16_LE),
                                  ('utf-16-be', codecs.BOM_UTF16_BE)):
                with self.subTest(member=member, encoding=encoding, bom_count=2):
                    payload = bom * 2 + malformed_text.encode(encoding)
                    with self.assertRaisesRegex(ValueError, 'EPUB resource is not well-formed'):
                        self._build(_put_member(raw, member, payload))

    def test_retained_declaration_at_the_read_limit_can_be_normalized(self):
        raw = _with_retained_pages(_make_source_epub(), 'utf-8')
        start = b'<?xml version="1.0"'
        end = b'encoding="bogus"?>'
        padding = b' ' * (alignment.EPUB_XML_DECL_MAX_BYTES - len(start) - len(end))
        body = (b'<!DOCTYPE html>\n'
                b'<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Caf\xc3\xa9.'
                b'</p></body></html>')
        raw = _put_member(raw, 'OEBPS/aux.xhtml', start + padding + end + body)
        built, _ = self._build(raw)
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            self.assertEqual(start + padding + b'encoding="utf-8"?>' + body,
                             archive.read('OEBPS/aux.xhtml'))

    def test_short_declared_encoding_can_be_rewritten_at_the_byte_limit(self):
        raw = _with_retained_pages(_make_source_epub(), 'utf-8')
        start = b'<?xml version="1.0"'
        limit = alignment.EPUB_XML_DECL_MAX_BYTES
        for member in ('OEBPS/aux.xhtml', 'OEBPS/nav.xhtml'):
            links = ('<nav epub:type="toc"><ol><li><a href="ch1.xhtml">Open</a>'
                     '</li></ol></nav>' if member.endswith('/nav.xhtml') else '')
            body = ('<!DOCTYPE html><html xmlns="http://www.w3.org/1999/xhtml" '
                    'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    f'{links}<p>Café.</p></body></html>')
            for declared, codec in (('L1', 'latin-1'), ('X', 'utf-8')):
                end = f' encoding="{declared}" standalone="yes"?>'.encode('ascii')
                padding = b' ' * (limit - len(start) - len(end))
                with self.subTest(member=member, declared=declared):
                    payload = start + padding + end + body.encode(codec)
                    built, _ = self._build(_put_member(raw, member, payload))
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        self.assertEqual(
                            b'<?xml version="1.0" encoding="utf-8" standalone="yes"?>'
                            + body.encode('utf-8'),
                            archive.read(member))
                    oversized = start + b' ' + padding + end + body.encode(codec)
                    with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed'):
                        self._build(_put_member(raw, member, oversized))

    def test_retained_declarations_conflicting_with_byte_encoding_keep_refusal(self):
        raw = _with_retained_pages(_make_source_epub(), 'utf-8')
        for member in ('OEBPS/aux.xhtml', 'OEBPS/nav.xhtml'):
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                page = archive.read(member).decode('utf-8')
            for actual, bom, declared in (
                    ('utf-8', b'', 'UTF-16'),
                    ('utf-16-le', codecs.BOM_UTF16_LE, 'UTF-8'),
                    ('utf-16-be', codecs.BOM_UTF16_BE, 'UTF-8'),
                    ('utf-16-le', codecs.BOM_UTF16_LE, 'UTF-16BE'),
                    ('utf-16-be', codecs.BOM_UTF16_BE, 'UTF-16LE'),
                    ('utf-16-le', b'', 'UTF-16BE'),
                    ('utf-16-be', b'', 'UTF-16LE')):
                with self.subTest(member=member, actual=actual, bom=bom, declared=declared):
                    refusal = ('Built EPUB XHTML is malformed' if actual == 'utf-8'
                               else 'EPUB resource is not well-formed')
                    if member == 'OEBPS/nav.xhtml' and actual == 'utf-8':
                        refusal = 'declares UTF-16.*OEBPS/nav.xhtml'
                    payload = bom + page.replace(
                        'encoding="utf-8"', f'encoding="{declared}"', 1).encode(actual)
                    with self.assertRaisesRegex(ValueError, refusal):
                        self._build(_put_member(raw, member, payload))

    def test_retained_transport_normalization_preserves_original_decoding(self):
        raw = _with_retained_pages(_make_source_epub(), 'utf-8')
        control, _ = self._build(raw)
        for member in ('OEBPS/aux.xhtml', 'OEBPS/nav.xhtml'):
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                original = archive.read(member).decode('utf-8')
            with zipfile.ZipFile(io.BytesIO(control)) as archive:
                expected = archive.read(member)
            for actual, bom, declared in (
                    ('utf-8', codecs.BOM_UTF8, 'UTF-8'),
                    ('utf-8', codecs.BOM_UTF8, 'UTF-16'),
                    ('utf-8', codecs.BOM_UTF8, 'bogus'),
                    ('utf-16-le', codecs.BOM_UTF16_LE, 'UTF-16'),
                    ('utf-16-be', codecs.BOM_UTF16_BE, 'UTF-16'),
                    ('utf-16-le', b'', 'UTF-16LE'),
                    ('utf-16-be', b'', 'UTF-16BE')):
                with self.subTest(member=member, actual=actual, bom=bom, declared=declared):
                    page = original.replace(
                        'encoding="utf-8"', f'encoding="{declared}"', 1)
                    built, _ = self._build(_put_member(raw, member, bom + page.encode(actual)))
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        self.assertEqual(expected, archive.read(member))

            # A conflicting single-byte declaration must not override the
            # UTF-8 BOM in the retained document or in the exported nav.
            body = ('<nav epub:type="toc"><ol><li><a href="ch1.xhtml">Open</a>'
                    '</li></ol></nav>' if member.endswith('/nav.xhtml') else '<p>Appendix</p>')
            payload = codecs.BOM_UTF8 + _retained_page(
                encoding='utf-8', title='Café', body=body, with_ops=True
            ).replace(b'utf-8', b'windows-1252', 1).replace(
                b'?>', b'?>\n<!DOCTYPE html>', 1)
            with self.subTest(member=member, declared='windows-1252'):
                built, _ = self._build(_put_member(raw, member, payload))
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertEqual(payload[3:].replace(b'windows-1252', b'utf-8', 1),
                                     archive.read(member))

    def test_retained_literal_replacement_character_survives(self):
        raw = _with_retained_pages(_make_source_epub(), 'utf-8')
        auxiliary = _retained_page(encoding='utf-8', title='Appendix',
                                   body='<p>Café. Literal \ufffd.</p>')
        control, _ = self._build(_put_member(raw, 'OEBPS/aux.xhtml', auxiliary))
        with zipfile.ZipFile(io.BytesIO(control)) as archive:
            expected = archive.read('OEBPS/aux.xhtml')
        self.assertIn('Café. Literal \ufffd.', ''.join(ET.fromstring(expected).itertext()))
        uppercase = auxiliary.replace(b'"utf-8"', b'"UTF-8"', 1)
        for label, payload, usable in (
                ('unusable declaration', auxiliary.replace(b'"utf-8"', b'"bogus"', 1), False),
                ('uppercase declaration without BOM', uppercase, True),
                ('UTF-8 BOM and uppercase declaration', codecs.BOM_UTF8 + uppercase, True),
                ('single UTF-16 BOM', auxiliary.decode('utf-8').replace(
                    'encoding="utf-8"', 'encoding="utf-16"', 1).encode('utf-16'), True)):
            with self.subTest(case=label):
                _, declared_usable = nanahoshi_epub_markup_cleanup._read_epub_markup(payload, errors='strict')
                self.assertIs(usable, declared_usable)
                built, _ = self._build(_put_member(raw, 'OEBPS/aux.xhtml', payload))
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertEqual(expected, archive.read('OEBPS/aux.xhtml'))


def _add_ncx(archive_bytes, ncx_bytes, *, keep_nav,
             media_type='application/x-dtbncx+xml', spine_toc=True):
    """Return a copy with an NCX member; drop the nav reader when asked."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as source, \
            zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            if not keep_nav and info.filename == 'OEBPS/nav.xhtml':
                continue
            data = source.read(info)
            if info.filename == 'OEBPS/content.opf':
                text = data.decode('utf-8')
                if not keep_nav:
                    text = text.replace(
                        '<item id="nav" href="nav.xhtml" '
                        'media-type="application/xhtml+xml" properties="nav"/>', '')
                text = text.replace(
                    '</manifest>',
                    f'<item id="ncx" href="toc.ncx" '
                    f'media-type="{media_type}"/></manifest>')
                if spine_toc:
                    text = text.replace('<spine>', '<spine toc="ncx">')
                data = text.encode('utf-8')
            target.writestr(info, data)
        target.writestr('OEBPS/toc.ncx', ncx_bytes)
    return buffer.getvalue()


class MislabelledPackageDocumentTests(unittest.TestCase):
    """#2707 review 3 L2: package metadata UTF-8 contradicts is read as declared."""

    def test_a_package_document_or_container_its_utf8_contradicts_is_read(self):
        # The contradicted-declaration refusal ran on the container and the
        # package document too, so a book whose OPF declares ISO-8859-1 over
        # UTF-8 in dc:title failed in extraction and read-aloud export while
        # load_epub read it. They hold metadata, not narration, so every
        # reader reads them as declared, as on main.
        from routers.script import extract_epub_text
        utf8 = 'Café señor, crème brûlée, Noël, ça, olé'
        self.assertGreaterEqual(sum(character > '\x7f' for character in utf8),
                                nanahoshi_epub_text_decode._UTF8_CONTRADICTION_MIN_SEQUENCES)
        def container(declaration, text=''):
            # ebooklib needs the rootfile's media type.
            return (f'<?xml version="1.0"{declaration}?><container version="1.0" '
                    'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf" '
                    'media-type="application/oebps-package+xml"/></rootfiles>'
                    f'{text}</container>').encode('utf-8')

        source = _put_member(_make_source_epub(), 'META-INF/container.xml', container(''))
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            opf = archive.read('OEBPS/content.opf').decode('utf-8')
        opf = opf.replace('encoding="UTF-8"', 'encoding="ISO-8859-1"').replace(
            'Synthetic Title', utf8).encode('utf-8')
        rows = (('package document', 'OEBPS/content.opf', opf),
                ('container', 'META-INF/container.xml',
                 container(' encoding="ISO-8859-1"', utf8)))
        for case, name, member in rows:
            with self.subTest(case=case):
                self.assertIn(utf8, alignment.decode_epub_markup(member))
                self.assertIn(utf8.encode().decode('latin-1'),
                              alignment.decode_epub_markup(member, package=True))
                self.assertIsNone(alignment.get_epub_markup_refusal(
                    member, name, package=True))
                raw = _put_member(source, name, member)
                self.assertIn('Hello synthetic world.',
                              extract_epub_text('s.epub', archive_bytes=raw))
                if alignment.EPUB_AVAILABLE:
                    # load_epub needs ebooklib, which the qwen-readalong
                    # workflow does not install. The unit shards run this.
                    with tempfile.TemporaryDirectory() as tmp:
                        path = os.path.join(tmp, 'book.epub')
                        with open(path, 'wb') as handle:
                            handle.write(raw)
                        self.assertIn(
                            'Hello synthetic world.', alignment.load_epub(path))
                built, report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                self.assertEqual(2, report['spine_documents'])
                self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])


    def test_retained_japanese_text_outside_the_latin_declaration(self):
        # Only the nav supplies narrated labels. The package reader still
        # retains the declared reading of a cover and an auxiliary page.
        from routers.script import extract_epub_text
        source = _put_member(
            _with_retained_pages(_make_source_epub(), 'utf-8'),
            'META-INF/container.xml',
            # ebooklib needs the rootfile's media type.
            b'<?xml version="1.0"?><container version="1.0" '
            b'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            b'<rootfile full-path="OEBPS/content.opf" '
            b'media-type="application/oebps-package+xml"/></rootfiles></container>')
        for name in ('OEBPS/nav.xhtml', 'OEBPS/aux.xhtml', 'OEBPS/cover.xhtml'):
            with zipfile.ZipFile(io.BytesIO(source)) as archive:
                member = archive.read(name).replace(
                    b'encoding="utf-8"', b'encoding="ISO-8859-1"')
            with self.subTest(member=name):
                refusal = alignment.get_epub_markup_refusal(member, name)
                self.assertEqual(name != 'OEBPS/cover.xhtml', refusal is not None)
                self.assertIsNone(alignment.get_epub_markup_refusal(
                    member, name, package=True))
                raw = _put_member(source, name, member)
                self.assertIn('Hello synthetic world.',
                              extract_epub_text('s.epub', archive_bytes=raw))
                if alignment.EPUB_AVAILABLE:
                    # load_epub needs ebooklib, which the qwen-readalong
                    # workflow does not install. The unit shards run this.
                    with tempfile.TemporaryDirectory() as tmp:
                        path = os.path.join(tmp, 'book.epub')
                        with open(path, 'wb') as handle:
                            handle.write(raw)
                        self.assertIn(
                            'Hello synthetic world.', alignment.load_epub(path))
                if name == 'OEBPS/nav.xhtml':
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'valid UTF-8.*nav.xhtml'):
                        build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                             audio_filename='audiobook.mp3', script_entries=_script_entries())
                    continue
                built, report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                self.assertEqual(2, report['spine_documents'])
                self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    exported = archive.read(name)
                self.assertIn(b'encoding="utf-8"', exported)
                text = ''.join(ET.fromstring(member).itertext())
                utf8 = ''.join(ET.fromstring(member.replace(
                    b'ISO-8859-1', b'utf-8')).itertext())
                self.assertNotEqual(utf8, text)
                self.assertEqual(text, ''.join(ET.fromstring(exported).itertext()))

    @staticmethod
    def _epub2(source, ncx):
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            opf = archive.read('OEBPS/content.opf').replace(b'version="3.0"', b'version="2.0"')
        return _add_ncx(_put_member(source, 'OEBPS/content.opf', opf), ncx, keep_nav=False)

    def test_bom_ncx_decode_failure_names_the_member(self):
        from routers.script import extract_epub_text
        for name in ('x-bogus', 'idna', 'undefined'):
            with self.subTest(name=name):
                declaration = f'<?xml version="1.0" encoding="{name}"?>'.encode()
                ncx = codecs.BOM_UTF8 + declaration + _NCX.replace(b'Chapter One', 'Café Noël'.encode() + b'\x92')
                raw = self._epub2(_make_source_epub(), ncx)
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal,
                                            r'not valid utf-8.*cannot decode.*OEBPS/toc\.ncx') as caught:
                    build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                         audio_filename='audiobook.mp3', script_entries=_script_entries())
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertIn('Hello synthetic world.', text)
                self.assertIn(str(caught.exception), report['readaloud_warning'])

    def _nav_with_legacy_majority(self, element, *, title=b'Chapter One'):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        legacy = 'Un été à la plage où l’on dîne '.encode('cp1252') * 3
        if element.startswith((b'<h1', b'<h2', b'<h3', b'<h4', b'<h5', b'<h6')):
            doc = (b'<?xml version="1.0" encoding="windows-1252"?>'
                   + nav.replace(b'<body>', b'<body><p>' + legacy + b'</p>')
                        .replace(b'<ol>', element + b'<ol>'))
        else:
            doc = (b'<?xml version="1.0" encoding="windows-1252"?>'
                   + nav.replace(b'<body>', b'<body><p>' + legacy + b'</p>' + element))
        return _put_member(source, 'OEBPS/nav.xhtml', doc.replace(b'Chapter One', title))

    def test_navigation_checks_later_mixed_runs_even_when_legacy_bytes_win_overall(self):
        # Only the second mixed run has a UTF-8 majority.
        label = 'Café Noël'.encode()
        legacy = 'Un été à la plage où l’on dîne '.encode('cp1252') * 3
        runs = ('Café'.encode() + b' \x92\x92<em>' + label + b' ' + label + b'\x92</em><b>' + legacy + b'</b>')
        raw = self._nav_with_legacy_majority(b'<h2>' + runs + b'</h2>')
        built, report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        self.assertEqual([{'resource': 'OEBPS/nav.xhtml', 'reason': 'mixed_navigation_title',
                           'label_position': None}], report.get('encoding_warnings'))
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            root = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
        self.assertEqual('Navigation', ''.join(root.find('.//{*}h2').itertext()))
        raw = self._nav_with_legacy_majority(b'<p>' + runs + b'</p>')
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'mixed encoding.*OEBPS/nav.xhtml'):
            build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                 audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_mixed_navigation_prose_alone_does_not_drop_spoken_titles(self):
        from routers.script import extract_epub_text
        from tests.test_epub_readaloud_title_prefix import _build
        for tail in (b'\x92', b' <em>x\x92</em>'):
            raw = self._nav_with_legacy_majority(b'<p>' + 'Café Noël'.encode() + tail + b'</p>', title=b'Prologue')
            text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
            self.assertIn('Prologue', text)
            self.assertEqual(text, extract_epub_text('s.epub', archive_bytes=raw))
            self.assertEqual(['selected_epub3_navigation'], [
                row['reason'] for row in report['rows'] if row['kind'] == 'navigation_source'])
            self.assertFalse([row for row in report['rows'] if row['kind'] == 'encoding_warning'])
            for qwen in (False, True):
                with self.subTest(tail=tail, qwen=qwen):
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'mixed encoding.*OEBPS/nav.xhtml') as caught:
                        _build(raw, text.split('\n\n'), qwen=qwen)
                    self.assertIn(str(caught.exception), report.get('readaloud_warning', ''))

    def _check_navigation_reading(self, name, label, codec, *, recovered=True, mixed_title=None):
        from routers.script import extract_epub_text
        source = _make_single_chapter_epub(
            er.XHTML_MEDIA_TYPE, f'<html xmlns="{er.XHTML_NS}"><body>'
            '<h1><img alt=""/></h1><p>Body text.</p></body></html>')
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        for member, template in (('OEBPS/nav.xhtml', nav), ('OEBPS/toc.ncx', _NCX)):
            with self.subTest(member=member, label=label, name=name, codec=codec):
                doc = (f'<?xml version="1.0" encoding="{name}"?>'.encode()
                       + template.replace(b'Chapter One', label.encode(codec)))
                expected = [(member, 'recovered_utf8')] if recovered else []
                if mixed_title:
                    expected.insert(0, (member, 'mixed_navigation_title'))
                    if template == _NCX:
                        doc = doc.replace(b'<navMap>', b'<docTitle><text>' + mixed_title
                                          + b'</text></docTitle><navMap>')
                    else:
                        doc = doc.replace(b'<ol>', b'<h1>' + mixed_title + b'</h1><ol>')
                raw = (self._epub2(source, doc) if template == _NCX else _put_member(source, member, doc))
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertEqual(label + '\n\nBody text.', text)
                self.assertEqual(text, extract_epub_text('s.epub', archive_bytes=raw))
                self.assertEqual(expected, [
                    (r['resource'], r['reason']) for r in report['rows'] if r['kind'] == 'encoding_warning'])
                self.assertNotIn('readaloud_warning', report)
                entries = [dict(index=i, prepared_text=line, start_frame=i * 12000,
                                end_frame=(i + 1) * 12000, sample_rate=24000)
                           for i, line in enumerate(text.split('\n\n'))]
                built, exported = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=entries)
                self._assert_nav_label(built, label)
                if mixed_title:
                    self.assertEqual([(member, 'mixed_navigation_title')], [
                        (r['resource'], r['reason']) for r in exported['encoding_warnings']])
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        self.assertIn(b'>Navigation<', archive.read(member))
                if not recovered and template == _NCX:
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        self.assertEqual(doc, archive.read(member))

    def test_navigation_recovers_unknown_but_valid_declarations(self):
        self._check_navigation_reading('ISO-8859-1', 'Café Noël', 'utf-8')
        self._check_navigation_reading('x-unknown', 'Café Noël', 'utf-8')
        for label in (b'', b'Chapter One'):
            doc = b'<?xml version="1.0" encoding="x-unknown"?>' + _NCX.replace(b'Chapter One', label)
            prepared, warnings = alignment.get_epub_navigation_import_bytes(doc, 'toc.ncx')
            self.assertEqual([], warnings)
            self.assertEqual('utf-8', alignment.get_epub_declared_encoding(prepared)[0].lower())
            self.assertEqual(label.decode(), ET.fromstring(prepared).find('.//{*}text').text or '')
        for declaration, data in ((b'x-unknown', b'bad\x92'), (b'x unknown', b'Good'), (b'idna', b'Good')):
            doc = b'<?xml version="1.0" encoding="' + declaration + b'"?>' + _NCX.replace(b'Chapter One', data)
            self.assertEqual((doc, []), alignment.get_epub_navigation_import_bytes(doc, 'toc.ncx'))

    def test_navigation_recovers_single_reading_and_long_chinese_titles(self):
        for name in ('GBK', 'GB18030'):
            self._check_navigation_reading(name, '第一章', 'utf-8')
            self._check_navigation_reading(name, '终章' * 4, 'utf-8')
            self._check_navigation_reading(name, '第一章', 'gbk', recovered=False)

    def test_navigation_reads_multibyte_declarations_in_both_formats(self):
        for name in ('GB2312', 'Shift_JIS', 'EUC-JP', 'Big5', 'EUC-KR'):
            self._check_navigation_reading(name, '第一章', 'utf-8')
            self._check_navigation_reading(name, '第一章', name, recovered=False)
        self._check_navigation_reading('Shift_JIS', '第一章 はじめに', 'utf-8')
        self._check_navigation_reading('GB2312', '终章' * 4, 'utf-8')

    def test_navigation_preserves_legacy_punctuation_and_recovers_latin_titles(self):
        for label in ('Я', 'Он', 'Она', 'Глава 1'):
            self._check_navigation_reading('windows-1251', label, 'cp1251', recovered=False)
        self._check_navigation_reading('windows-1251', 'Été', 'utf-8')
        self._check_navigation_reading('windows-1251', 'été', 'utf-8')
        self._check_navigation_reading('windows-1251', 'И', 'utf-8')
        self._check_navigation_reading('windows-1251', ' '.join(['Ünïcödé Tïtlé'] * 60), 'utf-8')
        self._check_navigation_reading('windows-1251', 'Café Noël', 'utf-8')

    def test_navigation_reads_the_label_after_replacing_the_only_legacy_title(self):
        heading = '«'.encode() + 'Оглавление'.encode('cp1251') + '»'.encode()
        self._check_navigation_reading('windows-1251', 'Глава 1', 'utf-8', mixed_title=heading)

    def test_navigation_refuses_conflicting_utf16_and_short_japanese_labels(self):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        for name, label in (('UTF-16', 'Café'), ('UTF-16BE', 'Foreword'),
                            *((codec, text) for codec in ('Shift_JIS', 'CP932')
                              for text in ('はじめに', '日本', 'あ山', '日本αβ'))):
            for member, template in (('OEBPS/nav.xhtml', nav), ('OEBPS/toc.ncx', _NCX)):
                with self.subTest(member=member, name=name, label=label):
                    doc = (f'<?xml version="1.0" encoding="{name}"?>'.encode()
                           + template.replace(b'Chapter One', label.encode()))
                    raw = (self._epub2(source, doc) if template == _NCX else _put_member(source, member, doc))
                    self.assertEqual((None, []), alignment.get_epub_navigation_import_bytes(doc, member))
                    text = self._assert_navigation_refused(raw, member, 'declares ' + name, skipped=True)
                    self.assertNotIn(label, text)
                    if not name.startswith('UTF'):
                        self.assertNotIn(label.encode().decode(name), text)

    def test_unused_ncx_encoding_refusal_preserves_epub3_navigation_with_report(self):
        import asyncio
        from routers.script import extract_epub_text
        from tests.test_upload_publication_source import UploadPublicationSourceTests

        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            opf = archive.read('OEBPS/content.opf').replace(
                b'</manifest>',
                b'<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/></manifest>',
            ).replace(b'<spine>', b'<spine toc="ncx">')
        base = _put_member(source, 'OEBPS/content.opf', opf)
        upload_helper = UploadPublicationSourceTests()

        async def upload_once(raw_epub, *, include_report):
            async with upload_helper.environment() as (_, uploads, client):
                response = await client.post(
                    '/api/upload',
                    params={'select_active': 'false', 'include_extraction_report': str(include_report).lower()},
                    files={'file': ('unused-ncx.epub', raw_epub, 'application/epub+zip')},
                )
                return response.status_code, response.json(), len(list(uploads.glob('*.txt')))

        for name, label in (('UTF-16LE', 'Spare contents'), ('Shift_JIS', 'はじめに')):
            ncx = f'<?xml version="1.0" encoding="{name}"?>'.encode() + _NCX.replace(b'Chapter One', label.encode())
            raw = _put_member(base, 'OEBPS/toc.ncx', ncx)
            for include_report in (False, True):
                with self.subTest(name=name, upload_report=include_report):
                    status, body, text_files = asyncio.run(upload_once(raw, include_report=include_report))
                    self.assertEqual(200, status)
                    self.assertEqual(1, text_files)
                    self.assertEqual(include_report, 'extraction_report' in body)
                    if include_report:
                        self.assertIn('OEBPS/toc.ncx', body['extraction_report'].get('readaloud_warning', ''))
            with self.subTest(name=name):
                plain = extract_epub_text('s.epub', archive_bytes=raw)
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertEqual(plain, text)
                self.assertIn('Chapter One', text)
                self.assertIn('Hello synthetic world.', text)
                self.assertIn('OEBPS/toc.ncx', report.get('readaloud_warning', ''))
                self.assertIn(name, report.get('readaloud_warning', ''))
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'declares ' + name + '.*OEBPS/toc.ncx'):
                    build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                         audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_navigation_preserves_shift_jis_dual_decoding_with_warning(self):
        from routers.script import extract_epub_text
        for name in ('Shift_JIS', 'CP932'):
            self._check_navigation_reading(name, '讀書', name, recovered=False)
            for label, alternate in (('讀･', '椥'), ('譏･', '春')):
                self._check_navigation_collision(name, label, alternate)
            # A narrow Japanese common-character margin (< 0.25) keeps declared labels with a warning.
            valid_labels = ('譌･', '蟄ｸ', '隴乗律')
            source = _make_single_chapter_epub(
                er.XHTML_MEDIA_TYPE, f'<html xmlns="{er.XHTML_NS}"><body>'
                '<p>First.</p><p id="p2">Second.</p><p id="p3">Third.</p></body></html>')
            with zipfile.ZipFile(io.BytesIO(source)) as archive:
                nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
            nav_links = ''.join(f'<li><a href="ch1.xhtml#p{i}">{lbl}</a></li>' if i > 1
                                else f'<li><a href="ch1.xhtml">{lbl}</a></li>'
                                for i, lbl in enumerate(valid_labels, 1))
            ncx_points = ''.join(
                f'<navPoint id="n{i}" playOrder="{i}"><navLabel><text>{lbl}</text></navLabel>'
                f'<content src="ch1.xhtml{f"#p{i}" if i > 1 else ""}"/></navPoint>'
                for i, lbl in enumerate(valid_labels, 1))
            nav_body = re.sub(rb'<ol>.*?</ol>', b'<ol>' + nav_links.encode(name) + b'</ol>', nav, flags=re.S)
            ncx_body = re.sub(rb'<navMap>.*?</navMap>', b'<navMap>' + ncx_points.encode(name) + b'</navMap>',
                              _NCX, flags=re.S)
            for member, body in (('OEBPS/nav.xhtml', nav_body), ('OEBPS/toc.ncx', ncx_body)):
                with self.subTest(member=member, name=name, margin='narrow'):
                    doc = f'<?xml version="1.0" encoding="{name}"?>'.encode() + body
                    raw = self._epub2(source, doc) if member.endswith('ncx') else _put_member(source, member, doc)
                    text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                    for lbl in valid_labels:
                        self.assertIn(lbl, text)
                    expected = [(member, 'ambiguous_navigation_encoding')]
                    self.assertEqual(expected, [(r['resource'], r['reason']) for r in report['rows']
                                                if r['kind'] == 'encoding_warning'])
                    entries = [dict(index=i, prepared_text=line, start_frame=i * 12000,
                                    end_frame=(i + 1) * 12000, sample_rate=24000)
                               for i, line in enumerate(text.split('\n\n'))]
                    built, exported = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3', script_entries=entries)
                    self.assertEqual(expected, [(r['resource'], r['reason'])
                                                for r in exported.get('encoding_warnings', [])])
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        root = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
                        self.assertEqual(list(valid_labels), [''.join(a.itertext()).strip()
                                                              for a in root.findall('.//{*}a')])

    def test_navigation_repetition_does_not_establish_an_encoding(self):
        for name, alternate in (('Shift_JIS', '春'), ('CP932', '春'), ('windows-1251', 'À la porte')):
            with self.subTest(name=name):
                links = ''.join(f'<li><a href="c{i}">{alternate}</a></li>' for i in range(8))
                doc = (f'<?xml version="1.0" encoding="{name}"?>'
                       '<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
                       f'<ol>{links}</ol></nav></body></html>').encode()
                if name == 'windows-1251':
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'valid UTF-8'):
                        alignment.get_epub_navigation_export_bytes(doc, 'nav.xhtml')
                else:
                    prepared, warnings = alignment.get_epub_navigation_import_bytes(doc, 'nav.xhtml')
                    self.assertEqual([{'resource': 'nav.xhtml', 'reason': 'ambiguous_navigation_encoding'}],
                                     warnings)
                    self.assertEqual(['譏･'] * 8, [a.text for a in ET.fromstring(prepared).iter('a')])
                    self.assertEqual(doc, alignment.get_epub_navigation_export_bytes(doc, 'nav.xhtml'))
        for name in ('Shift_JIS', 'CP932'):
            for count in (8, 9):
                alternating = ['春' if i % 2 == 0 else '昬' for i in range(count)]
                declared_expected = ['譏･' if i % 2 == 0 else '譏ｬ' for i in range(count)]
                nav_links = ''.join(f'<li><a href="c{i}">{lbl}</a></li>' for i, lbl in enumerate(alternating))
                ncx_points = ''.join(
                    f'<navPoint id="p{i}"><navLabel><text>{lbl}</text></navLabel>'
                    f'<content src="c{i}"/></navPoint>' for i, lbl in enumerate(alternating))
                nav_doc = (f'<?xml version="1.0" encoding="{name}"?>'
                           '<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
                           f'<ol>{nav_links}</ol></nav></body></html>').encode()
                ncx_doc = (f'<?xml version="1.0" encoding="{name}"?>'
                           '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
                           f'<navMap>{ncx_points}</navMap></ncx>').encode()
                for member, doc, tag in (('OPS/nav.xhtml', nav_doc, 'a'), ('OPS/toc.ncx', ncx_doc, 'text')):
                    with self.subTest(name=name, count=count, member=member):
                        expected_warn = [{'resource': member, 'reason': 'ambiguous_navigation_encoding'}]
                        prepared, warnings = alignment.get_epub_navigation_import_bytes(doc, member)
                        self.assertEqual(expected_warn, warnings)
                        self.assertEqual(declared_expected, [n.text for n in ET.fromstring(prepared).iter()
                                                             if n.tag.rsplit('}', 1)[-1] == tag])
                        exported_warnings = []
                        self.assertEqual(doc, alignment.get_epub_navigation_export_bytes(
                            doc, member, on_warning=exported_warnings.append))
                        self.assertEqual(expected_warn, exported_warnings)
            # Repeating two common UTF-8 kanji across 9 links stays refused rather than switching to UTF-8.
            repeated_two = ('春', '春', '冬') * 3
            links_two = ''.join(f'<li><a href="c{i}">{lbl}</a></li>' for i, lbl in enumerate(repeated_two))
            doc_two = (f'<?xml version="1.0" encoding="{name}"?>'
                       '<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
                       f'<ol>{links_two}</ol></nav></body></html>').encode()
            self.assertEqual((None, []), alignment.get_epub_navigation_import_bytes(doc_two, 'nav.xhtml'))
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'declares ' + name):
                alignment.get_epub_navigation_export_bytes(doc_two, 'nav.xhtml')
            # Eight or more distinct common UTF-8 Japanese characters still recover cleanly.
            distinct_ten = ('日本', '目次', '上巻', 'あ山', '春', '冬')
            links_ten = ''.join(f'<li><a href="c{i}">{lbl}</a></li>' for i, lbl in enumerate(distinct_ten))
            doc_ten = (f'<?xml version="1.0" encoding="{name}"?>'
                       '<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
                       f'<ol>{links_ten}</ol></nav></body></html>').encode()
            prepared_ten, warnings_ten = alignment.get_epub_navigation_import_bytes(doc_ten, 'nav.xhtml')
            self.assertEqual([{'resource': 'nav.xhtml', 'reason': 'recovered_utf8'}], warnings_ten)
            self.assertEqual(list(distinct_ten), [a.text for a in ET.fromstring(prepared_ten).iter('a')])
            exported_ten = alignment.get_epub_navigation_export_bytes(doc_ten, 'nav.xhtml')
            self.assertEqual(list(distinct_ten), [a.text for a in ET.fromstring(exported_ten).iter('a')])
            # Non-label narrated UTF-8 prose above threshold with ASCII links still recovers UTF-8.
            prose_doc = (f'<?xml version="1.0" encoding="{name}"?>'
                         '<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
                         '<p>日本目次上巻あ山春冬</p><ol><li><a href="c0">Part 1</a></li></ol>'
                         '</nav></body></html>').encode()
            prepared_prose, warnings_prose = alignment.get_epub_navigation_import_bytes(prose_doc, 'nav.xhtml')
            self.assertEqual([{'resource': 'nav.xhtml', 'reason': 'recovered_utf8'}], warnings_prose)
            self.assertIn('日本目次上巻あ山春冬', prepared_prose.decode('utf-8'))

    def test_navigation_japanese_counts_distinct_characters_across_visible_headings_and_links(self):
        for name in ('Shift_JIS', 'CP932'):
            for heading, labels, recover in (
                    ('日本目次上巻あ山春冬', ['日本'], True),
                    ('目次上巻あ山', ['日本'], True),
                    ('', ['上巻', '日本', 'あ山', '目次'], True),
                    ('日本目次上巻春春', ['日本'], False),
                    ('12345678 日本', ['日本'], False),
                    (''.join(f'&#{ord(c)};' for c in '目次上巻あ山'), ['日本'], False),
                    ('', [f'{i}: 日本' for i in range(8)], False)):
                links = ''.join(f'<li><a href="c{i}">{label}</a></li>' for i, label in enumerate(labels))
                points = ''.join(f'<navPoint id="n{i}"><navLabel><text>{label}</text></navLabel>'
                                 f'<content src="c{i}"/></navPoint>' for i, label in enumerate(labels))
                nav = ('<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
                       f'<h1>{heading}</h1><ol>{links}</ol></nav></body></html>')
                ncx = (f'<ncx><docTitle><text>{heading}</text></docTitle>'
                       f'<navMap>{points}</navMap></ncx>')
                for member, body, path in (('nav.xhtml', nav, './/a'), ('toc.ncx', ncx, './/navLabel/text')):
                    with self.subTest(member=member, name=name, heading=heading, labels=labels):
                        doc = (f'<?xml version="1.0" encoding="{name}"?>' + body).encode()
                        prepared, warnings = alignment.get_epub_navigation_import_bytes(doc, member)
                        if not recover:
                            self.assertEqual((None, []), (prepared, warnings))
                            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'declares ' + name):
                                alignment.get_epub_navigation_export_bytes(doc, member)
                            continue
                        self.assertEqual([{'resource': member, 'reason': 'recovered_utf8'}], warnings)
                        exported_warnings = []
                        exported = alignment.get_epub_navigation_export_bytes(
                            doc, member, on_warning=exported_warnings.append)
                        self.assertEqual([], exported_warnings)
                        for data in (prepared, exported):
                            self.assertEqual(labels, [node.text for node in ET.fromstring(data).findall(path)])
            # Inert XHTML containers (<template>, <head>, aria-hidden, hidden) do not corroborate UTF-8 日本.
            for container, expected_recover in (
                    ('<h2>目次上巻あ山春冬</h2>', True),
                    ('<template><h2>目次上巻あ山春冬</h2></template>', False),
                    ('<h2 aria-hidden="true">目次上巻あ山春冬</h2>', False),
                    ('<h2 hidden="hidden">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display: none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none !important">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none;display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:block!important;display:none">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:block;display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none!important;display:block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:/**/none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; color:red; display:">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:bogus">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none !important; display:block block !important">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none !important; display:bogus !important">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; font-family:&quot;Sample;display:block;Text&quot;">目次上巻あ山春冬</h2>', False),
                    ("<h2 style=\"display:none; font-family:'Sample;display:block;Text'\">目次上巻あ山春冬</h2>", False),
                    ('<h2 style="display:none; --fallback:fn(a;display:block;b)">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; --fallback:[a;display:block;b]">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; --fallback:{a;display:block;b}">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; --fallback:fn(a;display:block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; --fallback:fn(a/*);display:block;b*/)">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; /* unclosed; display:block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="font-family:&quot;/*&quot;; display:none; font-family:&quot;*/&quot;">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; font-family:&quot;a\\&quot;;display:block;b&quot;">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; font-family:&quot;a;display:block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; font-family:&quot;a&#10;;display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; font-family:&quot;a\\&#10;;display:block&quot;">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; background:url(a/*);display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; background:url(a\\);display:block)">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; background:url(a\\);display:block;)">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; background:url (a/*);display:block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; background:url/* */(a/*);display:block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; background:url(&quot;a);display:block;c&quot;)">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: image-set(url(data:text/plain,[x) 1x); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: image-set(url(data:text/plain,(x) 1x); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: image-set(url(data:text/plain,a\\)b) 1x); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: ur\\6c (data:text/plain,[x); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: image-set(ur\\6c (data:text/plain,[x) 1x); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: image-set(ur\\6c  (data:text/plain,[x) 1x); display:none">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; --cover:image-set(url(data:text/plain,[x) 1x); display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; --cover:image-set(url(data:text/plain,a\\\\) 1x); display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="--cover: image-set(url(data:text/plain,a\\29 b) 1x); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: image-set(url(data:text/plain,&quot;x) 1x); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: image-set(url(&quot;data:text/plain,[x&quot;) 1x); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: image-set(URL(data:text/plain,[x) 1x); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="--cover: #url(data:text/plain,[x); display:none">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="--cover: @url(data:text/plain,[x); display:none">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="--cover: 1url(data:text/plain,[x); display:none">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="--cover: fn(a\\[b); display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="@unknown {} display:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:block()">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; \u00e9url(a/*);display:block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:!important">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display block block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; --x:fn(a); display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:block !important !important">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:block !invalid">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:block !">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:&quot;block&quot;">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:bloc\u212a">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:bloc\\0">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:bloc\\d800">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:bloc\\110000">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:bl/**/ock">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="displ/**/ay:none">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="displ\\61y:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="displ\\61 y:none">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:block; display:n\\6f ne">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:bl\\6f ck">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:\\62 lock">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:\\000062lock">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:-webkit-box">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:\\-webkit-box">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:block !imp\\6frtant">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:block !/**/important">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="displ\\61y:block!important;display:none">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:run-in">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:list-item flex">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:list-item list-item">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:block block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:flow flow">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:block bogus">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:block flow-root list-item block">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; display:inline flow-root">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:list-item block flow-root">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:flow-root">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:contents">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:initial">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:unset">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:revert">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; display:math">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; color:red; /* ; */ display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; color:\\">目次上巻あ山春冬</h2>', False),
                    ('<h2 style="display:none; -\\61:1; display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; --a:1; display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; \u00e9:1; display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none; -:1; display:block">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:none!important; DISPLAY:Block ! IMPORTANT">目次上巻あ山春冬</h2>', True),
                    ('<h2 style="display:block!important; DISPLAY:None ! Important">目次上巻あ山春冬</h2>', False),
                    ('<h2><span style="display:/* ; */none">目次上巻あ山春冬</span></h2>', False),
                    ('<h2><span style="display:none;display:block">目次上巻あ山春冬</span></h2>', True),
                    ('<div style="display: none"><h2>目次上巻あ山春冬</h2></div>', False),
                    ('<h2><span style="display: none">目次上巻あ山春冬</span></h2>', False)):
                with self.subTest(name=name, container=container):
                    nav_doc = (
                        f'<?xml version="1.0" encoding="{name}"?>'
                        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                        '<head><title>Contents</title></head><body>'
                        f'{container}<nav epub:type="toc"><ol><li><a href="c0">日本</a></li></ol></nav>'
                        '</body></html>'
                    ).encode()
                    prepared, warnings = alignment.get_epub_navigation_import_bytes(nav_doc, 'nav.xhtml')
                    if not expected_recover:
                        self.assertEqual((None, []), (prepared, warnings))
                        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'declares ' + name):
                            alignment.get_epub_navigation_export_bytes(nav_doc, 'nav.xhtml')
                    else:
                        self.assertEqual([{'resource': 'nav.xhtml', 'reason': 'recovered_utf8'}], warnings)
                        exported = alignment.get_epub_navigation_export_bytes(nav_doc, 'nav.xhtml')
                        self.assertEqual(['日本'], [node.text for node in ET.fromstring(exported).findall('.//{*}a')])
            with self.subTest(name=name, container='head-h2'):
                head_h2 = (
                    f'<?xml version="1.0" encoding="{name}"?>'
                    '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                    '<head><title>Contents</title><h2>目次上巻あ山春冬</h2></head><body>'
                    '<nav epub:type="toc"><ol><li><a href="c0">日本</a></li></ol></nav>'
                    '</body></html>'
                ).encode()
                self.assertEqual((None, []), alignment.get_epub_navigation_import_bytes(head_h2, 'nav.xhtml'))
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'declares ' + name):
                    alignment.get_epub_navigation_export_bytes(head_h2, 'nav.xhtml')
            # A strong UTF-8 heading must not override an ambiguous legacy link whose own UTF-8 profile is weak.
            heading_utf8 = '日本目次上巻あ山春冬'.encode()
            ambiguous_link = '譏･'.encode(name)
            nav_ambig = (
                f'<?xml version="1.0" encoding="{name}"?>'.encode()
                + b'<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc"><h1>'
                + heading_utf8 + b'</h1><ol><li><a href="c0">' + ambiguous_link
                + b'</a></li></ol></nav></body></html>'
            )
            ncx_ambig = (
                f'<?xml version="1.0" encoding="{name}"?>'.encode()
                + b'<ncx><docTitle><text>' + heading_utf8
                + b'</text></docTitle><navMap><navPoint id="n0"><navLabel><text>' + ambiguous_link
                + b'</text></navLabel><content src="c0"/></navPoint></navMap></ncx>'
            )
            for member, doc, path in (('nav.xhtml', nav_ambig, './/a'), ('toc.ncx', ncx_ambig, './/navLabel/text')):
                with self.subTest(member=member, name=name, ambiguous_with_strong_heading=True):
                    expected_warn = [{'resource': member, 'reason': 'ambiguous_navigation_encoding'}]
                    prepared, warnings = alignment.get_epub_navigation_import_bytes(doc, member)
                    self.assertEqual(expected_warn, warnings)
                    self.assertEqual(['譏･'], [node.text for node in ET.fromstring(prepared).findall(path)])
                    exported_warnings = []
                    self.assertEqual(doc, alignment.get_epub_navigation_export_bytes(
                        doc, member, on_warning=exported_warnings.append))
                    self.assertEqual(expected_warn, exported_warnings)

    def test_navigation_cp1251_warns_on_ambiguous_labels(self):
        for label, alternate in (('Её', 'Ÿ'), ('ГЂ', 'À'), ('Part 1: Её', 'Part 1: Ÿ'),
                                 ('Unit 2 - ГЂ', 'Unit 2 - À')):
            self._check_navigation_collision('windows-1251', label, alternate)
        self._check_navigation_collision('windows-1251', 'С…', 'х')

    def _check_navigation_collision(self, name, label, alternate):
        from routers.script import extract_epub_text
        encoded = label.encode(name)
        self.assertEqual(alternate.encode(), encoded)
        source = _make_single_chapter_epub(
            er.XHTML_MEDIA_TYPE, f'<html xmlns="{er.XHTML_NS}"><body>'
            '<p>First paragraph.</p><p id="second">Second paragraph.</p></body></html>')
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        for count in (1, 2):
            nav_body, ncx_body = nav, _NCX
            if count == 2:
                nav_body = nav.replace(
                    b'</ol>', b'<li><a href="ch1.xhtml#second">Chapter One</a></li></ol>')
                ncx_body = _NCX.replace(
                    b'</navMap>', b'<navPoint id="n2" playOrder="2"><navLabel><text>Chapter One</text>'
                    b'</navLabel><content src="ch1.xhtml#second"/></navPoint></navMap>')
            for member, body in (('OEBPS/nav.xhtml', nav_body), ('OEBPS/toc.ncx', ncx_body)):
                with self.subTest(member=member, name=name, label=label, count=count):
                    doc = (f'<?xml version="1.0" encoding="{name}"?>'.encode()
                           + body.replace(b'Chapter One', encoded))
                    raw = self._epub2(source, doc) if member.endswith('ncx') else _put_member(source, member, doc)
                    text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                    self.assertEqual(text, extract_epub_text('s.epub', archive_bytes=raw))
                    self.assertEqual(count, text.split('\n\n').count(label))
                    self.assertNotIn(alternate, text)
                    expected = [(member, 'ambiguous_navigation_encoding')]
                    self.assertEqual(expected, [(r['resource'], r['reason']) for r in report['rows']
                                                if r['kind'] == 'encoding_warning'])
                    self.assertIn('two encodings', report.get('readaloud_warning', ''))
                    entries = [dict(index=i, prepared_text=line, start_frame=i * 12000,
                                    end_frame=(i + 1) * 12000, sample_rate=24000)
                               for i, line in enumerate(text.split('\n\n'))]
                    built, exported = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3', script_entries=entries)
                    self.assertEqual(expected, [(r['resource'], r['reason'])
                                                for r in exported.get('encoding_warnings', [])])
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        if member.endswith('ncx'):
                            self.assertEqual(doc, archive.read(member))
                        root = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
                        self.assertEqual([label] * count, [''.join(a.itertext()).strip()
                                                          for a in root.findall('.//{*}a')])

    def test_navigation_cp1251_short_exception_rejects_latin(self):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        for member, template, latin_bytes in (
                ('OEBPS/nav.xhtml', nav, 'À la porte'.encode()),
                ('OEBPS/nav.xhtml', nav, 'AÀ'.encode()),
                ('OEBPS/nav.xhtml', nav, 'Über'.encode()),
                ('OEBPS/toc.ncx', _NCX, 'Café'.encode()),
                ('OEBPS/toc.ncx', _NCX, 'Noël'.encode()),
                ('OEBPS/nav.xhtml', nav, '<span>À</span> la porte'.encode()),
                ('OEBPS/toc.ncx', _NCX, 'À la porte'.encode())):
            with self.subTest(member=member, latin=latin_bytes):
                doc = b'<?xml version="1.0" encoding="windows-1251"?>' + template.replace(b'Chapter One', latin_bytes)
                raw = self._epub2(source, doc) if template == _NCX else _put_member(source, member, doc)
                text = self._assert_navigation_refused(raw, member, 'valid UTF-8', skipped=True)
                self.assertNotIn('ГЂ la porte', text)
        self._check_navigation_reading('windows-1251', 'À côté', 'utf-8')

    def test_navigation_cp1251_latin_heading_and_label_evidence(self):
        from routers.script import extract_epub_text
        source = _make_single_chapter_epub(
            er.XHTML_MEDIA_TYPE, f'<html xmlns="{er.XHTML_NS}"><body>'
            '<h1><img alt=""/></h1><p>Body text.</p></body></html>')
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        # Independent Latin words across visible heading (h1/docTitle) and link recover UTF-8.
        for member, template, tag in (('OEBPS/nav.xhtml', nav, 'h1'), ('OEBPS/toc.ncx', _NCX, 'docTitle'),
                                      ('OEBPS/toc.ncx', _NCX, 'docAuthor')):
            with self.subTest(member=member, tag=tag):
                marker = b'<navMap>' if template == _NCX else b'<ol>'
                content = '<text>Préface</text>' if template == _NCX else 'Préface'
                heading = f'<{tag}>{content}</{tag}>'.encode() + marker
                doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       + template.replace(marker, heading, 1).replace(b'Chapter One', 'Café'.encode()))
                raw = self._epub2(source, doc) if template == _NCX else _put_member(source, member, doc)
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertEqual('Café\n\nBody text.', text)
                self.assertEqual([(member, 'recovered_utf8')], [
                    (r['resource'], r['reason']) for r in report['rows'] if r['kind'] == 'encoding_warning'])
                self.assertNotIn('readaloud_warning', report)
                entries = [dict(index=i, prepared_text=line, start_frame=i * 12000,
                                end_frame=(i + 1) * 12000, sample_rate=24000)
                           for i, line in enumerate(text.split('\n\n'))]
                built, exported = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=entries)
                self._assert_nav_label(built, 'Café')
                self.assertFalse(exported.get('encoding_warnings'))
        # Repeating the same single-accent word across heading and link stays refused.
        refuse_source = _make_source_epub()
        for repeated_word, label in (('À la porte', 'À la porte'), ('Café', 'Café'),
                                     ('CAFÉ', 'Café'), ('Contents', "Café'Café")):
            for member, template in (('OEBPS/nav.xhtml', nav), ('OEBPS/toc.ncx', _NCX)):
                with self.subTest(member=member, repeated=repeated_word):
                    heading = (b'<docTitle><text>' + repeated_word.encode() + b'</text></docTitle><navMap>'
                               if template == _NCX else b'<h1>' + repeated_word.encode() + b'</h1><ol>')
                    marker = b'<navMap>' if template == _NCX else b'<ol>'
                    doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                           + template.replace(marker, heading, 1).replace(b'Chapter One', label.encode()))
                    raw = self._epub2(refuse_source, doc) if template == _NCX else _put_member(refuse_source, member, doc)
                    self._assert_navigation_refused(raw, member, 'valid UTF-8', skipped=True)
        # Non-visible head <title> and inert <template> headings do not supply visible evidence.
        head_only = (b'<?xml version="1.0" encoding="windows-1251"?>'
                     + nav.replace(b'<title>Nav</title>',
                                   b'<title>' + 'Préface'.encode() + b'</title>')
                     .replace(b'Chapter One', 'Café'.encode()))
        self.assertIn('Préface'.encode(), head_only)
        self._assert_navigation_refused(
            _put_member(refuse_source, 'OEBPS/nav.xhtml', head_only), 'OEBPS/nav.xhtml', 'valid UTF-8', skipped=True)
        template_only = (b'<?xml version="1.0" encoding="windows-1251"?>'
                         + nav.replace(b'<body>', b'<body><template><h2>' + 'Préface'.encode() + b'</h2></template>')
                         .replace(b'Chapter One', 'Café'.encode()))
        self._assert_navigation_refused(
            _put_member(refuse_source, 'OEBPS/nav.xhtml', template_only), 'OEBPS/nav.xhtml', 'valid UTF-8', skipped=True)

    def test_navigation_cp1251_isolated_utf8_letters_refuse_in_mixed_prose(self):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        prefix = 'Москва и окрестности. '.encode('cp1251')
        for mixed_text in (prefix + 'А Б'.encode(), prefix + 'В Д'.encode(),
                           prefix + 'В\xa0(Москве). В\xa0(Туле). '.encode('cp1251') + 'А Б'.encode(),
                           ('ГОТО'.encode('cp1251') + 'В'.encode() + b'! ') * 2,
                           ('ПРА'.encode('cp1251') + 'В'.encode() + b' ') * 2,
                           ('‘ГОТО'.encode('cp1251') + 'В'.encode() + '’! '.encode('cp1251')) * 2,
                           ('‘ГОТО'.encode('cp1251') + 'В'.encode() + b'&#8217;! ') * 2,
                           ('‘ГОТО'.encode('cp1251') + 'В'.encode() + ' ПОЙТИ’! '.encode('cp1251')) * 2,
                           (b"'" + 'ГОТО'.encode('cp1251') + 'В'.encode() + b"'! ") * 2,
                           *(((opener + 'ГОТО').encode('cp1251') + 'В'.encode()
                              + (' ПОЙТИ' + closer + '! ').encode('cp1251')) * 2
                             for opener, closer in (("'", "'"), ('&apos;', '&apos;'), ('&#39;', '&#x27;'),
                                                    ("'", "?'"), ('‘Глава ‚', '’ далее’'))),
                           *(('‘ГОТО'.encode('cp1251') + 'В'.encode() + tail.encode('cp1251')) * 2
                             for tail in (' ‚Уйти’ сказал’. ', ' ‚Уйти’ он сказал’. ', ' ‚Уйти’, сказал’. ',
                                          ' ‚Уйти!’ он сказал’. ', ' ПОЙТИ ЗАВТРА’! ',
                                          '. Теперь можно идти’. ', '! Остальные ушли’. ',
                                          '? Остальные ушли’. ', '… Остальные ушли’. ',
                                          ' слушать jazz’. ', ' играть Andr&#233;’. ',
                                          ' слушать jazz’ music. ', ' читает writers’ книги. ',
                                          ' слушать blues’ was a plan. ',
                                          ' слушать the blues’ was a plan. ',
                                          ' слушать blues’ sounded great. ',
                                          ' встретить Max’ startled the guide. ',
                                          ' слушать the blues’ echoed through the hall. ',
                                          ' увидеть Ren&#xE9;&apos; startled the guide. ',
                                          ' встретить Max’ replied softly. ',
                                          ' встретить Max’ spoke. ',
                                          ' встретить Max’ fragte den F&#252;hrer. ',
                                          ' встретить Max’ lachte. ',
                                          ' слушать the blues’ faded away. ',
                                          ' слушать blues’ died. ',
                                          ' увидеть Rene&#x301;&apos; startled the guide. ',
                                          ' встретить Max’, she said. ',
                                          ' слушать blues’ — nobody spoke. ',
                                          ' слушать blues’ (loudly). ',
                                          ' слушать blues’)',
                                          '. Meet Max’ startled the guide. ',
                                          '. Meet Max’ replied quietly. ',
                                          '. The blues’ echoed through the hall. ',
                                          '. Call James’ and leave. ',
                                          '. Call James’ and Charles’ startled them. ',
                                          ' сейчас. Max’ saw the guide. ',
                                          ' сейчас. Max’ replied quietly. ',
                                          ' слушать James’ and Charles’ books. ',
                                          '. Call Max’, Fritz’. ',
                                          ' Andr&#233;&apos;. ',
                                          ' слово я&#x301;’. ',
                                          " слушать jazz'. ",
                                          " слушать writers'. ",
                                          " слушать James' was a plan. ",
                                          ' слушать Andr&#233;&apos;. ',
                                          " play Andr&#233;'. ",
                                          " hear writers'. ",
                                          ' завершён. Max’ war ein Plan. ',
                                          ' завершён. Теперь Andr&#233;’. ',
                                          ' завершён. слушать blues’ sounded great. ',
                                          ' завершён. fans’. ',
                                          ' was Andr&#233;’. ',
                                          ' the s’ choice. ',
                                          ' the словоs’ choice. ',
                                          ' the jazz’ music. ',
                                          ", слушать Andr&#233;&apos;. ",
                                          ' слушать fans’. ', ' слушать fans’ . ',
                                          ' читает writers’ книги’. ',
                                          ' сейчас. Ask James’ said Anna. ',
                                          ' сейчас. Ask James’ seemed pointless. ',
                                          ' сейчас. Ask Rene&#x301;&#8217; said Anna. ',
                                          ' сейчас. Frag Max’ rief Anna. ',
                                          ' слушать the bells’ rang. ',
                                          " слово1'a ",
                                          " словоa'1 ",
                                          ' и &#937;’. ', " стал СМИ'. ", ' s’ choice. ',
                                          ' и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал &#937;’. ',
                                          " и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал СМИ'. ")),
                           ('‘Начало ‘ГОТО'.encode('cp1251') + 'В'.encode() + '’ end’. '.encode('cp1251')) * 2,
                           'foo!’ ‘ПРИМЕР’ и ‘ТЕАТР’.'.encode('cp1251'),
                           ('ГОТО'.encode('cp1251') + 'В'.encode() + '! ‘ПРИМЕР’ и ‘ТЕАТР’.'.encode('cp1251')),
                           ('‘ГОТО'.encode('cp1251') + 'В'.encode() + ' ‚УЙТИ’ Сейчас’. '.encode('cp1251')) * 2,
                           ('‘ГОТО'.encode('cp1251') + 'В'.encode() + " 'Уйти' сказал’. ".encode('cp1251')) * 2,
                           ('‘ГОТО'.encode('cp1251') + 'В'.encode() + " ПОЙТИ'! ".encode('cp1251')) * 2,
                           (b"'" + 'ГОТО'.encode('cp1251') + 'В'.encode() + " ‚Уйти’ сказал'. ".encode('cp1251')) * 2,
                           (b"'" + 'ГОТО'.encode('cp1251') + 'В'.encode() + b" books'! ") * 2,
                           ("‘Глава 'ГОТО".encode('cp1251') + 'В'.encode() + " books' закончилась’. ".encode('cp1251')) * 2,
                           ('‘Глава ‘ГОТО'.encode('cp1251') + 'В'.encode() + " books' ".encode('cp1251')) * 2,
                           ('‘Сказал ‚ГОТО'.encode('cp1251') + 'В'.encode() + ' вчера’ и ‚ГОТО'.encode('cp1251')
                            + 'В'.encode() + ' сегодня’ снова’.'.encode('cp1251')),
                           (b'No' + '\xa0'.encode() + '№ 4. '.encode('cp1251')) * 2,
                           (b'A' + '\xa0'.encode() + '№ 4. '.encode('cp1251')) * 2,
                           (b'No.' + '\xa0'.encode() + '№ 4. '.encode('cp1251')) * 2,
                           prefix + (b'No' + '\xa0'.encode() + '№ 4. '.encode('cp1251')) * 2,
                           *((prefix_tag + '\xa0'.encode() + b'&#8470; 4. ') * 2
                             for prefix_tag in (b'No', b'No<span/>', b'No<wbr/>', b'No<wbr></wbr>')),
                           (b'<b>No</b>' + '\xa0'.encode() + '№ 4. '.encode('cp1251')) * 2,
                           '№ 4. № 5. В\xa04. В\xa05.'.encode('cp1251'),
                           '№ 4. № 5. В\xa0(4). В\xa0(5).'.encode('cp1251'),
                           '№ 4. В\xa0(4). В\xa0(4).'.encode('cp1251'),
                           '№ 4. '.encode('cp1251') + 'А Б, В Д'.encode(),
                           'В\xa0<br/>№ 4. В\xa0<br/>№ 4.'.encode('cp1251'),
                           'В\xa0<i> </i>№ 4. В\xa0<i> </i>№ 4.'.encode('cp1251'),
                           'В\xa0<![CDATA[ ]]>№ 4. В\xa0<![CDATA[ ]]>№ 4.'.encode('cp1251')):
            nav_doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       + nav.replace(b'<ol>', b'<p>' + prefix + b'</p><p>' + mixed_text + b'</p><ol>'))
            ncx_doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       + _NCX.replace(b'<navMap>', b'<docAuthor><text>' + prefix + b'</text></docAuthor>'
                                      b'<navInfo><text>' + mixed_text + b'</text></navInfo><navMap>'))
            for member, doc in (('OEBPS/nav.xhtml', nav_doc), ('OEBPS/toc.ncx', ncx_doc)):
                with self.subTest(member=member, mixed_text=mixed_text):
                    raw = self._epub2(source, doc) if member.endswith('ncx') else _put_member(source, member, doc)
                    self._assert_navigation_refused(raw, member, 'contains a UTF-8 run')

    def test_navigation_warns_on_short_non_japanese_shift_jis_ties(self):
        doc = b'<?xml version="1.0" encoding="Shift_JIS"?>' + _NCX.replace(b'Chapter One', 'Café'.encode())
        expected = [{'resource': 'toc.ncx', 'reason': 'ambiguous_navigation_encoding'}]
        prepared, warnings = alignment.get_epub_navigation_import_bytes(doc, 'toc.ncx')
        self.assertEqual(expected, warnings)
        self.assertEqual('Cafﾃｩ', ET.fromstring(prepared).find('.//{*}text').text)
        exported = []
        self.assertEqual(doc, alignment.get_epub_navigation_export_bytes(doc, 'toc.ncx', on_warning=exported.append))
        self.assertEqual(expected, exported)

    def test_navigation_preserves_non_narrated_bytes_when_labels_agree(self):
        for name, note in (('GBK', '终章'), ('GB18030', '终章'), ('windows-1251', 'Привет'),
                           ('Shift_JIS', 'はじめに')):
            with self.subTest(name=name):
                doc = (f'<?xml version="1.0" encoding="{name}"?><!--{note}-->'.encode() + _NCX)
                self.assertNotEqual(doc.decode(name), doc.decode())
                self.assertEqual(doc, alignment.get_epub_navigation_export_bytes(doc, 'toc.ncx'))
                prepared, warnings = alignment.get_epub_navigation_import_bytes(doc, 'toc.ncx')
                self.assertEqual([], warnings)
                if name == 'windows-1251':
                    self.assertEqual(doc, prepared)
                else:
                    self.assertEqual('utf-8', alignment.get_epub_declared_encoding(prepared)[0].lower())
                self.assertEqual('Chapter One', ET.fromstring(prepared).find('.//{*}text').text)

    def test_navigation_keeps_quotes_before_a_declared_letter_entity(self):
        # The XHTML packager separately rejects retained internal doctypes.
        # Exercise the encoding decision before publication replaces the DTD.
        for root, tag, member in (('html', 'h2', 'nav.xhtml'), ('ncx', 'docAuthor', 'toc.ncx')):
            phrase = "‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал Ren&eacute;'s book."
            with self.subTest(member=member, suffix="Ren&eacute;'s book."):
                doc = (f'<?xml version="1.0" encoding="windows-1251"?>'
                       f'<!DOCTYPE {root} [<!ENTITY eacute "&#233;">]>'
                       f'<{root}><{tag}>{phrase}</{tag}></{root}>').encode('cp1251')
                prepared, warnings = alignment.get_epub_navigation_import_bytes(doc, member)
                self.assertEqual([], warnings)
                self.assertEqual(html.unescape(phrase), ET.fromstring(prepared)[0].text)
                try:
                    exported = alignment.get_epub_navigation_export_bytes(doc, member, on_warning=warnings.append)
                except alignment.EpubMarkupRefusal as exc:
                    self.fail(f'Unexpected refusal: {exc}')
                self.assertEqual([], warnings)
                self.assertEqual(doc, exported)
            trailing_phrase = "‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал Ren&eacute;'."
            with self.subTest(member=member, suffix="Ren&eacute;'."):
                doc = (f'<?xml version="1.0" encoding="windows-1251"?>'
                       f'<!DOCTYPE {root} [<!ENTITY eacute "&#233;">]>'
                       f'<{root}><{tag}>{trailing_phrase}</{tag}></{root}>').encode('cp1251')
                prepared, title_warnings = alignment.get_epub_navigation_import_bytes(doc, member)
                self.assertEqual([{'resource': member, 'reason': 'mixed_navigation_title', 'label_position': None}],
                                 title_warnings)
                self.assertNotEqual(doc, prepared)
                exported = alignment.get_epub_navigation_export_bytes(doc, member)
                self.assertNotEqual(doc, exported)
                self.assertNotIn('ПРИМЕР'.encode('cp1251'), exported)
        for root, tag, member in (('html', 'p', 'nav.xhtml'), ('ncx', 'navInfo', 'toc.ncx')):
            for label, decl, tail in (
                ('raw-cyr-curly', b'<!ENTITY cyr "' + 'Я'.encode('cp1251') + b'">', ' слово&cyr;’. '),
                ('raw-cyr-single-quoted', b"<!ENTITY cyr '" + 'Я'.encode('cp1251') + b"'>", " слово&cyr;'. "),
                ('raw-cyr-straight', b'<!ENTITY cyr "' + 'Я'.encode('cp1251') + b'">', " слово&cyr;'. "),
                ('hex-numeric-cyr', b'<!ENTITY cyr "&#x042F;">', " слово&cyr;'. "),
                ('raw-e9-curly', b'<!ENTITY e "' + bytes([0xE9]) + b'">', ' слово&e;’. '),
                ('raw-e9-straight', b'<!ENTITY e "' + bytes([0xE9]) + b'">', " слово&e;'. "),
                ('first-decl-wins', b'<!ENTITY x "' + 'Я'.encode('cp1251') + b'"><!ENTITY x "&#233;">', " слово&x;'. "),
                ('cyr-before-s-entity', b'<!ENTITY s "s">', ' слово&s;’. '),
                ('numeric-cyr', b'<!ENTITY cyr "&#1071;">', " слово&cyr;'. "),
                ('undef-byte', b'<!ENTITY b "' + bytes([0x98]) + b'">', " слово&b;'. "),
                ('multi-char', b'<!ENTITY m "ab">', " слово&m;'. "),
                ('nested-ref', b'<!ENTITY r "&apos;">', " слово&r;'. "),
                ('param-ignored', b'<!ENTITY cyr "' + 'Я'.encode('cp1251') + b'"><!ENTITY % cyr "s">', " слово&cyr;'. "),
                ('non-alpha-midword-ignored', b'<!ENTITY d "1">', " слово&d;'a "),
                ('amp-protected', b'<!ENTITY amp "' + 's'.encode('cp1251') + b'">', " Ren&amp;'. "),
            ):
                with self.subTest(member=member, label=label):
                    phrase = ('‘ГОТО'.encode('cp1251') + 'В'.encode() + tail.encode('cp1251')) * 2
                    inner = (b'<text>' + phrase + b'</text>') if tag == 'navInfo' else phrase
                    doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                           b'<!DOCTYPE ' + root.encode() + b' [' + decl + b']>'
                           b'<' + root.encode() + b'><' + tag.encode() + b'>' + inner
                           + b'</' + tag.encode() + b'></' + root.encode() + b'>')
                    self.assertEqual((doc, []), alignment.get_epub_navigation_import_bytes(doc, member))
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'contains a UTF-8 run'):
                        alignment.get_epub_navigation_export_bytes(doc, member)
            for label, decl, phrase in (
                ('numeric-latin-255-midword', '<!ENTITY ynum "&#255;">', "‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал Ren&ynum;'s book."),
                ('hex-numeric-latin-midword', '<!ENTITY eacute "&#xE9;">', "‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал Ren&eacute;'s book."),
                ('single-quoted-latin-midword', "<!ENTITY eacute '&#233;'>", "‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал Ren&eacute;'s book."),
                ('first-decl-wins-latin', '<!ENTITY eacute "&#233;"><!ENTITY eacute "1">', "‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал Ren&eacute;'s book."),
                ('raw-cyr-midword', '<!ENTITY pe "п">', "‘ПРИМЕР’ и ‘ТЕАТР’ у &pe;’ятницю."),
            ):
                with self.subTest(member=member, label=label):
                    doc = (f'<?xml version="1.0" encoding="windows-1251"?>'
                           f'<!DOCTYPE {root} [{decl}]>'
                           f'<{root}><{tag}>{phrase}</{tag}></{root}>').encode('cp1251')
                    prepared, warnings = alignment.get_epub_navigation_import_bytes(doc, member)
                    self.assertEqual((doc, []), (prepared, warnings))
                    try:
                        exported = alignment.get_epub_navigation_export_bytes(doc, member, on_warning=warnings.append)
                    except alignment.EpubMarkupRefusal as exc:
                        self.fail(f'Unexpected refusal: {exc}')
                    self.assertEqual((doc, []), (exported, warnings))
            trailing_doc = (f'<?xml version="1.0" encoding="windows-1251"?>'
                            f'<!DOCTYPE {root} [<!ENTITY eacute "&#233;">]>'
                            f'<{root}><{tag}>'
                            f"{'<text>' if tag == 'navInfo' else ''}"
                            f"‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал Ren&eacute;'."
                            f"{'</text>' if tag == 'navInfo' else ''}"
                            f'</{tag}></{root}>').encode('cp1251')
            with self.subTest(member=member, label='trailing-entity-fails-closed'):
                self.assertEqual((trailing_doc, []), alignment.get_epub_navigation_import_bytes(trailing_doc, member))
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'contains a UTF-8 run'):
                    alignment.get_epub_navigation_export_bytes(trailing_doc, member)

    def test_inline_css_display_none_crlf_and_eof_edges(self):
        for style, expected in (
            ('display:none; font-family:"a\\\r\n;display:block', True),
            ('display:none; font-family:"a\\\r\n;display:block"', True),
            ('display:none; font-family:"a\r\n;display:block"', True),
            ('display:none; font-family:"a\r\n;display:block', False),
            ('display:none; font-family:"a\r\n;display:block;"', False),
            ('display:none; font-family:"a\\', True),
            ('display:none; display:\\62\r\nlock', False),
            ('display:none; display:bl\\6f\r\nck', False),
            ('display:none; display:\\', True),
            ('display:none; display:block;', False),
            ('display:none; display:none !important', True),
            ('display:none!important; display:block!important', False),
            ('display:block; display:none; display:bogus', True),
            ('display:none; display:block\tflow-root', False),
            ('display:none; display:a b c d', True),
            ('display:none; --x:fn(a[b{c};display:block])', True),
            ('display:none; --x:); display:block', False),
            ('display:none; --x:a; display:inline flow-root', False),
            ('--cover: image-set(url(  data:text/plain,[x) 1x); display:none', True),
            ('display:none; --cover: image-set(url(a) foo; display:block; );', True),
            ('display:none; --cover: url( "a);display:block;" )', True),
            ('display:none; --cover: image-set(ur\\6c\r\n(data:text/plain,[x) 1x); display:block', False),
            ('display:none; --cover: url(data:text/plain,a\\\n); display:block', False),
            ('display:none; --cover: url(data:text/plain,unclosed; display:block', True),
            ('display:none; --cover: url(; display:block', True),
            ('display:none; --cover: #0url(data:text/plain,[x); display:block', True),
            ('display:none; --cover: 1.5url(data:text/plain,[x); display:block', True),
            ('display:none; --cover: .5url(data:text/plain,[x); display:block', True),
            ('display:none; --cover: 100; display:block', False),
            ('display:none; --cover: 1.5; display:block', False),
            ('display:none; --cover: .5; display:block', False),
            ('display:none; --cover: #fff; display:block', False),
            ('display:none; --cover: @foo; display:block', False),
            ('display:none; --cover: {a:b} display:block', True),
            ('@unknown { display:block } display:none', True),
            ('@unknown (a) display:none', False),
            ('@unknown; display:none', True),
            ('display:none; display:url(a)', True),
            ('display:none; display:block()', True),
            ('display:none; display:1', True),
            ('display:none; display:#abc', True),
            ('display:none; display:@foo', True),
            ('display:none; display:@foo block', True),
            ('display:none; display:#abc block', True),
            ('display:none; display:1 block', True),
            ('display:none; display:url(a) block', True),
            ('display:none; display:block() block', True),
        ):
            with self.subTest(style=style):
                self.assertIs(expected, nanahoshi_epub_navigation_text._is_navigation_display_none(ET.Element('h2', style=style)))

    def test_navigation_cp1251_competing_readings_quote_resolution(self):
        # One genuine balanced quote plus two mixed quotes with unmatched
        # trailing apostrophes must fail closed and refuse export.
        mixed_after_clean = (
            '‘ПРИМЕР’ завершён. '.encode('cp1251')
            + ('‘ГОТО'.encode('cp1251') + 'В'.encode() + ' слушать blues’ was a plan. '.encode('cp1251')) * 2
        )
        for root, tag, member in (('html', 'p', 'nav.xhtml'), ('ncx', 'navInfo', 'toc.ncx')):
            inner = (b'<text>' + mixed_after_clean + b'</text>') if tag == 'navInfo' else mixed_after_clean
            doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                   b'<' + root.encode() + b'><' + tag.encode() + b'>' + inner
                   + b'</' + tag.encode() + b'></' + root.encode() + b'>')
            with self.subTest(member=member):
                self.assertEqual((doc, []), alignment.get_epub_navigation_import_bytes(doc, member))
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'contains a UTF-8 run'):
                    alignment.get_epub_navigation_export_bytes(doc, member)
        # Strictly balanced single quotes and mid-word contractions yield exact spans.
        self.assertEqual(
            [(6, 8), (24, 26)],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends('‘ПРИМЕР’ завершён. ‘ТЕАТР’ открыт.')))
        self.assertEqual(
            [],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends("'ПРИМЕР’")))
        self.assertEqual(
            [],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends("'ПРИМЕР’ и ТЕАТР")))
        self.assertEqual(
            [],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends("‘Глава 'ПРИМЕР’ закончена’.")))
        self.assertEqual(
            [(13, 15)],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends("'Глава ‚ПРИМЕР’ закончилась'.")))
        self.assertEqual(
            [(21, 23)],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends("‘После 'СТУК' и ПРИМЕР’.")))
        self.assertEqual(
            [(6, 8), (26, 28)],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends("‘ПРИМЕР’ don't stop. ‘ТЕАТР’ it's open.")))
        self.assertEqual(
            [(6, 8)],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends('‘ПРИМЕР’ завершён. Rene\u0301’s book.')))
        self.assertEqual(
            [(6, 8)],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends('‘ПРИМЕР’ у п’ятницю.')))
        self.assertEqual(
            [(13, 15)],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends('‘Глава ‚ПРИМЕР’ закончилась’.')))
        self.assertEqual(
            [(7, 9)],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends('a‘ПРИМЕР’!')))
        self.assertEqual(
            [(11, 13)],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends('e\u0301’s ‘ПРИМЕР’')))
        # Mid-word helper only skips apostrophes between letters (with Mn marks).
        self.assertEqual(
            [],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends("‘ПРИМЕР’ 1'a")))
        self.assertEqual(
            [],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends("‘ПРИМЕР’ a'1")))
        self.assertEqual(
            [],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends('‘ПРИМЕР’ \u0301’a')))
        self.assertEqual(
            [],
            list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends('‘ПРИМЕР’ ’word’')))
        # Any unmatched trailing apostrophe, unmatched closer, curly/straight
        # mismatch, or unclosed opener fails closed and yields nothing.
        for fail_closed_text in (
            '‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал Ren\u00e9’.',
            "‘ПРИМЕР’ was James' book. ‘ТЕАТР’ was Jones' play.",
            '‘ПРИМЕР’ — the sailors’ final report. ‘ТЕАТР’ открыт.',
            '‘ПРИМЕР’ — the builders’ shed. ‘ТЕАТР’ открыт.',
            '‘ПРИМЕР’ завершён. Jules’, Ellis’, and Tobias’ gardens were quiet. ‘ТЕАТР’ открыт.',
            '‘ПРИМЕР’ завершён. Max’ Buch liegt dort. ‘ТЕАТР’ открыт.',
            'СМИ’ choice. ‘ПРИМЕР’ и ‘ТЕАТР’.',
            '‘ГОТОР’ слушать blues’ was a plan. ‘ГОТОР’ слушать blues’ was a plan.',
            '‘ГОТОР’ сейчас. Ask James’ said Anna. ‘ГОТОР’ сейчас. Ask James’ said Anna.',
            '‘ГОТОР’ слушать the bells’ rang. ‘ГОТОР’ слушать the bells’ rang.',
            '‘ПРИМЕР’ и ‘ТЕАТР’ завершены. fans’. fans’.',
            '‘ПРИМЕР’ fans’. fans’. ‘ТЕАТР’ открыт.',
            '‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал \u03a9’.',
            "‘Глава 'ГОТОР’ books' закончилась’.",
            "‘Глава ‘ГОТОР’ books'",
            '‘ПРИМЕР’ и ‘ТЕАТР’ и ‘НАЧАЛО',
        ):
            with self.subTest(fail_closed_text=fail_closed_text):
                self.assertEqual([], list(nanahoshi_epub_text_decode._get_cp1251_quoted_ends(fail_closed_text)))

    def test_navigation_cp1251_trailing_apostrophes_fail_closed(self):
        # Mixed UTF-8 with straight-opener/curly-closer quotes (top-level and
        # nested), lone unmasked Р’/С’ lookalikes, trailing apostrophes, and
        # ambiguous cp1251 paragraphs must fail closed in both EPUB 3 nav.xhtml
        # and EPUB 2 toc.ncx.
        mixed_straight_open_curly_close = (
            "'КОСТЁ".encode('cp1251') + bytes.fromhex('d0 92')
            + " горел. 'ГОЛО".encode('cp1251') + bytes.fromhex('d1 92')
            + ' умолк.'.encode('cp1251')
        )
        mixed_nested_straight_open_curly_close = (
            "‘Глава 'КОСТЁ".encode('cp1251') + bytes.fromhex('d0 92')
            + " был готов’. ‘Тема 'ГОЛО".encode('cp1251') + bytes.fromhex('d1 92')
            + ' был тих’.'.encode('cp1251')
        )
        mixed_single_straight_open_curly_close_r = (
            "'КОСТЁ".encode('cp1251') + bytes.fromhex('d0 92') + ' горел.'.encode('cp1251')
        )
        mixed_single_straight_open_curly_close_s = (
            "'ГОЛО".encode('cp1251') + bytes.fromhex('d1 92') + ' умолк.'.encode('cp1251')
        )
        mixed_lone_r_trailing = (
            'В Москве стоял ‘КОСТЁ'.encode('cp1251') + bytes.fromhex('d0 92')
            + ' возле дома. The guards’ coats were dry.'.encode('cp1251')
        )
        mixed_lone_s_trailing = (
            'В Москве стоял ‘ГОЛО'.encode('cp1251') + bytes.fromhex('d1 92')
            + ' возле дома. The guards’ coats were dry.'.encode('cp1251')
        )
        mixed_lone_r_entity_trailing = (
            'В Москве стоял ‘КОСТЁ'.encode('cp1251') + bytes.fromhex('d0 92')
            + ' возле дома. The guards&#8217; lamp.'.encode('cp1251')
        )
        mixed_lone_r_no_open = (
            'Москва и окрестности. КОСТЁ'.encode('cp1251') + bytes.fromhex('d0 92')
            + ' у дома.'.encode('cp1251')
        )
        mixed_lone_s_no_open = (
            'Москва и окрестности. ГОЛО'.encode('cp1251') + bytes.fromhex('d1 92')
            + ' у дома.'.encode('cp1251')
        )
        mixed_lone_r_curly_straight = (
            'Москва. ‘КОСТЁ'.encode('cp1251') + bytes.fromhex('d0 92')
            + " горел'.".encode('cp1251')
        )
        mixed_lone_r_punct_collision = (
            'Москва. СССР” стоял. ‘КОСТЁ'.encode('cp1251') + bytes.fromhex('d0 92')
            + ' возле дома. The guards’ lamp.'.encode('cp1251')
        )
        mixed_lone_r_non_cyrillic_invalid = (
            'The “'.encode('cp1251') + bytes.fromhex('d0 92') + '” end.'.encode('cp1251')
        )
        mixed_s_entity = ('‘ЛЕ'.encode('cp1251') + 'ђ'.encode()
                          + ' услышать the blues&#8217; echoed. '.encode('cp1251')) * 2
        mixed_after_possessive = (
            '‘ПРИМЕР’ завершён. Max’ Buch lag dort. '.encode('cp1251')
            + '‘ГОТО'.encode('cp1251') + 'В'.encode()
            + ' слушать the blues’ echoed through the hall. '.encode('cp1251')
        )
        mixed_ask_james = (
            '‘ГОТО'.encode('cp1251') + 'В'.encode()
            + ' сейчас. Ask James’ said Anna. '.encode('cp1251')
        ) * 2
        mixed_bells_rang = (
            '‘ГОТО'.encode('cp1251') + 'В'.encode()
            + ' слушать the bells’ rang. '.encode('cp1251')
        ) * 2
        mixed_max_startled = (
            '‘ГОТО'.encode('cp1251') + 'В'.encode()
            + ' встретить Max’ startled the guide. '.encode('cp1251')
        ) * 2
        mixed_jazz = (
            '‘ГОТО'.encode('cp1251') + 'В'.encode()
            + " слушать jazz'. ".encode('cp1251')
        ) * 2
        ambiguous_cases = (
            ('mixed-straight-open-curly-close', mixed_straight_open_curly_close),
            ('mixed-nested-straight-open-curly-close', mixed_nested_straight_open_curly_close),
            ('mixed-single-straight-open-curly-close-r', mixed_single_straight_open_curly_close_r),
            ('mixed-single-straight-open-curly-close-s', mixed_single_straight_open_curly_close_s),
            ('mixed-lone-r-trailing', mixed_lone_r_trailing),
            ('mixed-lone-s-trailing', mixed_lone_s_trailing),
            ('mixed-lone-r-entity-trailing', mixed_lone_r_entity_trailing),
            ('mixed-lone-r-no-open', mixed_lone_r_no_open),
            ('mixed-lone-s-no-open', mixed_lone_s_no_open),
            ('mixed-lone-r-curly-straight', mixed_lone_r_curly_straight),
            ('mixed-lone-r-punct-collision', mixed_lone_r_punct_collision),
            ('mixed-lone-r-non-cyrillic-invalid', mixed_lone_r_non_cyrillic_invalid),
            ('legacy-single-collision-r', 'Москва. ‘КОСТЁР’ горел возле дома. The guards’ lamp.'.encode('cp1251')),
            ('legacy-single-collision-s', 'Москва. ‘ГОЛОС’ умолк возле дома. The guards’ lamp.'.encode('cp1251')),
            ('legacy-single-no-open-r', 'Москва и окрестности. КОСТЁР’ у дома.'.encode('cp1251')),
            ('legacy-single-no-open-s', 'Москва и окрестности. ГОЛОС’ у дома.'.encode('cp1251')),
            ('legacy-straight-open-curly-close', "Он пишет: 'ПРИМЕР’! И снова 'ТЕАТР’!".encode('cp1251')),
            ('legacy-nested-straight-open-curly-close', "‘Глава 'ПРИМЕР’ п'ятниця’. ‘Тема 'ТЕАТР’ п'ятниця’.".encode('cp1251')),
            ('mixed-s-entity', mixed_s_entity),
            ('mixed-after-possessive', mixed_after_possessive),
            ('mixed-ask-james-said-anna', mixed_ask_james),
            ('mixed-bells-rang', mixed_bells_rang),
            ('mixed-max-startled', mixed_max_startled),
            ('mixed-jazz', mixed_jazz),
            ('ambig-james-book', "‘ПРИМЕР’ was James' book. ‘ТЕАТР’ was Jones' play.".encode('cp1251')),
            ('ambig-writers-choice', '‘ПРИМЕР’ стал the writers’ choice. ‘ТЕАТР’ стал the actors’ choice.'.encode('cp1251')),
            ('ambig-sailors-report', '‘ПРИМЕР’ — the sailors’ final report. ‘ТЕАТР’ открыт.'.encode('cp1251')),
            ('ambig-builders-shed', '‘ПРИМЕР’ — the builders’ shed. ‘ТЕАТР’ открыт.'.encode('cp1251')),
            ('ambig-max-buch', '‘ПРИМЕР’ завершён. Max’ Buch liegt dort. ‘ТЕАТР’ открыт.'.encode('cp1251')),
            ('ambig-serial-coord', '‘ПРИМЕР’ завершён. Jules’, Ellis’, and Tobias’ gardens were quiet. ‘ТЕАТР’ открыт.'.encode('cp1251')),
            ('ambig-leading-cyr-apos', "СМИ’ choice. ‘ПРИМЕР’ и ‘ТЕАТР’.".encode('cp1251')),
            ('ambig-nested-possessive', "‘Глава ‚ПРИМЕР’ и James' book’. ‘Тема ‚ТЕАТР’ и Jones' play’.".encode('cp1251')),
        )
        for label, payload in ambiguous_cases:
            for root, tag, member in (('html', 'p', 'nav.xhtml'), ('ncx', 'navInfo', 'toc.ncx')):
                inner = (b'<text>' + payload + b'</text>') if tag == 'navInfo' else payload
                doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       b'<' + root.encode() + b'><' + tag.encode() + b'>' + inner
                       + b'</' + tag.encode() + b'></' + root.encode() + b'>')
                with self.subTest(label=label, member=member):
                    self.assertEqual((doc, []), alignment.get_epub_navigation_import_bytes(doc, member))
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'contains a UTF-8 run'):
                        alignment.get_epub_navigation_export_bytes(doc, member)
        # A lone unmasked lookalike in an ambiguous nbsp paragraph refuses export
        # instead of emitting an ambiguity warning.
        lone_nbsp_doc = (
            '<?xml version="1.0" encoding="windows-1251"?><html><p>'.encode('cp1251')
            + 'Москва. ‘КОСТЁ'.encode('cp1251') + bytes.fromhex('d0 92')
            + ' горел. В\xa0(Москве). The guards’ lamp.</p></html>'.encode('cp1251')
        )
        lone_nbsp_warnings = []
        self.assertEqual((lone_nbsp_doc, []), alignment.get_epub_navigation_import_bytes(lone_nbsp_doc, 'nav.xhtml'))
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'contains a UTF-8 run'):
            alignment.get_epub_navigation_export_bytes(lone_nbsp_doc, 'nav.xhtml', on_warning=lone_nbsp_warnings.append)
        self.assertEqual([], lone_nbsp_warnings)
        # A lone unmasked lookalike in a non-prose heading emits a warning instead of passing silently.
        heading_doc = (
            '<?xml version="1.0" encoding="windows-1251"?><html><h2>Москва. КОСТЁ'.encode('cp1251')
            + bytes.fromhex('d0 92') + ' у дома.</h2></html>'.encode('cp1251')
        )
        _, heading_warnings = alignment.get_epub_navigation_import_bytes(heading_doc, 'nav.xhtml')
        self.assertEqual(
            [('nav.xhtml', 'mixed_navigation_title')],
            [(w['resource'], w['reason']) for w in heading_warnings])
        # Windows-1251 paragraphs without Р’/С’ ambiguity still export trailing
        # possessives cleanly verbatim, as do balanced quotes with contractions.
        for label, text in (
            ('no-candidate-sailors', 'Москва и окрестности. The sailors’ final report.'),
            ('no-candidate-guards', 'Весна в Москве. The guards’ coats and Fritz\' lamp.'),
            ('no-candidate-max-buch', 'Москва и окрестности. Max’ Buch liegt dort.'),
            ('no-candidate-serial-coord', 'Москва и окрестности. Jules’, Ellis’, and Tobias’ gardens were quiet.'),
            ('balanced-curly-r-and-s', '‘КОСТЁР’ горел. ‘ГОЛОС’ умолк.'),
            ('balanced-straight-r-and-s', "'КОСТЁР' горел. 'ГОЛОС' умолк."),
            ('balanced-contractions', "‘ПРИМЕР’ don't stop. ‘ТЕАТР’ it's open. ‘ИТОГ’ can’t fail."),
            ('balanced-nested', '‘ГОТОВ ‚Уйти’ сказал’. ‘ТЕАТР ‚Войти’ ответил’.'),
            ('balanced-nested-straight-in-curly', "‘После 'СТУК' затих ГОЛОС’. ‘Наш КОСТЁР’ погас."),
            ('balanced-nested-curly-in-straight', "'Глава ‚ПРИМЕР’ закончилась'. 'Тема ‚ТЕАТР’ завершена'."),
        ):
            payload = text.encode('cp1251')
            for root, tag, member in (('html', 'p', 'nav.xhtml'), ('ncx', 'navInfo', 'toc.ncx')):
                inner = (b'<text>' + payload + b'</text>') if tag == 'navInfo' else payload
                doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       b'<' + root.encode() + b'><' + tag.encode() + b'>' + inner
                       + b'</' + tag.encode() + b'></' + root.encode() + b'>')
                with self.subTest(label=label, member=member):
                    warnings = []
                    self.assertEqual((doc, []), alignment.get_epub_navigation_import_bytes(doc, member))
                    try:
                        exported = alignment.get_epub_navigation_export_bytes(doc, member, on_warning=warnings.append)
                    except alignment.EpubMarkupRefusal as exc:
                        self.fail(f'Unexpected refusal: {exc}')
                    self.assertEqual((doc, []), (exported, warnings))
        # Non-cp1251 single-byte codecs whose bytes coincide with D0 92 / D1 92
        # (Windows-1252 Ð’ and Ñ’) are not cp1251 quote lookalikes and stay clean.
        cp1252_payload = 'Un été à la plage où l’on dîne. ‘CAÑ’ et ‘ESPAÑ’ et Ð’ fin.'.encode('cp1252')
        for root, tag, member in (('html', 'p', 'nav.xhtml'), ('ncx', 'navInfo', 'toc.ncx')):
            inner = (b'<text>' + cp1252_payload + b'</text>') if tag == 'navInfo' else cp1252_payload
            doc = (b'<?xml version="1.0" encoding="windows-1252"?>'
                   b'<' + root.encode() + b'><' + tag.encode() + b'>' + inner
                   + b'</' + tag.encode() + b'></' + root.encode() + b'>')
            with self.subTest(label='cp1252-d092-d192-control', member=member):
                warnings = []
                self.assertEqual((doc, []), alignment.get_epub_navigation_import_bytes(doc, member))
                try:
                    exported = alignment.get_epub_navigation_export_bytes(doc, member, on_warning=warnings.append)
                except alignment.EpubMarkupRefusal as exc:
                    self.fail(f'Unexpected refusal: {exc}')
                self.assertEqual((doc, []), (exported, warnings))

    def test_navigation_keeps_genuine_legacy_prose_and_headings(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        for name, legacy, phrase in (
                ('windows-1251', 'Глава первая. Москва и окрестности. ', 'Москва, СССР…'),
                ('windows-1251', 'Глава первая. Москва и окрестности. ', 'СССР… и снова СССР…'),
                ('windows-1251', 'Глава первая. Москва и окрестности. ', 'В\xa0Москве. В\xa0Туле.'),
                *(('windows-1251', 'Москва и окрестности. ', f'В\xa0{word}. В\xa0{word}.')
                  for word in ('ёлках', 'Ёлках', 'Їжаку', '5 городах', '№1 книги', '№ 4')),
                ('windows-1251', 'Москва и окрестности. ', 'В\xa0(Москве).'),
                ('windows-1251', 'Москва и окрестности. ', '‘МИР’! ‘СССР’!'),
                ('windows-1251', 'Москва и окрестности. ', 'Он пишет: ‘ПРИМЕР’! И снова ‘ПРИМЕР’!'),
                ('windows-1251', 'Москва и окрестности. ', 'Он пишет: &#8216;ПРИМЕР’! И снова &#8216;ПРИМЕР’!'),
                ('windows-1251', 'Москва и окрестности. ', 'Он пишет: &#x2018;ПРИМЕР’! И снова &#x2018;ПРИМЕР’!'),
                ('windows-1251', 'Москва и окрестности. ', "Он пишет: 'ПРИМЕР'! И снова 'ПРИМЕР'!"),
                ('windows-1251', 'Москва и окрестности. ', 'Он пишет: &apos;ПРИМЕР&apos;! И снова &apos;ПРИМЕР&apos;!'),
                ('windows-1251', 'Москва и окрестности. ', "'ПРИМЕР'! ('ТЕАТР'!)"),
                ('windows-1251', 'Москва и окрестности. ', '‘ПРИМЕР’&#33; ‘ТЕАТР’&#33;'),
                ('windows-1251', 'Москва и окрестности. ', 'Говори: ‚ПРИМЕР’! Снова ‚ПРИМЕР’!'),
                ('windows-1251', 'Москва и окрестности. ', '‘ПРИМЕР’ у п’ятницю. ‘ПРИМЕР’ у п’ятницю.'),
                ('windows-1251', 'Москва и окрестности. ', '‘ПРИМЕР’ и ‘ТЕАТР’ завершены. ‘ИТОГ’ стал Ren&#xE9;’s.'),
                ('windows-1251', 'Москва и окрестности. ', '‘ПРИМЕР’ завершён. Rene&#x301;’s book. ‘ТЕАТР’ открыт.'),
                ('windows-1251', 'Москва и окрестности. ', "‘ПРИМЕР’ don't stop. ‘ТЕАТР’ it's open."),
                ('windows-1251', 'Москва и окрестности. ', '‘ПРИМЕР’ can’t fail. ‘ТЕАТР’ won’t stop.'),
                ('windows-1251', 'Москва и окрестности. ', '‘ГОТОВ ‚Уйти’ сказал’. ‘ТЕАТР ‚Войти’ ответил’.'),
                ('windows-1251', 'Москва и окрестности. ', '‘ПРИМЕР’ was James’s book. ‘ТЕАТР’ was Jones’s play.'),
                ('windows-1251', 'Москва и окрестности. ', 'The sailors’ final report. Max’ Buch liegt dort.'),
                ('windows-1251', 'Москва и окрестности. ', "‘Глава '(ПЕРВАЯ)' и ПРИМЕР’. ‘Тема '(ВТОРАЯ)' и ТЕАТР’."),
                ('windows-1251', 'Москва и окрестности. ', "‘Глава 'James' и ПРИМЕР’. ‘Тема 'Jones' и ТЕАТР’."),
                ('windows-1251', 'Москва и окрестности. ', '‘Глава ‚ПРИМЕР’ закончилась’. ‘Тема ‚ПРИМЕР’ завершена’.'),
                ('windows-1251', 'Москва и окрестности. ', '‘Глава ‚ПРИМЕР’ и СССР’. ' * 2),
                ('windows-1251', 'Москва и окрестности. ', "‘Глава 'СТУК' п'ятниця и ПРИМЕР’. " * 2),
                ('windows-1251', 'Москва и окрестности. ', "'Глава ‚ПРИМЕР’ закончилась'. " * 2),
                ('windows-1251', 'Москва и окрестности. ', 'В\xa0&#8470; 4. В\xa0&#8470; 4.'),
                ('windows-1251', 'Москва и окрестности. ', 'В\xa0&#x2116; 4. В\xa0&#x2116; 4.'),
                ('windows-1251', 'Москва и окрестности. ', 'В\xa0№ 4. В\xa0&#8470; 4.'),
                ('windows-1251', 'Москва и окрестности. ', '«СССР» и «СССР»'),
                ('windows-1251', 'Москва и окрестности. ', '“СССР” и “СССР”'),
                ('windows-1251', 'Москва и окрестности. ', 'СССР— и снова СССР—'),
                ('windows-1251', 'Глава первая. Москва и окрестности. ', '«Привет, СССР»'),
                ('windows-1251', 'Глава первая. Москва и окрестности. ', 'С…'),
                ('windows-1252', 'Un été à la plage où l’on dîne ', 'Gruß… Fuß…'),
                ('windows-1252', 'Un été à la plage où l’on dîne ', 'PÅ\xa0vei')):
            declaration = f'<?xml version="1.0" encoding="{name}"?>'.encode()
            body = (f'<p>{legacy * 3}</p><p>{phrase}</p><div>{phrase}</div>'
                    f'<h2>{phrase}</h2><p title="{phrase}" data-note="{phrase}"/>').encode(name)
            info = (f'<docAuthor><text>{legacy * 3}</text></docAuthor>'
                    f'<navInfo><text>{phrase}</text></navInfo>').encode(name)
            expected_nav_phrase = html.unescape(phrase)
            for member, page in (('OEBPS/nav.xhtml', nav.replace(b'<body>', b'<body>' + body)),
                                 ('OEBPS/toc.ncx', _NCX.replace(b'<navMap>', info + b'<navMap>'))):
                with self.subTest(phrase=phrase, member=member):
                    doc = declaration + page
                    raw = (self._epub2(source, doc) if member.endswith('ncx')
                           else _put_member(source, member, doc))
                    _, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                    self.assertNotIn('readaloud_warning', report)
                    self.assertFalse([r for r in report['rows'] if r['kind'] == 'encoding_warning'])
                    built, exported = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3', script_entries=_script_entries())
                    self.assertFalse(exported.get('encoding_warnings'))
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        if member.endswith('ncx'):
                            self.assertEqual(doc, archive.read(member))
                        else:
                            self.assertEqual(5, html.unescape(archive.read(member).decode()).count(expected_nav_phrase))
        # Inline markup around a Windows-1251 numero sign preserves adjacency for standalone В\xa0№.
        for markup, expected_inline in (
                ('В\xa0<i>№</i> 4. В\xa0<i>№</i> 4. В\xa0<i>№</i> 4.', 'В\xa0№ 4. В\xa0№ 4. В\xa0№ 4.'),
                ('В\xa0<span class="num">№</span> 4. В\xa0<span>&#8470;</span> 4.', 'В\xa0№ 4. В\xa0№ 4.')):
            nav_doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       + nav.replace(b'<body>', ('<body><p>Москва и окрестности.</p><p>'
                                                 + markup + '</p>').encode('cp1251')))
            ncx_doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       + _NCX.replace(b'<navMap>', ('<docAuthor><text>Москва и окрестности.</text></docAuthor>'
                                                    '<navInfo><text>' + markup + '</text></navInfo><navMap>').encode('cp1251')))
            for member, doc in (('OEBPS/nav.xhtml', nav_doc), ('OEBPS/toc.ncx', ncx_doc)):
                with self.subTest(inline_numero=markup, member=member):
                    raw = self._epub2(source, doc) if member.endswith('ncx') else _put_member(source, member, doc)
                    _, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                    self.assertNotIn('readaloud_warning', report)
                    self.assertFalse([r for r in report['rows'] if r['kind'] == 'encoding_warning'])
                    built, exported = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3', script_entries=_script_entries())
                    self.assertFalse(exported.get('encoding_warnings'))
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        if member.endswith('ncx'):
                            self.assertEqual(doc, archive.read(member))
                        else:
                            root = ET.fromstring(archive.read(member))
                            self.assertIn(expected_inline, [''.join(p.itertext()) for p in root.findall('.//{*}p')])
        # Genuine Windows-1251 punctuation must not mask a real UTF-8
        # run in a separate paragraph of the same document.
        mixed = (b'<?xml version="1.0" encoding="windows-1251"?>'
                 + nav.replace(b'<ol>', '<p>Москва, СССР…</p>'.encode('cp1251')
                               + '<p>Привет</p><ol>'.encode()))
        self._assert_navigation_refused(_put_member(source, 'OEBPS/nav.xhtml', mixed), 'OEBPS/nav.xhtml')
        # The legacy letters in the same paragraph cannot hide a UTF-8 word.
        body = '<p>Москва, СССР… и снова СССР… '.encode('cp1251') + 'Привет</p>'.encode()
        mixed = (b'<?xml version="1.0" encoding="windows-1251"?>'
                 + nav.replace(b'<ol>', body + b'<ol>'))
        self._assert_navigation_refused(_put_member(source, 'OEBPS/nav.xhtml', mixed),
                                        'OEBPS/nav.xhtml', 'contains a UTF-8 run')

    def test_navigation_cp1251_ambiguous_nbsp_before_opening_punctuation_warns(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        mixed_nbsp_bytes = ('\xa0'.encode() + '(Москва). '.encode('cp1251')) * 2
        cases = (
            *((f'В\xa0{word}. В\xa0{word}.'.encode('cp1251'), f'В\xa0{word}. В\xa0{word}.')
              for word in ('(Москве)', '[Туле]', '«Киеве»', '„Киеве“', '“Туле”')),
            (mixed_nbsp_bytes, 'В\xa0(Москва). В\xa0(Москва). '),
        )
        for prose_bytes, expected_text in cases:
            nav_doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       + nav.replace(b'<ol>', b'<p>' + prose_bytes + b'</p><ol>'))
            ncx_doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       + _NCX.replace(b'<navMap>', b'<navInfo><text>' + prose_bytes + b'</text></navInfo><navMap>'))
            for member, doc in (('OEBPS/nav.xhtml', nav_doc), ('OEBPS/toc.ncx', ncx_doc)):
                with self.subTest(member=member, prose=expected_text):
                    raw = self._epub2(source, doc) if member.endswith('ncx') else _put_member(source, member, doc)
                    _, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                    expected_warn = [(member, 'ambiguous_navigation_encoding')]
                    self.assertEqual(expected_warn, [(r['resource'], r['reason']) for r in report['rows']
                                                     if r['kind'] == 'encoding_warning'])
                    self.assertIn('two encodings', report.get('readaloud_warning', ''))
                    built, exported = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3', script_entries=_script_entries())
                    self.assertEqual(expected_warn, [(r['resource'], r['reason'])
                                                     for r in exported.get('encoding_warnings', [])])
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        if member.endswith('ncx'):
                            self.assertEqual(doc, archive.read(member))
                        else:
                            self.assertIn(expected_text, archive.read(member).decode())
        # When another paragraph is genuinely mixed, refuse export without adding an ambiguity notice on import.
        both_doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                    + nav.replace(b'<ol>', b'<p>' + 'В\xa0(Москве). В\xa0(Москве).'.encode('cp1251')
                                  + b'</p><p>' + 'Москва и окрестности. '.encode('cp1251')
                                  + 'А Б'.encode() + b'</p><ol>'))
        _, import_warnings = alignment.get_epub_navigation_import_bytes(both_doc, 'OEBPS/nav.xhtml')
        self.assertEqual([], import_warnings)
        self._assert_navigation_refused(
            _put_member(source, 'OEBPS/nav.xhtml', both_doc), 'OEBPS/nav.xhtml', 'contains a UTF-8 run')

    def test_navigation_refuses_cross_script_single_byte_collision(self):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        for member, template in (('OEBPS/nav.xhtml', nav), ('OEBPS/toc.ncx', _NCX)):
            with self.subTest(member=member):
                doc = (b'<?xml version="1.0" encoding="windows-1251"?>'
                       + template.replace(b'Chapter One', 'Я…'.encode('cp1251')))
                raw = (self._epub2(source, doc) if template == _NCX else _put_member(source, member, doc))
                text = self._assert_navigation_refused(raw, member, 'valid UTF-8', skipped=True)
                self.assertNotIn('\u07c5', text)
        self._check_navigation_reading('windows-1251', 'Привет', 'utf-8')

    def _assert_navigation_refused(self, raw, member, reason='mixed encoding', *, skipped=False):
        from routers.script import extract_epub_text
        text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
        self.assertIn('Hello synthetic world.', text)
        if skipped:
            expected = 'missing_or_malformed_navigation'  # The label itself is unsafe.
        else:
            expected = 'selected_epub2_navigation' if member.endswith('ncx') else 'selected_epub3_navigation'
        self.assertIn((member, expected), [(row['resource'], row['reason']) for row in report['rows']
                                          if row['kind'] == 'navigation_source'])
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, reason + '.*' + member) as caught:
            build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                 audio_filename='audiobook.mp3', script_entries=_script_entries())
        self.assertIn(str(caught.exception), report.get('readaloud_warning', ''))
        return text

    def test_mixed_navigation_other_attributes_and_instructions_refuse(self):
        bad = 'Café Noël'.encode() + b'\x92'
        for value in (b'<p aria-description="' + bad + b'"/>', b"<p data-title='" + bad + b"'/>",
                      b'<?note ' + bad + b'?>', b'<p data-target="a > b" custom="' + bad + b'"/>'):
            with self.subTest(value=value):
                raw = self._nav_with_legacy_majority(value)
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    doc = archive.read('OEBPS/nav.xhtml').replace(b'windows-1252', b'ISO-8859-1')
                self._assert_navigation_refused(_put_member(raw, 'OEBPS/nav.xhtml', doc), 'OEBPS/nav.xhtml')

    def test_navigation_titles_warn_even_under_a_legacy_majority(self):
        from routers.script import extract_epub_text
        label = 'Café Noël'.encode()
        legacy = 'Un été à la plage où l’on dîne’'.encode('cp1252')
        for element in (b'<h2>%s</h2>', b'<h2>%s\x92\x92\x92</h2>', b'<h2>%s<em>' + legacy + b'</em></h2>',
                        b'<p title="%s"/>', b'<!--%s-->'):
            with self.subTest(element=element):
                raw = self._nav_with_legacy_majority(element % label)
                _, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                built, exported = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                for warnings in ([r for r in report['rows'] if r['kind'] == 'encoding_warning'],
                                 exported.get('encoding_warnings', [])):
                    self.assertEqual([('OEBPS/nav.xhtml', 'mixed_navigation_title', None)], [
                        (w['resource'], w['reason'], w['label_position']) for w in warnings])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    page = archive.read('OEBPS/nav.xhtml')
                    self.assertIn(b'Navigation', page)
                    self.assertNotIn(b'Caf', page)
                self._assert_nav_label(built, 'Chapter One')

    def test_legacy_majority_cannot_hide_utf8_navigation_prose(self):
        label = 'Café Noël'.encode()
        with self.subTest(tag='p'):
            raw = self._nav_with_legacy_majority(b'<p>' + label + b'</p>')
            self._assert_navigation_refused(raw, 'OEBPS/nav.xhtml', 'declares windows-1252 but contains a UTF-8 run')
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                doc = archive.read('OEBPS/nav.xhtml')
            majority = doc.replace(label, label * 20)
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'looks mostly UTF-8.*OEBPS/nav.xhtml'):
                alignment.get_epub_navigation_export_bytes(majority, 'OEBPS/nav.xhtml')
        legacy = 'Un été à la plage où l’on dîne '.encode('cp1252') * 3
        for tag, tail in ((b'docTitle', b''), (b'navInfo', b''), (b'navInfo', b'<em>x\x92\x92\x92</em>')):
            with self.subTest(tag=tag, tail=tail):
                block = b'<' + tag + b'><text>' + label + tail + b'</text></' + tag + b'>'
                doc = (b'<?xml version="1.0" encoding="windows-1252"?>'
                       + _NCX.replace(b'<navMap>', b'<docAuthor><text>' + legacy
                                      + b'</text></docAuthor>' + block + b'<navMap>'))
                raw = self._epub2(_make_source_epub(), doc)
                if tag == b'navInfo':
                    self._assert_navigation_refused(raw, 'OEBPS/toc.ncx')
                else:
                    built, report = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3', script_entries=_script_entries())
                    self.assertEqual(['mixed_navigation_title'], [w['reason'] for w in report.get('encoding_warnings', [])])
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        self.assertIn(b'<text>Navigation</text>', archive.read('OEBPS/toc.ncx'))

    def test_split_mixed_navigation_prose_outside_paragraphs_refuses(self):
        for tag in (b'div', b'blockquote', b'li', b'span'):
            for tail in (b'x\x92', b'<em>x\x92</em>'):
                with self.subTest(tag=tag, tail=tail):
                    element = b'<' + tag + b'>' + 'Café Noël '.encode() + tail + b'</' + tag + b'>'
                    self._assert_navigation_refused(self._nav_with_legacy_majority(element), 'OEBPS/nav.xhtml')

    def test_navigation_export_obeys_bom_and_recovers_unreadable_legacy_labels(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            container = archive.read('META-INF/container.xml')
        source = _put_member(source, 'META-INF/container.xml', container.replace(
            b'<rootfile ', b'<rootfile media-type="application/oebps-package+xml" '))
        for bom, name, label in ((True, 'ISO-8859-1', 'Café'), (True, 'GBK', '第一章'),
                                 (True, 'x-bogus', 'Café Noël'), (True, 'idna', 'Café Noël'),
                                 (True, 'undefined', 'Café Noël'),
                                 (False, 'GBK', '第一章'), (False, 'GB18030', '第一章')):
            with self.subTest(bom=bom, name=name):
                declaration = f'<?xml version="1.0" encoding="{name}"?>'.encode()
                if bom:
                    declaration = codecs.BOM_UTF8 + declaration
                ncx = declaration + _NCX.replace(b'Chapter One', label.encode())
                if not bom:
                    with self.assertRaises(UnicodeDecodeError):
                        ncx.decode(name)
                raw = self._epub2(source, ncx)
                if bom:
                    prepared = alignment.get_epub_navigation_export_bytes(ncx)
                    self.assertEqual(label, ET.fromstring(prepared).find('.//{*}text').text)
                    if alignment.EPUB_AVAILABLE:
                        with tempfile.TemporaryDirectory() as tmp:
                            path = os.path.join(tmp, 'book.epub')
                            with open(path, 'wb') as handle:
                                handle.write(raw)
                            self.assertIn('Hello synthetic world.', alignment.load_epub(path))
                text = extract_epub_text('s.epub', archive_bytes=raw)
                self.assertIn(label, text)
                built, _ = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                self._assert_nav_label(built, label)
                self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertEqual(ncx, archive.read('OEBPS/toc.ncx'))

    def test_nav_recovery_does_not_repair_malformed_declarations(self):
        # Python accepts a space in a codec alias. XML EncName does not.
        invalid = (b'<?xml version="1.0" encoding="ISO 8859-1"?>'
                   + _NCX.replace(b'Chapter One', 'Café'.encode()))
        self.assertEqual(invalid, alignment.get_epub_navigation_export_bytes(invalid))
        # A valid BOM overrides even a readable single-byte declaration.
        svg = codecs.BOM_UTF8 + b'<?xml version="1.0" encoding="GBK"?><svg><text>ABC</text></svg>'
        self.assertTrue(er._svg_has_text(io.BytesIO(svg)))
        valid = codecs.BOM_UTF8 + invalid.replace(b'ISO 8859-1', b'ISO-8859-1')
        self.assertIn('Café', ''.join(ET.fromstring(
            alignment.get_epub_navigation_export_bytes(valid)).itertext()))

    def test_an_ncx_its_utf8_contradicts_exports(self):
        # Strict UTF-8 in a Latin-declared NCX must agree with the generated nav.
        from routers.script import extract_epub_text
        source = _put_member(
            _make_source_epub(), 'META-INF/container.xml',
            # ebooklib needs the rootfile's media type.
            b'<?xml version="1.0"?><container version="1.0" '
            b'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            b'<rootfile full-path="OEBPS/content.opf" '
            b'media-type="application/oebps-package+xml"/></rootfiles></container>')
        manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                            'media_type': 'application/x-dtbncx+xml'}}
        for label in ('Café', 'Café crème brûlée façade naïve élan côté'):
            ncx = (b'<?xml version="1.0" encoding="ISO-8859-1"?>'
                   + _NCX.replace(b'Chapter One', label.encode('utf-8')))
            with self.subTest(label=label):
                self.assertIsNone(alignment.get_epub_markup_refusal(ncx, 'OEBPS/toc.ncx'))
                raw = self._epub2(source, ncx)
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertIn('Hello synthetic world.', text)
                self.assertNotIn(label.encode().decode('latin-1'), text)
                self.assertIn(label, text)
                self.assertEqual(['OEBPS/toc.ncx'], [r['resource'] for r in report['rows']
                                                     if r['kind'] == 'encoding_warning'])
                if alignment.EPUB_AVAILABLE:
                    # load_epub needs ebooklib, which the qwen-readalong
                    # workflow does not install. The unit shards run this.
                    with tempfile.TemporaryDirectory() as tmp:
                        path = os.path.join(tmp, 'book.epub')
                        with open(path, 'wb') as handle:
                            handle.write(raw)
                        self.assertIn(
                            'Hello synthetic world.', alignment.load_epub(path))
                self.assertEqual(
                    [label],
                    [point['label'] for point in get_ncx_points(
                        raw, manifest, 'OEBPS/content.opf')])
                built, report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                self.assertEqual(2, report['spine_documents'])
                self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])
                self._assert_nav_label(built, label)
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    retained = ET.fromstring(archive.read('OEBPS/toc.ncx'))
                    self.assertEqual(label, retained.find('.//{*}text').text)

    def _assert_nav_label(self, built, label):
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            nav = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
        link = nav.find('.//{*}a')
        self.assertEqual(('ch1.xhtml', label), (link.get('href'), link.text))

    def test_export_converts_legacy_ncx_labels_and_preserves_the_original(self):
        from routers.script import extract_epub_text
        for codec, label in (('GBK', '第一章 开始'), ('Shift_JIS', '第一章　はじめに'),
                             ('ISO-8859-1', 'Café'), ('GBK', '目录')):
            with self.subTest(codec=codec, label=label):
                ncx = (f'<?xml version="1.0" encoding="{codec}"?>'.encode()
                       + _NCX.replace(b'Chapter One', label.encode(codec)))
                raw = self._epub2(_make_source_epub(), ncx)
                self.assertIn('Hello synthetic world.',
                              extract_epub_text('s.epub', archive_bytes=raw))
                built, _ = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                self._assert_nav_label(built, ' '.join(label.split()))
                self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertEqual(ncx, archive.read('OEBPS/toc.ncx'))

    def test_mixed_navigation_warns_and_exports_the_chapter_heading(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        ncx = _NCX.replace(b'</navPoint>', (
            b'<navPoint id="n2"><navLabel><text>Chapter Two</text></navLabel>'
            b'<content src="ch2.xhtml"/></navPoint></navPoint>'))
        for member, body in (('OEBPS/toc.ncx', ncx), ('OEBPS/nav.xhtml', nav)):
            for position, codec in ((1, 'ISO-8859-1'), (2, 'windows-1252')):
                title = (b'Chapter One', b'Chapter Two')[position - 1]
                bad = 'Café Noël'.encode() + b'\x92'
                if member.endswith('xhtml'):
                    bad = b'<span>' + bad + b'</span>'
                mixed = (f'<?xml version="1.0" encoding="{codec}"?>'.encode()
                         + body.replace(title, bad))
                raw = (self._epub2(source, mixed) if member.endswith('ncx')
                       else _put_member(source, member, mixed))
                warning = {'resource': member, 'reason': 'mixed_navigation_label',
                           'label_position': position}
                text = extract_epub_text('s.epub', archive_bytes=raw)
                with self.subTest(member=member, position=position, stage='import'):
                    reported, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                    self.assertEqual(text, reported)
                    self.assertEqual(text, extract_epub_text('s.epub', archive_bytes=source))
                    self.assertIn(dict(warning, kind='encoding_warning', count=1), report['rows'])
                    self.assertNotIn('Caf', str(report))
                with self.subTest(member=member, position=position, stage='export'):
                    built, report = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3', script_entries=_script_entries())
                    self.assertEqual([warning], report['encoding_warnings'])
                    self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        root = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
                        self.assertEqual([('ch1.xhtml', 'Chapter One'), ('ch2.xhtml', 'Chapter Two')],
                                         [(link.get('href'), ''.join(link.itertext()))
                                          for link in root.iter(f'{{{er.XHTML_NS}}}a')])
                        for name in {member, 'OEBPS/nav.xhtml'}:
                            self.assertNotIn(b'Caf', archive.read(name))
                            self.assertNotIn('\ufffd', ''.join(ET.fromstring(archive.read(name)).itertext()))

    def test_navigation_titles_and_labels_are_repaired_together_or_alone(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        bad = 'Café Noël'.encode() + b'\x92'
        label = b'<navLabel><text>' + bad + b'</text></navLabel><content src="ch2.xhtml"/>'
        rows = [
            ('span', nav.replace(b'<ol>', b'<ol><li><span>' + bad + b'</span></li>', 1), 1),
            ('pageList', _NCX.replace(b'</ncx>', b'<pageList><pageTarget>' + label
                                      + b'</pageTarget></pageList></ncx>'), 2),
            ('navList', _NCX.replace(b'</ncx>', b'<navList><navTarget>' + label
                                     + b'</navTarget></navList></ncx>'), 2),
            ('title', nav.replace(b'>Nav<', b'>' + bad + b'<'), None),
            ('h2', nav.replace(b'<ol>', b'<h2>' + bad + b'</h2><ol>'), None),
            ('attribute', nav.replace(b'<a href=', b"<a title='" + bad + b"' href=", 1), None),
        ]
        for tag in (b'docTitle', b'docAuthor'):
            title = b'<' + tag + b'><text>' + bad + b'</text></' + tag + b'>'
            rows.append((tag, _NCX.replace(b'<navMap>', title + b'<navMap>'), None))
        for place, body, position in rows:
            for both in (False, True):
                with self.subTest(place=place, both=both):
                    if both:
                        body = body.replace(b'Chapter One', bad)
                    doc = b'<?xml version="1.0" encoding="ISO-8859-1"?>' + body
                    member = 'OEBPS/toc.ncx' if body.startswith(b'<ncx') else 'OEBPS/nav.xhtml'
                    raw = (self._epub2(source, doc) if member.endswith('ncx')
                           else _put_member(source, member, doc))
                    text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                    self.assertNotIn('Caf', text)
                    self.assertNotIn('Caf', str(report))
                    expected = ([1, 2] if both else [position]) if position else ([1] if both else [])
                    self.assertEqual(expected, [r['label_position'] for r in report['rows']
                                                if r['kind'] == 'encoding_warning'
                                                and r['reason'] == 'mixed_navigation_label'])
                    built, report = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3', script_entries=_script_entries())
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        for path in {member, 'OEBPS/nav.xhtml'}:
                            data = archive.read(path)
                            self.assertNotIn(b'Caf', data)
                            self.assertNotIn('Ã', ET.tostring(ET.fromstring(data), encoding='unicode'))
                    warnings = report['encoding_warnings']
                    self.assertEqual(expected, [r['label_position'] for r in warnings
                                                if r['reason'] == 'mixed_navigation_label'])
                    self.assertEqual([] if position else [(member, None)], [
                        (r['resource'], r['label_position']) for r in warnings
                        if r['reason'] == 'mixed_navigation_title'])
                    self.assertNotIn('Caf', str(report))

    def test_navigation_replacements_respect_attribute_and_target_boundaries(self):
        from epub_package import parse_epub_xml

        declaration = b'<?xml version="1.0" encoding="ISO-8859-1"?>'
        bad = 'Café Noël'.encode() + b'\x92'
        raw = declaration + b'<nav data-name="' + bad + b'" title="' + bad + b'"/>'
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'mixed encoding.*nav.xhtml'):
            alignment.get_epub_navigation_export_bytes(raw, 'nav.xhtml')
        clean = raw.replace(b'data-name="' + bad, b'data-name=" title=untouched')
        self.assertEqual(clean.replace(b'title="' + bad, b'title="Navigation'),
                         alignment.get_epub_navigation_export_bytes(clean))

        # A navLabel after a pageTarget has no chapter target of its own.
        raw = declaration + (b'<ncx><pageList><pageTarget><content src="ch1.xhtml"/></pageTarget>'
                             b'</pageList><navList><navLabel><text>' + bad
                             + b'</text></navLabel></navList></ncx>')
        self.assertEqual([{}], [row[2] for row in alignment.get_epub_mixed_navigation_labels(raw, 'toc')])

        raw = declaration + b'<package><title>Caf\xc3\xa9</title></package>'
        self.assertEqual('CafÃ©', parse_epub_xml(raw, package=True).find('title').text)
        self.assertEqual('Café', parse_epub_xml(raw).find('title').text)
        # A strict non-Latin contradiction in an unused NCX is preserved.
        ncx = (b'<?xml version="1.0" encoding="windows-1251"?>'
               + _NCX.replace(b'Chapter One', 'Café'.encode()))
        self.assertEqual(ncx, alignment.get_epub_navigation_export_bytes(ncx, retained_only=True))

    def test_ambiguous_legacy_navigation_cannot_fall_back_to_utf8(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        for member, body in (('OEBPS/toc.ncx', _NCX), ('OEBPS/nav.xhtml', nav)):
            with self.subTest(member=member):
                doc = (b'<?xml version="1.0" encoding="windows-1252"?>'
                       + body.replace(b'Chapter One', 'Gruß…'.encode('cp1252')))
                raw = (self._epub2(source, doc) if member.endswith('ncx')
                       else _put_member(source, member, doc))
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertNotIn('Gru', text)
                self.assertNotIn('recovered_utf8', str(report))
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'valid UTF-8.*' + member):
                    build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                         audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_split_navigation_titles_warn_once_and_preserve_links(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        legacy = b'Un \xe9t\xe9 \xe0 la plage o\xf9 on d\xeene ' * 3
        nav = nav.replace(b'<body>', b'<body><p>' + legacy + b'</p>')
        label = 'Café Noël'.encode()
        link = b'<a href="ch2.xhtml">Intro</a>'
        for name, tag, body in (
                ('windows-1252', 'h2', nav.replace(
                    b'<ol>', b'<h2>' + label + b' <em>x\x92</em></h2><ol>')),
                ('windows-1252', 'h4', nav.replace(
                    b'<ol>', b'<h4>' + label + b'\x92<em>' + legacy + b'</em></h4><ol>')),
                ('ISO-8859-1', 'h2', nav.replace(
                    b'<ol>', b'<h2>' + label + b'<br/>\xe9</h2><ol>')),
                ('windows-1252', 'title', nav.replace(b'>Nav<', b'>' + label + b'<!--c-->\x92<')),
                ('windows-1252', 'docTitle', _NCX.replace(
                    b'<navMap>', b'<docAuthor><text>' + legacy + b'</text></docAuthor>'
                    b'<docTitle><text>' + label + b'<!--c-->\x92</text></docTitle><navMap>')),
                ('windows-1252', 'docAuthor', _NCX.replace(
                    b'<navMap>', b'<docTitle><text>' + legacy + b'</text></docTitle>'
                    b'<docAuthor>\n  <text>' + label + b'<!--c-->\x92</text>\n</docAuthor><navMap>')),
                ('windows-1252', 'h3', nav.replace(
                    b'<ol>', b'<h3>' + label + link + b'<![CDATA[x\x92]]></h3><ol>'))):
            with self.subTest(name=name, tag=tag):
                doc = f'<?xml version="1.0" encoding="{name}"?>'.encode() + body
                member = 'OEBPS/toc.ncx' if tag.startswith('doc') else 'OEBPS/nav.xhtml'
                raw = (self._epub2(source, doc) if member.endswith('ncx')
                       else _put_member(source, member, doc))
                _, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                built, exported = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    root = ET.fromstring(archive.read(member))
                title = root.find('.//{*}' + tag)
                if tag.startswith('doc'):
                    title = title.find('{*}text')
                self.assertEqual('NavigationIntro' if tag == 'h3' else 'Navigation',
                                 ''.join(title.itertext()))
                if tag == 'h3':
                    self.assertEqual('ch2.xhtml', title.find('{*}a').get('href'))
                for warnings in ([r for r in report['rows'] if r['kind'] == 'encoding_warning'],
                                 exported.get('encoding_warnings', [])):
                    self.assertEqual([(member, 'mixed_navigation_title', None)], [
                        (w['resource'], w['reason'], w['label_position']) for w in warnings])

    def test_split_navigation_prose_refuses_with_declared_label(self):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        legacy = b'Un \xe9t\xe9 \xe0 la plage o\xf9 on d\xeene ' * 3
        for name in ('windows-1252', 'ISO-8859-1'):
            for split in (b' <em>x\x92</em>', b'\x92', b'\x92<em>' + legacy + b'</em>'):
                bad = 'Café Noël'.encode() + split
                declaration = f'<?xml version="1.0" encoding="{name}"?>'.encode()
                for member in ('OEBPS/nav.xhtml', 'OEBPS/toc.ncx'):
                    with self.subTest(member=member, name=name, split=split):
                        if member.endswith('ncx'):
                            doc = _NCX.replace(b'<navMap>', b'<docAuthor><text>' + legacy
                                               + b'</text></docAuthor><navMap><navInfo><text>'
                                               + bad + b'</text></navInfo>')
                            raw = self._epub2(source, declaration + doc)
                        else:
                            doc = nav.replace(b'<ol>', b'<p>' + legacy + b'</p><p>' + bad + b'</p><ol>')
                            raw = _put_member(source, member, declaration + doc)
                        with self.assertRaisesRegex(alignment.EpubMarkupRefusal,
                                                    f'declares {name}.*mixed encoding.*{member}'):
                            build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                                 audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_ambiguous_navigation_label_keeps_declared_reading_and_warns(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        legacy = b'Un \xe9t\xe9 \xe0 la plage o\xf9 on d\xeene ' * 3
        for member, body in (
                ('OEBPS/nav.xhtml', nav.replace(b'<ol>', b'<p>' + legacy + b'</p><ol>')),
                ('OEBPS/toc.ncx', _NCX.replace(
                    b'<navMap>', b'<docAuthor><text>' + legacy + b'</text></docAuthor><navMap>'))):
            for label in ('Café Noël'.encode(), 'Gruß…'.encode('cp1252')):
                with self.subTest(member=member, label=label):
                    doc = (b'<?xml version="1.0" encoding="windows-1252"?>'
                           + body.replace(b'Chapter One', label))
                    raw = (self._epub2(source, doc) if member.endswith('ncx')
                           else _put_member(source, member, doc))
                    text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                    self.assertIn(label.decode('cp1252'), text)
                    self.assertEqual(text, extract_epub_text('s.epub', archive_bytes=raw))
                    warnings = [r for r in report['rows'] if r['kind'] == 'encoding_warning']
                    self.assertEqual([(member, 'ambiguous_mixed_encoding', 1)], [
                        (r['resource'], r['reason'], r['label_position']) for r in warnings])
                    self.assertNotIn(label.decode('cp1252'), str(warnings))
                    self.assertNotIn(label.decode(), str(warnings))

    def test_label_repairs_cannot_mask_mixed_prose(self):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        label = 'Café Noël'.encode()
        nav = nav.replace(b'Chapter One', label).replace(b'Chapter Two', label).replace(
            b'<ol>', b'<p>' + label + b'\x92</p><p>\xe9t\xe9 \xe0 l\xe0</p><ol>')
        raw = _put_member(source, 'OEBPS/nav.xhtml', b'<?xml version="1.0" encoding="ISO-8859-1"?>' + nav)
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'mixed encoding.*OEBPS/nav.xhtml'):
            build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                 audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_only_ncx_with_mixed_title_still_supplies_the_toc(self):
        from routers.script import extract_epub_text
        ncx = (b'<?xml version="1.0" encoding="ISO-8859-1"?>'
               + _NCX.replace(b'<navMap>', b'<docTitle><text>' + 'Café Noël'.encode()
                              + b'\x92</text></docTitle><navMap>'))
        raw = self._epub2(_make_source_epub(), ncx)
        _, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
        self.assertIn('selected_epub2_navigation', [r['reason'] for r in report['rows']
                                                    if r['kind'] == 'navigation_source'])
        self.assertEqual(['mixed_navigation_title'], [r['reason'] for r in report['rows']
                                                      if r['kind'] == 'encoding_warning'])

    def test_navigation_heading_keeps_links_and_label_numbers(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        member = 'OEBPS/nav.xhtml'
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read(member).split(b'?>', 1)[1]
        bad = 'Café Noël'.encode() + b'\x92'
        link = b'<a href="ch1.xhtml">Intro</a>'
        legacy = b'<p>' + 'Un été à la plage où l’on dîne '.encode('cp1252') * 3 + b'</p>'
        for prefix, heading, later, expected in (
                (b'', link, bad, [3]),
                (b'', bad + link, b'Chapter Two', [None]),
                (b'', link + b'<em>' + bad + b'</em>', b'Chapter Two', [None]),
                (b'', bad, b'Chapter Two', [None]),
                (legacy, bad, b'Chapter Two', [None]),
                (legacy, b'<span>Start</span>' + link, bad, [3])):
            with self.subTest(prefix=prefix, heading=heading):
                doc = (b'<?xml version="1.0" encoding="windows-1252"?>'
                       + nav.replace(b'<body>', b'<body>' + prefix, 1)
                            .replace(b'<ol>', b'<h3>' + heading + b'</h3><ol>', 1)
                            .replace(b'Chapter Two', later))
                raw = _put_member(source, member, doc)
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertEqual(text, extract_epub_text('s.epub', archive_bytes=raw))
                self.assertEqual(expected, [r['label_position'] for r in report['rows']
                                            if r['kind'] == 'encoding_warning'])
                if later != bad:
                    self.assertIn('selected_epub3_navigation', str(report))
                    self.assertTrue(get_spine_documents(raw)[-1]['toc'])
                built, report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                self.assertEqual(expected, [r['label_position'] for r in report['encoding_warnings']])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    data = archive.read(member)
                    self.assertNotIn(b'Caf', data)
                    if later != bad:
                        self.assertIn(b'Navigation', data)
                    links = [(a.get('href'), a.text) for a in ET.fromstring(data).findall('.//{*}a')]
                    self.assertEqual(([('ch1.xhtml', 'Intro')] if link in heading else []) +
                                     [('ch1.xhtml', 'Chapter One'), ('ch2.xhtml', 'Chapter Two')], links)

    def test_mixed_navigation_attributes_and_comments_do_not_survive_export(self):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        bad = 'Café Noël'.encode() + b'\x92'
        for body in (
                nav.replace(b'<nav ', b'<nav aria-label="' + bad + b'" '),
                nav.replace(b'Chapter One', b'Chapter One<img alt="' + bad + b'" src="x.png"/>'),
                nav.replace(b'<ol>', b'<!--' + bad + b'--><ol>'),
                nav.replace(b'Chapter One', b'<span title="' + bad + b'">' + bad + b'</span>'),
                _NCX.replace(b'<navMap>', b'<head><meta name="test" content="' + bad
                             + b'"/></head><navMap>')):
            member = 'OEBPS/toc.ncx' if body.startswith(b'<ncx') else 'OEBPS/nav.xhtml'
            with self.subTest(body=body):
                doc = b'<?xml version="1.0" encoding="ISO-8859-1"?>' + body
                raw = (self._epub2(source, doc) if member.endswith('ncx')
                       else _put_member(source, member, doc))
                built, report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    for name in {member, 'OEBPS/nav.xhtml'}:
                        data = archive.read(name)
                        self.assertNotIn(b'Caf', data)
                        ET.fromstring(data)
                self._assert_nav_label(built, 'Chapter One')
                self.assertEqual([member], [w['resource'] for w in report.get('encoding_warnings', [])])

    def test_mixed_navigation_prose_refuses_even_beside_legacy_text_or_another_nav(self):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        bad = 'Café Noël'.encode() + b'\x92'
        legacy = 'Un été à la plage où l’on dîne '.encode('cp1252') * 3
        declaration = b'<?xml version="1.0" encoding="windows-1252"?>'
        for keep_nav, other in ((True, b''), (True, legacy), (False, legacy), (None, legacy)):
            with self.subTest(keep_nav=keep_nav, other=other):
                if keep_nav is None:
                    member = 'OEBPS/nav.xhtml'
                    doc = nav.replace(b'<ol>', b'<p>' + other + b'</p><p>' + bad + b'</p><ol>')
                    raw = _put_member(source, member, declaration + doc)
                else:
                    member = 'OEBPS/toc.ncx'
                    doc = _NCX.replace(b'<navMap>', b'<docAuthor><text>' + other
                                       + b'</text></docAuthor><navMap><navInfo><text>'
                                       + bad + b'</text></navInfo>')
                    raw = _add_ncx(source, declaration + doc, keep_nav=keep_nav)
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'mixed encoding.*' + member):
                    build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                         audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_remaining_mixed_ncx_prose_names_the_member(self):
        bad = 'Café Noël'.encode() + b'\x92'
        for label in (b'Chapter One', bad):
            with self.subTest(label=label):
                ncx = (b'<?xml version="1.0" encoding="ISO-8859-1"?>'
                       + _NCX.replace(b'Chapter One', label).replace(
                           b'</ncx>', b'<note>' + bad + b'</note></ncx>'))
                raw = self._epub2(_make_source_epub(), ncx)
                # The later retained-copy check cannot protect direct NCX callers.
                manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                                    'media_type': 'application/x-dtbncx+xml'}}
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal,
                                            'looks mostly UTF-8.*OEBPS/toc.ncx'):
                    get_ncx_points(raw, manifest, 'OEBPS/content.opf')
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal,
                                            'looks mostly UTF-8.*OEBPS/toc.ncx'):
                    build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                         audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_mixed_label_positions_and_legacy_siblings(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        ncx = _NCX.replace(b'</navMap>', b'<navPoint id="n2"><navLabel><text>Chapter Two</text>'
                           b'</navLabel><content src="ch2.xhtml"/></navPoint></navMap>')
        bad = 'Café Noël'.encode() + b'\x92'
        declaration = b'<?xml version="1.0" encoding="windows-1252"?>'
        for body, member in ((nav, 'OEBPS/nav.xhtml'), (ncx, 'OEBPS/toc.ncx')):
            with self.subTest(member=member):
                mixed = declaration + body.replace(b'Chapter One', 'Un été Noël à'.encode('cp1252')).replace(
                    b'Chapter Two', bad)
                raw = (self._epub2(source, mixed) if member.endswith('ncx')
                       else _put_member(source, member, mixed))
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertNotIn('Caf', text)
                self.assertNotIn('Caf', extract_epub_text('s.epub', archive_bytes=raw))
                self.assertEqual([2], [r['label_position'] for r in report['rows']
                                       if r['kind'] == 'encoding_warning'])
                self.assertEqual([], get_spine_documents(raw)[-1]['toc'])
        empty = nav.replace(b'<ol>', b'<ol><li><a/></li>').replace(b'Chapter One', bad)
        self.assertEqual([2], [r['label_position'] for *_, r in
                               alignment.get_epub_mixed_navigation_labels(declaration + empty, 'nav')])
        # In this legacy file the first label alone is also valid UTF-8.
        # It has no invalid byte of its own, so keep the actual Windows text.
        legacy = nav.replace(b'Chapter One', 'Gruß…'.encode('cp1252')).replace(
            b'Chapter Two', 'Un été Noël à'.encode('cp1252'))
        self.assertEqual([], alignment.get_epub_mixed_navigation_labels(declaration + legacy, 'nav'))
        # A stray byte outside the label makes the whole file mixed.
        separate = nav.replace(b'Chapter One', 'Café Noël'.encode()).replace(b'</ol>', b'\x92</ol>')
        self.assertTrue(alignment.get_epub_mixed_navigation_labels(declaration + separate, 'nav'))
        gbk = b'<?xml version="1.0" encoding="GBK"?>' + nav.replace(b'Chapter One', bad)
        self.assertEqual([], alignment.get_epub_mixed_navigation_labels(gbk, 'nav'))

    def test_safe_navigation_heading_and_target(self):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            chapter = archive.read('OEBPS/ch1.xhtml')
        mixed = (b'<?xml version="1.0" encoding="windows-1252"?>'
                 + _NCX.replace(b'Chapter One', 'Café Noël'.encode() + b'\x92'))
        for heading, expected in (('A &amp; B &lt;火&gt;', 'A & B <火>'), ('A�B', 'Section 1'),
                                  ('x' * 513, 'Section 1')):
            with self.subTest(heading=heading):
                raw = _put_member(source, 'OEBPS/ch1.xhtml', chapter.replace(
                    b'Chapter One', heading.encode()))
                entries = _script_entries()
                entries[0]['prepared_text'] = 'A and B 火' if '&' in heading else heading
                built, _ = build_epub_readaloud(
                    retained_epub_bytes=self._epub2(raw, mixed), audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=entries)
                self._assert_nav_label(built, expected)
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertTrue(archive.read('OEBPS/toc.ncx').isascii())
        # Only the fragment is non-ASCII. The chapter path alone would match.
        raw = self._epub2(source, mixed.replace(b'ch1.xhtml', b'ch1.xhtml#\xe9'))
        built, _ = build_epub_readaloud(retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                                       audio_filename='audiobook.mp3', script_entries=_script_entries())
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            self.assertIn(b'Section 1', archive.read('OEBPS/toc.ncx'))

    def test_a_legacy_sibling_cannot_hide_one_mixed_navigation_label(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
            chapter = archive.read('OEBPS/ch2.xhtml')
        chapter = chapter.replace(b'<title>Chapter Two</title>', b'<title/>').replace(
            b'<h1>Chapter Two</h1>', b'<p>Chapter Two</p>')
        source = _put_member(source, 'OEBPS/ch2.xhtml', chapter)
        nav = (b'<?xml version="1.0" encoding="windows-1252"?>'
               + nav.replace(b'Chapter One', 'Un été'.encode('cp1252'))
               .replace(b'Chapter Two', 'Café Noël'.encode() + b'\x81'))
        raw = _put_member(source, 'OEBPS/nav.xhtml', nav)
        text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
        self.assertNotIn('Caf', text)
        self.assertEqual([2], [row['label_position'] for row in report['rows']
                               if row['kind'] == 'encoding_warning'])
        built, report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        self.assertEqual([2], [row['label_position'] for row in report['encoding_warnings']])
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            root = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
            self.assertEqual(['Un été', 'Section 2'],
                             [link.text for link in root.iter(f'{{{er.XHTML_NS}}}a')])

    def test_unused_ncx_gets_the_same_label_repair_beside_a_good_nav(self):
        from routers.script import extract_epub_text
        source = _make_source_epub()
        for label in ('Café Noël'.encode() + b'\x92', b'Appendix', '第一章'.encode()):
            with self.subTest(label=label):
                ncx = (b'<?xml version="1.0" encoding="ISO-8859-1"?>'
                       + _NCX.replace(b'Chapter One', label))
                if label == '第一章'.encode():
                    ncx = ncx.replace(b'ISO-8859-1', b'GBK')
                raw = _add_ncx(source, ncx, keep_nav=True)
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertEqual(text, extract_epub_text('s.epub', archive_bytes=source))
                expected = [1] if label.endswith(b'\x92') else []
                warnings = [row for row in report['rows'] if row['kind'] == 'encoding_warning']
                if label == '第一章'.encode():
                    self.assertEqual(['recovered_utf8'], [row['reason'] for row in warnings])
                else:
                    self.assertEqual(expected, [row['label_position'] for row in warnings])
                built, report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                self.assertEqual(expected, [row['label_position']
                                            for row in report.get('encoding_warnings', [])])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertEqual(ncx.replace(label, b'Chapter One') if expected else ncx,
                                     archive.read('OEBPS/toc.ncx'))

    def test_export_progress_names_the_mixed_label_without_its_text(self):
        from project import ProjectManager
        from readalong_export import build_epub_export
        from tests import test_readalong_r4 as fixtures
        source = fixtures._make_source_epub_nested()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        mixed = (b'<?xml version="1.0" encoding="ISO-8859-1"?>'
                 + nav.replace(b'Chapter One', 'Café Noël'.encode() + b'\x92')
                 .replace(b'<ol>', b'<h3>' + 'Café Noël'.encode() + b'\x92</h3><ol>', 1))
        raw = _put_member(source, 'OEBPS/nav.xhtml', mixed)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(fixtures, '_make_source_epub_nested', return_value=raw):
                fixtures._setup_epub_book(tmp, ['Chapter One', 'Hello synthetic world.',
                                                'Second paragraph here.', 'Quoted line here.',
                                                'First list item.'])
            messages = []
            ok, message = build_epub_export(ProjectManager(tmp), lambda: False, messages.append)
            self.assertTrue(ok, message)
            self.assertIn('OEBPS/nav.xhtml at label 1', ' '.join(messages))
            self.assertIn('Replaced a mixed-encoding title in OEBPS/nav.xhtml.', messages)
            self.assertNotIn('label None', ' '.join(messages))
            self.assertNotIn('Caf', ' '.join(messages))

    def test_export_progress_reports_two_encodings_without_the_title(self):
        # #2957. GBK 璧為將 also reads as UTF-8 赞錢; the progress line names the file only.
        from project import ProjectManager
        from readalong_export import build_epub_export
        from tests import test_readalong_r4 as fixtures
        source = fixtures._make_source_epub_nested()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
        ambiguous = (b'<?xml version="1.0" encoding="GBK"?>'
                     + nav.replace(b'Chapter One', b'Chapter 12 ' + '璧為將'.encode('gbk')))
        raw = _put_member(source, 'OEBPS/nav.xhtml', ambiguous)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(fixtures, '_make_source_epub_nested', return_value=raw):
                fixtures._setup_epub_book(tmp, ['Chapter One', 'Hello synthetic world.',
                                                'Second paragraph here.', 'Quoted line here.',
                                                'First list item.'])
            messages = []
            ok, message = build_epub_export(ProjectManager(tmp), lambda: False, messages.append)
            self.assertTrue(ok, message)
            self.assertIn('Two encodings are possible for OEBPS/nav.xhtml. Check the chapter titles.',
                          messages)
            joined = ' '.join(messages)
            for words in ('Chapter 12', '璧', '赞', 'label'):
                self.assertNotIn(words, joined)


class ShortChineseNavigationTests(unittest.TestCase):
    """#2957. Both readings are strict. Only one belongs in the audiobook."""

    def _check(self, label, *, codec='utf-8', declaration='GBK', heading='', body='Body text.',
               chapter_codec='utf-8', expected=None, warning=False, fragment='', book_title='Book',
               spoken=None):
        from routers.script import extract_epub_text
        expected = expected or label
        chapter = (f'<?xml version="1.0" encoding="{chapter_codec}"?>'
                   f'<html xmlns="{er.XHTML_NS}"><head><title>{book_title}</title></head>'
                   f'<body>{heading}<p>{body}</p></body></html>').encode(chapter_codec)
        source = _make_single_chapter_epub(er.XHTML_MEDIA_TYPE, chapter)
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            nav = archive.read('OEBPS/nav.xhtml').split(b'?>', 1)[1]
            opf = archive.read('OEBPS/content.opf').replace(b'Single Chapter', book_title.encode())
        source = _put_member(source, 'OEBPS/content.opf', opf)
        for name, template in (('nav.xhtml', nav), ('toc.ncx', _NCX)):
            with self.subTest(member=name, label=label, declaration=declaration):
                header = f'<?xml version="1.0" encoding="{declaration}"?>'.encode()
                member = header + template.replace(b'Chapter One', label.encode(codec)).replace(
                    b'ch1.xhtml', ('ch1.xhtml' + fragment).encode())
                self.assertNotEqual(member.decode(declaration), member.decode('utf-8'))
                raw = (MislabelledPackageDocumentTests._epub2(source, member) if name == 'toc.ncx'
                       else _put_member(source, 'OEBPS/nav.xhtml', member))
                text, report = extract_epub_text('s.epub', archive_bytes=raw, include_report=True)
                self.assertEqual([expected], [r['label'] for r in report['rows']
                                               if r['kind'] == 'navigation_target'])
                self.assertEqual(1, text.count(spoken or expected), text)
                self.assertIn(body, text)
                plain, notice, _ = extract_epub_text('s.epub', archive_bytes=raw, include_navigation_only=True)
                self.assertEqual(text, plain)
                self.assertEqual(warning, bool(notice and notice.get('readaloud_warning')))
                if warning:
                    self.assertNotIn('declared encoding was kept', notice['readaloud_warning'])
                self.assertEqual(int(warning), sum(r.get('reason') == 'ambiguous_navigation_encoding'
                                                   for r in report['rows']))
                entries = [dict(index=i, prepared_text=line, start_frame=i * 12000,
                                end_frame=(i + 1) * 12000, sample_rate=24000)
                           for i, line in enumerate(text.splitlines()) if line.strip()]
                built, exported = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=entries)
                self.assertEqual(['ambiguous_navigation_encoding'] if warning else [],
                                 [w['reason'] for w in exported.get('encoding_warnings', [])])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    page = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
                    self.assertEqual(expected, page.find('.//{*}a').text)
                    if name == 'toc.ncx':
                        retained = archive.read('OEBPS/toc.ncx')
                        if expected == label.encode(codec).decode('utf-8'):
                            self.assertEqual(expected, ET.fromstring(retained).find('.//{*}text').text)
                        else:
                            self.assertEqual(member, retained)
                        bundle = get_spine_documents(raw)
                        self.assertEqual(expected, get_ncx_points(raw, bundle[3], bundle[0])[0]['label'])

    def test_chinese_typography_is_neutral_in_both_readings(self):
        for label in ('序·一', '卷Ⅱ', '卷ⅳ', '卷１', '卷Ａ'):
            self._check(label)
        for mark in '·•Ⅰⅿ１Ａｚ°¨™□':
            with self.subTest(mark=mark):
                self.assertEqual('tie', alignment.get_chinese_navigation_encoding('卷' + mark, '卷'))
                self.assertEqual('tie', alignment.get_chinese_navigation_encoding('卷', '卷' + mark))

    def test_exact_heading_beats_a_shared_fuzzy_prefix(self):
        for label in ('Chapter 12 尴尬', '1. 尴尬', 'Part 1 尾聲'):
            self._check(label, heading=f'<h2>{label}</h2>')
        self._check('1. 尴尬', heading='<h2>1. 尴尬!</h2>')
        self._check('Chapter 12 缁堢珷', codec='gbk', heading='<h2>Chapter 12 缁堢珷</h2>')
        self._check('Chapter 12 缁堢珷', codec='gbk',
                    heading='<h2>Chapter 12 缁堢珷</h2><h3>12 终章</h3>')

    def test_stronger_fuzzy_heading_decides_despite_a_shared_prefix(self):
        for title in ('Chapter 12: 尴尬', 'Chapter 12 尴尬！', 'Chapter Twelve 尴尬'):
            with self.subTest(title=title):
                self._check('Chapter 12 尴尬', heading=f'<h2>{title}</h2>', spoken=title)
        self._check('Chapter 12 缁堢珷', codec='gbk', heading='<h2>Chapter 12 缁堢珷！</h2>')
        # Both readings qualify. The UTF-8 match scores 1, the GBK match 6/7.
        self._check('Chapter 12 尴尬', heading='<h2>XII 尴尬</h2><h3>灏村艾。</h3>', spoken='XII 尴尬')

    def test_ascii_heading_cannot_change_a_gbk_title(self):
        for label, heading, spoken in (
                ('Chapter 12 皎潔', '<h2>Chapter 12</h2>', 'Chapter 12'),
                ('Chapter 12 皎潔', '<h2>Chapter 12</h2><h3>皎潔</h3>', 'Chapter 12'),
                ('Chapter 12 一聽', '<h2>Chapter 12</h2>', 'Chapter 12'),
                ('Chapter 12 聽聽', '<h2>Chapter 12</h2><h3>聽聽</h3>', 'Chapter 12'),
                ('Part 1. 皎潔', '<h2>Part 1.</h2>', 'Part 1.')):
            with self.subTest(heading=heading):
                self._check(label, codec='gbk', heading=heading, chapter_codec='gbk', spoken=spoken)

    def test_fuzzy_limits_apply_before_removing_ascii(self):
        for prefix, number in (('A' * 499, '1'), ('A', '1' * 499)):
            self._check(prefix + '尴尬', heading=f'<h2>{number}尴尬</h2>',
                        expected=prefix + '灏村艾', spoken=number + '尴尬', warning=True)

    def test_equal_fuzzy_scores_leave_the_choice_to_character_evidence(self):
        # Neither partial heading clears the threshold.
        self._check('Chapter 12 尴尬', heading='<h2>Chapter 12! 尴?</h2><h3>Chapter 12! 灏</h3>',
                    expected='Chapter 12 灏村艾', spoken='Chapter 12! 尴?', warning=True)
        # Both readings score 1 after removing ASCII. The tier alone warns.
        self._check('Chapter 12 尴尬', heading='<h2>12 尴尬</h2><h3>12 灏村艾</h3>',
                    expected='Chapter 12 灏村艾', spoken='12 尴尬', warning=True)

    def test_mixed_script_utf8_reading_warns_without_heading_evidence(self):
        for label in ('爱α恨', '爱а恨', 'α爱恨'):
            self._check(label, expected=label.encode().decode('gbk'), body='这是正文。', warning=True)
        self._check('爱α恨', heading='<h2>爱α恨</h2>')

    def test_mixed_letters_in_separate_labels_warn_for_the_whole_document(self):
        # One encoding must cover both labels, even when only one contains a Latin letter.
        raw = ('<?xml version="1.0" encoding="GBK"?>'
               '<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">'
               '<a href="a">é</a><a href="b">尴尬</a></nav>').encode()
        prepared, warnings = alignment.get_epub_navigation_import_bytes(raw, 'nav.xhtml')
        self.assertEqual(['茅', '灏村艾'], [link.text for link in ET.fromstring(prepared)])
        self.assertEqual(['ambiguous_navigation_encoding'], [w['reason'] for w in warnings])

    def test_book_title_does_not_vote_for_a_chapter_label(self):
        # The declared reading matches the book title repeated in the XHTML head.
        self._check('终章', book_title='缁堢珷')

    def test_only_toc_links_vote_for_the_navigation_encoding(self):
        # The TOC alone ties. Counting 前言 elsewhere would force UTF-8.
        header = '<?xml version="1.0" encoding="GBK"?>'
        for kind in ('landmarks', 'page-list', 'toc'):
            page = ('<html xmlns:epub="http://www.idpf.org/2007/ops">'
                    '<nav epub:type="toc"><a href="one">尾聲</a></nav>'
                    f'<nav epub:type="{kind}"><a href="two">前言</a></nav></html>')
            with self.subTest(kind=kind):
                raw, warnings = alignment.get_epub_navigation_import_bytes((header + page).encode(), 'nav.xhtml')
                self.assertIn('灏捐伈', raw.decode())
                self.assertEqual(['ambiguous_navigation_encoding'], [w['reason'] for w in warnings])
        ncx = (_NCX.replace(b'Chapter One', '尾聲'.encode()).replace(
            b'</ncx>', ('<pageList><pageTarget><navLabel><text>前言</text></navLabel>'
                        '<content src="two"/></pageTarget></pageList></ncx>').encode()))
        raw, warnings = alignment.get_epub_navigation_import_bytes(header.encode() + ncx, 'toc.ncx')
        self.assertIn('灏捐伈', raw.decode())
        self.assertEqual(['ambiguous_navigation_encoding'], [w['reason'] for w in warnings])

    def test_target_heading_overrules_character_tier(self):
        self._check('尴尬', heading='<h2>尴尬</h2>')
        self._check('尴尬', heading='<p>Opening.</p><p id="part">尴尬</p>', fragment='#part')
        self._check('尴尬', heading='<p>尴<em>尬</em></p>')
        self._check('缁堢珷', codec='gbk', heading='<h3>缁堢珷</h3>')

    def test_script_and_level_one_decide_without_headings(self):
        # Chinese Wikisource navigation labels and diary headings.
        for label in ('鶻溲篤釘', '封面', '关于', '正月', '终章'):
            self._check(label)
        self._check('二月', declaration='GB18030')
        # A tie on the first label must not mask evidence in a later link.
        pooled = ('<?xml version="1.0" encoding="GBK"?>'
                  '<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">'
                  '<a href="a">尾聲</a><a href="b">前言</a></nav>').encode()
        prepared = alignment.get_epub_navigation_export_bytes(pooled)
        self.assertIn(b'utf-8', prepared.lower())
        self.assertEqual(['尾聲', '前言'], [a.text for a in ET.fromstring(prepared)])

    def test_gbk_labels_survive_utf8_chapters(self):
        for label in ('目录', '唯唯诺诺', '姊风爱'):
            self._check(label, codec='gbk', body='这是正文。', warning=label == '姊风爱')

    def test_weak_utf8_tier_win_keeps_the_reading_but_warns(self):
        # GBK 璧為將 and UTF-8 赞錢 have identical bytes. Only 赞 is Level 1.
        self._check('Chapter 12 璧為將', codec='gbk', expected='Chapter 12 赞錢', warning=True)
        self._check('Chapter 12 璧為將', codec='gbk', expected='Chapter 12 赞錢', warning=True,
                    heading='<h2>Chapter 12 璧</h2>', chapter_codec='gbk', spoken='Chapter 12 璧')
        self._check('Chapter 12 赞錢', warning=True)
        self._check('Chapter 12 赞錢', heading='<h2>Chapter 12 赞錢</h2>')
        self._check('Chapter 12 终章')

    def test_only_a_full_level_one_share_wins_silently_by_tier(self):
        self.assertEqual('declared', alignment.get_chinese_navigation_encoding('璧為將', '终章'))
        # A middle dot alone offers no ideographs to compare against GBK 路.
        self._check('Part I · Opening', expected='Part I 路 Opening', warning=True)
        self._check('Part I 路 Opening', codec='gbk', warning=True)
        self._check('Part I · Opening', heading='<h2>Part I · Opening</h2>')
        # The first link alone is strong. The second lowers the pooled share to 3/4.
        raw = ('<?xml version="1.0" encoding="GBK"?>'
               '<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">'
               '<a href="a">终章</a><a href="b">赞錢</a></nav>').encode()
        prepared, warnings = alignment.get_epub_navigation_import_bytes(raw, 'nav.xhtml')
        self.assertEqual(['终章', '赞錢'], [link.text for link in ET.fromstring(prepared)])
        self.assertEqual(['ambiguous_navigation_encoding'], [w['reason'] for w in warnings])

    def test_only_an_all_chinese_tie_uses_package_evidence(self):
        self._check('尾聲', body='这是正文。')
        # Real GBK e5 bf b4 54 reads as 忴T in UTF-8.
        self._check('蹇碩', codec='gbk', body='这是正文。', warning=True)
        self._check('灏捐伈', codec='gbk', chapter_codec='gbk', body='这是正文。')

    def test_unresolved_titles_warn_even_without_the_optional_report(self):
        self._check('尾聲', expected='灏捐伈', warning=True)
        self._check('尴尬', expected='灏村艾', body='这是正文。', warning=True)
        # Neither reading is all Chinese. A UTF-8 chapter cannot break this tie.
        self._check('前言é', body='这是正文。', expected='鍓嶈█茅', warning=True)


class Utf32MarkupRefusalReaderTests(unittest.TestCase):
    """#2448 rev2: every reader and the export give one named UTF-32 refusal."""

    def test_a_bomless_utf16_chapter_exports_like_origin_main(self):
        # Review 5 B1 (blocker rev5): origin/main's read-aloud reader (Expat)
        # read a BOM-less UTF-16 chapter with leading whitespace and no
        # declaration, and exported the book. The one shared decode now reads
        # the same code unit order, so the export still succeeds and never
        # refuses the book by the embedded-NUL name.
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as archive:
            ch1 = archive.read('OEBPS/ch1.xhtml').decode('utf-8')
        plain = ch1.replace('<?xml version="1.0"?>', '')
        for label, encoding, lead in (('utf16le-tab', 'utf-16-le', '\t'),
                                      ('utf16be-space', 'utf-16-be', ' '),
                                      ('utf16le-eight-tabs', 'utf-16-le',
                                       '\t' * 8)):
            with self.subTest(case=label):
                raw = _put_member(_make_source_epub(), 'OEBPS/ch1.xhtml',
                                  (lead + plain).encode(encoding))
                built, report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3',
                    script_entries=_script_entries())
                self.assertEqual(2, report['spine_documents'])
                validate_epub_readaloud(built)

    def test_a_large_bom_first_utf16_svg_spine_item_exports(self):
        # BLOCKER rev2: origin/main exported this book (3,543 bytes); the
        # widened check saw the streaming probe's odd 65,539-byte slice and
        # refused a legal UTF-16 SVG, aborting the whole export.
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
               + '<g/>' * 40000 + '</svg>')
        payload = b'\xff\xfe' + ('\t' * 8 + svg).encode('utf-16-le')
        self.assertGreaterEqual(len(payload), 65539)
        raw = _with_svg_spine_item(_make_source_epub(), payload)
        built, _report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        validate_epub_readaloud(built)

    def test_utf32_nav_and_ncx_are_advisory_outside_the_spine(self):
        # Review 7 MEDIUM-1 (narrowing L3 rev2): navigation the shared decode
        # refuses loses only the table of contents, as origin/main did for the
        # nav/NCX it could not parse. The in-spine rule is the same, and is
        # pinned separately below (review gate 2 MEDIUM-1).
        from routers.script import extract_epub_text
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as archive:
            nav = archive.read('OEBPS/nav.xhtml')
        nav_raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml',
                              nav.decode('utf-8').encode('utf-32'))
        text, report = extract_epub_text(
            'synthetic.epub', archive_bytes=nav_raw, include_report=True)
        self.assertIn('Hello synthetic world.', text)
        self.assertEqual([], get_spine_documents(nav_raw)[5]['toc'])
        self.assertIn('missing_or_malformed_navigation',
                      [row.get('reason') for row in report['rows']])
        ncx = _NCX.decode('utf-8').encode('utf-32')
        manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                            'media_type': 'application/x-dtbncx+xml'}}
        raw = _add_ncx(_make_source_epub(), ncx, keep_nav=True)
        self.assertEqual([], get_ncx_points(raw, manifest, 'OEBPS/content.opf'))
        # Extraction prefers the nav, so a nav-less book is the NCX path.
        raw = _add_ncx(_make_source_epub(), ncx, keep_nav=False)
        text, report = extract_epub_text(
            'synthetic.epub', archive_bytes=raw, include_report=True)
        self.assertIn('Hello synthetic world.', text)
        self.assertIn('missing_or_malformed_navigation',
                      [row.get('reason') for row in report['rows']])

    def test_a_decoding_refusal_names_the_navigation_member_in_the_export(self):
        # #2478: the retained nav is parsed once by
        # _repair_recovered_nav_links before the output validator. A nav the
        # shared decode refuses must name the member, as every other reader
        # does, instead of surfacing only the kind of markup. #2471: the kind
        # must describe the source bytes, not a re-encoded copy of them, so a
        # UTF-32 or malformed UTF-16 nav is never reported as holding U+0000.
        # Truncation is named with a BOM, with a ``<\0`` signature and with
        # neither: a BOM-first nav used to be copied raw and refused for the
        # NULs of the UTF-8 declaration prepended to it.
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as archive:
            nav = archive.read('OEBPS/nav.xhtml')
        nav_text = nav.decode('utf-8')
        rows = (
            ('utf32', nav_text.encode('utf-32'), r'is UTF-32 encoded'),
            ('nul', nav.replace(b'Chapter One', b'Chapter\x00One'),
             r'contains U\+0000'),
            ('truncated-utf16',
             (('\t' * 8 + nav_text).encode('utf-16-le')) + b'\x00',
             r'is malformed UTF-16'),
            ('truncated-utf16le-bom-odd-byte',
             codecs.BOM_UTF16_LE + nav_text.encode('utf-16-le') + b'\x00',
             r'is malformed UTF-16'),
            ('truncated-utf16be-bom-dropped-byte',
             codecs.BOM_UTF16_BE + nav_text.encode('utf-16-be')[:-1],
             r'is malformed UTF-16'),
            ('truncated-utf16le-bom-lone-high-surrogate',
             codecs.BOM_UTF16_LE + nav_text.encode('utf-16-le') + b'\x3d\xd8',
             r'is malformed UTF-16'),
            ('truncated-utf16be-bom-lone-high-surrogate',
             codecs.BOM_UTF16_BE + nav_text.encode('utf-16-be') + b'\xd8\x3d',
             r'is malformed UTF-16'),
            ('lone-low-surrogate',
             codecs.BOM_UTF16_LE + nav_text.encode('utf-16-le') + b'\x00\xdc',
             r'is malformed UTF-16 .*unpaired surrogate at the end'),
            ('inserted-byte',
             codecs.BOM_UTF16_LE + nav_text.encode('utf-16-le').replace(
                 b'C\x00h\x00', b'C\x00Xh\x00', 1),
             r'is malformed UTF-16 .*odd length'),
            ('truncated-utf16le-signature',
             nav_text.encode('utf-16-le') + b'\x00',
             r'is malformed UTF-16'),
        )
        for label, payload, kind in rows:
            with self.subTest(case=label):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml', payload)
                with self.assertRaisesRegex(
                        alignment.EpubMarkupRefusal,
                        kind + r".*'OEBPS/nav\.xhtml'") as caught:
                    build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries())
                if label != 'nul':
                    self.assertNotIn('U+0000', str(caught.exception))

    def test_a_decoding_refusal_names_an_auxiliary_page_in_the_export(self):
        # #2471: the export re-raises the shared decode's refusal for every
        # retained XHTML page, not only the nav. A UTF-32 or malformed UTF-16
        # auxiliary page is named for its source bytes, never for the U+0000
        # of a re-encoded copy.
        base = _with_retained_pages(_make_source_epub(), 'utf-8')
        with zipfile.ZipFile(io.BytesIO(base)) as archive:
            page = archive.read('OEBPS/aux.xhtml').decode('utf-8')
        body = page.split('?>', 1)[1]
        rows = (
            ('utf32', body.encode('utf-32'), r'is UTF-32 encoded'),
            ('truncated-utf16le-bom-odd-byte',
             codecs.BOM_UTF16_LE + body.encode('utf-16-le') + b'\x00',
             r'is malformed UTF-16'),
            ('truncated-utf16be-bom-lone-high-surrogate',
             codecs.BOM_UTF16_BE + body.encode('utf-16-be') + b'\xd8\x3d',
             r'is malformed UTF-16'),
        )
        for label, payload, kind in rows:
            with self.subTest(case=label):
                raw = _put_member(base, 'OEBPS/aux.xhtml', payload)
                with self.assertRaisesRegex(
                        alignment.EpubMarkupRefusal,
                        kind + r".*'OEBPS/aux\.xhtml'") as caught:
                    build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries())
                self.assertNotIn('U+0000', str(caught.exception))

    def test_only_the_strict_decode_names_a_bom_first_truncated_utf16_member(self):
        # #2471 LOW: the retained export decodes strictly, so a BOM-first
        # UTF-16 member whose final code unit is incomplete is named for that,
        # as the BOM-less shape already is. #2449: extraction's tolerant decode
        # no longer reads it ending in U+FFFD; it gives the same refusal. A
        # malformed UTF-8 sequence is not UTF-16 truncation, and the strict
        # decode keeps the codec error for it.
        text = '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Hi.</p></body></html>'
        truncated = (
            ('le-odd-byte', codecs.BOM_UTF16_LE + text.encode('utf-16-le') + b'\x00'),
            ('be-dropped-byte', codecs.BOM_UTF16_BE + text.encode('utf-16-be')[:-1]),
            ('le-lone-high-surrogate',
             codecs.BOM_UTF16_LE + text.encode('utf-16-le') + b'\x3d\xd8'),
        )
        for label, payload in truncated:
            with self.subTest(case=label):
                self.assertRegex(
                    str(alignment.get_epub_markup_refusal(payload, 'x.xhtml')),
                    r"is malformed UTF-16.*'x\.xhtml'")
                for errors in ('replace', 'strict'):
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal,
                                                r"is malformed UTF-16.*'x\.xhtml'"):
                        alignment.decode_epub_markup(
                            payload, resource='x.xhtml', errors=errors)
        # #2654: a lone surrogate before the end is not truncation either. The
        # strict decode names it, and since #2449 so does extraction's
        # tolerant decode, which used to read it as U+FFFD.
        middle = text.replace('Hi.', 'H\ud83di.')
        for label, payload in (
                ('le', codecs.BOM_UTF16_LE + middle.encode('utf-16-le', 'surrogatepass')),
                ('be', codecs.BOM_UTF16_BE + middle.encode('utf-16-be', 'surrogatepass')),
                ('le odd length',
                 codecs.BOM_UTF16_LE + middle.encode('utf-16-le', 'surrogatepass') + b'\x00')):
            with self.subTest(case=f'utf-16 lone surrogate mid-document {label}'):
                self.assertRegex(
                    str(alignment.get_epub_markup_refusal(payload, 'x.xhtml')),
                    r"contains an unpaired UTF-16 surrogate.*'x\.xhtml'")
                for errors in ('replace', 'strict'):
                    with self.assertRaisesRegex(
                            alignment.EpubMarkupRefusal,
                            r"contains an unpaired UTF-16 surrogate.*'x\.xhtml'"):
                        alignment.decode_epub_markup(
                            payload, resource='x.xhtml', errors=errors)
        not_truncated = (
            # An incomplete final UTF-8 sequence is not UTF-16, whatever the
            # parity of the member's length.
            ('utf-8 cut sequence, even length', text.encode('utf-8') + b'\xc3'),
            ('utf-8 cut sequence, odd length', text.encode('utf-8') + b' \xc3'),
        )
        for label, payload in not_truncated:
            with self.subTest(case=label):
                with self.assertRaises(UnicodeDecodeError):
                    alignment.decode_epub_markup(
                        payload, resource='x.xhtml', errors='strict')
        self.assertEqual(text, alignment.decode_epub_markup(
            codecs.BOM_UTF16_LE + text.encode('utf-16-le'), resource='x.xhtml',
            errors='strict'))

    def test_a_retained_page_is_refused_in_the_export_for_what_it_contains(self):
        # #2654: a BOM-first or ``<\0``-signature UTF-16 page with a lone
        # surrogate mid-document was copied raw and refused for the U+0000 of
        # that copy; one with U+000B failed as "Built EPUB XHTML is
        # malformed." without naming the member. #2655: a BOM-less UTF-16 page
        # led by eight tabs or four CRLFs with either was called UTF-32. Each
        # is refused, as before, but for what the page holds and by member.
        surrogate = r'contains an unpaired UTF-16 surrogate'
        base = _with_retained_pages(_make_source_epub(), 'utf-8')
        with zipfile.ZipFile(io.BytesIO(base)) as archive:
            pages = {
                'OEBPS/nav.xhtml': (archive.read('OEBPS/nav.xhtml').decode('utf-8'), '第一章'),
                'OEBPS/aux.xhtml': (archive.read('OEBPS/aux.xhtml').decode('utf-8'), '補助'),
            }

        def build(raw):
            built, _report = build_epub_readaloud(
                retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                audio_filename='audiobook.mp3', script_entries=_script_entries())
            validate_epub_readaloud(built)
            return built

        for member, (page, mark) in pages.items():
            declared = page.replace('encoding="utf-8"', 'encoding="utf-16"', 1)
            undeclared = page.split('?>', 1)[1]

            def put(text, insert, mark=mark):
                return text.replace(mark, mark[0] + insert + mark[1:], 1)

            rows = (
                ('bom-le high surrogate', codecs.BOM_UTF16_LE + put(declared, '\ud83d')
                 .encode('utf-16-le', 'surrogatepass'), surrogate),
                ('bom-be low surrogate', codecs.BOM_UTF16_BE + put(declared, '\ude00')
                 .encode('utf-16-be', 'surrogatepass'), surrogate),
                ('le signature high surrogate', put(declared, '\ud83d')
                 .encode('utf-16-le', 'surrogatepass'), surrogate),
                ('bom-le U+000B', codecs.BOM_UTF16_LE + put(declared, '\x0b')
                 .encode('utf-16-le'), r'contains U\+000B'),
                ('bom-be U+0001', codecs.BOM_UTF16_BE + put(declared, '\x01')
                 .encode('utf-16-be'), r'contains U\+0001'),
                ('utf-8 U+000B', put(page, '\x0b').encode('utf-8'), r'contains U\+000B'),
                ('bom-less 8 tabs U+000B', ('\t' * 8 + put(undeclared, '\x0b'))
                 .encode('utf-16-le'), r'contains U\+000B'),
                ('bom-less 4 CRLFs high surrogate', ('\r\n' * 4 + put(undeclared, '\ud83d'))
                 .encode('utf-16-le', 'surrogatepass'), surrogate),
                ('bom-less 8 tabs U+0000', ('\t' * 8 + put(undeclared, '\x00'))
                 .encode('utf-16-le'), r'contains U\+0000'),
            )
            for label, payload, kind in rows:
                with self.subTest(member=member, case=label):
                    with self.assertRaisesRegex(
                            alignment.EpubMarkupRefusal,
                            kind + f".*'{member}'") as caught:
                        build(_put_member(base, member, payload))
                    self.assertNotIn('UTF-32', str(caught.exception))
                    if 'U+0000' not in label:
                        self.assertNotIn('U+0000', str(caught.exception))
            # Controls: the same shapes without the forbidden character build,
            # and the page comes out as the UTF-8 twin's bytes.
            expected = build(base)
            with zipfile.ZipFile(io.BytesIO(expected)) as archive:
                twin = archive.read(member)
            for label, payload in (
                    ('bom-le', codecs.BOM_UTF16_LE + declared.encode('utf-16-le')),
                    ('le signature', declared.encode('utf-16-le')),
                    ('bom-less 8 tabs', ('\t' * 8 + undeclared).encode('utf-16-le')),
                    ('bom-less 4 CRLFs', ('\r\n' * 4 + undeclared).encode('utf-16-le'))):
                with self.subTest(member=member, control=label):
                    built = build(_put_member(base, member, payload))
                    with zipfile.ZipFile(io.BytesIO(built)) as archive:
                        page_bytes = archive.read(member)
                    self.assertNotIn(b'\x00', page_bytes)
                    self.assertEqual(ET.tostring(ET.fromstring(twin)),
                                     ET.tostring(ET.fromstring(page_bytes)))

    def test_a_retained_page_names_a_form_feed_or_noncharacter(self):
        # #2662: U+000C, U+FFFE and U+FFFF are not XML characters, so the
        # export's XHTML validation refused a retained page holding one as
        # "Built EPUB XHTML is malformed." without naming it. The strict decode
        # now names the character and the member. The refusal is unchanged.
        base = _with_retained_pages(_make_source_epub(), 'utf-8')
        with zipfile.ZipFile(io.BytesIO(base)) as archive:
            page = archive.read('OEBPS/aux.xhtml').decode('utf-8')
        declared = page.replace('encoding="utf-8"', 'encoding="utf-16"', 1)
        for insert, kind in (('\x0c', r'contains U\+000C'),
                             ('￾', r'contains U\+FFFE'),
                             ('￿', r'contains U\+FFFF')):
            for label, payload in (
                    ('utf-8', page.replace('補助', '補' + insert + '助', 1)
                     .encode('utf-8')),
                    ('bom-le', codecs.BOM_UTF16_LE + declared.replace(
                        '補助', '補' + insert + '助', 1).encode('utf-16-le'))):
                with self.subTest(character=kind, case=label):
                    with self.assertRaisesRegex(
                            alignment.EpubMarkupRefusal,
                            kind + r", which XML 1\.0 does not allow: "
                                   r"'OEBPS/aux\.xhtml'"):
                        build_epub_readaloud(
                            retained_epub_bytes=_put_member(
                                base, 'OEBPS/aux.xhtml', payload),
                            audio_bytes=b'\xff\xfbx', audio_filename='audiobook.mp3',
                            script_entries=_script_entries())
        # Extraction's tolerant decode keeps a form feed, which HTML reads as
        # whitespace.
        self.assertIn('補\x0c助', alignment.decode_epub_markup(
            page.replace('補助', '補\x0c助', 1).encode('utf-8'), resource='x'))

    def test_the_export_refuses_a_page_its_codec_cannot_decode(self):
        # #2449: a spine chapter declared ``utf-7`` over UTF-8 bytes reached
        # the synchronizer as U+FFFD text, and a retained page declared UTF-8
        # over cp1252 bytes failed as "Built EPUB XHTML is malformed.". Both
        # are refused by the codec and the member.
        base = _with_retained_pages(_make_source_epub(), 'utf-8')
        with zipfile.ZipFile(io.BytesIO(base)) as archive:
            chapter = archive.read('OEBPS/ch1.xhtml').decode('utf-8')
        chapter = ('<?xml version="1.0" encoding="utf-7"?>'
                   + chapter.split('?>', 1)[1]).replace('Hello', 'Héllo')
        aux = ('<?xml version="1.0" encoding="utf-8"?>'
               '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Aux</title>'
               '</head><body><p>Café.</p></body></html>')
        for member, payload, kind in (
                ('OEBPS/ch1.xhtml', chapter.encode('utf-8'),
                 'is not valid utf-7: it contains bytes utf-7 cannot decode'),
                ('OEBPS/aux.xhtml', aux.encode('cp1252'),
                 'is not valid utf-8: it contains bytes utf-8 cannot decode')):
            with self.subTest(member=member):
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal,
                                            kind + f": '{member}'"):
                    build_epub_readaloud(
                        retained_epub_bytes=_put_member(base, member, payload),
                        audio_bytes=b'\xff\xfbx', audio_filename='audiobook.mp3',
                        script_entries=_script_entries())

    def test_a_page_whose_only_decode_damage_is_in_its_title_exports_as_on_main(self):
        # #2449 owner decision: decode damage confined to a head title does
        # not refuse the page. A retained cover page with it fails the
        # strict export as on main (the reader parses the bytes itself), and
        # a narrated chapter with it exports with the same SMIL as its UTF-8
        # twin: no replacement reaches narrated or SMIL-referenced text, and
        # the title is re-encoded into the page as decoded. Since #2707
        # review 1 the spine reader reads the ASCII page as extraction does,
        # so the cover fails at the export check, like the UTF-7 page.
        from routers.script import extract_epub_text
        base = _with_retained_pages(_make_source_epub(), 'utf-8')
        with zipfile.ZipFile(io.BytesIO(base)) as archive:
            cover = archive.read('OEBPS/cover.xhtml').decode('utf-8')
            chapter = archive.read('OEBPS/ch1.xhtml').decode('utf-8')
        cover_body = cover.split('?>', 1)[1]
        for codec, message in (('ascii', 'Built EPUB XHTML is malformed'),
                               ('utf-7', 'Built EPUB XHTML is malformed')):
            payload = (f'<?xml version="1.0" encoding="{codec}"?>'
                       + cover_body).encode('utf-8')
            raw = _put_member(base, 'OEBPS/cover.xhtml', payload)
            with self.subTest(page='cover', codec=codec):
                self.assertIsNone(alignment.get_epub_markup_refusal(payload, 'OEBPS/cover.xhtml'))
                self.assertNotIn('\ufffd', extract_epub_text('s.epub', archive_bytes=raw))
                with self.assertRaisesRegex(ValueError, message) as caught:
                    build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries())
                self.assertNotIsInstance(caught.exception, alignment.EpubMarkupRefusal)
        titled = chapter.split('?>', 1)[1].replace(
            '<title>Chapter One</title>', '<title>第一章 Café</title>')

        def build(payload):
            built, _report = build_epub_readaloud(
                retained_epub_bytes=_put_member(base, 'OEBPS/ch1.xhtml', payload),
                audio_bytes=b'\xff\xfbx', audio_filename='audiobook.mp3',
                script_entries=_script_entries())
            validate_epub_readaloud(built)
            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                return {name: archive.read(name) for name in archive.namelist()}

        twin = build(('<?xml version="1.0" encoding="utf-8"?>' + titled).encode('utf-8'))
        damaged = build(('<?xml version="1.0" encoding="utf-7"?>' + titled).encode('utf-8'))
        self.assertEqual(twin['OEBPS/ch1.smil'], damaged['OEBPS/ch1.smil'])
        for name, data in damaged.items():
            if name.endswith('.smil'):
                self.assertNotIn('\ufffd'.encode('utf-8'), data, name)
        page = damaged['OEBPS/ch1.xhtml'].decode('utf-8')
        title = page.split('<title>', 1)[1].split('</title>', 1)[0]
        self.assertIn('\ufffd', title)
        self.assertNotIn('\ufffd', page.split('</head>', 1)[1])
        self.assertEqual(twin['OEBPS/ch1.xhtml'].decode('utf-8').split('</head>', 1)[1],
                         page.split('</head>', 1)[1])

    def test_a_legal_utf16_navigation_document_exports_like_its_utf8_twin(self):
        # #2471: the retained nav was copied as UTF-16 bytes under a UTF-8
        # declaration, so the output validator reparsed NUL-interleaved bytes
        # and refused a legal book. Each UTF-16 shape must build the same nav
        # bytes as the same document written in UTF-8: declaration and bytes
        # agree, and no NUL reaches the output.
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as archive:
            nav_text = archive.read('OEBPS/nav.xhtml').decode('utf-8')
        self.assertTrue(nav_text.startswith('<?xml version="1.0"?>'))
        undeclared = nav_text.split('?>', 1)[1]
        rows = (
            ('bom-first utf-16le', nav_text, codecs.BOM_UTF16_LE, 'utf-16-le'),
            ('bom-first utf-16be', nav_text, codecs.BOM_UTF16_BE, 'utf-16-be'),
            ('bom-less utf-16le after tabs', '\t' * 8 + undeclared, b'', 'utf-16-le'),
            ('bom-less utf-16be after a space', ' ' + undeclared, b'', 'utf-16-be'),
        )

        def build_nav(payload):
            raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml', payload)
            built, report = build_epub_readaloud(
                retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                audio_filename='audiobook.mp3', script_entries=_script_entries())
            validate_epub_readaloud(built)
            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                return archive.read('OEBPS/nav.xhtml'), report

        for label, text, bom, codec in rows:
            with self.subTest(case=label):
                expected, control_report = build_nav(text.encode('utf-8'))
                nav_bytes, report = build_nav(bom + text.encode(codec))
                self.assertEqual(expected, nav_bytes)
                self.assertNotIn(b'\x00', nav_bytes)
                root = ET.fromstring(nav_bytes)
                self.assertIn('Chapter One', ''.join(root.itertext()))
                self.assertEqual(control_report['spine_documents'],
                                 report['spine_documents'])

    def test_a_nul_bearing_or_truncated_advisory_navigation_drops_only_the_toc(self):
        # Review 7 MEDIUM-1: a stray NUL, an NCX NUL, a truncated BOM-less
        # UTF-16 nav and a UTF-32 nav are all advisory outside the spine --
        # extraction imports the chapters, the read-along spine reader keeps
        # the spine with no toc, and no NUL reaches text or a title.
        from routers.script import extract_epub_text
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as archive:
            nav = archive.read('OEBPS/nav.xhtml')
        nav_text = nav.decode('utf-8')
        ncx_text = _NCX.decode('utf-8')
        nav_rows = (
            ('nav-utf8-nul', nav.replace(b'Chapter One', b'Chapter\x00One')),
            ('nav-truncated-utf16',
             (('\t' * 8 + nav_text).encode('utf-16-le')) + b'\x00'),
        )
        for label, payload in nav_rows:
            with self.subTest(case=label):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml', payload)
                text, report = extract_epub_text(
                    'synthetic.epub', archive_bytes=raw, include_report=True)
                self.assertIn('Hello synthetic world.', text)
                self.assertNotIn('\x00', text)
                self.assertIn('missing_or_malformed_navigation',
                              [row.get('reason') for row in report['rows']])
                bundle = get_spine_documents(raw)
                self.assertEqual(2, len(bundle[4]))
                self.assertEqual([], bundle[5]['toc'])
                for entry in bundle[5]['toc']:
                    self.assertNotIn('\x00', entry['label'])
        ncx_rows = (
            ('ncx-utf8-nul', _NCX.replace(b'Chapter One', b'Chapter\x00One')),
            ('ncx-truncated-utf16',
             (('\t' * 8 + ncx_text).encode('utf-16-le')) + b'\x00'),
        )
        manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                            'media_type': 'application/x-dtbncx+xml'}}
        for label, payload in ncx_rows:
            with self.subTest(case=label):
                raw = _add_ncx(_make_source_epub(), payload, keep_nav=True)
                self.assertEqual([], get_ncx_points(raw, manifest, 'OEBPS/content.opf'))
                raw = _add_ncx(_make_source_epub(), payload, keep_nav=False)
                text, report = extract_epub_text(
                    'synthetic.epub', archive_bytes=raw, include_report=True)
                self.assertIn('Hello synthetic world.', text)
                self.assertNotIn('\x00', text)
                self.assertIn('missing_or_malformed_navigation',
                              [row.get('reason') for row in report['rows']])

    def test_an_in_spine_navigation_document_is_advisory_like_main(self):
        # Review gate 2 MEDIUM-1: every navigation document is advisory, in
        # the spine or out of it. No narrator treats an in-spine nav as a
        # chapter: extraction skips every properties="nav" spine item,
        # load_epub skips it, and the read-aloud build skips it. A refused one
        # drops only the table of contents and the chapters import, exactly as
        # origin/main did (gate 2 run2/g2_nav.py nav-in/rows). Review 7's
        # in-spine exception (and review 9 NIT-1's two exemption branches) are
        # gone.
        import tempfile
        from pathlib import Path
        import alexandria_alignment as alignment
        from routers.script import extract_epub_text
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as archive:
            nav = archive.read('OEBPS/nav.xhtml')
        nav_text = nav.decode('utf-8')
        rows = (
            ('nav-nul', nav.replace(b'Chapter One', b'Chapter\x00One')),
            ('nav-truncated-utf16',
             (('\t' * 8 + nav_text).encode('utf-16-le')) + b'\x00'),
            ('nav-utf32', nav_text.encode('utf-32')),
        )
        manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                            'media_type': 'application/x-dtbncx+xml'}}
        for label, payload in rows:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml', payload)
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    opf = archive.read('OEBPS/content.opf').decode('utf-8')
                raw = _put_member(
                    raw, 'OEBPS/content.opf',
                    opf.replace('<spine>', '<spine><itemref idref="nav"/>')
                    .encode('utf-8'))
                text, report = extract_epub_text(
                    'synthetic.epub', archive_bytes=raw, include_report=True)
                self.assertIn('Hello synthetic world.', text)
                # The chapter's own h1 keeps its title; the dropped TOC must
                # not add a second copy of the nav label.
                self.assertEqual(1, text.count('Chapter One'))
                self.assertNotIn('\x00', text)
                self.assertIn('missing_or_malformed_navigation',
                              [row.get('reason') for row in report['rows']])
                bundle = get_spine_documents(raw)
                self.assertEqual(
                    ['OEBPS/nav.xhtml', 'OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'],
                    [document['path'] for document in bundle[4]])
                self.assertEqual([], bundle[5]['toc'])
                self.assertEqual([], get_ncx_points(raw, manifest, bundle[0]))
                if alignment.EPUB_AVAILABLE:
                    # load_epub needs ebooklib. The qwen-readalong workflow
                    # installs none, while the unit shards and the local run do,
                    # so the parity assertion runs wherever the reader can.
                    loadable = _put_member(
                        raw, 'META-INF/container.xml',
                        b'<?xml version="1.0"?><container version="1.0" '
                        b'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                        b'<rootfiles><rootfile full-path="OEBPS/content.opf" '
                        b'media-type="application/oebps-package+xml"/>'
                        b'</rootfiles></container>')
                    path = Path(tmp) / 'book.epub'
                    path.write_bytes(loadable)
                    try:
                        loaded = alignment.load_epub(str(path))
                    except IndexError:
                        # ebooklib cannot index these nav bytes on head or
                        # origin/main (gate 2 table); it is not this PR's
                        # refusal.
                        loaded = ''
                    self.assertNotIn('\x00', loaded)
                    if label == 'nav-nul':
                        self.assertIn('Hello synthetic world.', loaded)

    def test_a_refused_svg_spine_item_never_fails_a_reader(self):
        # Reader audit (review gate 2b MEDIUM-1, finding 3): an SVG spine item
        # is never narrated, so a refused member must not fail a reader for a
        # book main handled. Extraction skips every non-HTML spine item before
        # the shared decode, load_epub skips every non-document item, and
        # get_spine_documents returns the spine without reading a chapter. The
        # export's probe is the one reader that saw the bytes; it is now
        # skipped and named (test_a_refused_svg_spine_item_is_skipped_and_named).
        import tempfile
        from pathlib import Path
        import alexandria_alignment as alignment
        from routers.script import extract_epub_text
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="10" '
               'height="10"><g/></svg>')
        rows = (
            ('svg-nul', svg.replace('<g/>', '<!--\x00--><g/>').encode()),
            ('svg-utf32', svg.encode('utf-32')),
        )
        for label, payload in rows:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                raw = _with_svg_spine_item(_make_source_epub(), payload)
                text, report = extract_epub_text(
                    'synthetic.epub', archive_bytes=raw, include_report=True)
                self.assertIn('Hello synthetic world.', text)
                self.assertNotIn('\x00', text)
                self.assertIn('non_html_resource',
                              [row.get('reason') for row in report['rows']])
                bundle = get_spine_documents(raw)
                self.assertEqual(
                    ['OEBPS/pic.svg', 'OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'],
                    [document['path'] for document in bundle[4]])
                if alignment.EPUB_AVAILABLE:
                    # Same ebooklib guard as the in-spine nav test: the
                    # qwen-readalong workflow installs none.
                    loadable = _put_member(
                        raw, 'META-INF/container.xml',
                        b'<?xml version="1.0"?><container version="1.0" '
                        b'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                        b'<rootfiles><rootfile full-path="OEBPS/content.opf" '
                        b'media-type="application/oebps-package+xml"/>'
                        b'</rootfiles></container>')
                    path = Path(tmp) / 'book.epub'
                    path.write_bytes(loadable)
                    loaded = alignment.load_epub(str(path))
                    self.assertIn('Hello synthetic world.', loaded)
                    self.assertNotIn('\x00', loaded)

    def test_an_in_spine_ncx_is_advisory_and_never_refuses_the_book(self):
        # Review 8 LOW-1: an NCX is never a text chapter, so an NCX in the
        # spine keeps the advisory rule -- extraction records the malformed
        # navigation and imports the chapters, get_ncx_points drops the toc,
        # and the export fails only for the harmless reason that it has no
        # navigation document to convert (as on origin/main). An in-spine
        # (X)HTML nav is advisory too (the test above). Review 8's m2b, m4b and
        # m9 implement the old refusal and now fail these assertions.
        from routers.script import extract_epub_text
        ncx_text = _NCX.decode('utf-8')
        manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                            'media_type': 'application/x-dtbncx+xml'}}
        cases = (
            ('ncx-utf8-nul', _NCX.replace(b'Chapter One', b'Chapter\x00One')),
            ('ncx-truncated-utf16',
             (('\t' * 8 + ncx_text).encode('utf-16-le')) + b'\x00'),
            ('ncx-utf32', _NCX.decode('utf-8').encode('utf-32')),
        )
        for label, payload in cases:
            with self.subTest(case=label):
                raw = _add_ncx(_make_source_epub(), payload, keep_nav=False)
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    opf = archive.read('OEBPS/content.opf').decode('utf-8')
                raw = _put_member(
                    raw, 'OEBPS/content.opf',
                    opf.replace('<spine toc="ncx">',
                                '<spine toc="ncx"><itemref idref="ncx"/>')
                    .encode('utf-8'))
                text, report = extract_epub_text(
                    'synthetic.epub', archive_bytes=raw, include_report=True)
                self.assertIn('Hello synthetic world.', text)
                self.assertNotIn('\x00', text)
                self.assertIn('missing_or_malformed_navigation',
                              [row.get('reason') for row in report['rows']])
                spine_reasons = {row.get('resource'): row.get('reason')
                                 for row in report['rows']
                                 if row.get('kind') == 'spine'}
                self.assertEqual('non_html_resource',
                                 spine_reasons['OEBPS/toc.ncx'])
                self.assertEqual(
                    [], get_ncx_points(raw, manifest, 'OEBPS/content.opf'))
                with self.assertRaisesRegex(
                        ValueError,
                        'no navigation document and no NCX to convert'):
                    build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries())
        # Control: the same in-spine NCX, readable, still imports and exports.
        raw = _add_ncx(_make_source_epub(), _NCX, keep_nav=False)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            opf = archive.read('OEBPS/content.opf').decode('utf-8')
        raw = _put_member(
            raw, 'OEBPS/content.opf',
            opf.replace('<spine toc="ncx">',
                        '<spine toc="ncx"><itemref idref="ncx"/>')
            .encode('utf-8'))
        text, _report = extract_epub_text(
            'synthetic.epub', archive_bytes=raw, include_report=True)
        self.assertIn('Hello synthetic world.', text)
        self.assertEqual(
            'Chapter One',
            get_ncx_points(raw, manifest, 'OEBPS/content.opf')[0]['label'])
        built, _build_report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        validate_epub_readaloud(built)

    def test_an_ncx_media_type_selects_the_ncx_at_every_site(self):
        # Review 9 NIT-2: the three selection sites share the one
        # case-insensitive, parameter-dropping predicate (mutants m09, m10,
        # m11). One upper-case and one parameterised spelling each run through
        # _get_epub2_toc_entries' fallback selection (no spine toc=),
        # get_ncx_points and build_epub_readaloud's ncx_id lookup.
        from routers.script import extract_epub_text
        ncx = _NCX.replace(b'Chapter One', b'Contents Marker')
        for media_type in ('APPLICATION/X-DTBNCX+XML',
                           'application/x-dtbncx+xml; charset=utf-8'):
            with self.subTest(media_type=media_type):
                raw = _add_ncx(_make_source_epub(), ncx, keep_nav=False,
                               media_type=media_type, spine_toc=False)
                text = extract_epub_text('synthetic.epub', archive_bytes=raw)
                self.assertIn('Contents Marker', text)
                manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                                    'media_type': media_type}}
                self.assertEqual(
                    'Contents Marker',
                    get_ncx_points(raw, manifest, 'OEBPS/content.opf')[0]['label'])
                built, _report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3',
                    script_entries=_script_entries())
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    package = ET.fromstring(archive.read('OEBPS/content.opf'))
                spine = package.find('{http://www.idpf.org/2007/opf}spine')
                self.assertEqual('ncx', spine.get('toc'))

    def test_validate_epub_readaloud_names_the_utf32_smil(self):
        # L4 rev2: the SMIL reader shares the one decision. A future
        # ``except ValueError`` would turn this back into "Built EPUB SMIL is
        # malformed." and no other test would notice.
        built, _report = build_epub_readaloud(
            retained_epub_bytes=_make_source_epub(), audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            smil = archive.read('OEBPS/ch1.smil')
        raw = _put_member(built, 'OEBPS/ch1.smil',
                          smil.decode('utf-8').encode('utf-32'))
        with self.assertRaisesRegex(
                ValueError, r"UTF-32.*'OEBPS/ch1\.smil'"):
            validate_epub_readaloud(raw)


class MalformedHrefReaderTests(unittest.TestCase):
    """#2377 rev2: one unparsable-href rule in every read-aloud resolver."""

    _MALFORMED = ('http://[', 'http://[::1', '//[')
    _NAV = (b'<html xmlns="http://www.w3.org/1999/xhtml" '
            b'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
            b'<nav epub:type="toc"><ol>'
            b'<li><a href="{href}">Bad</a></li>'
            b'<li><a href="ch1.xhtml">Chapter One</a></li>'
            b'</ol></nav></body></html>')

    def _opf_with_href(self, item_id, href):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            opf = archive.read('OEBPS/content.opf')
        marker = f'id="{item_id}" href="'.encode()
        start = opf.index(marker) + len(marker)
        end = opf.index(b'"', start)
        return _put_member(source, 'OEBPS/content.opf',
                           opf[:start] + href.encode() + opf[end:])

    def test_a_malformed_manifest_href_is_the_documented_external_refusal(self):
        for href in self._MALFORMED:
            with self.subTest(href=href):
                raw = self._opf_with_href('c1', href)
                with self.assertRaisesRegex(
                        ValueError, 'Retained EPUB has an external manifest reference'):
                    get_spine_documents(raw)
                with self.assertRaisesRegex(
                        ValueError, 'Retained EPUB has an external manifest reference'):
                    build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries())

    def test_a_malformed_nav_href_is_skipped_like_an_external_link(self):
        for href in self._MALFORMED:
            with self.subTest(href=href):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml',
                                  self._NAV.replace(b'{href}', href.encode()))
                _opf, _package, _ns, _manifest, spine, metadata = get_spine_documents(raw)
                self.assertEqual(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'],
                                 [document['path'] for document in spine])
                self.assertEqual(['OEBPS/ch1.xhtml'],
                                 [link['path'] for link in metadata['toc']])

    def test_a_malformed_ncx_content_src_is_the_documented_external_refusal(self):
        for href in self._MALFORMED:
            with self.subTest(href=href):
                ncx = ('<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" '
                       'version="2005-1"><navMap><navPoint id="n1">'
                       '<navLabel><text>Chapter One</text></navLabel>'
                       f'<content src="{href}"/></navPoint></navMap></ncx>').encode()
                raw = _put_member(_make_source_epub(), 'OEBPS/toc.ncx', ncx)
                manifest = {'ncx': {'path': 'OEBPS/toc.ncx',
                                    'media_type': 'application/x-dtbncx+xml'}}
                with self.assertRaisesRegex(
                        ValueError, 'Retained EPUB NCX has an external NCX reference'):
                    get_ncx_points(raw, manifest, 'OEBPS/content.opf')

    def test_a_malformed_retained_smil_href_is_the_documented_refusal(self):
        source = _make_source_epub()
        opf_path, package, namespace, manifest, spine, meta = get_spine_documents(source)
        manifest_el = package.find(namespace + 'manifest')
        item = ET.SubElement(manifest_el, namespace + 'item')
        item.set('id', 'bad-smil')
        item.set('href', 'http://[')
        item.set('media-type', er.SMIL_MEDIA_TYPE)
        with patch_family(
                (norn_epub_structure, er),
                'get_spine_documents',
                return_value=(opf_path, package, namespace, manifest, spine, meta)):
            with self.assertRaisesRegex(
                    ValueError,
                    'Retained EPUB has an external/fragment SMIL reference'):
                build_epub_readaloud(
                    retained_epub_bytes=source, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3',
                    script_entries=_script_entries())

    def test_a_malformed_href_in_a_built_epub_is_the_documented_refusal(self):
        built, _report = build_epub_readaloud(
            retained_epub_bytes=_make_source_epub(), audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            opf = archive.read('OEBPS/content.opf')
            nav = archive.read('OEBPS/nav.xhtml')
            smil = archive.read('OEBPS/ch1.smil')
        cases = (
            ('manifest', 'OEBPS/content.opf',
             opf.replace(b'href="ch1.xhtml"', b'href="http://["', 1),
             'Built EPUB manifest has an external/fragment reference'),
            ('nav', 'OEBPS/nav.xhtml',
             nav.replace(b'href="ch1.xhtml"', b'href="http://["', 1),
             'Built EPUB nav link is external'),
            ('audio', 'OEBPS/ch1.smil',
             smil.replace(b'src="audio/audiobook.mp3"', b'src="http://["'),
             'Built EPUB SMIL audio reference is invalid'),
        )
        for name, member, data, message in cases:
            with self.subTest(case=name):
                with self.assertRaisesRegex(ValueError, message):
                    validate_epub_readaloud(_put_member(built, member, data))


class CaseInsensitiveReadaloudResolutionTests(unittest.TestCase):
    """#2325: read-aloud uses the shared resolver so recovered chapters sync."""

    @staticmethod
    def _rename_members(archive_bytes, mapping, extra=None):
        buffer = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as src, \
                zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                new_name = mapping.get(info.filename, info.filename)
                compress = zipfile.ZIP_STORED if new_name == 'mimetype' else zipfile.ZIP_DEFLATED
                dst.writestr(new_name, src.read(info.filename), compress_type=compress)
            for name, payload in (extra or {}).items():
                dst.writestr(name, payload, compress_type=zipfile.ZIP_DEFLATED)
        return buffer.getvalue()

    @staticmethod
    def _without_members(archive_bytes, names):
        buffer = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as src, \
                zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                if info.filename in names:
                    continue
                compress = zipfile.ZIP_STORED if info.filename == 'mimetype' else zipfile.ZIP_DEFLATED
                dst.writestr(info.filename, src.read(info.filename), compress_type=compress)
        return buffer.getvalue()

    def test_a_spine_item_cannot_read_another_items_exact_file(self):
        # #2324 gate blocker through read-aloud: item c2 declares `CH1.XHTML`
        # (absent) while `OEBPS/ch1.xhtml` is item c1's exact file. The build
        # must refuse rather than give two manifest items one href.
        from epub_package import EpubMissingSpineResourceError
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as source:
            opf = source.read('OEBPS/content.opf').replace(
                b'href="ch2.xhtml"', b'href="CH1.XHTML"')
        raw = self._without_members(
            _put_member(_make_source_epub(), 'OEBPS/content.opf', opf),
            {'OEBPS/ch2.xhtml'})
        with self.assertRaises(EpubMissingSpineResourceError) as ctx:
            get_spine_documents(raw)
        self.assertIn('spine index 1', str(ctx.exception))
        self.assertIn("'OEBPS/CH1.XHTML'", str(ctx.exception))
        with self.assertRaises(EpubMissingSpineResourceError) as build_ctx:
            build_epub_readaloud(
                retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                audio_filename='audiobook.mp3', script_entries=_script_entries())
        self.assertIn('spine index 1', str(build_ctx.exception))

    def _reserved_claim_book(self, href):
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as source:
            opf = source.read('OEBPS/content.opf').replace(
                b'href="ch2.xhtml"', f'href="{href}"'.encode())
        return self._without_members(
            _put_member(_make_source_epub(), 'OEBPS/content.opf', opf),
            {'OEBPS/ch2.xhtml'})

    def test_reserved_ocf_members_are_never_recovered_as_spine_chapters(self):
        # #2461 gate 2 blocker in read-aloud: a missing chapter that declares
        # a case variant of the OPF, mimetype or container.xml must stay
        # missing, not be narrated from the container's own file.
        from epub_package import EpubMissingSpineResourceError
        for href, declared in (('CONTENT.OPF', 'OEBPS/CONTENT.OPF'),
                               ('../MIMETYPE', 'MIMETYPE'),
                               ('../meta-inf/CONTAINER.XML',
                                'meta-inf/CONTAINER.XML')):
            with self.subTest(href=href):
                raw = self._reserved_claim_book(href)
                with self.assertRaises(EpubMissingSpineResourceError) as ctx:
                    get_spine_documents(raw)
                message = str(ctx.exception)
                self.assertIn('spine index 1', message)
                self.assertIn(repr(declared), message)
                with self.assertRaises(EpubMissingSpineResourceError):
                    build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries())

    def _nav_in_spine_book(self):
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as source:
            opf = source.read('OEBPS/content.opf').replace(
                b'<spine><itemref idref="c1"/>',
                b'<spine><itemref idref="nav"/><itemref idref="c1"/>')
        return _put_member(_make_source_epub(), 'OEBPS/content.opf', opf)

    def test_a_missing_in_spine_navigation_document_is_advisory(self):
        # Every navigation document is advisory (#2455's rule, decided for
        # #2461 r7): a missing in-spine nav loses only the table of contents.
        # main imported the book and no narrated text is lost.
        raw = self._without_members(self._nav_in_spine_book(),
                                    {'OEBPS/nav.xhtml'})
        _opf, _package, _namespace, _manifest, spine, meta = (
            get_spine_documents(raw))
        self.assertEqual(['OEBPS/nav.xhtml', 'OEBPS/ch1.xhtml',
                          'OEBPS/ch2.xhtml'], [item['path'] for item in spine])
        self.assertEqual([], meta.get('toc') or [])

    def test_an_ambiguous_in_spine_navigation_document_is_advisory(self):
        # The gate found this shape refusing in read-aloud while extraction
        # imported it; both are advisory now.
        raw = self._rename_members(self._nav_in_spine_book(),
                                   {'OEBPS/nav.xhtml': 'OEBPS/Nav.xhtml'})
        raw = _put_member(
            raw, 'OEBPS/NAV.xhtml',
            b'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" '
            b'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
            b'<nav epub:type="toc"><a href="ch1.xhtml">Chapter One</a>'
            b'</nav></body></html>')
        _opf, _package, _namespace, _manifest, spine, meta = (
            get_spine_documents(raw))
        self.assertEqual(['OEBPS/nav.xhtml', 'OEBPS/ch1.xhtml',
                          'OEBPS/ch2.xhtml'], [item['path'] for item in spine])
        self.assertEqual([], meta.get('toc') or [])

    def test_exact_references_to_reserved_ocf_members_behave_as_on_main(self):
        # An exact reference still resolves to that member, as main read it;
        # only case recovery is excluded. The build then refuses exactly where
        # main refused (the member is not an XHTML chapter).
        cases = (
            ('content.opf', 'OEBPS/content.opf',
             'Spine document is not in the XHTML namespace'),
            ('../mimetype', 'mimetype', 'Spine document is malformed'),
            ('../META-INF/container.xml', 'META-INF/container.xml',
             'Spine document is not in the XHTML namespace'),
        )
        for href, member, message in cases:
            with self.subTest(href=href):
                raw = self._reserved_claim_book(href)
                _opf, _package, _namespace, _manifest, spine, _meta = (
                    get_spine_documents(raw))
                self.assertEqual(member, spine[1]['path'])
                with self.assertRaises(ValueError) as ctx:
                    build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3',
                        script_entries=_script_entries())
                self.assertIn(message, str(ctx.exception))
                self.assertIn(member, str(ctx.exception))

    def test_get_xhtml_segments_cannot_read_another_items_exact_file(self):
        # The gate's reproducer through the one reader that opens chapter
        # bytes: `OEBPS/CH1.XHTML` is absent and `OEBPS/ch1.xhtml` belongs to
        # item c1, so the direct API must keep main's missing-document refusal
        # instead of returning chapter one's text.
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as source:
            opf = source.read('OEBPS/content.opf').replace(
                b'href="ch2.xhtml"', b'href="CH1.XHTML"')
        raw = self._without_members(
            _put_member(_make_source_epub(), 'OEBPS/content.opf', opf),
            {'OEBPS/ch2.xhtml'})
        with self.assertRaises(ValueError) as ctx:
            get_xhtml_segments(raw, 'OEBPS/CH1.XHTML')
        self.assertEqual('Spine document is missing: OEBPS/CH1.XHTML',
                         str(ctx.exception))
        # The member itself is still readable by its exact name.
        _root, segments, _full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        self.assertIn('Hello synthetic world.', '\n'.join(s['text'] for s in segments))

    def test_get_xhtml_segments_cannot_recover_the_package_document(self):
        # Rev8 NIT-3: a direct caller that supplied only ``declared_paths``
        # used to recover the OPF by case and read the package metadata. The
        # reserved-member guard is unconditional, so the OPF is never a
        # case-recovery candidate at this reader either. An exact reference
        # still reaches the member, exactly as on ``main``.
        raw = _make_source_epub()
        with self.assertRaises(ValueError) as ctx:
            get_xhtml_segments(
                raw, 'OEBPS/CONTENT.OPF',
                declared_paths=['OEBPS/CH1.XHTML', 'OEBPS/CONTENT.OPF'])
        self.assertEqual('Spine document is missing: OEBPS/CONTENT.OPF',
                         str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            get_xhtml_segments(raw, 'OEBPS/content.opf')
        self.assertIn('not in the XHTML namespace', str(ctx.exception))

    def test_spine_document_media_type_matches_a_case_recovered_items_declared_path(self):
        # main's media-type lookup compared the manifest href, so a
        # media_type=None caller naming a case-recovered item's declared path
        # still got its media type (and hidden handling). Restored here.
        raw = self._rename_members(
            _make_source_epub(), {'OEBPS/ch2.xhtml': 'OEBPS/Ch2.xhtml'})
        _opf, _package, _namespace, manifest, spine, _meta = get_spine_documents(raw)
        self.assertEqual('OEBPS/Ch2.xhtml', spine[1]['path'])
        self.assertEqual('OEBPS/ch2.xhtml', spine[1]['declared_path'])
        self.assertEqual('application/xhtml+xml',
                         er._spine_document_media_type(raw, 'OEBPS/ch2.xhtml'))
        _root, segments, _full = get_xhtml_segments(raw, 'OEBPS/ch2.xhtml')
        self.assertIn('Final synthetic paragraph.', '\n'.join(s['text'] for s in segments))

    def test_two_missing_items_sharing_one_recovery_member_refuse_in_readaloud(self):
        from epub_package import EpubAmbiguousResourceError
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as source:
            opf = source.read('OEBPS/content.opf').replace(
                b'href="ch1.xhtml"', b'href="Ch1.xhtml"').replace(
                b'href="ch2.xhtml"', b'href="CH1.XHTML"')
        raw = self._without_members(
            _put_member(_make_source_epub(), 'OEBPS/content.opf', opf),
            {'OEBPS/ch2.xhtml'})
        with self.assertRaises(EpubAmbiguousResourceError) as ctx:
            get_spine_documents(raw)
        message = str(ctx.exception)
        self.assertIn('spine index 0', message)
        self.assertIn("'OEBPS/Ch1.xhtml'", message)
        self.assertIn("'OEBPS/CH1.XHTML'", message)
        self.assertIn("'OEBPS/ch1.xhtml'", message)
        self.assertIn('both match', message)
        with self.assertRaises(EpubAmbiguousResourceError):
            build_epub_readaloud(
                retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_a_text_spine_item_cannot_read_an_image_items_exact_file(self):
        from epub_package import EpubMissingSpineResourceError
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as source:
            opf = source.read('OEBPS/content.opf').replace(
                b'href="ch2.xhtml"', b'href="PLATE.PNG"').replace(
                b'<item id="cover"',
                b'<item id="plate" href="plate.png" media-type="image/png"/>'
                b'<item id="cover"')
        raw = self._without_members(
            _put_member(_make_source_epub(), 'OEBPS/content.opf', opf),
            {'OEBPS/ch2.xhtml'})
        raw = _put_member(raw, 'OEBPS/plate.png', b'\x89PNG\r\n\x1a\nsynthetic')
        with self.assertRaises(EpubMissingSpineResourceError) as ctx:
            get_spine_documents(raw)
        self.assertIn('spine index 1', str(ctx.exception))
        self.assertIn("'OEBPS/PLATE.PNG'", str(ctx.exception))

    def test_a_navigation_target_cannot_recover_another_items_exact_file(self):
        # A navigation target that only folds onto another manifest item's
        # exact file stays unresolved, as on main; it is not rewritten.
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as source:
            opf = source.read('OEBPS/content.opf').replace(
                b'<item id="cover"',
                b'<item id="extra" href="Extra.xhtml" '
                b'media-type="application/xhtml+xml"/><item id="cover"')
            nav = source.read('OEBPS/nav.xhtml').replace(
                b'href="ch2.xhtml"', b'href="EXTRA.XHTML"')
        raw = _put_member(_make_source_epub(), 'OEBPS/content.opf', opf)
        raw = _put_member(raw, 'OEBPS/nav.xhtml', nav)
        raw = _put_member(
            raw, 'OEBPS/Extra.xhtml',
            b'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
            b'<body><p>Extra paragraph.</p></body></html>')
        _opf, _pkg, _ns, _manifest, _spine, meta = get_spine_documents(raw)
        self.assertIn('OEBPS/EXTRA.XHTML', [entry['path'] for entry in meta['toc']])

    def test_epub3_case_mismatched_spine_and_nav_synchronize_and_validate(self):
        raw = self._rename_members(
            _make_source_epub(),
            {'OEBPS/ch2.xhtml': 'OEBPS/Ch2.xhtml', 'OEBPS/nav.xhtml': 'OEBPS/Nav.xhtml'})
        _opf, _pkg, _ns, manifest, spine, meta = get_spine_documents(raw)
        self.assertEqual('OEBPS/Ch2.xhtml', spine[1]['path'])
        self.assertEqual('OEBPS/Nav.xhtml', manifest['nav']['path'])
        self.assertIn('OEBPS/Ch2.xhtml', [entry['path'] for entry in meta['toc']])
        _root, segments, _full = get_xhtml_segments(raw, 'OEBPS/ch2.xhtml')
        self.assertTrue(any('Final synthetic paragraph.' in s['text'] for s in segments))

        built, report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        self.assertEqual(2, report['spine_documents'])
        validation = validate_epub_readaloud(built)
        self.assertEqual(2, validation['smil_files'])
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            self.assertIn('OEBPS/Ch2.xhtml', archive.namelist())
            self.assertIn('OEBPS/Ch2.smil', archive.namelist())

    def test_epub2_case_mismatched_ncx_and_spine_synchronize_and_validate(self):
        ncx = (
            b'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
            b'<navMap>'
            b'<navPoint id="n1"><navLabel><text>Chapter One</text></navLabel>'
            b'<content src="ch1.xhtml"/></navPoint>'
            b'<navPoint id="n2"><navLabel><text>Chapter Two</text></navLabel>'
            b'<content src="CH2.XHTML"/></navPoint>'
            b'</navMap></ncx>'
        )
        base = _make_source_epub()
        buffer = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(base)) as src, \
                zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                if info.filename == 'OEBPS/nav.xhtml':
                    continue
                data = src.read(info.filename)
                if info.filename == 'OEBPS/content.opf':
                    data = data.replace(b'version="3.0"', b'version="2.0"').replace(
                        b'<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
                        b'<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
                    ).replace(b'<spine>', b'<spine toc="ncx">')
                target_name = 'OEBPS/Ch2.xhtml' if info.filename == 'OEBPS/ch2.xhtml' else info.filename
                compress = zipfile.ZIP_STORED if target_name == 'mimetype' else zipfile.ZIP_DEFLATED
                dst.writestr(target_name, data, compress_type=compress)
            dst.writestr('OEBPS/Toc.ncx', ncx)
        raw = buffer.getvalue()
        _opf, _pkg, _ns, manifest, _spine, _meta = get_spine_documents(raw)
        points = get_ncx_points(raw, manifest, 'OEBPS/content.opf')
        self.assertEqual(['OEBPS/ch1.xhtml', 'OEBPS/Ch2.xhtml'], [pt['full'] for pt in points])
        built, report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        self.assertEqual(2, report['spine_documents'])
        self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])

    def test_case_or_parameter_variant_ncx_media_type_is_still_the_ncx(self):
        # The manifest classification, get_ncx_points and the build's spine
        # `toc` update share one normalized predicate (Rule 15).
        ncx = (
            b'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
            b'<navMap>'
            b'<navPoint id="n1"><navLabel><text>Chapter One</text></navLabel>'
            b'<content src="ch1.xhtml"/></navPoint>'
            b'<navPoint id="n2"><navLabel><text>Chapter Two</text></navLabel>'
            b'<content src="ch2.xhtml"/></navPoint>'
            b'</navMap></ncx>'
        )
        for media_type in (b'Application/X-DTBNCX+XML',
                           b'application/x-dtbncx+xml; charset=utf-8'):
            with self.subTest(media_type=media_type):
                buffer = io.BytesIO()
                with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as src, \
                        zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as dst:
                    for info in src.infolist():
                        if info.filename == 'OEBPS/nav.xhtml':
                            continue
                        data = src.read(info.filename)
                        if info.filename == 'OEBPS/content.opf':
                            data = data.replace(b'version="3.0"', b'version="2.0"').replace(
                                b'<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
                                b'<item id="ncx" href="toc.ncx" media-type="'
                                + media_type + b'"/>'
                            ).replace(b'<spine>', b'<spine toc="ncx">')
                        compress = (zipfile.ZIP_STORED if info.filename == 'mimetype'
                                    else zipfile.ZIP_DEFLATED)
                        dst.writestr(info.filename, data, compress_type=compress)
                    dst.writestr('OEBPS/toc.ncx', ncx, compress_type=zipfile.ZIP_DEFLATED)
                raw = buffer.getvalue()
                _opf, _pkg, _ns, manifest, _spine, _meta = get_spine_documents(raw)
                points = get_ncx_points(raw, manifest, 'OEBPS/content.opf')
                self.assertEqual(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'],
                                 [pt['full'] for pt in points])
                built, _report = build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                    audio_filename='audiobook.mp3', script_entries=_script_entries())
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    self.assertIn(b'toc="ncx"', archive.read('OEBPS/content.opf'))

    def test_ambiguous_navigation_target_names_the_navigation_context(self):
        from epub_package import EpubAmbiguousResourceError
        raw = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(raw)) as source:
            nav = source.read('OEBPS/nav.xhtml').replace(
                b'href="ch2.xhtml"', b'href="CH2.XHTML"')
            ch2 = source.read('OEBPS/ch2.xhtml')
        raw = _put_member(raw, 'OEBPS/nav.xhtml', nav)
        raw = _put_member(raw, 'OEBPS/Ch2.xhtml', ch2)
        raw = _put_member(raw, 'OEBPS/CH2.xhtml', ch2)
        with self.assertRaises(EpubAmbiguousResourceError) as ctx:
            get_spine_documents(raw)
        message = str(ctx.exception)
        self.assertIn('Ambiguous EPUB navigation target:', message)
        self.assertNotIn('spine index', message)
        self.assertEqual(1, ctx.exception.spine_index)

    def test_ambiguous_case_match_is_refused_in_readaloud(self):
        from epub_package import EpubAmbiguousResourceError
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as src:
            ch2_bytes = src.read('OEBPS/ch2.xhtml')
        raw = self._rename_members(
            _make_source_epub(),
            {'OEBPS/ch2.xhtml': 'OEBPS/Ch2.xhtml'},
            extra={'OEBPS/CH2.xhtml': ch2_bytes})
        with self.assertRaises(EpubAmbiguousResourceError) as ctx:
            build_epub_readaloud(
                retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                audio_filename='audiobook.mp3', script_entries=_script_entries())
        message = str(ctx.exception)
        self.assertIn('spine index 1', message)
        self.assertIn("'OEBPS/ch2.xhtml'", message)
        self.assertIn("'OEBPS/CH2.xhtml'", message)
        self.assertIn("'OEBPS/Ch2.xhtml'", message)

    def test_an_ambiguous_ncx_document_is_advisory(self):
        # Every navigation document is advisory (#2455's rule, decided for
        # #2461 r7): an ambiguous NCX loses only the table of contents. The
        # build then names the missing navigation it needs for EPUB 3 output,
        # as main's builds failed too; no narrated chapter is affected.
        ncx = (
            b'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
            b'<navMap><navPoint id="n1"><navLabel><text>Chapter One</text></navLabel>'
            b'<content src="ch1.xhtml"/></navPoint></navMap></ncx>'
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as src, \
                zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                if info.filename == 'OEBPS/nav.xhtml':
                    continue
                data = src.read(info.filename)
                if info.filename == 'OEBPS/content.opf':
                    data = data.replace(b'version="3.0"', b'version="2.0"').replace(
                        b'<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
                        b'<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
                    ).replace(b'<spine>', b'<spine toc="ncx">')
                compress = (zipfile.ZIP_STORED if info.filename == 'mimetype'
                            else zipfile.ZIP_DEFLATED)
                dst.writestr(info.filename, data, compress_type=compress)
            # No exact `OEBPS/toc.ncx`; two case variants make the NCX ambiguous.
            dst.writestr('OEBPS/Toc.ncx', ncx, compress_type=zipfile.ZIP_DEFLATED)
            dst.writestr('OEBPS/TOC.ncx', ncx, compress_type=zipfile.ZIP_DEFLATED)
        raw = buffer.getvalue()
        _opf, _package, _namespace, manifest, spine, meta = get_spine_documents(raw)
        self.assertEqual(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'],
                         [item['path'] for item in spine])
        self.assertEqual('OEBPS/toc.ncx', manifest['ncx']['path'])
        self.assertEqual([], meta.get('toc') or [])
        # With no usable nav and no XHTML nav to generate from, the build's
        # own output rule refuses; main's builds failed here too.
        with self.assertRaises(ValueError) as build_ctx:
            build_epub_readaloud(
                retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                audio_filename='audiobook.mp3', script_entries=_script_entries())
        self.assertIn('no navigation document and no NCX',
                      str(build_ctx.exception))

    def test_ambiguous_orphan_manifest_item_does_not_refuse_readaloud(self):
        # read-aloud never reads an unreferenced, non-navigation manifest item;
        # its ambiguity must not abort a spine that is fully resolvable.
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as src:
            opf = src.read('OEBPS/content.opf')
        opf = opf.replace(
            b'<item id="cover"',
            b'<item id="orphan" href="orphan.css" media-type="text/css"/>'
            b'<item id="cover"')
        raw = _put_member(_make_source_epub(), 'OEBPS/content.opf', opf)
        raw = _put_member(raw, 'OEBPS/Orphan.css', b'body{}')
        raw = _put_member(raw, 'OEBPS/ORPHAN.css', b'body{}')
        _opf_path, _package, _namespace, manifest, spine, _meta = get_spine_documents(raw)
        self.assertEqual(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'],
                         [item['path'] for item in spine])
        self.assertEqual('OEBPS/orphan.css', manifest['orphan']['path'])
        self.assertFalse(manifest['orphan']['recovered'])

    def test_unique_case_orphan_manifest_item_is_still_recovered(self):
        # Skipping an orphan's refusal must not skip its resolution: a unique
        # case/NFC match is still recovered (and rewritten by the build).
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as src:
            opf = src.read('OEBPS/content.opf')
        opf = opf.replace(
            b'<item id="cover"',
            b'<item id="orphan" href="Orphan.css" media-type="text/css"/>'
            b'<item id="cover"')
        raw = _put_member(_make_source_epub(), 'OEBPS/content.opf', opf)
        raw = _put_member(raw, 'OEBPS/orphan.css', b'body{}')
        _opf_path, _package, _namespace, manifest, spine, _meta = get_spine_documents(raw)
        self.assertEqual(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'],
                         [item['path'] for item in spine])
        self.assertEqual('OEBPS/orphan.css', manifest['orphan']['path'])
        self.assertEqual('OEBPS/Orphan.css', manifest['orphan']['declared_path'])
        self.assertTrue(manifest['orphan']['recovered'])


class IncompleteDuplicateManifestIdTests(unittest.TestCase):
    """#2566: a repeated id refuses even when one of its items has no href."""

    _USABLE = b'<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
    _NO_HREF = b'<item id="c1" media-type="application/xhtml+xml"/>'
    _REFUSAL = 'Retained EPUB has duplicate manifest ids'

    def _with_manifest_items(self, replacement):
        source = _make_source_epub()
        with zipfile.ZipFile(io.BytesIO(source)) as archive:
            opf = archive.read('OEBPS/content.opf')
        self.assertEqual(1, opf.count(self._USABLE))
        return _put_member(source, 'OEBPS/content.opf',
                           opf.replace(self._USABLE, replacement))

    def _assert_refused(self, raw):
        with self.assertRaisesRegex(ValueError, self._REFUSAL):
            get_spine_documents(raw)
        # The direct-call fallback reads the same manifest (Rule 15).
        with self.assertRaisesRegex(ValueError, self._REFUSAL):
            get_xhtml_segments(raw, 'OEBPS/ch1.xhtml',
                               media_type='application/xhtml+xml')

    def _assert_accepted(self, raw):
        _opf, _package, _ns, manifest, spine, _meta = get_spine_documents(raw)
        self.assertEqual(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'],
                         [document['path'] for document in spine])
        self.assertEqual('OEBPS/ch1.xhtml', manifest['c1']['path'])
        _root, segments, _full = get_xhtml_segments(
            raw, 'OEBPS/ch1.xhtml', media_type='application/xhtml+xml')
        self.assertIn('Hello synthetic world.',
                      [segment['text'] for segment in segments])
        return manifest

    def test_a_no_href_item_before_the_usable_item_refuses(self):
        self._assert_refused(self._with_manifest_items(self._NO_HREF + self._USABLE))

    def test_a_no_href_item_after_the_usable_item_refuses(self):
        self._assert_refused(self._with_manifest_items(self._USABLE + self._NO_HREF))

    def test_two_complete_items_sharing_an_id_still_refuse(self):
        self._assert_refused(self._with_manifest_items(
            self._USABLE
            + b'<item id="c1" href="ch2.xhtml" media-type="application/xhtml+xml"/>'))

    def test_a_unique_no_href_item_is_still_skipped(self):
        for order in ('before', 'after'):
            with self.subTest(order=order):
                stub = b'<item id="c1-stub" media-type="application/xhtml+xml"/>'
                items = (stub + self._USABLE if order == 'before'
                         else self._USABLE + stub)
                manifest = self._assert_accepted(self._with_manifest_items(items))
                self.assertNotIn('c1-stub', manifest)

    def test_items_without_an_id_are_still_skipped(self):
        manifest = self._assert_accepted(self._with_manifest_items(
            b'<item href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            b'<item href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            b'<item id="" media-type="application/xhtml+xml"/>'
            b'<item id="" href="ch2.xhtml" media-type="application/xhtml+xml"/>'
            + self._USABLE))
        self.assertNotIn('', manifest)


def _nav_with_type(epub_type, *, tag='nav'):
    """The source nav with its toc element's tag and epub:type replaced."""
    with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as archive:
        nav = archive.read('OEBPS/nav.xhtml').decode('utf-8')
    return nav.replace('<nav epub:type="toc">', f'<{tag} epub:type="{epub_type}">').replace(
        '</nav>', f'</{tag}>')


class TocNavTokenListTests(unittest.TestCase):
    """#2652: epub:type is a token list; every toc-nav reader agrees."""

    ACCEPTED = ('toc', 'landmarks toc', 'toc landmarks', 'landmarks  toc ',
                'landmarks\ttoc')
    REFUSED = ('landmarks', 'tocx', 'TOC', 'toc-list', 'page-list', '')

    def _build(self, raw):
        return build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_a_toc_token_in_a_list_exports_and_validates(self):
        for epub_type in self.ACCEPTED:
            with self.subTest(epub_type=epub_type):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml',
                                  _nav_with_type(epub_type).encode('utf-8'))
                built, report = self._build(raw)
                self.assertEqual(2, report['toc_entries'])
                result = validate_epub_readaloud(built)
                self.assertEqual(2, result['toc_links'])
                self.assertEqual(2, result['labelled_toc_entries'])
                with zipfile.ZipFile(io.BytesIO(built)) as archive:
                    nav = ET.fromstring(archive.read('OEBPS/nav.xhtml'))
                nav_el = next(el for el in nav.iter() if er._local(el.tag) == 'nav')
                # The retained nav keeps the book's own token list (an XML
                # parser reads a tab in an attribute value as a space).
                self.assertEqual(epub_type.split(),
                                 nav_el.get('{http://www.idpf.org/2007/ops}type').split())

    def test_a_nav_without_a_toc_token_is_still_refused(self):
        # Paired negative control: only the whole ``toc`` token names the
        # table of contents. Case, prefixes and other nav types stay refused,
        # and a non-nav element typed toc is not the toc nav.
        rows = [(value, 'nav') for value in self.REFUSED] + [('toc', 'section')]
        for epub_type, tag in rows:
            with self.subTest(epub_type=epub_type, tag=tag):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml',
                                  _nav_with_type(epub_type, tag=tag).encode('utf-8'))
                with self.assertRaisesRegex(
                        ValueError, '^Built EPUB nav document has no epub:type toc nav element\\.$'):
                    self._build(raw)

    def test_the_output_validator_reads_the_built_nav_by_token(self):
        built, _report = self._build(_make_source_epub())
        for epub_type in self.ACCEPTED:
            with self.subTest(accepted=epub_type):
                changed = _put_member(built, 'OEBPS/nav.xhtml',
                                      _nav_with_type(epub_type).encode('utf-8'))
                self.assertEqual(2, validate_epub_readaloud(changed)['toc_links'])
        for epub_type in self.REFUSED:
            with self.subTest(refused=epub_type):
                changed = _put_member(built, 'OEBPS/nav.xhtml',
                                      _nav_with_type(epub_type).encode('utf-8'))
                with self.assertRaisesRegex(ValueError, 'no epub:type toc nav element'):
                    validate_epub_readaloud(changed)

    def test_every_toc_nav_reader_agrees(self):
        # Rule 15: the spine reader's toc, the case-recovery link repair and
        # the output validator answer "is this the toc nav?" the same way.
        built, _report = self._build(_make_source_epub())
        resolver = er.EpubResourceResolver(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'])
        for epub_type in self.ACCEPTED + self.REFUSED:
            with self.subTest(epub_type=epub_type):
                nav = _nav_with_type(epub_type)
                source = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml', nav.encode('utf-8'))
                spine_toc = bool(get_spine_documents(source)[-1]['toc'])
                cased = nav.replace('href="ch1.xhtml"', 'href="CH1.xhtml"').encode('utf-8')
                repaired = er._repair_recovered_nav_links(cased, 'OEBPS/nav.xhtml', resolver)
                repair_reads = b'href="ch1.xhtml"' in repaired
                try:
                    validate_epub_readaloud(_put_member(
                        built, 'OEBPS/nav.xhtml', nav.encode('utf-8')))
                    validator_reads = True
                except ValueError:
                    validator_reads = False
                self.assertEqual(epub_type in self.ACCEPTED, spine_toc)
                self.assertEqual(spine_toc, repair_reads)
                self.assertEqual(spine_toc, validator_reads)

    def test_tokens_split_on_xml_whitespace_only(self):
        # epub:type splits on XML whitespace, the rule
        # epub_package.is_navigation_document already uses (Rule 15). A
        # character reference keeps a tab, line feed or carriage return in the
        # parsed value; a no-break or em space joins two tokens into one.
        built, _report = self._build(_make_source_epub())
        resolver = er.EpubResourceResolver(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'])
        rows = (('landmarks&#9;toc', True), ('landmarks&#10;toc', True),
                ('landmarks&#13;toc', True), ('landmarks&#160;toc', False),
                ('landmarks toc', False), ('landmarks toc', False),
                ('toc ', False))
        for epub_type, is_toc in rows:
            with self.subTest(epub_type=epub_type):
                nav = _nav_with_type(epub_type)
                source = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml', nav.encode('utf-8'))
                self.assertEqual(is_toc, bool(get_spine_documents(source)[-1]['toc']))
                cased = nav.replace('href="ch1.xhtml"', 'href="CH1.xhtml"').encode('utf-8')
                repaired = er._repair_recovered_nav_links(cased, 'OEBPS/nav.xhtml', resolver)
                self.assertEqual(is_toc, b'href="ch1.xhtml"' in repaired)
                changed = _put_member(built, 'OEBPS/nav.xhtml', nav.encode('utf-8'))
                if is_toc:
                    self.assertEqual(2, self._build(source)[1]['toc_entries'])
                    self.assertEqual(2, validate_epub_readaloud(changed)['toc_links'])
                else:
                    with self.assertRaisesRegex(ValueError, 'no epub:type toc nav element'):
                        self._build(source)
                    with self.assertRaisesRegex(ValueError, 'no epub:type toc nav element'):
                        validate_epub_readaloud(changed)

    def test_the_first_toc_nav_is_the_table_of_contents(self):
        # A nav document may carry more than one nav typed toc. The first is
        # the table of contents, as the spine reader reads it, and the output
        # validator checks and counts only that one: a later nav's external
        # link does not refuse the export, valid links in a later toc nav do
        # not inflate toc_entries, and an external, empty or href-less first
        # toc nav refuses the export even when a valid toc nav follows.
        nav = _nav_with_type('toc')
        external = ('<nav epub:type="{}"><ol><li><a href="https://example.org/">'
                    'Ext</a></li></ol></nav>')
        empty = '<nav epub:type="{}"><h1>Contents</h1><ol></ol></nav>'
        no_href = '<nav epub:type="{}"><ol><li><a>Start</a></li></ol></nav>'
        valid_extra = ('<nav epub:type="{}"><ol>'
                       '<li><a href="ch1.xhtml">Extra One</a></li>'
                       '<li><a href="ch2.xhtml">Extra Two</a></li>'
                       '</ol></nav>')
        later = nav.replace('</nav>', '</nav>' + external, 1)
        later_valid = nav.replace('</nav>', '</nav>' + valid_extra, 1)
        first = nav.replace('<nav epub:type="toc">', external + '<nav epub:type="toc">', 1)
        first_empty = nav.replace('<nav epub:type="toc">', empty + '<nav epub:type="toc">', 1)
        first_no_href = nav.replace('<nav epub:type="toc">', no_href + '<nav epub:type="toc">', 1)
        for epub_type in ('landmarks toc', 'toc'):
            with self.subTest(later=epub_type):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml',
                                  later.format(epub_type).encode('utf-8'))
                built, report = self._build(raw)
                self.assertEqual(2, report['toc_entries'])
                self.assertEqual(2, validate_epub_readaloud(built)['toc_links'])
            with self.subTest(later_valid=epub_type):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml',
                                  later_valid.format(epub_type).encode('utf-8'))
                self.assertEqual(2, len(get_spine_documents(raw)[-1]['toc']))
                built, report = self._build(raw)
                self.assertEqual(2, report['toc_entries'])
                self.assertEqual(2, validate_epub_readaloud(built)['toc_links'])
            with self.subTest(first=epub_type):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml',
                                  first.format(epub_type).encode('utf-8'))
                with self.assertRaisesRegex(ValueError, '^Built EPUB nav link is external\\.$'):
                    self._build(raw)
            with self.subTest(first=(epub_type, 'empty')):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml',
                                  first_empty.format(epub_type).encode('utf-8'))
                with self.assertRaisesRegex(ValueError, '^Built EPUB nav document has no toc links\\.$'):
                    self._build(raw)
            with self.subTest(first=(epub_type, 'no_href')):
                raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml',
                                  first_no_href.format(epub_type).encode('utf-8'))
                with self.assertRaisesRegex(ValueError, '^Built EPUB nav document has no toc links\\.$'):
                    self._build(raw)

    def test_case_recovery_repairs_links_in_every_toc_nav(self):
        # _repair_recovered_nav_links repairs case-recovered hrefs across every
        # toc-typed nav, not only the first one, while leaving non-toc navs untouched.
        resolver = er.EpubResourceResolver(['OEBPS/ch1.xhtml', 'OEBPS/ch2.xhtml'])
        nav = _nav_with_type('toc')
        non_toc = ('<nav epub:type="landmarks"><ol>'
                   '<li><a href="CH2.xhtml">Landmark</a></li></ol></nav>')
        for second_type in ('toc', 'landmarks toc'):
            with self.subTest(second_type=second_type):
                second = (f'<nav epub:type="{second_type}"><ol>'
                          '<li><a href="CH2.xhtml">Later Two</a></li></ol></nav>')
                doc = nav.replace('</nav>', '</nav>' + second + non_toc, 1)
                repaired = er._repair_recovered_nav_links(
                    doc.encode('utf-8'), 'OEBPS/nav.xhtml', resolver)
                root = ET.fromstring(repaired)
                navs = [el for el in root.iter() if er._local(el.tag) == 'nav']
                hrefs = [[a.get('href') for a in el.iter() if er._local(a.tag) == 'a']
                         for el in navs]
                self.assertEqual([['ch1.xhtml', 'ch2.xhtml'], ['ch2.xhtml'], ['CH2.xhtml']],
                                 hrefs)


def _with_head_meta(markup, meta):
    head_end = markup.index('</title>') + len('</title>')
    return markup[:head_end] + meta + markup[head_end:]


def _declared(markup, encoding):
    assert markup.startswith('<?xml version="1.0"?>')
    return markup.replace('<?xml version="1.0"?>',
                          f'<?xml version="1.0" encoding="{encoding}"?>', 1)


class ReencodedMetaCharsetTests(unittest.TestCase):
    """#2651: a document written as UTF-8 declares UTF-8 everywhere it says."""

    def _build_member(self, name, payload):
        raw = _put_member(_make_source_epub(), name, payload)
        built, report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        validate_epub_readaloud(built)
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            return archive.read(name), report

    def _source(self, name):
        with zipfile.ZipFile(io.BytesIO(_make_source_epub())) as archive:
            return archive.read(name).decode('utf-8')

    def test_validator_refuses_stale_xhtml_charset_after_build(self):
        built, _ = build_epub_readaloud(
            retained_epub_bytes=_make_source_epub(), audio_bytes=b'abc',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        for path in ('OEBPS/nav.xhtml', 'OEBPS/ch1.xhtml'):
            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                text = archive.read(path).decode()
            for declaration in ('<meta charset="utf-16"/>',
                                '<h:meta xmlns:h="http://www.w3.org/1999/xhtml" CHARSET="utf&#45;16"/>',
                                '<meta http-equiv="Content-Type" content="text/html;charset=latin1"/>'):
                with self.subTest(path=path, declaration=declaration):
                    payload = _with_head_meta(text, declaration)
                    with self.assertRaisesRegex(ValueError, 'charset'):
                        validate_epub_readaloud(_put_member(built, path, payload.encode()))
            control = _with_head_meta(text, '<link charset="utf-16"/><meta charset="utf8"/>'
                                      '<meta xmlns="" charset="utf-16"/>')
            validate_epub_readaloud(_put_member(built, path, control.encode()))

    def test_unicode_namespace_scopes_and_meta_only_rewrites(self):
        ns = 'http://www.w3.org/1999/xhtml'
        escaped = ns.replace('h', '&#104;', 1)
        page = self._source('OEBPS/nav.xhtml')
        keep = ('<link charset="latin1"/><script charset="shift_jis"/>'
                '<META charset="latin1"/><meta charset="unicode20utf8"/>'
                '<meta charset="x-unicode20utf8"/>')
        scoped = (f'<é xmlns:h="{escaped}"><h:link charset="latin1"/>'
                  '<h:meta charset="utf-16"/></é>'
                  # A combining mark is a name character, not a name start (#2674).
                  f'<e\u0301x xmlns:h="{escaped}"><h:meta charset="utf-16"/></e\u0301x>'
                  f'<a xmlns="urn:other"><b xmlns="{escaped}"><meta charset="utf-16"/></b></a>'
                  '<s:svg xmlns:s="urn:svg" xmlns="urn:other"><meta charset="latin1"/></s:svg>'
                  '<meta charset="utf-16"/>')
        actual, _ = self._build_member('OEBPS/nav.xhtml', _with_head_meta(page, keep + scoped).encode())
        expected, _ = self._build_member('OEBPS/nav.xhtml', page.encode())
        self.assertEqual(_with_head_meta(expected.decode(), keep + scoped.replace('utf-16', 'utf-8')),
                         actual.decode())

    def test_manifest_properties_use_xml_whitespace_for_overlay_and_cover(self):
        from epub_publication import get_epub_publication_candidate
        name = 'OEBPS/content.opf'
        original = self._source(name)
        for space in (' ', '\u00a0'):
            with self.subTest(space=space):
                props = 'cover-image' + space + 'other'
                opf = original.replace('cover-image', props)
                source = _put_member(_make_source_epub(), name, opf.encode())
                candidate = get_epub_publication_candidate(source, filename='book.epub', text_sha256='0'*64)
                self.assertEqual(space != ' ', candidate['cover_status'] == 'not_declared')
        props = 'other\u00a0media-overlay'
        opf = original.replace('properties="nav"', f'properties=" \t&#10;nav {props} media-overlay "')
        built, _ = build_epub_readaloud(
            retained_epub_bytes=_put_member(_make_source_epub(), name, opf.encode()),
            audio_bytes=b'abc', audio_filename='audiobook.mp3', script_entries=_script_entries())
        with zipfile.ZipFile(io.BytesIO(built)) as archive:
            emitted = archive.read(name).decode()
        self.assertIn(f'properties="nav {props}"', emitted)
        validate_epub_readaloud(built)
        with self.assertRaisesRegex(ValueError, 'properties token'):
            validate_epub_readaloud(_put_member(built, name, emitted.replace(props, 'media-overlay').encode()))

    def test_a_reencoded_document_exports_like_its_utf8_twin(self):
        # The same document written in its own codec and in UTF-8 must build
        # identical bytes: the XML declaration and every <meta> encoding
        # declaration say UTF-8, and nothing else in the markup moves.
        meta_charset = '<meta charset="{}"/>'
        http_equiv = ('<meta http-equiv="Content-Type" '
                      'content="application/xhtml+xml; charset={}"/>')
        http_equiv_upper = ("<meta content='text/html;charset={}' "
                            "http-equiv='content-type'/>")
        rows = (
            ('retained nav, utf-16 BOM, meta charset', 'OEBPS/nav.xhtml',
             meta_charset, 'utf-16', 'utf-16', 'utf-16'),
            ('retained nav, utf-16 BOM, http-equiv', 'OEBPS/nav.xhtml',
             http_equiv, 'utf-16', 'utf-16', 'utf-16'),
            ('retained nav, shift_jis, http-equiv reordered', 'OEBPS/nav.xhtml',
             http_equiv_upper, 'shift_jis', 'Shift_JIS', 'shift_jis'),
            ('retained nav, utf-16 BOM, capitalised charset parameter',
             'OEBPS/nav.xhtml', http_equiv.replace('charset=', 'Charset='),
             'utf-16', 'utf-16', 'utf-16'),
            ('narrated chapter, utf-16 BOM, meta charset', 'OEBPS/ch1.xhtml',
             meta_charset, 'utf-16', 'UTF-16', 'utf-16'),
            ('narrated chapter, utf-16 BOM, http-equiv', 'OEBPS/ch1.xhtml',
             http_equiv, 'utf-16', 'utf-16', 'utf-16'),
        )
        for label, name, meta, declared, label_in_meta, codec in rows:
            with self.subTest(case=label):
                source = self._source(name)
                control, control_report = self._build_member(
                    name, _declared(_with_head_meta(source, meta.format('utf-8')),
                                    'utf-8').encode('utf-8'))
                legacy = _declared(_with_head_meta(source, meta.format(label_in_meta)),
                                   declared)
                output, report = self._build_member(name, legacy.encode(codec))
                self.assertNotIn(b'\x00', output)
                self.assertNotIn(label_in_meta.lower().encode('ascii'), output.lower())
                self.assertEqual(control, output)
                self.assertEqual(control_report['spine_documents'], report['spine_documents'])
                self.assertEqual(control_report['toc_entries'], report['toc_entries'])

    def test_declarations_that_already_match_or_are_not_encodings_are_unchanged(self):
        # Paired negative controls: a UTF-8 declaration keeps its own spelling,
        # and text that only looks like a charset is not a declaration.
        source = self._source('OEBPS/nav.xhtml')
        unchanged = (
            '<meta charset="UTF-8"/>',
            "<meta charset='utf8'/>",
            '<meta http-equiv="Content-Type" content="text/html; charset=UTF-8"/>',
            '<meta name="description" content="charset=utf-16"/>',
            '<meta http-equiv="refresh" content="5; charset=utf-16"/>',
            '<!-- <meta charset="utf-16"/> -->',
            '<!--\n<meta charset="utf-16"/>\n-->',
            '<meta name="charset" content="utf-16"/>',
            '<![CDATA[<meta charset="utf-16"/>]]>',
            '<![CDATA[\n<meta charset="utf-16"/>\n]]>',
            '<?pi\n<meta charset="utf-16"/>\n?>',
            '<script>&lt;meta charset="utf-16"/&gt;</script>',
        )
        for meta in unchanged:
            with self.subTest(meta=meta):
                nav = _with_head_meta(source, meta)
                output, _report = self._build_member('OEBPS/nav.xhtml', nav.encode('utf-8'))
                self.assertEqual(nav.encode('utf-8'),
                                 output.replace(b'\n<!DOCTYPE html>', b'', 1))
                # The same page re-encoded from UTF-16 keeps those bytes too.
                output, _report = self._build_member(
                    'OEBPS/nav.xhtml', _declared(nav, 'utf-16').encode('utf-16'))
                self.assertEqual(_declared(nav, 'utf-8').encode('utf-8'),
                                 output.replace(b'\n<!DOCTYPE html>', b'', 1))

    def test_every_declaration_in_a_page_names_utf8(self):
        # Each row is a page in UTF-16 and its UTF-8 twin, as a retained nav
        # and as a narrated chapter. Both export the same bytes, and no
        # UTF-16 label is left: every declaration in the page is rewritten,
        # a quoted charset parameter is replaced whole (quotes kept), and
        # "charset" is found the way HTML finds it.
        rows = (
            ('two declarations', '<meta charset="{0}"/>'
             '<meta http-equiv="Content-Type" content="text/html; charset={0}"/>'),
            ('two charset parameters',
             '<meta http-equiv="Content-Type" content="text/html; charset={0}; charset={0}"/>'),
            ('double-quoted parameter',
             '<meta http-equiv="Content-Type" content=\'text/html; charset="{0}"\'/>'),
            ('single-quoted parameter',
             '<meta http-equiv="Content-Type" content="text/html; charset=\'{0}\'"/>'),
            ('entity-quoted parameter',
             '<meta http-equiv="Content-Type" content="text/html; charset=&quot;{0}&quot;"/>'),
            ('parameter inside a longer name',
             '<meta http-equiv="Content-Type" content="text/html;xcharset={0}"/>'),
            ('line break inside content',
             '<meta http-equiv="Content-Type" content="text/html;\n charset={0}"/>'),
            ('spaces around the equals sign',
             '<meta http-equiv="Content-Type" content="text/html; charset = {0}"/>'),
            ('value ended by a space',
             '<meta http-equiv="Content-Type" content="text/html; charset={0} ; x=1"/>'),
            ('padded http-equiv',
             '<meta http-equiv=" Content-Type " content="text/html; charset={0}"/>'),
            ('character reference in http-equiv',
             '<meta http-equiv="Content&#45;Type" content="text/html; charset={0}"/>'),
            ('newline reference in http-equiv',
             '<meta http-equiv="Content-Type&#10;" content="text/html; charset={0}"/>'),
            ('upper-case attribute names', '<meta CHARSET="{0}"/>'
             '<meta HTTP-EQUIV="Content-Type" CONTENT="text/html; charset={0}"/>'),
            ('charset and http-equiv on one meta', '<meta charset="{0}" '
             'http-equiv="Content-Type" content="text/html; charset={0}"/>'),
            ('prefixed XHTML meta',
             '<h:meta xmlns:h="http://www.w3.org/1999/xhtml" charset="{0}"/>'),
        )
        for name in ('OEBPS/nav.xhtml', 'OEBPS/ch1.xhtml'):
            source = self._source(name)
            for label, meta in rows:
                with self.subTest(member=name, case=label):
                    control, _report = self._build_member(
                        name, _declared(_with_head_meta(source, meta.format('utf-8')),
                                        'utf-8').encode('utf-8'))
                    legacy = _declared(_with_head_meta(source, meta.format('utf-16')), 'utf-16')
                    output, _report = self._build_member(name, legacy.encode('utf-16'))
                    self.assertNotIn(b'utf-16', output.lower())
                    self.assertEqual(control, output)

    def test_labels_that_are_utf8_or_not_declarations_stay_put(self):
        # Paired negative controls for the rows above: a padded UTF-8 label is
        # UTF-8, an unmatched quote or a missing "=" is no declaration in
        # HTML, and a meta in another namespace is not an XHTML meta.
        source = self._source('OEBPS/nav.xhtml')
        unchanged = (
            '<meta charset=" UTF-8 "/>',
            '<meta charset="unicode-1-1-utf-8"/>',
            '<meta charset="utf&#45;8"/>',
            '<meta http-equiv="Content-Type" content=\'text/html; charset=" utf-8 "\'/>',
            '<meta http-equiv="Content-Type" content="text/html; charset=unicode-1-1-utf-8"/>',
            '<meta http-equiv="Content-Type" content="text/html; charset=utf&#45;8"/>',
            '<meta http-equiv="Content-Type" content="text/html; charset=&quot;utf-16"/>',
            '<meta http-equiv="Content-Type" content="text/html; charset=&quot;utf-16; charset=utf-16"/>',
            '<meta http-equiv="Content-Type" content="text/html; charset utf-16"/>',
            '<meta http-equiv="Content-Type\xa0" content="text/html; charset=utf-16"/>',
            '<x:meta xmlns:x="urn:example:not-xhtml" charset="utf-16"/>',
            '<meta http-equiv="Content-Type" content="text/html; charset=;"/>',
            # A long s is not an ASCII "s": HTML matches "charset" ASCII-only.
            '<meta http-equiv="Content-Type" content="text/html; char\u017fet=utf-16"/>',
        )
        for meta in unchanged:
            with self.subTest(meta=meta):
                nav = _with_head_meta(source, meta)
                output, _report = self._build_member('OEBPS/nav.xhtml', nav.encode('utf-8'))
                self.assertEqual(nav.encode('utf-8'),
                                 output.replace(b'\n<!DOCTYPE html>', b'', 1))
                output, _report = self._build_member(
                    'OEBPS/nav.xhtml', _declared(nav, 'utf-16').encode('utf-16'))
                self.assertEqual(_declared(nav, 'utf-8').encode('utf-8'),
                                 output.replace(b'\n<!DOCTYPE html>', b'', 1))

    def test_non_ascii_whitespace_around_utf8_label_is_rewritten(self):
        # WHATWG strips ASCII whitespace only: NBSP around a UTF-8 label makes
        # it a non-UTF-8 label that must be rewritten to utf-8.
        rows = (
            ('<meta charset="{}"/>', '\xa0utf-8\xa0'),
            ('<meta http-equiv="Content-Type" content="text/html; charset=\'{}\'"/>',
             'utf-8\xa0'),
        )
        for name in ('OEBPS/nav.xhtml', 'OEBPS/ch1.xhtml'):
            source = self._source(name)
            for meta, bad_label in rows:
                with self.subTest(member=name, label=bad_label):
                    control, _report = self._build_member(
                        name, _declared(_with_head_meta(source, meta.format('utf-8')),
                                        'utf-8').encode('utf-8'))
                    legacy = _declared(_with_head_meta(source, meta.format(bad_label)),
                                       'utf-16')
                    output, _report = self._build_member(name, legacy.encode('utf-16'))
                    self.assertEqual(control, output)

    def test_namespace_and_prefix_scoping_for_meta_elements(self):
        # Namespace bindings follow element scope: declarations inside comments
        # or closed siblings do not bind prefixes, and an unprefixed <meta>
        # under a non-XHTML default namespace (e.g. <svg> or xmlns="") is not
        # rewritten while a following XHTML <meta> still is.
        unchanged = (
            '<!-- xmlns:h="http://www.w3.org/1999/xhtml" --><h:meta charset="utf-16"/>',
            '<p xmlns:h="http://www.w3.org/1999/xhtml"/><h:meta charset="utf-16"/>',
            '<svg xmlns="http://www.w3.org/2000/svg"><meta charset="utf-16"/></svg>',
        )
        for snippet in unchanged:
            with self.subTest(unchanged=snippet):
                self.assertEqual(snippet, er._normalize_meta_charset_to_utf8(snippet))
        scoped = (
            ('<html xmlns="http://www.w3.org/1999/xhtml">'
             '<svg xmlns="http://www.w3.org/2000/svg"><meta charset="utf-16"/></svg>'
             '<meta charset="utf-16"/></html>',
             '<html xmlns="http://www.w3.org/1999/xhtml">'
             '<svg xmlns="http://www.w3.org/2000/svg"><meta charset="utf-16"/></svg>'
             '<meta charset="utf-8"/></html>'),
            ('<html xmlns="http://www.w3.org/1999/xhtml">'
             '<div xmlns=""><meta charset="utf-16"/></div>'
             '<meta charset="utf-16"/></html>',
             '<html xmlns="http://www.w3.org/1999/xhtml">'
             '<div xmlns=""><meta charset="utf-16"/></div>'
             '<meta charset="utf-8"/></html>'),
        )
        for source_xml, expected_xml in scoped:
            with self.subTest(scoped=source_xml):
                self.assertEqual(expected_xml, er._normalize_meta_charset_to_utf8(source_xml))
        # End-to-end EPUB export: <svg><meta charset="utf-16"/></svg> stays
        # untouched while the XHTML <head><meta> becomes utf-8; an ancestor
        # xmlns:h rewrites <h:meta> unless shadowed by a non-XHTML binding.
        for name in ('OEBPS/nav.xhtml', 'OEBPS/ch1.xhtml'):
            with self.subTest(svg_export=name):
                base = self._source(name)
                page = _with_head_meta(base, '<meta charset="utf-16"/>').replace(
                    '</body>',
                    '<svg xmlns="http://www.w3.org/2000/svg">'
                    '<meta charset="utf-16"/></svg></body>')
                twin = _with_head_meta(base, '<meta charset="utf-8"/>').replace(
                    '</body>',
                    '<svg xmlns="http://www.w3.org/2000/svg">'
                    '<meta charset="utf-16"/></svg></body>')
                control, _ = self._build_member(
                    name, _declared(twin, 'utf-8').encode('utf-8'))
                output, _ = self._build_member(
                    name, _declared(page, 'utf-16').encode('utf-16'))
                self.assertEqual(control, output)
                self.assertIn(b'charset="utf-16"', output)
                self.assertIn(b'charset="utf-8"', output)
        nav = self._source('OEBPS/nav.xhtml').replace(
            'xmlns="http://www.w3.org/1999/xhtml"',
            'xmlns="http://www.w3.org/1999/xhtml" xmlns:h="http://www.w3.org/1999/xhtml"', 1)
        shadowed = _with_head_meta(nav, '<h:meta charset="utf-16"/>').replace(
            '</body>',
            '<g xmlns:h="urn:example:not-xhtml"><h:meta charset="utf-16"/></g>'
            '<h:meta charset="utf-16"/></body>')
        shadowed_twin = _with_head_meta(nav, '<h:meta charset="utf-8"/>').replace(
            '</body>',
            '<g xmlns:h="urn:example:not-xhtml"><h:meta charset="utf-16"/></g>'
            '<h:meta charset="utf-8"/></body>')
        control, _ = self._build_member(
            'OEBPS/nav.xhtml', _declared(shadowed_twin, 'utf-8').encode('utf-8'))
        output, _ = self._build_member(
            'OEBPS/nav.xhtml', _declared(shadowed, 'utf-16').encode('utf-16'))
        self.assertEqual(control, output)
        self.assertEqual(2, output.count(b'<h:meta charset="utf-8"/>'))
        self.assertIn(
            b'<g xmlns:h="urn:example:not-xhtml"><h:meta charset="utf-16"/></g>'
            b'<h:meta charset="utf-8"/>',
            output)

    def test_an_empty_quoted_label_and_an_unknown_reference_are_handled(self):
        # An empty quoted label is no encoding, like an empty <meta charset>,
        # so it becomes utf-8. A reference that does not stand for one
        # character (an entity from a DTD) still counts as one character, so
        # a later charset value is replaced at its own offset.
        self.assertEqual('<meta charset="utf-8"/>',
                         er._normalize_meta_charset_to_utf8('<meta charset=""/>'))
        meta = '<meta http-equiv="Content-Type" content=\'text/html; charset=""\'/>'
        self.assertEqual(meta.replace('""', '"utf-8"'),
                         er._normalize_meta_charset_to_utf8(meta))
        meta = '<meta http-equiv="Content-Type" content="a=&custom; charset={}"/>'
        self.assertEqual(meta.format('utf-8'),
                         er._normalize_meta_charset_to_utf8(meta.format('utf-16')))

    def test_unterminated_markup_is_consumed_by_one_match(self):
        # A malformed page cannot make the rewrite quadratic: an unterminated
        # comment, CDATA section or processing instruction is one match that
        # runs to the end of the text, so the scan never retries it from a
        # later position and a <meta> after it is not rewritten. Counted, not
        # timed.
        for opener in ('<!--', '<![CDATA[', '<?'):
            with self.subTest(opener=opener):
                text = opener * 3 + '<meta charset="utf-16"/>'
                spans = [match.span() for match in er._META_OR_SKIPPED_RE.finditer(text)]
                self.assertEqual([(0, len(text))], spans)
                self.assertEqual(text, er._normalize_meta_charset_to_utf8(text))

    def test_an_undecodable_retained_page_keeps_its_bytes_and_refusal(self):
        # The normaliser never touches a member the shared decoder refuses:
        # the validator still names the malformed copy (#2503 contract).
        nav = _with_head_meta(self._source('OEBPS/nav.xhtml'), '<meta charset="bogus"/>')
        payload = _declared(nav, 'bogus').encode('utf-8').replace(b'Nav</title>',
                                                                  b'Nav\xff</title>')
        raw = _put_member(_make_source_epub(), 'OEBPS/nav.xhtml', payload)
        with self.assertRaisesRegex(ValueError, 'Built EPUB XHTML is malformed'):
            build_epub_readaloud(
                retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                audio_filename='audiobook.mp3', script_entries=_script_entries())

    def test_inline_events_label_spacing_and_ruby_title_skip_witnesses(self):
        # F2: pin _inline_events ruby in_svg forwarding and
        # mark_empty_boundaries title-skip and depth+1 label spacing behavior.
        import xml.etree.ElementTree as ET

        x = 'http://www.w3.org/1999/xhtml'
        svg = 'http://www.w3.org/2000/svg'

        def flat(el, excluded, **kwargs):
            events = er._inline_events(el, excluded, **kwargs)
            return ''.join(
                value if kind == 'text' else ' '
                for kind, value in events if kind in ('text', 'break', 'space'))

        # HM33 / L2378: text/html never speaks a title outside a graphic (#3300),
        # so a title-only ruby does not clear ForeignLabelSpacing._after_label.
        ruby_out = ET.fromstring(
            f'<p xmlns="{x}"><svg xmlns="{svg}"><text>Alpha</text></svg>'
            '<ruby><title>OnlyTitle</title></ruby>'
            f'<svg xmlns="{svg}"><text>Beta</text></svg></p>')
        self.assertEqual('Alpha Beta', flat(ruby_out, er._EXCLUDE_METADATA))

        # Forwarding in_svg into _collect_ruby_element keeps nested <html><title> spoken.
        ruby_in_svg = ET.fromstring(
            f'<p xmlns="{x}"><svg xmlns="{svg}"><text>Alpha</text></svg>'
            f'<ruby><html xmlns="{x}"><title>OnlyTitle</title></html></ruby>'
            f'<svg xmlns="{svg}"><text>Beta</text></svg></p>')
        self.assertEqual(
            'AlphaOnlyTitleBeta',
            flat(ruby_in_svg, er._EXCLUDE_METADATA, in_svg=True))

        # HM32 / L2333: mark_empty_boundaries only skips <title>, not arbitrary
        # empty SVG children like <g/>, when skip_titles=True.
        empty_g = ET.fromstring(
            f'<p xmlns="{x}"><svg xmlns="{svg}"><text>Alpha<tspan><g/></tspan>Beta</text></svg></p>')
        self.assertEqual(
            'Alpha Beta',
            flat(empty_g, er._EXCLUDE_METADATA, skip_titles=True))

        # L2336 Witness A: mark_empty_boundaries must recurse with depth + 1 (not depth + 0,
        # depth | 1, depth / 1, depth // 1, depth * 1, or depth ** 1).
        nested_svg = ET.fromstring(
            f'<p xmlns="{x}"><svg xmlns="{svg}"><text>Alpha<tspan>'
            f'<span xmlns="{x}"><svg xmlns="{svg}"/></span>'
            '</tspan>Beta</text></svg></p>')
        self.assertEqual('AlphaBeta', flat(nested_svg, er._XHTML_BODY_EXCLUDE))

        # L2336 Witness B: mark_empty_boundaries must recurse with depth + 1 (not depth ^ 1).
        nested_tspan = ET.fromstring(
            f'<p xmlns="{x}"><svg xmlns="{svg}"><text>Alpha<tspan><tspan/></tspan></text>'
            '<tspan>Beta</tspan></svg></p>')
        self.assertEqual('Alpha Beta', flat(nested_tspan, er._EXCLUDE_METADATA))


if __name__ == "__main__":
    unittest.main()
