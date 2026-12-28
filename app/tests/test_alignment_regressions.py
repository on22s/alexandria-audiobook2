import codecs
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"test_{name}", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


alignment = load_script("alexandria_alignment")
sys.modules.setdefault("alexandria_alignment", alignment)
import nanahoshi_alignment_text_match
import nanahoshi_epub_markup_cleanup
from tests.refactor_patch_helpers import patch_family
compare = load_script("alexandria_compare")


def spine_epub(manifest, spine, members, *, metadata=""):
    """Build an ordinary EPUB 3 archive from literal manifest/spine fragments."""
    package = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
        'unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">urn:test:2369</dc:identifier>'
        '<dc:title>Synthetic</dc:title><dc:language>en</dc:language>'
        f'{metadata}</metadata>'
        f'<manifest>{manifest}</manifest><spine>{spine}</spine></package>'
    )
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as archive:
        archive.writestr('mimetype', 'application/epub+zip')
        archive.writestr(
            'META-INF/container.xml',
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="book.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr('book.opf', package)
        for name, content in members.items():
            archive.writestr(name, content)
    return output.getvalue()


class AlignmentCliRegressionTests(unittest.TestCase):
    def test_spelled_number_words_are_recognized(self):
        self.assertTrue(alignment.is_spelled_number(["twenty", "one"]))
        self.assertTrue(alignment.is_spelled_number(["one", "hundred", "and", "five"]))
        self.assertTrue(alignment.is_spelled_number(["Twelve"]))
        self.assertFalse(alignment.is_spelled_number(["and"]))
        self.assertFalse(alignment.is_spelled_number(["hundred"]))
        self.assertFalse(alignment.is_spelled_number(["Where", "is", "the", "train"]))
        self.assertFalse(alignment.is_spelled_number([]))

    def test_proper_noun_boundary_policy_is_per_call(self):
        chunk = ["coodo", "anchor"]
        source = ["kudou", "anchor"]
        names_for_book_a = frozenset({"kudou"})
        names_for_book_b = frozenset({"othername"})
        self.assertEqual((0, 2), alignment.trim_span_to_alignment(
            chunk, source, 0, 2, names_for_book_a))
        self.assertEqual((1, 2), alignment.trim_span_to_alignment(
            chunk, source, 0, 2, names_for_book_b))
        self.assertEqual((0, 2), alignment.trim_span_to_alignment(
            chunk, source, 0, 2, names_for_book_a))

    def test_epub_preflight_rejects_resource_exhaustion_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.epub"
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("first.xhtml", "A" * 1000)
                archive.writestr("second.xhtml", "B" * 1000)
            alignment.validate_epub_archive(str(path))
            for limit, value, message in (
                    ("EPUB_MAX_ARCHIVE_BYTES", 1, "input limit"),
                    ("EPUB_MAX_MEMBERS", 1, "too many entries"),
                    ("EPUB_MAX_EXPANDED_BYTES", 100, "expands beyond"),
                    ("EPUB_MAX_EXPANSION_RATIO", 5, "expansion ratio")):
                with self.subTest(limit=limit), patch.object(alignment, limit, value):
                    with self.assertRaisesRegex(ValueError, message):
                        alignment.validate_epub_archive(str(path))

    def test_epub_preflight_rejects_an_entry_with_an_empty_filename(self):
        # zipfile.ZipInfo.is_dir() indexes filename[-1], so an entry written
        # with a zero-length name raised IndexError inside the preflight
        # instead of being refused (#2367).
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, "w") as archive:
            archive.writestr(zipfile.ZipInfo(""), b"")
            archive.writestr("first.xhtml", "A" * 100)
        with self.assertRaisesRegex(ValueError, "empty filename"):
            alignment.validate_epub_archive("book.epub", archive_bytes=raw.getvalue())

    def test_epub_preflight_names_unreadable_entries_and_reads_open_files(self):
        # #4215: these raised RuntimeError or NotImplementedError, or passed.
        import stat
        from tests.test_epub_package import _patch_zip_entry_header
        from tests.test_epub_structure import _load_fuzz_common

        fuzz_common = _load_fuzz_common()

        def build(name, mode=0, data=b"chapter.xhtml"):
            raw = io.BytesIO()
            with zipfile.ZipFile(raw, "w") as archive:
                archive.writestr("first.xhtml", "A" * 100)
                entry = zipfile.ZipInfo(name)
                entry.external_attr = mode << 16
                archive.writestr(entry, data)
            return raw.getvalue()

        plain = build("odd.xhtml", stat.S_IFREG | 0o644)
        cases = (
            ("encrypted: 'odd.xhtml'", _patch_zip_entry_header(plain, 1, flag_or=0x1)),
            ("encrypted: 'odd.xhtml'", _patch_zip_entry_header(plain, 1, flag_or=0x40)),
            (r"unsupported compression method: 'odd.xhtml' \(.+\)",
             _patch_zip_entry_header(plain, 1, compress_type=99)),
            ("symbolic link: 'odd.xhtml'", build("odd.xhtml", stat.S_IFLNK | 0o777)),
            ("symbolic link: 'odd/'", build("odd/", stat.S_IFLNK | 0o777)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "book.epub"
            for message, raw in cases:
                path.write_bytes(raw)
                for source, options in ((str(path), {}), ("", {"archive_bytes": raw}), (io.BytesIO(raw), {})):
                    with self.subTest(message=message, source=type(source).__name__, options=list(options)):
                        with self.assertRaisesRegex(ValueError, message) as caught:
                            try:
                                alignment.validate_epub_archive(source, **options)
                            except ValueError as error:
                                self.assertTrue(fuzz_common.is_expected_epub_extract_value_error(error))
                                self.assertTrue(fuzz_common.is_expected_load_epub_value_error(error))
                                raise
                        self.assertIs(ValueError, type(caught.exception))
            # Nothing reads a directory, so its flags do not matter.
            for raw in (plain, _patch_zip_entry_header(build("odd/", data=b""), 1, flag_or=0x1)):
                path.write_bytes(raw)
                with path.open("rb") as opened:
                    for source in (str(path), opened, io.BytesIO(raw)):
                        alignment.validate_epub_archive(source)
                        with patch.object(alignment, "EPUB_MAX_ARCHIVE_BYTES", len(raw) - 1):
                            with self.assertRaisesRegex(ValueError, "input limit"):
                                alignment.validate_epub_archive(source)

        class WithoutDescriptor:
            def __init__(self, raw):
                source = io.BytesIO(raw)
                self.read, self.seek, self.tell = source.read, source.seek, source.tell
                self.seekable = source.seekable

        alignment.validate_epub_archive(WithoutDescriptor(plain))
        stream = io.BytesIO(plain)
        stream.seek(7)
        with patch.object(alignment, "EPUB_MAX_ARCHIVE_BYTES", len(plain) - 1), \
                self.assertRaisesRegex(ValueError, "input limit"):
            alignment.validate_epub_archive(stream)
        self.assertEqual(7, stream.tell())
        # Python can be built without a codec. zipfile then raises a plain RuntimeError.
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, "w", zipfile.ZIP_LZMA) as archive:
            archive.writestr("odd.xhtml", "A" * 100)
        with patch.object(zipfile, "lzma", None), self.assertRaisesRegex(
                ValueError, "unsupported compression method: 'odd.xhtml'"):
            alignment.validate_epub_archive(raw)

    def test_epub_loader_rejects_archive_before_ebooklib_reads_it(self):
        with patch_family((nanahoshi_alignment_text_match, nanahoshi_epub_markup_cleanup, alignment), "EPUB_AVAILABLE", True), \
             patch.object(alignment, "validate_epub_archive",
                          side_effect=ValueError("unsafe EPUB")):
            with self.assertRaisesRegex(ValueError, "unsafe EPUB"):
                alignment.load_epub("book.epub")

    def test_epub_loader_applies_the_same_whole_nav_token_rule_as_extraction(self):
        # Round-trip real synthetic EPUBs through ebooklib.epub.read_epub:
        # ebooklib splits manifest `properties` on ASCII space only, so a
        # space-separated `nav` token becomes epub.EpubNav (properties == [],
        # get_type() == ITEM_DOCUMENT), while XML character references
        # (&#9;, &#10;, &#13;) survive XML attribute normalization and remain
        # unsplit inside EpubHtml.properties. Both load_epub and
        # extract_epub_text must skip those nav spellings and keep non-matches
        # (`navx`, NBSP `nav&#xA0;x`, uppercase `NAV`).
        from epub_package import is_navigation_document
        from routers.script import extract_epub_text
        from tests.test_epub_navigation_document import navigation_epub

        nav_body = (
            '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops">'
            '<head><title>Contents</title></head>'
            '<body><nav epub:type="toc"><h1>NAVMARKER</h1>'
            '<ol><li><a href="one.xhtml">A Cold Morning</a></li>'
            '<li><a href="two.xhtml">The Bridge</a></li></ol>'
            '</nav></body></html>'
        )
        with tempfile.TemporaryDirectory() as tmp:
            for index, (properties, skipped) in enumerate((
                ('nav', True),
                ('scripted nav', True),
                ('scripted&#9;nav', True),
                ('&#10;nav', True),
                ('nav&#13;', True),
                ('navx', False),
                ('nav&#xA0;x', False),
                ('NAV', False),
            )):
                with self.subTest(properties=properties):
                    raw = navigation_epub(nav_properties=properties, nav_body=nav_body)
                    path = Path(tmp) / f'book_{index}.epub'
                    path.write_bytes(raw)
                    loaded = alignment.load_epub(str(path))
                    extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
                    expected_count = 0 if skipped else 1
                    self.assertEqual(expected_count, loaded.count('NAVMARKER'))
                    self.assertEqual(expected_count, extracted.count('NAVMARKER'))
                    self.assertIn('Story begins.', loaded)
                    self.assertIn('Story ends.', loaded)

            # EbookLib's tolerant lxml parser accepts &#12; into properties.
            # Check its token split independently of strict upload parsing.
            with self.subTest(properties='scripted&#12;nav'):
                raw = navigation_epub(nav_properties='scripted&#12;nav', nav_body=nav_body)
                path = Path(tmp) / 'book_ff.epub'
                path.write_bytes(raw)
                loaded = alignment.load_epub(str(path))
                self.assertEqual(0, loaded.count('NAVMARKER'))
                self.assertIn('Story begins.', loaded)
                self.assertIn('Story ends.', loaded)
                self.assertTrue(is_navigation_document('scripted\fnav'))

    def test_epub_loader_reads_text_html_and_normalized_xhtml_media_types(self):
        # #2369: ebooklib builds EpubHtml only for the exact-lowercase
        # application/xhtml+xml spelling. Every other HTML media type is an
        # EpubItem and was silently dropped even though extraction narrated
        # it. The one media-type rule now selects both readers identically.
        from routers.script import extract_epub_text

        manifest = ('<item id="c1" href="c1.html" media-type="%s"/>'
                    % '{media_type}')
        spine = '<itemref idref="c1"/>'
        body = ('<html><head><title>Chapter title</title></head>'
                '<body><p>Synthetic chapter prose.</p></body></html>')
        for media_type in ('text/html', 'APPLICATION/XHTML+XML',
                           'application/xhtml+xml; charset=utf-8',
                           ' TEXT/HTML ; charset=UTF-8 '):
            with self.subTest(media_type=media_type):
                raw = spine_epub(manifest.format(media_type=media_type), spine,
                                 {'c1.html': body})
                extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / 'book.epub'
                    path.write_bytes(raw)
                    loaded = alignment.load_epub(str(path))
                    loaded_source = alignment.load_source(str(path))
                self.assertEqual('Synthetic chapter prose.',
                                 ' '.join(loaded.split()))
                self.assertNotIn('Chapter title', loaded)
                self.assertEqual('Synthetic chapter prose.', extracted)
                # Both the preparer and compare enter through load_source.
                self.assertEqual(loaded, loaded_source)

    def test_epub_loader_preserves_mixed_spine_order_and_non_html_skips(self):
        from routers.script import extract_epub_text

        manifest = (
            '<item id="xhtml" href="one.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="html" href="two.html" media-type="text/html"/>'
            '<item id="image" href="cover.png" media-type="image/png"/>'
            '<item id="css" href="style.css" media-type="text/css"/>')
        spine = ('<itemref idref="xhtml"/><itemref idref="image"/>'
                 '<itemref idref="html"/><itemref idref="css"/>')
        raw = spine_epub(manifest, spine, {
            'one.xhtml': ('<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                          '<p>Chapter one.</p></body></html>'),
            'two.html': '<html><body><p>Chapter two.</p></body></html>',
            'cover.png': b'\x89PNG synthetic cover',
            'style.css': 'p { content: "CSS SECRET"; }',
        })
        extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'book.epub'
            path.write_bytes(raw)
            loaded = alignment.load_epub(str(path))
            loaded_source = alignment.load_source(str(path))
        self.assertLess(loaded.index('Chapter one.'), loaded.index('Chapter two.'))
        self.assertEqual(loaded, loaded_source)
        self.assertNotIn('CSS SECRET', loaded)
        self.assertNotIn('CSS SECRET', extracted)
        self.assertEqual(['Chapter one.', 'Chapter two.'],
                         [line for line in extracted.splitlines() if line])

    def test_epub_loader_skips_text_html_navigation_on_the_whole_nav_token(self):
        from routers.script import extract_epub_text
        from tests.test_epub_navigation_document import navigation_epub

        nav_body = ('<html xmlns="http://www.w3.org/1999/xhtml">'
                    '<head><title>Contents</title></head><body>'
                    '<p>NAVMARKER</p><nav epub:type="toc">'
                    '<a href="one.xhtml">One</a></nav></body></html>')
        for nav_media_type in ('text/html', 'APPLICATION/XHTML+XML',
                               'application/xhtml+xml; charset=utf-8'):
            for properties, skipped in (('nav', True), ('scripted&#9;nav', True),
                                        ('navx', False), ('NAV', False),
                                        ('scripted&#xA0;nav', False)):
                with self.subTest(nav_media_type=nav_media_type,
                                  properties=properties):
                    raw = navigation_epub(
                        nav_body=nav_body, nav_properties=properties,
                        nav_media_type=nav_media_type,
                        chapter_media_type='text/html')
                    extracted = extract_epub_text(
                        'synthetic.epub', archive_bytes=raw)
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / 'book.epub'
                        path.write_bytes(raw)
                        loaded = alignment.load_epub(str(path))
                    self.assertEqual(not skipped, 'NAVMARKER' in loaded)
                    self.assertEqual(not skipped, 'NAVMARKER' in extracted)
                    self.assertIn('Story begins.', loaded)
                    self.assertIn('Story ends.', loaded)

    def test_html_properties_come_from_the_loaded_opf_manifest_item(self):
        from routers.script import extract_epub_text

        for placement in ('metadata', 'metadata_opf', 'foreign_child',
                          'nested_child'):
            for properties, other_properties, skip in (
                    ('nav', '', True), ('navx', 'nav', False)):
                with self.subTest(placement=placement, properties=properties):
                    if placement == 'nested_child':
                        extra = ('<vendor:group xmlns:vendor="urn:vendor">'
                                 f'<item id="extra" properties="{other_properties}"/>'
                                 '</vendor:group>')
                    elif placement == 'metadata_opf':
                        # OPF namespace, but under metadata rather than the
                        # manifest. EbookLib never loads it as a book item.
                        extra = (f'<item id="extra" '
                                 f'properties="{other_properties}"/>')
                    else:
                        extra = (f'<vendor:item xmlns:vendor="urn:vendor" '
                                 f'id="extra" properties="{other_properties}"/>')
                    manifest = (f'<item id="extra" href="extra.html" '
                                f'media-type="text/html" properties="{properties}"/>'
                                '<item id="story" href="story.html" media-type="text/html"/>')
                    in_metadata = placement in ('metadata', 'metadata_opf')
                    raw = spine_epub(
                        manifest if in_metadata else extra + manifest,
                        '<itemref idref="extra"/><itemref idref="story"/>',
                        {'extra.html': '<html><body><p>Extra text.</p></body></html>',
                         'story.html': '<html><body><p>Main story.</p></body></html>'},
                        metadata=extra if in_metadata else '')
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / 'book.epub'
                        path.write_bytes(raw)
                        loaded = alignment.load_epub(str(path))
                    extracted = extract_epub_text('book.epub', archive_bytes=raw)
                    self.assertEqual(not skip, 'Extra text.' in loaded)
                    self.assertEqual(not skip, 'Extra text.' in extracted)
                    self.assertIn('Main story.', loaded)

    def test_opf_namespaced_metadata_item_is_not_a_manifest_item(self):
        # A spine idref may only name a direct manifest child. An OPF-namespaced
        # item under metadata is not loaded by EbookLib, so extraction must not
        # turn it into a chapter either.
        from routers.script import extract_epub_text

        raw = spine_epub(
            '<item id="story" href="story.html" media-type="text/html"/>',
            '<itemref idref="ghost"/><itemref idref="story"/>',
            {'ghost.html': '<html><body><p>Metadata ghost.</p></body></html>',
             'story.html': '<html><body><p>Main story.</p></body></html>'},
            metadata='<item id="ghost" href="ghost.html" media-type="text/html"/>')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'book.epub'
            path.write_bytes(raw)
            with self.assertRaisesRegex(
                    ValueError, 'EPUB spine references missing document: ghost'):
                alignment.load_epub(str(path))
        with self.assertRaisesRegex(
                ValueError, r'Missing EPUB spine resource at spine index 0.*ghost'):
            extract_epub_text('book.epub', archive_bytes=raw)

    def test_prefixed_direct_manifest_item_is_read_by_both_readers(self):
        from routers.script import extract_epub_text

        raw = spine_epub(
            '<opf:item xmlns:opf="http://www.idpf.org/2007/opf" id="story" '
            'href="story.html" media-type="text/html"/>',
            '<itemref idref="story"/>',
            {'story.html': '<html><body><p>Prefixed story.</p></body></html>'})
        extracted = extract_epub_text('book.epub', archive_bytes=raw)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'book.epub'
            path.write_bytes(raw)
            loaded = alignment.load_epub(str(path))
        self.assertEqual('Prefixed story.', extracted)
        self.assertEqual('Prefixed story.', ' '.join(loaded.split()))

    def test_blank_media_type_is_not_an_html_declaration_in_either_reader(self):
        # #2528: EbookLib guesses text/html from the href for an explicitly
        # empty media-type, but extraction read the empty declaration and
        # skipped the chapter. A blank declaration is invalid, so neither
        # reader selects it; declared HTML and XHTML keep being read.
        from routers.script import extract_epub_text

        manifest_head = ('<item id="a" href="a.xhtml" '
                         'media-type="application/xhtml+xml"/>')
        body_b = '<html><body><p>CHAPTER B</p></body></html>'
        for declaration, readable in (
                ('media-type=""', False),
                ('', False),
                ('media-type="  "', False),
                ('media-type="text/html"', True),
                ('media-type="application/xhtml+xml"', True)):
            with self.subTest(declaration=declaration):
                raw = spine_epub(
                    manifest_head + f'<item id="b" href="b.html" {declaration}/>',
                    '<itemref idref="a"/><itemref idref="b"/>',
                    {'a.xhtml': '<html><body><p>CHAPTER A</p></body></html>',
                     'b.html': body_b})
                extracted = extract_epub_text('book.epub', archive_bytes=raw)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / 'book.epub'
                    path.write_bytes(raw)
                    loaded = alignment.load_epub(str(path))
                self.assertIn('CHAPTER A', loaded)
                expected = 'CHAPTER A CHAPTER B' if readable else 'CHAPTER A'
                self.assertEqual(expected, ' '.join(loaded.split()))
                self.assertEqual(readable, 'CHAPTER B' in extracted)
                self.assertEqual(expected, ' '.join(extracted.split()))

    def test_duplicate_manifest_ids_are_refused_by_both_readers(self):
        # #2553: a manifest id must be unique, including off the spine.
        with patch.object(sys, 'path', [str(ROOT), *sys.path]):
            from tools.fuzz import _common as fuzz_common
        from routers.script import extract_epub_text

        first = '<item id="b" href="a.xhtml" media-type="application/xhtml+xml"/>'
        alternate = '<item id="b" href="b.html" media-type="application/xhtml+xml"/>'
        blank = '<item id="b" href="b.html" media-type=""/>'
        missing_href = '<item id="b" media-type="application/xhtml+xml"/>'
        image = '<item id="b" href="cover.png" media-type="image/png"/>'
        cases = {
            'valid_first_blank_second': first + blank,
            'blank_first_valid_second': blank + first,
            'both_valid_first_a_then_b': first + alternate,
            'both_valid_first_b_then_a': alternate + first,
            'first_item_missing_href': missing_href + alternate,
            'second_item_missing_href': first + missing_href,
            'same_href': first + first,
            'sigil_repair': first + first,
            'image_first': image + first,
            'image_second': first + image,
            'off_spine': image + first.replace('href="a.xhtml"', 'href="b.html"')
                         + first.replace('id="b"', 'id="chapter"'),
        }
        for name, manifest in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                spine_id = 'chapter' if name == 'off_spine' else 'b'
                metadata = ('<meta property="identifier" refines">"#pub-i">Fixture</meta>'
                            if name == 'sigil_repair' else '')
                raw = spine_epub(
                    manifest, f'<itemref idref="{spine_id}"/>',
                    {'a.xhtml': '<html><body><p>CHAPTER A</p></body></html>',
                     'b.html': '<html><body><p>CHAPTER B</p></body></html>',
                     'cover.png': b'synthetic image'}, metadata=metadata)
                with self.assertRaisesRegex(
                        ValueError,
                        r"Invalid EPUB: duplicate manifest id 'b'"):
                    try:
                        extract_epub_text('book.epub', archive_bytes=raw)
                    except ValueError as error:
                        self.assertTrue(fuzz_common.is_expected_epub_extract_value_error(error))
                        raise
                path = Path(tmp) / 'book.epub'
                path.write_bytes(raw)
                with self.assertRaisesRegex(
                        alignment.EpubMarkupRefusal,
                        r"Invalid EPUB: duplicate manifest id 'b'"):
                    try:
                        alignment.load_epub(str(path))
                    except ValueError as error:
                        self.assertTrue(fuzz_common.is_expected_load_epub_value_error(error))
                        raise

    def test_duplicate_manifest_ids_are_refused_after_ebooklib_xml_recovery(self):
        chapter = '<item id="b" href="a.xhtml" media-type="application/xhtml+xml"/>'
        blank_media = '<item id="b" href="b.html" media-type=""/>'
        members = {'a.xhtml': '<html><body><p>CHAPTER A</p></body></html>',
                   'b.html': '<html><body><p>CHAPTER B</p></body></html>'}
        cases = {
            'extra-opf-element': ('book.opf', lambda xml: xml + b'<extra/>'),
            'extra-container-element': ('META-INF/container.xml', lambda xml: xml + b'<extra/>'),
            'repeated-attribute': ('book.opf', lambda xml: xml.replace(
                b'<dc:title>', b'<dc:title id="t" id="t">')),
            'shift-jis': ('book.opf', lambda xml: xml.decode().replace(
                'encoding="utf-8"', 'encoding="shift_jis"').replace(
                'Synthetic', '合成').encode('shift_jis')),
        }
        for name, (member, change) in cases.items():
            for duplicate in (False, True):
                with self.subTest(name=name, duplicate=duplicate), \
                        tempfile.TemporaryDirectory() as tmp:
                    second = blank_media if duplicate else blank_media.replace('id="b"', 'id="other"')
                    raw = spine_epub(chapter + second, '<itemref idref="b"/>', members)
                    path = Path(tmp) / 'book.epub'
                    with zipfile.ZipFile(io.BytesIO(raw)) as original, \
                            zipfile.ZipFile(path, 'w') as archive:
                        for name in original.namelist():
                            content = original.read(name)
                            archive.writestr(name, change(content) if name == member else content)
                    if duplicate:
                        with self.assertRaisesRegex(alignment.EpubMarkupRefusal,
                                                    r"Invalid EPUB: duplicate manifest id 'b'"):
                            alignment.load_epub(str(path))
                    else:
                        self.assertEqual('CHAPTER A', ' '.join(alignment.load_epub(str(path)).split()))

    def test_unique_manifest_id_control_is_read_by_both_readers(self):
        from routers.script import extract_epub_text

        chapter = '<item id="b" href="a.xhtml" media-type="application/xhtml+xml"/>'
        for empty_id in ('id=""', ''):
            with self.subTest(empty_id=empty_id), tempfile.TemporaryDirectory() as tmp:
                raw = spine_epub(
                    chapter + ''.join(f'<item {empty_id} href="{name}" media-type="text/css"/>'
                                      for name in ('a.css', 'b.css')),
                    '<itemref idref="b"/>',
                    {'a.xhtml': '<html><body><p>CHAPTER A</p></body></html>',
                     'a.css': '', 'b.css': ''})
                self.assertEqual('CHAPTER A',
                                 extract_epub_text('book.epub', archive_bytes=raw))
                path = Path(tmp) / 'book.epub'
                path.write_bytes(raw)
                self.assertEqual('CHAPTER A', ' '.join(alignment.load_epub(str(path)).split()))

    def test_duplicate_probe_uses_the_package_selected_by_ebooklib(self):
        chapter = '<item id="b" href="a.xhtml" media-type="application/xhtml+xml"/>'
        raw = spine_epub(chapter, '<itemref idref="b"/>',
                        {'a.xhtml': '<html><body><p>CHAPTER A</p></body></html>'})
        for last_package, duplicate in (('clean.opf', False), ('duplicate.opf', True)):
            with self.subTest(last_package=last_package), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'book.epub'
                with zipfile.ZipFile(io.BytesIO(raw)) as original, zipfile.ZipFile(path, 'w') as archive:
                    opf = original.read('book.opf')
                    archive.writestr('duplicate.opf', opf.replace(b'</manifest>',
                                      chapter.encode() + b'</manifest>'))
                    archive.writestr('clean.opf', opf)
                    archive.writestr('a.xhtml', original.read('a.xhtml'))
                    archive.writestr('META-INF/container.xml',
                        '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                        '<rootfiles><rootfile full-path="duplicate.opf"/>'
                        '<rootfile full-path="clean.opf" media-type="application/oebps-package+xml"/>'
                        f'<rootfile full-path="./{last_package}" media-type="application/oebps-package+xml"/>'
                        '<rootfile full-path="duplicate.opf"/>'
                        '</rootfiles></container>')
                if duplicate:
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'duplicate manifest id'):
                        alignment.load_epub(str(path))
                else:
                    self.assertEqual('CHAPTER A', ' '.join(alignment.load_epub(str(path)).split()))

    def test_duplicate_manifest_has_a_clean_exit_in_both_source_clis(self):
        from tests.test_preparer_run_state import preparer

        chapter = '<item id="b" href="a.xhtml" media-type="application/xhtml+xml"/>'
        raw = spine_epub(chapter + chapter, '<itemref idref="b"/>',
                        {'a.xhtml': '<html><body><p>CHAPTER A</p></body></html>'})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'book.epub'
            source.write_bytes(raw)
            script = root / 'book.jsonl'
            script.write_text('{"text":"CHAPTER A"}\n')
            output = root / 'corrected.jsonl'
            with patch.object(sys, 'argv', ['compare', '--jsonl', str(script), '--source',
                                          str(source), '--output', str(output)]):
                with self.assertRaisesRegex(SystemExit, "duplicate manifest id 'b'"):
                    compare.main()
            self.assertFalse(output.exists())
            with self.assertRaisesRegex(SystemExit, "duplicate manifest id 'b'"):
                preparer._build_source_state(str(source), no_auto_anchor=True)

    def test_html_manifest_recovery_visits_off_spine_items_linearly(self):
        from ebooklib import epub

        original = epub.EpubBook.get_items
        for size in (100, 200):
            with self.subTest(assets=size):
                manifest = '<item id="story" href="story.html" media-type="text/html"/>'
                members = {'story.html': '<html><body><p>Main story.</p></body></html>'}
                for index in range(size):
                    name = f'asset{index}.css'
                    manifest += f'<item id="asset{index}" href="{name}" media-type="text/css"/>'
                    members[name] = 'p { margin: 0; }'
                raw = spine_epub(manifest, '<itemref idref="story"/>', members)
                visits = 0

                def count_items(book):
                    nonlocal visits
                    for item in original(book):
                        visits += 1
                        yield item

                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / 'book.epub'
                    path.write_bytes(raw)
                    with patch.object(epub.EpubBook, 'get_items', count_items):
                        loaded = alignment.load_epub(str(path))
                self.assertIn('Main story.', loaded)
                # Measured growth: three complete item-list passes plus two
                # item visits for this fixture, `3 * (size + 1) + 2`. A
                # separate item lookup for each off-spine asset would grow
                # quadratically and exceed this bound.
                self.assertLessEqual(visits, 3 * (size + 1) + 2)

    def test_epub_loader_tolerates_multi_token_nav_epub_type(self):
        # ebooklib 0.20 selects the toc nav with an exact whole-attribute XPath
        # match and indexes it, so a valid `epub:type="landmarks toc"` (or a
        # nav document without a toc nav) raised IndexError from read_epub.
        # load_epub only needs the spine; the toc is never read (#2371).
        from routers.script import extract_epub_text
        from tests.test_epub_navigation_document import navigation_epub

        for nav_type in ('landmarks toc', 'landmarks'):
            with self.subTest(nav_type=nav_type):
                nav_body = (
                    '<html xmlns="http://www.w3.org/1999/xhtml" '
                    'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    f'<nav epub:type="{nav_type}"><ol>'
                    '<li><a href="one.xhtml">A Cold Morning</a></li>'
                    '<li><a href="two.xhtml">The Bridge</a></li>'
                    '</ol></nav></body></html>'
                )
                raw = navigation_epub(nav_body=nav_body)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / 'multi_nav.epub'
                    path.write_bytes(raw)
                    with patch.object(alignment, '_needs_manifest_properties',
                                      wraps=alignment._needs_manifest_properties) as check:
                        loaded = alignment.load_epub(str(path))
                    if nav_type == "landmarks toc":
                        check.assert_called_once()
                        book, = check.call_args.args
                        self.assertEqual(["A Cold Morning", "The Bridge"], [row.title for row in book.toc])
                    else:
                        check.assert_not_called()
                extracted, report = extract_epub_text(
                    'synthetic.epub', archive_bytes=raw, include_report=True,
                )
                spine = [row for row in report['rows'] if row['kind'] == 'spine']
                self.assertEqual(['navigation_document', 'included', 'included'],
                                 [row['reason'] for row in spine])
                self.assertIn('Story begins.', loaded)
                self.assertIn('Story ends.', loaded)
                self.assertNotIn('A Cold Morning', loaded)
                self.assertEqual(extracted.count('Story begins.'),
                                 loaded.count('Story begins.'))
                self.assertEqual(extracted.count('Story ends.'),
                                 loaded.count('Story ends.'))

    def test_epub_loader_reads_the_spine_past_a_non_utf8_navigation_document(self):
        # #2471: ebooklib parses the nav document from its raw bytes, so a
        # UTF-16 or UTF-32 nav, or a truncated one, matched no toc XPath and
        # read_epub raised IndexError before load_epub reached the spine
        # (6f9121beb). The tolerant reader from #2371 covers these encodings
        # too; load_epub narrates the chapters and never the nav labels.
        from tests.test_epub_navigation_document import navigation_epub

        nav = ('<html xmlns="http://www.w3.org/1999/xhtml" '
               'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Contents</title></head>'
               '<body><nav epub:type="toc"><ol>'
               '<li><a href="one.xhtml">A Cold Morning</a></li>'
               '<li><a href="two.xhtml">The Bridge</a></li>'
               '</ol></nav></body></html>')
        rows = (
            ('utf-8 control', nav.encode('utf-8')),
            ('utf-16le bom', codecs.BOM_UTF16_LE + nav.encode('utf-16-le')),
            ('utf-16be bom', codecs.BOM_UTF16_BE + nav.encode('utf-16-be')),
            ('bom-less utf-16le after tabs', ('\t' * 8 + nav).encode('utf-16-le')),
            ('bom-less utf-16be after a space', (' ' + nav).encode('utf-16-be')),
            ('utf-32', nav.encode('utf-32')),
            ('truncated bom-less utf-16le',
             ('\t' * 8 + nav).encode('utf-16-le') + b'\x00'),
        )
        for label, payload in rows:
            for nav_in_spine in (True, False):
                with self.subTest(case=label, nav_in_spine=nav_in_spine):
                    raw = navigation_epub(nav_body=payload, nav_in_spine=nav_in_spine)
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / 'nav.epub'
                        path.write_bytes(raw)
                        loaded = alignment.load_epub(str(path))
                    self.assertIn('Story begins.', loaded)
                    self.assertIn('Story ends.', loaded)
                    self.assertLess(loaded.index('Story begins.'),
                                    loaded.index('Story ends.'))
                    self.assertNotIn('A Cold Morning', loaded)
                    self.assertNotIn('\x00', loaded)

    def test_epub_preflight_counts_decompressed_bytes_not_only_zip_headers(self):
        class UnderreportedMember:
            file_size = 1
            compress_size = 1
            def is_dir(self):
                return False

        class UnderreportedArchive:
            def __enter__(self):
                return self
            def __exit__(self, *_):
                return False
            def infolist(self):
                return [UnderreportedMember()]
            def open(self, _member):
                return io.BytesIO(b"A" * 200)

        with patch.object(alignment.os.path, "getsize", return_value=1), \
             patch.object(alignment.zipfile, "ZipFile", return_value=UnderreportedArchive()), \
             patch.object(alignment, "EPUB_MAX_EXPANDED_BYTES", 100):
            with self.assertRaisesRegex(ValueError, "expands beyond"):
                alignment.validate_epub_archive("underreported.epub")

    def test_mashup_word_does_not_duplicate_pause_markers(self):
        self.assertEqual(
            ".... *Trull* *Sengar* ....",
            alignment.merge_annotations_with_source(
                ".... *Tralesengar* ....", ["Trull", "Sengar"]),
        )

    def test_repeated_exact_phrase_prefers_match_nearest_cursor(self):
        phrase = "one two three four five".split()
        source = phrase + ["pad", "pad"] + phrase + ["pad", "pad"] + ["tail"] * 7
        self.assertEqual((7, 12, 1.0), alignment.find_best_match(
            phrase, source, cursor=8, window=30, backtrack=20))

    def test_auto_anchor_prefers_strong_prose_over_weak_intro_match(self):
        entries = [{"text": "intro " * 10}, {"text": "chapter " * 10}]
        with patch.object(nanahoshi_alignment_text_match, "find_anchor_position",
                          side_effect=[(500, 510, 0.41), (10, 20, 0.95)]):
            self.assertEqual((1, 10, 0.95), alignment.auto_anchor(entries, ["source"] * 600))

    def test_auto_anchor_keeps_earliest_high_confidence_prose(self):
        entries = [{"text": "first " * 10}, {"text": "later " * 10}]
        with patch.object(nanahoshi_alignment_text_match, "find_anchor_position",
                          side_effect=[(10, 20, 0.92), (100, 110, 1.0)]) as find:
            self.assertEqual((0, 10, 0.92), alignment.auto_anchor(entries, ["source"] * 120))
        self.assertEqual(1, find.call_count)

    def test_quality_estimate_advances_at_the_callers_threshold(self):
        entries = [{"text": "one two three four five"},
                   {"text": "six seven eight nine ten"}]
        with patch.object(nanahoshi_alignment_text_match, "find_best_match",
                          side_effect=[(2, 7, 0.40), (7, 12, 0.80)]) as find:
            alignment.estimate_alignment_quality(
                entries, ["source"] * 20, initial_cursor=0, threshold=0.35)
        self.assertEqual(0, find.call_args_list[0].args[2])
        self.assertEqual(7, find.call_args_list[1].args[2])

    def test_missing_epub_dependency_exits_with_install_instructions(self):
        with patch_family((nanahoshi_alignment_text_match, nanahoshi_epub_markup_cleanup, alignment), "EPUB_AVAILABLE", False):
            with self.assertRaisesRegex(SystemExit, "EPUB support requires"):
                alignment.load_epub("book.epub")

    def test_compare_exits_non_zero_on_a_refused_source_markup(self):
        # L4 rev1: load_epub now raises the named refusal, so compare must
        # report it and exit non-zero instead of a traceback (#2448).
        args = SimpleNamespace(
            jsonl="book.jsonl", source="book.epub", output="out.jsonl",
            threshold=0.8, review_all=False, reset=False, reset_entry=None,
            reset_from=None, reset_range=None, also_clear_log=False,
            source_start=None, source_start_text=None, no_auto_anchor=True,
            review_preanchor=False,
        )
        # Use the class compare itself imported: this module loads
        # alexandria_alignment dynamically, and an earlier test in the same
        # process may already own sys.modules['alexandria_alignment'].
        refusal = compare.EpubMarkupRefusal(
            "EPUB resource is UTF-32 encoded, which EPUB 3.3 does not allow: "
            "'ch1.xhtml'")
        with patch.object(compare.argparse.ArgumentParser, "parse_args",
                          return_value=args), \
             patch.object(compare, "load_jsonl", return_value=[]), \
             patch.object(compare, "get_checkpoint_identity", return_value={}), \
             patch.object(compare, "load_source", side_effect=refusal), \
             self.assertRaises(SystemExit) as caught:
            compare.main()
        self.assertIn("UTF-32", str(caught.exception))
        self.assertNotEqual(0, caught.exception.code)

    def test_fresh_compare_uses_cli_threshold_for_quality_estimate(self):
        args = SimpleNamespace(
            jsonl="book.jsonl", source="book.txt", output="out.jsonl",
            threshold=0.83, review_all=False, reset=False, reset_entry=None,
            reset_from=None, reset_range=None, also_clear_log=False,
            source_start=None, source_start_text=None, no_auto_anchor=True,
            review_preanchor=False,
        )
        entries = [{"text": "one two three"}]

        with patch.object(compare.argparse.ArgumentParser, "parse_args", return_value=args), \
             patch.object(compare, "load_jsonl", return_value=entries), \
             patch.object(compare, "load_source", return_value="one two three"), \
             patch.object(compare, "get_checkpoint_identity", return_value={}), \
             patch.object(compare, "load_checkpoint", return_value={}), \
             patch.object(compare, "get_alignment_quality_prescan",
                          return_value=SimpleNamespace(metrics=(1.0, 1, 0, 0))) as estimate, \
             patch.object(compare, "run") as run:
            compare.main()

        self.assertEqual(0.83, estimate.call_args.kwargs["threshold"])
        self.assertEqual(0.83, run.call_args.kwargs["threshold"])

    def test_skipped_entry_is_prompted_again_on_resume(self):
        decisions = {"0": {"action": "skip", "text": "old", "ratio": 0.2,
                           "cursor_after": 99}}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(compare, "find_best_match", return_value=(0, 5, 1.0)) as find, \
             patch.object(compare, "save_checkpoint", return_value="fixture-generation"), \
             patch.object(compare, "write_output"), \
             patch.object(compare, "log_decision"), \
             patch("builtins.input", return_value="k") as prompt:
            compare.run([{"text": "one two three four five"}],
                        ["one", "two", "three", "four", "five"],
                        ["one", "two", "three", "four", "five"],
                        decisions, 0, 0.9, True, str(Path(tmp) / "book.jsonl"),
                        str(Path(tmp) / "out.jsonl"), Path(tmp) / "review.log")
        self.assertEqual(1, prompt.call_count)
        self.assertEqual(0, find.call_args.args[2])
        self.assertEqual("keep", decisions["0"]["action"])

    def test_preanchor_keeps_do_not_suppress_quality_check(self):
        args = SimpleNamespace(
            jsonl="book.jsonl", source="book.txt", output="out.jsonl",
            threshold=0.9, review_all=False, reset=False, reset_entry=None,
            reset_from=None, reset_range=None, also_clear_log=False,
            source_start=None, source_start_text=None, no_auto_anchor=False,
            review_preanchor=False,
        )
        entries = [{"text": "intro"}, {"text": "prose"}]
        with patch.object(compare.argparse.ArgumentParser, "parse_args", return_value=args), \
             patch.object(compare, "load_jsonl", return_value=entries), \
             patch.object(compare, "load_source", return_value="intro prose"), \
             patch.object(compare, "get_checkpoint_identity", return_value={}), \
             patch.object(compare, "load_checkpoint", return_value={}), \
             patch.object(compare, "auto_anchor", return_value=(1, 0, 0.95)), \
             patch.object(compare, "save_checkpoint"), \
             patch.object(compare, "get_alignment_quality_prescan",
                          return_value=SimpleNamespace(metrics=(1.0, 1, 0, 0))) as estimate, \
             patch.object(compare, "run"):
            compare.main()
        self.assertEqual(1, estimate.call_args.kwargs["start_entry_idx"])

    def test_compare_rejects_unsafe_auto_approval_thresholds(self):
        args = SimpleNamespace(threshold=0.0)
        with patch.object(compare.argparse.ArgumentParser, "parse_args", return_value=args), \
             patch.object(compare, "load_jsonl") as load:
            for value in (0, -0.1, 1.1, float("nan"), float("inf")):
                with self.subTest(value=value), self.assertRaises(SystemExit):
                    args.threshold = value
                    compare.main()
        load.assert_not_called()

    def test_targeted_reset_uses_nonblank_entry_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "book.jsonl"
            output = Path(tmp) / "corrected.jsonl"
            source.write_text('\n{"text":"first"}\n\n{"text":"second"}\n')
            output.write_text('{"text":"edited first"}\n{"text":"edited second"}\n')
            compare.apply_targeted_reset(str(source), str(output),
                                         Path(tmp) / "review.log", {1}, False)
            self.assertEqual(["edited first", "second"],
                             [entry["text"] for entry in compare.load_jsonl(str(output))])

    def test_targeted_reset_recovers_from_corrupt_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "book.jsonl"
            output = Path(tmp) / "corrected.jsonl"
            source.write_text('{"text":"original"}\n')
            output.write_text('{"text":"edited"}\n')
            checkpoint = compare.checkpoint_path(str(source))
            checkpoint.write_text('{"decisions":')
            compare.apply_targeted_reset(str(source), str(output),
                                         Path(tmp) / "review.log", {0}, False)
            self.assertEqual("original", compare.load_jsonl(str(output))[0]["text"])
            self.assertEqual({}, json.loads(checkpoint.read_text())["decisions"])

    def test_failed_jsonl_write_preserves_prior_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "corrected.jsonl"
            output.write_text('{"text":"prior complete output"}\n')
            with self.assertRaises(TypeError):
                compare.write_output([{"text": "first"}, {"text": object()}],
                                     {}, str(output))
            self.assertEqual('{"text":"prior complete output"}\n', output.read_text())
            self.assertEqual([], list(Path(tmp).glob(".corrected.jsonl.*.tmp")))

    def test_checkpoint_rejects_changed_source_input_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.txt"
            jsonl = Path(tmp) / "book.jsonl"
            source.write_text("edition A")
            jsonl.write_text('{"text":"chapter"}\n')
            identity = compare.get_checkpoint_identity(
                str(jsonl), str(source), str(Path(tmp) / "out.jsonl"))
            compare.save_checkpoint(str(jsonl), {"0": {"action": "keep"}},
                                    12, identity)
            self.assertEqual(12, compare.load_checkpoint(str(jsonl), identity)["cursor"])
            for changed_file, changed_text in ((source, "edition B"),
                                               (jsonl, '{"text":"new chapter"}\n')):
                with self.subTest(changed_file=changed_file):
                    original = changed_file.read_text()
                    changed_file.write_text(changed_text)
                    changed_identity = compare.get_checkpoint_identity(
                        str(jsonl), str(source), str(Path(tmp) / "out.jsonl"))
                    with self.assertRaisesRegex(SystemExit, "different or older inputs"):
                        compare.load_checkpoint(str(jsonl), changed_identity)
                    changed_file.write_text(original)
            changed_output = compare.get_checkpoint_identity(
                str(jsonl), str(source), str(Path(tmp) / "other.jsonl"))
            with self.assertRaisesRegex(SystemExit, "different or older inputs"):
                compare.load_checkpoint(str(jsonl), changed_output)

    def test_targeted_reset_refuses_mismatched_checkpoint_before_output_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.txt"
            jsonl = Path(tmp) / "book.jsonl"
            output = Path(tmp) / "corrected.jsonl"
            source.write_text("edition A")
            jsonl.write_text('{"text":"original"}\n')
            output.write_text('{"text":"edited"}\n')
            identity = compare.get_checkpoint_identity(str(jsonl), str(source), str(output))
            compare.save_checkpoint(str(jsonl), {"0": {"action": "edit"}}, 5, identity)
            source.write_text("edition B")
            changed = compare.get_checkpoint_identity(str(jsonl), str(source), str(output))
            with self.assertRaisesRegex(SystemExit, "different or older inputs"):
                compare.apply_targeted_reset(str(jsonl), str(output),
                                             Path(tmp) / "review.log", {0}, False, changed)
            self.assertEqual('{"text":"edited"}\n', output.read_text())




class SourceDiacriticCleanupTests(unittest.TestCase):
    def test_abbreviation_initials_stay_separate_and_detached_endings_still_rejoin(self):
        cases={'café e.g.':'café e.g.','résumé a.m.':'résumé a.m.',
               'fiancé i.e. arrived':'fiancé i.e. arrived',
               'fianc é':'fiancé','fiancé e':'fiancée',
               'fiancé e. Next.':'fiancée. Next.',
               'fiancé e, then':'fiancée, then','fiancé event':'fiancé event'}
        for source,expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(expected,alignment.clean_source_text(source))
                # The comparison CLI imports the same two cleanup expressions.
                cleaned=compare._DIACRITIC_REJOIN.sub(r'\1\2',source)
                cleaned=compare._DIACRITIC_REJOIN_TAIL.sub(r'\1\2',cleaned)
                self.assertEqual(expected,cleaned)


class SpokenYearAlignmentTests(unittest.TestCase):
    def test_years_match_digits_and_preserve_both_source_boundaries(self):
        for words,year in ((['nineteen','ninety'],1990),(['twenty','twenty-four'],2024),
                           (['twenty','twenty','four'],2024),(['eighteen','sixty','five'],1865),
                           (['ten','sixty-six'],1066)):
            with self.subTest(words=words):
                self.assertEqual(year,nanahoshi_alignment_text_match._parse_number(words))
                self.assertTrue(nanahoshi_alignment_text_match._num_eq(words,[str(year)]))
                self.assertFalse(nanahoshi_alignment_text_match._num_eq(words,[str(sum(
                    nanahoshi_alignment_text_match._parse_number([word]) for word in words))]))
                self.assertEqual((0,2),alignment.trim_span_to_alignment(['in',*words],['in',str(year)],0,2))
                self.assertEqual((0,2),alignment.trim_span_to_alignment([*words,'began'],[str(year),'began'],0,2))

    def test_conventional_cardinals_keep_their_existing_value(self):
        for words,value in ((['twenty','five'],25),(['ninety','nine'],99),
                            (['two','thousand','and','eight'],2008),
                            (['sixteen','hundred','eleven'],1611),(['forty-seven'],47)):
            with self.subTest(words=words):
                self.assertEqual(value,nanahoshi_alignment_text_match._parse_number(words))
        self.assertIsNone(nanahoshi_alignment_text_match._parse_number(['nineteen','bananas']))
        self.assertFalse(nanahoshi_alignment_text_match._num_eq(['twenty','five'],['2005']))

    def test_public_is_same_number_names_the_predicate(self):
        # script_preflight uses the public alias; test it directly so it cannot
        # drift away from _num_eq (review 17, N3).
        self.assertIs(alignment.is_same_number, nanahoshi_alignment_text_match._num_eq)
        self.assertTrue(alignment.is_same_number(['twenty'], ['20']))
        self.assertTrue(alignment.is_same_number(['twenty', 'five'], ['25']))
        self.assertFalse(alignment.is_same_number(['twenty'], ['21']))
        self.assertFalse(alignment.is_same_number(['twenty'], ['not a number']))


class CheckpointLocaleTests(unittest.TestCase):
    def test_checkpoint_reconstructs_exact_utf8_edits_under_non_utf8_default_locale(self):
        original_read=Path.read_text
        def locale_read(path,encoding=None,errors=None):
            return original_read(path,encoding=encoding or 'cp1252',errors=errors)
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp,'metadata.jsonl'))
            decisions={'0':{'action':'edit','text':'café résumé 日本語'}}
            compare.save_checkpoint(path,decisions,1)
            with patch.object(Path,'read_text',locale_read):
                recovered=compare.load_checkpoint(path)
            self.assertEqual(decisions,recovered['decisions'])
            self.assertEqual(1,recovered['cursor'])


class SkippedEntryCursorTests(unittest.TestCase):
    def test_real_skip_resume_retains_exact_entry_text_and_source_position(self):
        import contextlib
        for initial,source,entries,choices in ((0,['one'],[{'text':'one'}],['s']),
                (0,['one','two'],[{'text':'one'},{'text':'two'}],['s','k']),
                (2,['One','other','one'],[{'text':'one'}],['s'])):
            with self.subTest(initial=initial,entries=entries),tempfile.TemporaryDirectory() as tmp:
                jsonl=str(Path(tmp,'metadata.jsonl'));output=str(Path(tmp,'output.jsonl'))
                Path(jsonl).write_text(''.join(json.dumps(entry)+'\n' for entry in entries),encoding='utf-8')
                kwargs=dict(entries=entries,orig_display=source,orig_match=[word.lower() for word in source],decisions={},
                    cursor=initial,threshold=.9,review_all=True,jsonl_path=jsonl,output_path=output,
                    log_path=compare.review_log_path(output))
                with patch('builtins.input',side_effect=choices),contextlib.redirect_stdout(io.StringIO()):
                    compare.run(**kwargs)
                checkpoint=compare.load_checkpoint(jsonl)
                kwargs.update(decisions=checkpoint['decisions'],cursor=checkpoint['cursor'])
                with patch('builtins.input',return_value='a'),contextlib.redirect_stdout(io.StringIO()):
                    compare.run(**kwargs)
                self.assertEqual([entry['text'] for entry in entries],
                                 [json.loads(line)['text'] for line in Path(output).read_text(encoding='utf-8').splitlines()])
                records=[json.loads(line) for line in compare.review_log_path(output).read_text(encoding='utf-8').splitlines()]
                record=next(row for row in records if row['entry_idx']==0)
                self.assertEqual('one',record['original'])
                self.assertGreater(record['ratio'],.99)


if __name__ == "__main__":
    unittest.main()
