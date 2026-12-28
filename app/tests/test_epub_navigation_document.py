"""EPUB 3 navigation documents are not story text (#2327).

Synthetic books only: a spine of nav/one/two, an EPUB 2 NCX book, and a
navigation document that also carries prose. Extraction and read-aloud
must agree about which text the book contains.
"""
import io
from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import zipfile
import xml.etree.ElementTree as ET

from fastapi import FastAPI
import httpx
import alexandria_alignment
import core
import nanahoshi_epub_navigation_text
import nanahoshi_epub_text_decode
from alexandria_alignment import EPUB_XML_DECL_MAX_BYTES
from epub_package import (EpubMissingSpineResourceError,
                          get_epub_declared_encoding, is_navigation_document,
                          is_ncx_document, _get_epub3_toc_entries, _resolve_epub_href)
from epub_readaloud import build_epub_readaloud, validate_epub_readaloud
from routers import script
from routers.script import extract_epub_text
from tests.test_epub_readaloud import (_make_source_epub, _put_member, _replace_declaration,
                                       _script_entries)
from tests.test_epub_readaloud_title_prefix import _build, _clips
import ruijerd_epub_text_import
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


CHAPTERS = 'A Cold Morning\n\nStory begins.\n\nThe Bridge\n\nStory ends.'


def navigation_epub(*, version='3.0', nav_in_spine=True, nav_linear=None,
                    nav_properties='nav', nav_body=None, include_ncx=False,
                    chapter_in_spine=True, cover=False, omit_nav_member=False,
                    empty_body=False, ncx_declaration='<?xml version="1.0"?>',
                    nav_media_type='application/xhtml+xml',
                    chapter_media_type='application/xhtml+xml',
                    title='Synthetic', author=None):
    """Synthetic EPUB whose navigation document links to two chapters."""
    if nav_body is None:
        nav_body = ('<html xmlns="http://www.w3.org/1999/xhtml" '
                    'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Contents</title></head>'
                    '<body><nav epub:type="toc">'
                    '<a href="one.xhtml">A Cold Morning</a>'
                    '<a href="two.xhtml">The Bridge</a>'
                    '</nav></body></html>')
    prose_one, prose_two = ('', '') if empty_body else ('<p>Story begins.</p>', '<p>Story ends.</p>')
    one = ('<html xmlns="http://www.w3.org/1999/xhtml"><head><title>A Cold Morning</title></head>'
           f'<body>{prose_one}</body></html>')
    two = ('<html xmlns="http://www.w3.org/1999/xhtml"><head><title>The Bridge</title></head>'
           f'<body>{prose_two}</body></html>')
    properties = f' properties="{nav_properties}"' if nav_properties is not None else ''
    manifest = ('<item id="nav" href="nav.xhtml" media-type="%s"%s/>' % (nav_media_type, properties)
                + '<item id="one" href="one.xhtml" media-type="%s"/>' % chapter_media_type
                + '<item id="two" href="two.xhtml" media-type="%s"/>' % chapter_media_type)
    if cover:
        manifest += '<item id="cover" href="cover.png" media-type="image/png" properties="cover-image"/>'
    if include_ncx:
        manifest += '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
    spine_attributes = ' toc="ncx"' if include_ncx else ''
    spine = '<itemref idref="cover"/>' if cover else ''
    if nav_in_spine:
        linear = f' linear="{nav_linear}"' if nav_linear is not None else ''
        spine += f'<itemref idref="nav"{linear}/>'
    if chapter_in_spine:
        spine += '<itemref idref="one"/><itemref idref="two"/>'
    creator = f'<dc:creator>{author}</dc:creator>' if author else ''
    package = ('<package xmlns="http://www.idpf.org/2007/opf" version="%s" unique-identifier="uid">'
               '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
               f'<dc:identifier id="uid">urn:test:2327</dc:identifier><dc:title>{title}</dc:title>'
               f'{creator}'
               '<dc:language>en</dc:language></metadata>'
               '<manifest>%s</manifest><spine%s>%s</spine></package>'
               % (version, manifest, spine_attributes, spine))
    ncx = (ncx_declaration + '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
           '<navMap><navPoint id="n1"><navLabel><text>A Cold Morning</text></navLabel>'
           '<content src="one.xhtml"/></navPoint><navPoint id="n2"><navLabel><text>The Bridge</text>'
           '</navLabel><content src="two.xhtml"/></navPoint></navMap></ncx>')
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as archive:
        archive.writestr('mimetype', 'application/epub+zip')
        archive.writestr('META-INF/container.xml',
                         '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                         '<rootfiles><rootfile full-path="book.opf" '
                         'media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr('book.opf', package)
        if not omit_nav_member:
            archive.writestr('nav.xhtml', nav_body)
        archive.writestr('one.xhtml', one)
        archive.writestr('two.xhtml', two)
        if cover:
            archive.writestr('cover.png', b'\x89PNG synthetic cover')
        if include_ncx:
            archive.writestr('toc.ncx', ncx)
    return output.getvalue()


def extract(raw):
    return extract_epub_text('synthetic.epub', archive_bytes=raw, include_report=True)


@asynccontextmanager
async def upload_client():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        uploads = root / 'uploads'
        uploads.mkdir()
        app = FastAPI()
        app.include_router(script.router)
        app.add_exception_handler(core.AppError, core.handle_app_error)
        with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(root)):
            async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                    base_url='http://fixture') as client:
                yield client


class EpubNavigationDocumentTests(unittest.TestCase):
    def test_spine_navigation_document_is_not_narrated(self):
        text, report = extract(navigation_epub())
        self.assertEqual(CHAPTERS, text)
        self.assertEqual(text, extract(navigation_epub(nav_in_spine=False))[0])
        spine = [row for row in report['rows'] if row['kind'] == 'spine']
        self.assertEqual(['nav', 'one', 'two'], [row['item_id'] for row in spine])
        self.assertEqual(['navigation_document', 'included', 'included'],
                         [row['reason'] for row in spine])

    def test_only_the_whole_nav_properties_token_marks_the_navigation_document(self):
        nav_body = ('<html xmlns="http://www.w3.org/1999/xhtml"><body>'
                    '<p>Navigation words.</p></body></html>')
        for properties, skipped in (('nav', True), (' nav ', True),
                                    ('cover-image nav', True), ('navx', False),
                                    ('scripted nav-like', False), ('', False),
                                    # EPUB tokens are case-sensitive: only the
                                    # lowercase manifest term names the nav doc.
                                    ('NAV', False), ('Nav', False),
                                    # XML whitespace (tab/LF/CR; FF is outside
                                    # XML 1.0 but tolerated) separates tokens;
                                    # NBSP and other Unicode spaces do not.
                                    ('\tnav\n', True), ('cover-image\tnav', True),
                                    ('nav\u00a0cover-image', False),
                                    ('\u00a0nav\u00a0', False)):
            with self.subTest(properties=properties):
                text, _report = extract(navigation_epub(
                    nav_properties=properties, nav_body=nav_body))
                self.assertEqual(skipped, text == 'Story begins.\n\nStory ends.')
                self.assertEqual(not skipped, text.startswith('Navigation words.'))

    def test_ncx_media_type_is_one_case_insensitive_predicate(self):
        # Review 8 LOW-1: "is this member the NCX?" is one media-type rule
        # (RFC 6838 sec. 4.2: type/subtype is case-insensitive, parameters are
        # not part of it). It selects the NCX at every reader's call site.
        for media_type, expected in (
                ('application/x-dtbncx+xml', True),
                (' APPLICATION/X-DTBNCX+XML ', True),
                ('application/x-dtbncx+xml; charset=utf-8', True),
                ('application/x-dtbncx+xml;charset=utf-8', True),
                ('application/xhtml+xml', False),
                ('text/html', False),
                ('application/x-dtbncx+xmlx', False),
                ('application/x-dtbncx', False),
                ('', False), (None, False)):
            with self.subTest(media_type=media_type):
                self.assertEqual(expected, is_ncx_document(media_type))

    def test_xml_whitespace_tokenisation_of_properties(self):
        # XML attribute normalization rewrites CR/LF/FF before this point, so
        # the full set is checked on the shared predicate directly.
        for properties, expected in (('nav\rnav2', True), ('nav\f', True),
                                     ('a\rb\fnav', True), ('nav\u00a0', False),
                                     ('\u2003nav', False), ('NAV', False),
                                     ('Nav', False), ('navx', False),
                                     ('', False), (None, False)):
            with self.subTest(properties=properties):
                self.assertEqual(expected, is_navigation_document(properties))

    def test_prose_in_a_navigation_document_is_dropped_with_the_whole_document(self):
        nav_body = ('<html xmlns="http://www.w3.org/1999/xhtml" '
                    'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    '<p>Preface prose stays out.</p><nav epub:type="toc">'
                    '<a href="one.xhtml">A Cold Morning</a><a href="two.xhtml">The Bridge</a>'
                    '</nav><p>Trailing prose stays out.</p></body></html>')
        text, report = extract(navigation_epub(nav_body=nav_body))
        self.assertNotIn('Preface prose stays out.', text)
        self.assertNotIn('Trailing prose stays out.', text)
        self.assertEqual(CHAPTERS, text)
        reasons = [row['reason'] for row in report['rows']
                   if row['kind'] == 'spine' and row['item_id'] == 'nav']
        self.assertEqual(['navigation_document'], reasons)

    def test_a_nav_only_book_whose_nav_member_is_absent_is_not_navigation_only(self):
        # The nav is advisory even in the spine (#2455's rule, decided for
        # #2461 r7), so nothing was skipped: with no other text document the
        # book is not navigation-only and main's generic empty refusal applies
        # at upload instead.
        text, report, navigation_only = extract_epub_text(
            'synthetic.epub',
            archive_bytes=navigation_epub(chapter_in_spine=False,
                                          omit_nav_member=True),
            include_report=True,
            include_navigation_only=True,
        )
        self.assertEqual('', text)
        self.assertFalse(navigation_only)
        spine = [row for row in report['rows'] if row['kind'] == 'spine']
        self.assertEqual('missing_archive_resource', spine[0]['reason'])

    def test_epub2_ncx_and_nav_outside_the_spine_are_unchanged(self):
        epub2 = extract(navigation_epub(version='2.0', nav_in_spine=False,
                                        include_ncx=True, nav_properties=None))
        no_spine_nav = extract(navigation_epub(nav_in_spine=False))
        for text, report in (epub2, no_spine_nav):
            self.assertEqual(CHAPTERS, text)
            self.assertNotIn('navigation_document',
                             [row.get('reason') for row in report['rows']])

    def test_toc_entries_pointing_into_the_skipped_navigation_document_are_reported(self):
        nav_body = ('<html xmlns="http://www.w3.org/1999/xhtml" '
                    'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    '<nav epub:type="toc"><a href="nav.xhtml#top">Contents</a>'
                    '<a href="nav.xhtml">Contents again</a>'
                    '<a href="one.xhtml">A Cold Morning</a><a href="two.xhtml">The Bridge</a>'
                    '</nav></body></html>')
        text, report = extract(navigation_epub(nav_body=nav_body))
        self.assertEqual(CHAPTERS, text)
        targets = [row for row in report['rows']
                   if row['kind'] == 'navigation_target' and row['resource'] == 'nav.xhtml']
        self.assertEqual(['top', None], [row['fragment'] for row in targets])
        self.assertEqual(['navigation_document'], sorted({row['reason'] for row in targets}))

    def test_only_unknown_codecs_and_readable_charsets_recover_strict_utf8_navigation(self):
        # #2370: ET.fromstring raises LookupError or, for a codec expat cannot
        # stream, ValueError('multi-byte encodings are not supported'); neither
        # is ET.ParseError, and the navigation readers caught only
        # KeyError/ET.ParseError.
        declarations = {
            'unknown': '<?xml version="1.0" encoding="bogus"?>',
            'shift_jis': '<?xml version="1.0" encoding="shift_jis"?>',
            'utf-16-le': '<?xml version="1.0" encoding="utf-16-le"?>',
            'utf-32-be': '<?xml version="1.0" encoding="utf-32-be"?>',
            # Expat hands these to Python's codec, which raises UnicodeError
            # rather than an Expat refusal; the shared unusable-codec decision
            # must still record them as malformed navigation (#2370).
            'punycode': '<?xml version="1.0" encoding="punycode"?>',
            'idna': '<?xml version="1.0" encoding="idna"?>',
            'undefined': '<?xml version="1.0" encoding="undefined"?>',
        }
        for name, bogus in declarations.items():
            with self.subTest(codec=name):
                nav_body = (bogus + '<html xmlns="http://www.w3.org/1999/xhtml" '
                            'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                            '<nav epub:type="toc"><a href="one.xhtml">A Cold Morning</a></nav>'
                            '</body></html>')
                text, report = extract(navigation_epub(nav_body=nav_body))
                if name in ('shift_jis', 'unknown'):
                    # ASCII needs no recovery warning. Both formats can use
                    # the parser copy even when Expat cannot stream the codec.
                    self.assertEqual('A Cold Morning\n\nStory begins.\n\nStory ends.', text)
                    self.assertIn('selected_epub3_navigation',
                                  [row.get('reason') for row in report['rows']])
                    self.assertNotIn('recovered_utf8', str(report))
                else:
                    # Without a table of contents the chapter labels are not inserted.
                    self.assertEqual('Story begins.\n\nStory ends.', text)
                    self.assertIn('missing_or_malformed_navigation',
                                  [row.get('reason') for row in report['rows']])

                epub2_text, epub2_report = extract(navigation_epub(
                    version='2.0', nav_in_spine=False, include_ncx=True,
                    nav_properties=None, ncx_declaration=bogus))
                if name in ('unknown', 'shift_jis'):
                    self.assertEqual(CHAPTERS, epub2_text)
                    self.assertNotIn('recovered_utf8', str(epub2_report))
                    self.assertIn('selected_epub2_navigation', [row.get('reason') for row in epub2_report['rows']])
                    continue
                self.assertEqual('Story begins.\n\nStory ends.', epub2_text)
                self.assertIn('missing_or_malformed_navigation',
                              [row.get('reason') for row in epub2_report['rows']])

    def test_padded_unusable_navigation_declarations_are_malformed(self):
        # Gate-2 B1: a declaration padded past the old 256-byte prolog window
        # was invisible to the shared classifier, so Expat handed
        # punycode/idna/undefined to Python and the reader aborted. The whole
        # declaration is read now, so the padded forms fall back like the
        # unpadded ones above.
        for codec in ('punycode', 'idna', 'undefined'):
            for pad in (230, 1000, 10000):
                declaration = ('<?xml version="1.0"' + ' ' * pad
                               + f' encoding="{codec}"?>')
                nav_body = (declaration.encode('ascii') +
                            b'<html xmlns="http://www.w3.org/1999/xhtml" '
                            b'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                            b'<nav epub:type="toc"><a href="one.xhtml">A Cold Morning</a></nav>'
                            b'</body></html>')
                with self.subTest(site='nav', codec=codec, pad=pad):
                    text, report = extract(navigation_epub(nav_body=nav_body))
                    self.assertEqual('Story begins.\n\nStory ends.', text)
                    self.assertIn('missing_or_malformed_navigation',
                                  [row.get('reason') for row in report['rows']])
                with self.subTest(site='ncx', codec=codec, pad=pad):
                    epub2_text, epub2_report = extract(navigation_epub(
                        version='2.0', nav_in_spine=False, include_ncx=True,
                        nav_properties=None, ncx_declaration=declaration))
                    self.assertEqual('Story begins.\n\nStory ends.', epub2_text)
                    self.assertIn('missing_or_malformed_navigation',
                                  [row.get('reason') for row in epub2_report['rows']])
                with self.subTest(site='ncx_bom', codec=codec, pad=pad):
                    raw = _replace_declaration(
                        navigation_epub(version='2.0', nav_in_spine=False,
                                        include_ncx=True, nav_properties=None),
                        'toc.ncx', b'\xef\xbb\xbf' + declaration.encode('ascii'))
                    bom_text, bom_report = extract(raw)
                    self.assertEqual(CHAPTERS, bom_text)
                    self.assertIn('selected_epub2_navigation',
                                  [row.get('reason') for row in bom_report['rows']])

    def test_a_utf8_bom_before_a_padded_declaration_is_still_classified(self):
        from epub_package import parse_epub_xml
        declaration = (b'\xef\xbb\xbf<?xml version="1.0"' + b' ' * 10000
                       + b' encoding="idna"?>')
        self.assertEqual('html', parse_epub_xml(declaration + b'<html/>').tag)
        nav_body = (declaration +
                    b'<html xmlns="http://www.w3.org/1999/xhtml" '
                    b'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    b'<nav epub:type="toc"><a href="one.xhtml">A Cold Morning</a></nav>'
                    b'</body></html>')
        text, report = extract(navigation_epub(nav_body=nav_body))
        self.assertEqual('A Cold Morning\n\nStory begins.\n\nStory ends.', text)
        self.assertIn('selected_epub3_navigation',
                      [row.get('reason') for row in report['rows']])

    def test_a_stylesheet_processing_instruction_is_not_the_declaration(self):
        # Review 3 N3: only ``<?xml`` followed by whitespace is the XML
        # declaration. A navigation document that starts with a
        # ``<?xml-stylesheet ... encoding="idna"?>`` processing instruction (no
        # declaration) carries no declaration, so the nav is used instead of
        # being refused as malformed; its pseudo-attribute is not rewritten.
        pi = (b'<?xml-stylesheet type="text/xsl" href="s.xsl" '
              b'encoding="idna"?>')
        self.assertEqual((None, False, False),
                         get_epub_declared_encoding(pi + b'<html/>'))
        visible = ruijerd_epub_text_import.get_epub_xhtml_text(pi + b'<html/>')
        self.assertIn('encoding="idna"', visible)
        self.assertNotIn('encoding="utf-8"', visible)
        # The declaration normaliser applies the same rule when it rewrites an
        # unusable declaration: a leading PI is not one and is left alone.
        import alexandria_alignment
        self.assertEqual(
            pi.decode('ascii'),
            nanahoshi_epub_text_decode._normalize_xml_declaration_to_utf8(
                pi.decode('ascii')))
        nav_body = (pi + b'<html xmlns="http://www.w3.org/1999/xhtml" '
                    b'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    b'<nav epub:type="toc"><a href="one.xhtml">A Cold Morning</a>'
                    b'<a href="two.xhtml">The Bridge</a></nav></body></html>')
        text, report = extract(navigation_epub(nav_body=nav_body))
        self.assertEqual(CHAPTERS, text)
        self.assertNotIn('missing_or_malformed_navigation',
                         [row.get('reason') for row in report['rows']])

    def test_external_manifest_href_is_skipped_and_a_spine_reference_is_refused(self):
        # #2377: urlsplit('http://[') raises ValueError before the href can be
        # classified as external. An unreferenced manifest item with that href
        # is skipped cleanly; a spine reference to it raises the documented
        # in-archive-href refusal (#2324), never raw "Invalid IPv6 URL".
        self.assertEqual((None, None), _resolve_epub_href('book.opf', 'http://['))

        def make_archive(spine_xml):
            raw = io.BytesIO()
            with zipfile.ZipFile(raw, 'w') as archive:
                archive.writestr('mimetype', 'application/epub+zip')
                archive.writestr(
                    'META-INF/container.xml',
                    '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfile full-path="book.opf"/></container>')
                archive.writestr(
                    'book.opf',
                    '<package><manifest>'
                    '<item id="bad" href="http://[" media-type="application/xhtml+xml"/>'
                    '<item id="one" href="one.xhtml" media-type="application/xhtml+xml"/>'
                    f'</manifest><spine>{spine_xml}</spine></package>')
                archive.writestr('one.xhtml', '<html><body><p>Story begins.</p></body></html>')
            return raw.getvalue()

        text, _report = extract(make_archive('<itemref idref="one"/>'))
        self.assertIn('Story begins.', text)
        with self.assertRaises(EpubMissingSpineResourceError) as ctx:
            extract(make_archive('<itemref idref="bad"/><itemref idref="one"/>'))
        self.assertIn('spine index 0', str(ctx.exception))
        self.assertIn("'bad'", str(ctx.exception))
        self.assertIn('has no in-archive href', str(ctx.exception))
        self.assertNotIn('Invalid IPv6', str(ctx.exception))

    def test_epub2_properties_in_the_spine_is_still_the_navigation_document(self):
        # Non-conforming EPUB 2 carrying the EPUB 3 ``properties="nav"`` token:
        # extraction skips the document, as read-aloud already did (#2327).
        text, report = extract(navigation_epub(version='2.0', include_ncx=True,
                                               nav_properties='nav'))
        self.assertEqual(CHAPTERS, text)
        spine = [row for row in report['rows'] if row['kind'] == 'spine']
        self.assertEqual(['nav', 'one', 'two'], [row['item_id'] for row in spine])
        self.assertEqual('navigation_document', spine[0]['reason'])

    def test_a_navigation_document_missing_from_the_archive_is_advisory(self):
        # Every navigation document is advisory (#2455's rule, decided for
        # #2461 r7): an absent in-spine nav drops the table of contents and
        # the chapters import, exactly as main imported these books. The spine
        # row is the warning; only the labels the nav supplied are gone.
        text, report = extract(navigation_epub(omit_nav_member=True))
        self.assertEqual('Story begins.\n\nStory ends.', text)
        spine = [row for row in report['rows'] if row['kind'] == 'spine']
        self.assertEqual('missing_archive_resource', spine[0]['reason'])
        self.assertEqual('nav.xhtml', spine[0]['resource'])
        sources = [(row['resource'], row['reason']) for row in report['rows']
                   if row['kind'] == 'navigation_source']
        self.assertIn(('nav.xhtml', 'missing_or_malformed_navigation'), sources)

    def test_navigation_only_classification_is_true_only_when_no_other_text_document_exists(self):
        for options, expected in (({'nav_in_spine': True, 'chapter_in_spine': False}, True),
                                  ({'nav_in_spine': True, 'chapter_in_spine': False,
                                    'cover': True}, True),
                                  ({'nav_in_spine': True, 'chapter_in_spine': False,
                                    'omit_nav_member': True}, False),
                                  ({}, False),
                                  ({'nav_in_spine': False}, False),
                                  # A declared chapter that yields no text is
                                  # still a text document: not navigation-only.
                                  ({'empty_body': True}, False)):
            with self.subTest(options=options):
                _text, report, navigation_only = extract_epub_text(
                    'synthetic.epub',
                    archive_bytes=navigation_epub(**options),
                    include_report=True,
                    include_navigation_only=True,
                )
                self.assertEqual(expected, navigation_only)
                if options.get('omit_nav_member'):
                    self.assertEqual(['missing_archive_resource'],
                                     [row['reason'] for row in report['rows'] if row['kind'] == 'spine'])
                self.assertNotIn('navigation_only_text', report)

    def test_nav_in_spine_with_linear_no_is_still_the_navigation_document(self):
        text, report = extract(navigation_epub(nav_linear='no'))
        self.assertEqual(CHAPTERS, text)
        spine = [row for row in report['rows'] if row['kind'] == 'spine']
        self.assertEqual('navigation_document', spine[0]['reason'])

    def test_readaloud_and_extraction_exclude_the_same_navigation_document(self):
        source = _make_source_epub()
        output = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(source)) as original, zipfile.ZipFile(output, 'w') as updated:
            for info in original.infolist():
                content = original.read(info)
                if info.filename == 'OEBPS/content.opf':
                    content = content.replace(b'<spine><itemref idref="c1"/>',
                                              b'<spine><itemref idref="nav"/><itemref idref="c1"/>')
                elif info.filename == 'OEBPS/nav.xhtml':
                    content = content.replace(b'<body>', b'<body><p>Preface prose stays out.</p>')
                updated.writestr(info, content)
        raw = output.getvalue()
        epub_bytes, report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
            audio_filename='audiobook.mp3', script_entries=_script_entries())
        self.assertEqual(2, report['spine_documents'])
        with zipfile.ZipFile(io.BytesIO(epub_bytes)) as archive:
            self.assertNotIn('OEBPS/nav.smil', archive.namelist())
        text, _extraction_report = extract(raw)
        self.assertNotIn('Preface prose stays out.', text)
        self.assertIn('Hello synthetic world.', text)


JAPANESE_CHAPTERS = '第一章\n\nStory begins.\n\n第二章\n\nStory ends.'
UNLABELLED_CHAPTERS = 'Story begins.\n\nStory ends.'


def japanese_nav(encoding, *, declaration=None, first_href='one.xhtml', second_href='two.xhtml'):
    """EPUB 3 nav whose ordered list holds Japanese labels, in ``encoding``."""
    if declaration is None:
        declaration = f'<?xml version="1.0" encoding="{encoding}"?>'
    return (declaration
            + '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>目次</title></head>'
            '<body><nav epub:type="toc"><ol>'
            f'<li><a href="{first_href}">第一章</a></li>'
            f'<li><a href="{second_href}">第二章</a></li>'
            '</ol></nav></body></html>').encode(encoding)


def navigation_sources(report):
    return [(row['resource'], row['reason']) for row in report['rows']
            if row['kind'] == 'navigation_source']


class NavigationTextBoundsTests(unittest.TestCase):
    def test_chapter_layout_does_not_change_legacy_navigation_encoding(self):
        nav = ('<?xml version="1.0" encoding="GBK"?>'
               '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
               '<head><title>Contents</title></head><body><nav epub:type="toc">'
               '<ol><li><a href="one.xhtml%s">尴尬</a></li><li><a href="two.xhtml">River</a></li></ol>'
               '</nav></body></html>')
        # The link can target the page, its body or the section around the sidebar.
        for fragment, depth in (('', 0), ('', 80), ('#part', 0), ('#part', 80), ('#part', 2000),
                                ('#chapter', 62), ('#chapter', 63)):
            with self.subTest(fragment=fragment, depth=depth):
                chapter = ('<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Book</title></head>'
                           '<body id="chapter"><section id="part"><h2>尴尬</h2><p>Story begins.</p><aside>' + '<div>' * depth
                           + '<p>About this edition.</p>' + '</div>' * depth + '</aside></section></body></html>')
                raw = _put_member(navigation_epub(nav_body=(nav % fragment).encode()), 'one.xhtml', chapter)
                text, report = extract(raw)
                self.assertEqual('尴尬\n\nStory begins.\n\nAbout this edition.\n\nRiver\n\nStory ends.', text)
                self.assertEqual(['尴尬', 'River'], [row['label'] for row in report['rows']
                                                  if row['kind'] == 'navigation_target'])
        # Nested headings beside the contents list must not stop the import.
        beside = (nav % '').replace('<body>', '<body>' + '<h2>' * 2000 + 'Edition' + '</h2>' * 2000)
        link = '<a href="one.xhtml">尴尬</a>'
        for title in (link, '<a href="one.xhtml"><h2>尴尬</h2></a>'):
            with self.subTest(title=title):
                raw = _put_member(navigation_epub(nav_body=beside.replace(link, title).encode()), 'one.xhtml',
                                  '<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>尴尬</h2></body></html>')
                self.assertEqual('尴尬\n\nRiver\n\nStory ends.', extract(raw)[0])
        # A heading can itself hold a link. Check title selection independently
        # of read-along list repairs for this nonstandard list item.
        inside = beside.replace(link, f'<h2>{link}</h2>')
        _, links = nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(inside, optional_headings=True)
        self.assertEqual([('尴尬', 'one.xhtml', True), ('River', 'two.xhtml', True)], links)

    def test_link_repair_beside_deep_markup_does_not_stop_the_import(self):
        # #4238: a heading in the list needs a repair, which writes the whole page.
        for encoding in ('GBK', 'UTF-8'):
            for tag in ('h2', 'div'):
                nav = (f'<?xml version="1.0" encoding="{encoding}"?>'
                       '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                       '<head><title>Contents</title></head><body>'
                       + f'<{tag}>' * 2000 + 'Edition' + f'</{tag}>' * 2000 + '<nav epub:type="toc">'
                       '<ol><li><h2><a href="one.xhtml">尴尬</a></h2></li><li><a href="two.xhtml">River</a></li></ol>'
                       '</nav></body></html>')
                raw = _put_member(navigation_epub(nav_body=nav.encode(encoding)), 'one.xhtml',
                                  '<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>尴尬</h2></body></html>')
                with self.subTest(encoding=encoding, tag=tag):
                    text, report = extract(raw)
                    self.assertEqual('尴尬\n\nRiver\n\nStory ends.', text)
                    self.assertEqual(['尴尬', 'River'], [row['label'] for row in report['rows']
                                                       if row['kind'] == 'navigation_target'])

    def test_contents_with_a_long_namespace_are_reported_and_the_text_kept(self):
        # #4192: only the contents page is refused, as for any malformed contents page.
        uri = 'u' * 1001
        nav = ('<?xml version="1.0" encoding="%s"?><html xmlns="http://www.w3.org/1999/xhtml" '
               f'xmlns:p="{uri}" xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
               '<ol><li><a href="one.xhtml">A Cold Morning</a></li></ol></nav></body></html>')
        ncx = (f'<ncx xmlns:p="{uri}"><navMap><navPoint><navLabel><text>A Cold Morning</text></navLabel>'
               '<content src="one.xhtml"/></navPoint></navMap></ncx>')
        books = {
            'UTF-8': ('nav.xhtml', navigation_epub(nav_body=(nav % 'UTF-8').encode())),
            'GBK': ('nav.xhtml', navigation_epub(nav_body=(nav % 'GBK').encode())),
            'NCX': ('toc.ncx', _put_member(navigation_epub(
                version='2.0', nav_properties=None, nav_in_spine=False, omit_nav_member=True,
                include_ncx=True), 'toc.ncx', ncx)),
        }
        for case, (member, raw) in books.items():
            with self.subTest(case=case):
                text, report = extract(raw)
                self.assertEqual('Story begins.\n\nStory ends.', text)
                self.assertIn((member, 'missing_or_malformed_navigation'), navigation_sources(report))

    def test_label_evidence_never_builds_a_tree_with_a_long_namespace(self):
        # #4192: a contents label with two readings makes the import look for the chapter's heading.
        nav = ('<?xml version="1.0" encoding="GBK"?>'
               '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
               '<nav epub:type="toc"><ol><li><a href="one.xhtml">尴尬</a></li></ol></nav></body></html>').encode()
        for length in (1000, 1001):
            uri = 'u' * length
            raw = _put_member(navigation_epub(nav_body=nav), 'one.xhtml',
                              f'<html xmlns="{uri}"><body><h2>尴尬</h2></body></html>')
            with self.subTest(length=length), patch.object(ET, 'fromstring', wraps=ET.fromstring) as build:
                extract(raw)
                self.assertEqual(length == 1000, any(uri in str(call.args[0]) for call in build.call_args_list))

    def test_legacy_encoding_checks_contents_limits_before_using_label_evidence(self):
        nav = ('<?xml version="1.0" encoding="GBK"?>'
               '<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">'
               '<ol><li><a href="one.xhtml">尴尬</a></li></ol></nav>').encode()
        ncx = ('<?xml version="1.0" encoding="GBK"?>'
               '<ncx><navMap><navPoint><navLabel><text>尴尬</text></navLabel>'
               '<content src="one.xhtml"/></navPoint></navMap></ncx>').encode()
        books = (
            ('nav.xhtml', navigation_epub(nav_body=nav)),
            ('toc.ncx', _put_member(navigation_epub(
                nav_properties=None, nav_in_spine=False, include_ncx=True), 'toc.ncx', ncx)),
        )
        for member, raw in books:
            with self.subTest(member=member), patch.object(
                    nanahoshi_epub_navigation_text, '_MAX_NAVIGATION_DEPTH', 3), patch(
                    'epub_package.EpubNavigationEvidence.get_heading_choice',
                    side_effect=AssertionError('over-limit label reached encoding evidence')):
                text, report = extract(raw)
                self.assertEqual(UNLABELLED_CHAPTERS, text)
                self.assertIn((member, 'missing_or_malformed_navigation'), navigation_sources(report))

    @staticmethod
    def _legacy_navigation_books(codec, title, depth):
        declaration = f'<?xml version="1.0" encoding="{codec}"?>'.encode()
        label = b'<em>' * depth + title + b'</em>' * depth
        nav = (declaration + b'<html xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc">'
               b'<ol><li><a href="one.xhtml">' + label + b'</a></li></ol></nav></body></html>')
        ncx = (declaration + b'<ncx><navMap><navPoint><navLabel><text>' + label
               + b'</text></navLabel><content src="one.xhtml"/></navPoint></navMap></ncx>')
        return (
            ('nav.xhtml', navigation_epub(nav_body=nav)),
            ('toc.ncx', _put_member(navigation_epub(
                version='2.0', nav_properties=None, nav_in_spine=False, omit_nav_member=True,
                include_ncx=True), 'toc.ncx', ncx)),
        )

    def test_over_limit_cp1251_navigation_cannot_warn_about_ambiguous_titles(self):
        # Windows-1251 reads the UTF-8 bytes of Ÿ as Её.
        for depth in (1, 65):
            for member, book in self._legacy_navigation_books('windows-1251', 'Ÿ'.encode(), depth):
                with self.subTest(member=member, depth=depth):
                    text, report = extract(book)
                    warnings = [row['reason'] for row in report['rows'] if row['kind'] == 'encoding_warning']
                    if depth == 1:
                        self.assertEqual('Её\n\n' + UNLABELLED_CHAPTERS, text)
                        self.assertEqual(['ambiguous_navigation_encoding'], warnings)
                    else:
                        self.assertEqual(UNLABELLED_CHAPTERS, text)
                        self.assertIn((member, 'missing_or_malformed_navigation'), navigation_sources(report))
                        self.assertEqual([], warnings)

    def test_discarded_legacy_contents_skip_label_recovery_and_warnings(self):
        for codec, title in (('windows-1251', 'И'.encode()), ('windows-1252', 'Café Noël'.encode()),
                             ('ISO-8859-1', 'Café Noël'.encode() + b'\x92'), ('x-unknown', 'Café Noël'.encode()),
                             ('GBK', '尴尬'.encode()), ('Shift_JIS', '第一章'.encode('shift_jis'))):
            for member, raw in self._legacy_navigation_books(codec, title, 65):
                with self.subTest(codec=codec, member=member), patch.object(
                        nanahoshi_epub_navigation_text, 'get_epub_mixed_navigation_labels',
                        side_effect=AssertionError('discarded contents reached label recovery')):
                    text, report = extract(raw)
                    self.assertEqual(UNLABELLED_CHAPTERS, text)
                    self.assertIn((member, 'missing_or_malformed_navigation'), navigation_sources(report))
                    self.assertFalse([r for r in report['rows'] if r['kind'] == 'encoding_warning'])
                    self.assertNotIn('ambiguous_navigation_encoding', report)
                    self.assertIn('text collection limits', report['readaloud_warning'])

    def test_an_embedded_nav_does_not_hide_oversized_ncx_labels(self):
        _, (member, book) = self._legacy_navigation_books('windows-1252', 'Café'.encode(), 65)
        with zipfile.ZipFile(io.BytesIO(book)) as archive:
            raw = archive.read(member)
        nav = b'<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc"/>'
        raw = raw.replace(b'<navMap>', nav + b'<navMap>')
        self.assertEqual((None, []), alexandria_alignment.get_epub_navigation_import_bytes(raw, member))

    def test_export_keeps_utf8_contents_above_the_limits(self):
        # Only legacy label recovery needs the limits before export.
        for member, book in self._legacy_navigation_books('utf-8', 'Café'.encode(), 65):
            with self.subTest(member=member), zipfile.ZipFile(io.BytesIO(book)) as archive:
                raw = archive.read(member)
                self.assertEqual(raw, alexandria_alignment.get_epub_navigation_export_bytes(raw, member))
                text, report = extract(book)
                self.assertEqual(UNLABELLED_CHAPTERS, text)
                self.assertIn((member, 'missing_or_malformed_navigation'), navigation_sources(report))
                self.assertNotIn('readaloud_warning', report)

    def test_legacy_structure_accepts_either_readable_encoding(self):
        # The attribute name is valid XML only under the actual encoding.
        page = ('<?xml version="1.0" encoding="windows-1252"?>'
                '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                '<body><nav epub:type="toc"><a href="one.xhtml" data-é="1">Café</a></nav></body></html>')
        for codec, expected in (('windows-1252', []), ('utf-8', ['recovered_utf8'])):
            with self.subTest(codec=codec):
                text, report = extract(navigation_epub(nav_body=page.encode(codec)))
                self.assertEqual('Café\n\n' + UNLABELLED_CHAPTERS, text)
                self.assertEqual(expected, [r['reason'] for r in report['rows'] if r['kind'] == 'encoding_warning'])

    def test_visible_label_readers_check_the_toc_exposed_by_removing_hidden_markup(self):
        # The raw page starts with a shallow TOC. Its visible reading selects the second one.
        for depth in (1, 65):
            page = ('<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                    '<body><div style="display:none"><h2>Hidden</h2></div><h2>Parts</h2>'
                    '<nav epub:type="toc" hidden="hidden"/><nav epub:type="toc"><a href="one.xhtml">'
                    + '<em>' * depth + 'Ÿ' + '</em>' * depth + '</a></nav></body></html>')
            with self.subTest(depth=depth):
                tie = nanahoshi_epub_navigation_text._is_short_cp1251_cyrillic_tie(page, page.encode().decode('cp1251'))
                self.assertEqual(depth == 1, tie)
                if depth == 1:
                    self.assertEqual((['Parts'], [('Ÿ', 'one.xhtml', True)]),
                                     nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(page))
                    # The heading costs six visits. The visible TOC needs only four.
                    with patch.object(nanahoshi_epub_navigation_text, '_MAX_NAVIGATION_TEXT_WORK', 5):
                        self.assertEqual(([], [('Ÿ', 'one.xhtml', True)]),
                                         nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(page))
                else:
                    with self.assertRaises(alexandria_alignment.EpubMarkupRefusal):
                        nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(page)

    def test_replacing_a_damaged_link_cannot_hide_its_original_depth(self):
        title = 'Часть'.encode() + b' \x92\xe9'
        for member, book in self._legacy_navigation_books('windows-1251', title, 65):
            with zipfile.ZipFile(io.BytesIO(book)) as archive:
                page = archive.read(member).replace(b'<em>', b'<v:em>').replace(b'</em>', b'</v:em>')
            with self.subTest(member=member), patch.object(
                    nanahoshi_epub_navigation_text, 'get_epub_mixed_navigation_labels',
                    side_effect=AssertionError('oversized damaged link reached label recovery')):
                text, report = extract(_put_member(book, member, page))
                self.assertEqual(UNLABELLED_CHAPTERS, text)
                self.assertFalse([row for row in report['rows'] if row['kind'] == 'encoding_warning'])

    def test_repaired_contents_still_have_to_fit_the_limits(self):
        for depth in (1, 65):
            for member, book in self._legacy_navigation_books('Windows-1252', b'Morning', depth):
                with zipfile.ZipFile(io.BytesIO(book)) as archive:
                    raw = archive.read(member)
                # The undeclared prefix sits inside a damaged second label.
                damaged = 'Café Noël été'.encode() + b' caf\xe9 <v:b>x</v:b>'
                second = (b'</a></li><li><a href="two.xhtml">' + damaged + b'</a>' if member == 'nav.xhtml' else
                          b'</text></navLabel><content src="one.xhtml"/></navPoint><navPoint><navLabel><text>'
                          + damaged + b'</text>')
                first = b'</a>' if member == 'nav.xhtml' else b'</text>'
                with self.subTest(depth=depth, member=member):
                    text, report = extract(_put_member(book, member, raw.replace(first, second, 1)))
                    self.assertEqual(UNLABELLED_CHAPTERS, text)
                    self.assertEqual(['mixed_navigation_label'] if depth == 1 else [],
                                     [row['reason'] for row in report['rows'] if row['kind'] == 'encoding_warning'])
        # Import keeps an ambiguous label, so the fault inside it stays.
        page = ('<?xml version="1.0" encoding="windows-1252"?><html xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                '<nav epub:type="toc"><a href="one.xhtml">Café Noël<v:b>x</v:b></a><a href="two.xhtml">River ').encode()
        text, report = extract(navigation_epub(nav_body=page + b'\x92\xe9</a></nav></body></html>'))
        self.assertEqual(UNLABELLED_CHAPTERS, text)
        self.assertFalse([row for row in report['rows'] if row['kind'] == 'encoding_warning'])

    def test_malformed_legacy_navigation_does_not_reach_label_recovery(self):
        # The existing declaration reader still owns an invalid encoding name.
        declaration = b'<?xml version="1.0" encoding="ISO 8859-1"?><ncx>caf\xc3\xa9</ncx>'
        self.assertEqual((declaration, []), alexandria_alignment.get_epub_navigation_import_bytes(
            declaration, 'toc.ncx'))
        for depth in (1, 65):
            for member, book in self._legacy_navigation_books('Windows-1252', 'Café'.encode(), depth):
                with zipfile.ZipFile(io.BytesIO(book)) as archive:
                    raw = archive.read(member).replace(b'<em>', b'<local:em>').replace(
                        b'</em>', b'</local:em>')
                book = _put_member(book, member, raw)
                for method in ('import', 'export'):
                    with self.subTest(depth=depth, member=member, method=method), patch.object(
                            nanahoshi_epub_navigation_text, 'get_epub_mixed_navigation_labels',
                            side_effect=AssertionError('malformed contents reached label recovery')):
                        if method == 'export':
                            on_warning = Mock()
                            self.assertEqual(raw, alexandria_alignment.get_epub_navigation_export_bytes(
                                raw, member, on_warning=on_warning))
                            on_warning.assert_not_called()
                        else:
                            text, report = extract(book)
                            self.assertEqual(UNLABELLED_CHAPTERS, text)
                            self.assertIn((member, 'missing_or_malformed_navigation'),
                                          navigation_sources(report))
                            self.assertFalse([row for row in report['rows'] if row['kind'] == 'encoding_warning'])

    def test_damaged_title_that_holds_the_only_xml_fault_keeps_the_contents(self):
        # Replacing the title also removes the undeclared entity or prefix.
        mixed = 'Café Noël été'.encode() + b' caf\xe9 '
        xhtml = b'<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">'
        dtd = b'<!DOCTYPE ncx PUBLIC "-//NISO//DTD ncx 2005-1//EN" "http://www.daisy.org/z3986/2005/ncx-2005-1.dtd">'
        titles = 'Morning\n\nStory begins.\n\nRiver\n\nStory ends.'
        cases = (
            (mixed + b'&nbsp;', b'Morning', titles, 'mixed_navigation_title', b'>Navigation<'),
            (mixed + b'&eacute;', b'Morning', titles, 'mixed_navigation_title', b'>Navigation<'),
            (b'Contents', mixed + b'<v:b>x</v:b>', UNLABELLED_CHAPTERS, 'mixed_navigation_label', b'>Section 1<'),
        )
        for heading, label, expected, reason, repaired in cases:
            nav = (b'<?xml version="1.0" encoding="windows-1252"?>' + xhtml
                   + b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                   b'<head><title>Book</title></head><body><nav epub:type="toc"><h1>' + heading
                   + b'</h1><ol><li><a href="one.xhtml">' + label
                   + b'</a></li><li><a href="two.xhtml">River</a></li></ol></nav></body></html>')
            ncx = (b'<?xml version="1.0" encoding="windows-1252"?>' + dtd + b'<ncx><docTitle><text>' + heading
                   + b'</text></docTitle><navMap><navPoint><navLabel><text>' + label
                   + b'</text></navLabel><content src="one.xhtml"/></navPoint><navPoint><navLabel><text>River</text>'
                   b'</navLabel><content src="two.xhtml"/></navPoint></navMap></ncx>')
            for member, page, book in (
                    ('nav.xhtml', nav, navigation_epub(nav_body=nav)),
                    ('toc.ncx', ncx, _put_member(navigation_epub(
                        version='2.0', nav_properties=None, nav_in_spine=False, omit_nav_member=True,
                        include_ncx=True), 'toc.ncx', ncx))):
                with self.subTest(member=member, reason=reason):
                    text, report = extract(book)
                    self.assertEqual(expected, text)
                    self.assertEqual([reason], [row['reason'] for row in report['rows']
                                                if row['kind'] == 'encoding_warning'])
                    self.assertNotIn('readaloud_warning', report)
                    self.assertIn(repaired, alexandria_alignment.get_epub_navigation_export_bytes(page, member))

    def test_ncx_fill_preserves_deep_landmarks_but_still_bounds_untyped_lists(self):
        for kind, depth, retained in (('landmarks', 70, True), ('landmarks', 2000, False), ('', 70, False)):
            with self.subTest(kind=kind, depth=depth):
                attr = ' e:type="landmarks"' if kind else ''
                page = ('<?xml version="1.0" encoding="windows-1252"?>'
                        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:e="http://www.idpf.org/2007/ops">'
                        f'<head><title>Book</title></head><body><nav{attr}>' + '<div>' * depth
                        + '<a href="one.xhtml">Café</a>' + '</div>' * depth + '</nav></body></html>')
                raw = navigation_epub(nav_body=page.encode('cp1252'), include_ncx=True)
                text, report = extract(raw)
                self.assertEqual(CHAPTERS, text)
                self.assertEqual(('toc.ncx', 'selected_epub2_navigation'), navigation_sources(report)[-1])
                self.assertEqual(retained, 'readaloud_warning' not in report)
                output, _ = _build(raw, text.split('\n\n'))
                with zipfile.ZipFile(io.BytesIO(output)) as archive:
                    nav = ET.fromstring(archive.read('nav.xhtml'))
                self.assertIsNotNone(alexandria_alignment.get_toc_navigation(nav))
                self.assertEqual(retained, 'Café' in ''.join(nav.itertext()))

    def test_retained_ncx_needs_no_label_collection_for_unmixed_single_byte_text(self):
        for title in (b'Morning', b'Caf\xe9', 'Café'.encode()):
            with self.subTest(title=title):
                raw = navigation_epub(include_ncx=True, ncx_declaration='<?xml version="1.0" encoding="windows-1252"?>')
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    ncx = archive.read('toc.ncx').replace(b'A Cold Morning', b'<em>' * 65 + title + b'</em>' * 65)
                raw = _put_member(raw, 'toc.ncx', ncx)
                text, report = extract(raw)
                self.assertEqual(CHAPTERS, text)
                self.assertEqual([('nav.xhtml', 'selected_epub3_navigation')], navigation_sources(report))
                self.assertNotIn('readaloud_warning', report)
                output, _ = _build(raw, text.split('\n\n'))
                with zipfile.ZipFile(io.BytesIO(output)) as archive:
                    self.assertIn('Café' if title != b'Morning' else 'Morning',
                                  ''.join(ET.fromstring(archive.read('toc.ncx')).itertext()))
                with self.assertRaises(alexandria_alignment.EpubMarkupRefusal):
                    alexandria_alignment.get_epub_navigation_export_bytes(ncx)
        mixed = ncx.replace('Café'.encode(), 'Café Noël'.encode() + b' caf\xe9')
        with self.assertRaisesRegex(alexandria_alignment.EpubMarkupRefusal, 'text collection limits'):
            alexandria_alignment.get_epub_navigation_export_bytes(mixed, retained_only=True)

    def test_damaged_prefixed_toc_uses_the_local_namespace_binding(self):
        # A sibling temporarily rebinds the prefix. Neither its list nor a
        # same-named attribute in a foreign namespace selects the TOC.
        page = (b'<?xml version="1.0" encoding="windows-1252"?>'
                b'<!DOCTYPE html SYSTEM "urn:html"><html xmlns:x="http://www.w3.org/1999/xhtml" '
                b'xmlns:e="http://www.idpf.org/2007/ops">'
                b'<body><x:nav xmlns:e="urn:other" e:type="toc">' + b'<i>' * 65 + b'</i>' * 65 + b'</x:nav>'
                b'<x:nav e:type="toc"><h1>' + 'Café Noël'.encode() + b' caf\xe9 &nbsp;</h1>'
                b'<a href="one.xhtml">Morning</a></x:nav></body></html>')
        text, report = extract(navigation_epub(nav_body=page))
        self.assertEqual('Morning\n\n' + UNLABELLED_CHAPTERS, text)
        self.assertEqual(['mixed_navigation_title'], [r['reason'] for r in report['rows']
                                                      if r['kind'] == 'encoding_warning'])

    def test_shift_jis_does_not_drop_excess_headings_to_decide_an_ambiguous_label(self):
        # The same bytes spell 椥 in UTF-8 and 讀･ in Shift_JIS. Above eight
        # headings the reader cannot use a partial set to break the tie.
        for depth in (8, 9):
            page = ('<?xml version="1.0" encoding="Shift_JIS"?>'
                    '<html xmlns:epub="http://www.idpf.org/2007/ops"><body>' + '<h2>' * depth + '椥'
                    + '</h2>' * depth + '<nav epub:type="toc"><a href="one.xhtml">椥</a></nav></body></html>').encode()
            with self.subTest(depth=depth):
                prepared, notices = alexandria_alignment.get_epub_navigation_import_bytes(page, 'nav.xhtml')
                self.assertEqual(depth == 9, prepared == page)
                self.assertEqual(['ambiguous_navigation_encoding'] if depth == 8 else [],
                                 [notice['reason'] for notice in notices])

    def test_deep_non_toc_nav_does_not_block_repairable_mixed_title(self):
        mixed = 'Café Noël été'.encode() + b' caf\xe9 &nbsp;'
        xhtml = b'<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">'
        cases = (
            ('epub', b'<div>' * 65 + b'<a href="one.xhtml">Start</a>' + b'</div>' * 65),
            ('epub', b'<a href="one.xhtml">' * 9 + b'Start' + b'</a>' * 9),
            ('ops', b'<div>' * 65 + b'<a href="one.xhtml">Start</a>' + b'</div>' * 65),
        )
        for prefix, landmarks_body in cases:
            with self.subTest(prefix=prefix, links=b'<a ' in landmarks_body[:20]):
                nav = (b'<?xml version="1.0" encoding="windows-1252"?>' + xhtml
                       + f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:{prefix}="http://www.idpf.org/2007/ops">'
                       f'<head><title>Book</title></head><body><nav {prefix}:type="toc"><h1>'.encode()
                       + mixed + b'</h1><ol><li><a href="one.xhtml">Morning</a></li>'
                       b'<li><a href="two.xhtml">River</a></li></ol></nav>'
                       + f'<nav {prefix}:type="landmarks">'.encode() + landmarks_body + b'</nav></body></html>')
                text, report = extract(navigation_epub(nav_body=nav))
                self.assertEqual('Morning\n\nStory begins.\n\nRiver\n\nStory ends.', text)
                self.assertEqual(['mixed_navigation_title'], [row['reason'] for row in report['rows']
                                                              if row['kind'] == 'encoding_warning'])
                self.assertNotIn('readaloud_warning', report)
                self.assertIn(b'>Navigation<', alexandria_alignment.get_epub_navigation_export_bytes(nav, 'nav.xhtml'))

    def test_nested_toc_navs_stay_linear_during_damaged_title_check(self):
        mixed = 'Café Noël été'.encode() + b' caf\xe9 &nbsp;'
        xhtml = b'<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">'
        nav = (b'<?xml version="1.0" encoding="windows-1252"?>' + xhtml
               + b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body>'
               + b'<nav epub:type="toc">' * 50 + b'<h1>' + mixed
               + b'</h1><ol><li><a href="one.xhtml">Morning</a></li></ol>' + b'<i/>' * 5000
               + b'</nav>' * 50 + b'</body></html>')
        with patch.object(nanahoshi_epub_navigation_text, '_check_navigation_text_limits',
                          wraps=nanahoshi_epub_navigation_text._check_navigation_text_limits) as check:
            self.assertTrue(nanahoshi_epub_navigation_text._is_damaged_navigation_bounded(nav))
        check.assert_called_once()
        self.assertEqual(5000, len(check.call_args.args[0].findall('.//i')))

    def test_oversized_damaged_link_without_nav_skips_label_recovery(self):
        mixed = 'Café Noël été'.encode() + b' caf\xe9 '
        nav = (b'<?xml version="1.0" encoding="windows-1252"?>'
               b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
               b'<body><a href="one.xhtml">' + b'<v:em>' * 65 + mixed + b'</v:em>' * 65 + b'</a></body></html>')
        with patch.object(nanahoshi_epub_navigation_text, 'get_epub_mixed_navigation_labels',
                          side_effect=AssertionError('oversized page without nav reached label recovery')):
            text, report = extract(navigation_epub(nav_body=nav))
            self.assertEqual(UNLABELLED_CHAPTERS, text)
            self.assertFalse([row for row in report['rows'] if row['kind'] == 'encoding_warning'])
            self.assertEqual(nav, alexandria_alignment.get_epub_navigation_export_bytes(nav, 'nav.xhtml'))

    def test_post_repair_recheck_rejects_remaining_fault_or_entity_expansion(self):
        mixed = 'Café Noël été'.encode() + b' caf\xe9 '
        xhtml = b'<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">'
        # Repaired title leaves an unbound prefix in a clean link.
        surviving_fault = (b'<?xml version="1.0" encoding="windows-1252"?>' + xhtml
                           + b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                           b'<body><nav epub:type="toc"><h1>' + mixed + b'&nbsp;</h1>'
                           b'<ol><li><a href="one.xhtml"><v:b>Morning</v:b></a></li></ol></nav></body></html>')
        text, report = extract(navigation_epub(nav_body=surviving_fault))
        self.assertEqual(UNLABELLED_CHAPTERS, text)
        self.assertFalse([row for row in report['rows'] if row['kind'] == 'encoding_warning'])
        self.assertEqual(surviving_fault,
                         alexandria_alignment.get_epub_navigation_export_bytes(surviving_fault, 'nav.xhtml'))
        # Repaired title leaves an internal entity that expands past the depth limit.
        entity_deep = (b'<?xml version="1.0" encoding="windows-1252"?>'
                       b'<!DOCTYPE html [ <!ENTITY deep "' + b'<em>' * 65 + b'x' + b'</em>' * 65 + b'"> ]>'
                       b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                       b'<body><nav epub:type="toc"><h1>' + mixed + b'&nbsp;</h1>'
                       b'<ol><li><a href="one.xhtml">&deep;</a></li></ol></nav></body></html>')
        text, report = extract(navigation_epub(nav_body=entity_deep))
        self.assertEqual(UNLABELLED_CHAPTERS, text)
        self.assertFalse([row for row in report['rows'] if row['kind'] == 'encoding_warning'])

    def test_multibyte_cdata_misparse_does_not_block_valid_utf8_navigation(self):
        aside = '<aside>' + '<div>' * 65 + '<p>Edition note.</p>' + '</div>' * 65 + '</aside>'
        # UTF-8 丁 (E4 B8 81) before ]]> pairs 0x81 0x5D under GBK, hiding <nav>.
        nav = ('<?xml version="1.0" encoding="GBK"?>'
               '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
               f'<body>{aside}<p><![CDATA[丁]]></p>'
               '<nav epub:type="toc"><ol><li><a href="one.xhtml">第一章</a></li>'
               '<li><a href="two.xhtml">第二章</a></li></ol></nav>'
               '<p><![CDATA[ok]]></p></body></html>').encode('utf-8')
        # The lossy reading might even select a second, oversized list.
        extra = b'<nav epub:type="toc">' + b'<i>' * 65 + b'</i>' * 65 + b'</nav>'
        for page in (nav, nav.replace(b'</body>', extra + b'</body>')):
            with self.subTest(second_list=page != nav):
                text, report = extract(navigation_epub(nav_body=page))
                self.assertEqual('第一章\n\nStory begins.\n\n第二章\n\nStory ends.', text)
                self.assertEqual([('nav.xhtml', 'selected_epub3_navigation')], navigation_sources(report))
                warnings = [row['reason'] for row in report['rows'] if row['kind'] == 'encoding_warning']
                self.assertEqual(['recovered_utf8'], warnings)
                self.assertNotIn('readaloud_warning', report)
        # Reverse: GBK CDATA hiding an oversized UTF-8 <nav> still hits the limit.
        oversized = ('<?xml version="1.0" encoding="GBK"?>'
                     '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                     '<body><p><![CDATA[丁]]></p><nav epub:type="toc"><ol><li><a href="one.xhtml">'
                     + '<em>' * 65 + '第一章' + '</em>' * 65 + '</a></li></ol></nav>'
                     '<p><![CDATA[ok]]></p></body></html>').encode('utf-8')
        text, report = extract(navigation_epub(nav_body=oversized))
        self.assertEqual(UNLABELLED_CHAPTERS, text)
        self.assertIn(('nav.xhtml', 'missing_or_malformed_navigation'), navigation_sources(report))
        self.assertFalse([row for row in report['rows'] if row['kind'] == 'encoding_warning'])
        self.assertIn('text collection limits', report['readaloud_warning'])

    def test_two_strict_readings_check_the_visible_toc_even_if_gbk_hides_it_in_cdata(self):
        # GBK can decode this entire UTF-8 file without replacement. Its
        # reading hides the TOC inside CDATA and sees only the outer layout.
        title = '尴尬' * 5
        for codec in ('GBK', 'GB18030'):
            for deep_list in (True, False):
                with self.subTest(codec=codec, deep_list=deep_list):
                    label = '<em>' * 65 + title + '</em>' * 65 if deep_list else title
                    aside = '' if deep_list else '<div>' * 65 + 'Note' + '</div>' * 65
                    nav = (f'<?xml version="1.0" encoding="{codec}"?>'
                           '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:e="http://www.idpf.org/2007/ops">'
                           f'<body><aside>{aside}</aside><p><![CDATA[七]]></p>'
                           f'<nav e:type="toc"><a href="one.xhtml">{label}</a><a href="two.xhtml">River</a></nav>'
                           '<p><![CDATA[ok]]></p></body></html>').encode()
                    self.assertIn('<nav ', ET.fromstring(nav.decode(codec)).find('.//{*}p').text)
                    text, report = extract(navigation_epub(nav_body=nav))
                    if deep_list:
                        self.assertEqual(UNLABELLED_CHAPTERS, text)
                        self.assertIn('text collection limits', report['readaloud_warning'])
                    else:
                        self.assertEqual(title + '\n\nStory begins.\n\nRiver\n\nStory ends.', text)
                        self.assertNotIn('readaloud_warning', report)

    def test_sidebar_outside_the_toc_keeps_both_chapter_titles(self):
        sidebar = '<aside>' + '<div>' * 65 + '<p>About this edition.</p>' + '</div>' * 65 + '</aside>'
        toc = ('<nav epub:type="toc"><ol><li><a href="one.xhtml">A Cold Morning</a>'
               '<ol><li><a href="two.xhtml">The <em>Bridge</em></a></li></ol></li></ol></nav>')
        for layout in ('', sidebar):
            with self.subTest(sidebar=bool(layout)):
                page = ('<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                        f'<head><title>Contents</title></head><body>{layout}{toc}</body></html>')
                raw = navigation_epub(nav_body=page)
                text, report = extract(raw)
                self.assertEqual(CHAPTERS, text)
                self.assertEqual([('nav.xhtml', 'selected_epub3_navigation')], navigation_sources(report))
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    entries, _ = _get_epub3_toc_entries(
                        archive, {'nav': {'path': 'nav.xhtml', 'properties': 'nav'}})
                self.assertEqual([('one.xhtml', None, 'A Cold Morning'),
                                  ('two.xhtml', None, 'The Bridge')], entries)

    def test_overlapping_legacy_labels_keep_original_bytes_without_claiming_utf8_recovery(self):
        links = b'<a href="one.xhtml">' * 9 + 'Café'.encode() + b'</a>' * 9
        page = (b'<?xml version="1.0" encoding="windows-1252"?>'
                b'<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">' + links + b'</nav>')
        self.assertEqual((page, []), alexandria_alignment.get_epub_navigation_import_bytes(page, 'nav.xhtml'))
        text, report = extract(navigation_epub(nav_body=page, include_ncx=True))
        self.assertEqual(CHAPTERS, text)
        self.assertEqual(('toc.ncx', 'selected_epub2_navigation'), navigation_sources(report)[-1])
        self.assertFalse([row for row in report['rows'] if row['kind'] == 'encoding_warning'])

    def test_nested_links_do_not_stall_import(self):
        depth = 2048
        links = '<a href="one.xhtml">aaaaaaaaaaaaaaaaaaaa' * depth + '</a>' * depth
        nav = '<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">' + links + '</nav>'
        raw = navigation_epub(nav_body=nav)
        start = time.perf_counter()
        text, report = extract(raw)
        self.assertLess(time.perf_counter() - start, 1.0)
        self.assertEqual(UNLABELLED_CHAPTERS, text)
        self.assertIn(('nav.xhtml', 'missing_or_malformed_navigation'), navigation_sources(report))

    def test_deep_inline_markup_uses_ncx_without_partial_nav_callbacks(self):
        nav = ('<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">'
               '<a href="one.xhtml">Discard me</a><a href="two.xhtml">'
               + '<span>' * 1000 + 'Too deep' + '</span>' * 1000 + '</a></nav>')
        raw = navigation_epub(nav_body=nav, include_ncx=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries, _ = _get_epub3_toc_entries(
                archive, {'nav': {'path': 'nav.xhtml', 'properties': 'nav'}},
                on_toc=self.fail, on_link=lambda *_: self.fail('partial link'))
        self.assertIsNone(entries)
        text, report = extract(raw)
        self.assertEqual(CHAPTERS, text)
        self.assertEqual(('toc.ncx', 'selected_epub2_navigation'), navigation_sources(report)[-1])

    def test_eight_list_levels_keep_titles_inline_text_and_visible_tails(self):
        nav = ('<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">'
               '<ol><li><a href="one.xhtml">Part <em>One</em></a>'
               + '<ol><li><span>Group</span>' * 6
               + '<ol><li><a href="two.xhtml"><span>Section <em>Two</em></span>'
               '<span aria-hidden="true">omit</span> ends</a>' + '</li></ol>' * 8 + '</nav>')
        raw = navigation_epub(nav_body=nav, include_ncx=True)
        text, report = extract(raw)
        self.assertEqual('Part One\n\nStory begins.\n\nSection Two ends\n\nStory ends.', text)
        self.assertEqual([('nav.xhtml', 'selected_epub3_navigation')], navigation_sources(report))

    def test_ncx_sublists_keep_own_labels_but_overlapping_labels_are_bounded(self):
        raw = navigation_epub(nav_properties=None, nav_in_spine=False, include_ncx=True)
        one = '<navPoint><navLabel><text>Part <em>One</em></text></navLabel><content src="one.xhtml"/>'
        two = '<navPoint><navLabel><text>Two</text></navLabel><content src="two.xhtml"/></navPoint>'
        ncx = '<ncx><navMap>' + one + two + '</navPoint></navMap></ncx>'
        text, _ = extract(_put_member(raw, 'toc.ncx', ncx))
        self.assertEqual('Part One\n\nStory begins.\n\nTwo\n\nStory ends.', text)
        nested = ('<navPoint><navLabel><text>' * 9 + 'Discard'
                  + '</text></navLabel><content src="one.xhtml"/></navPoint>' * 9)
        text, report = extract(_put_member(raw, 'toc.ncx', ncx.replace(two, nested)))
        self.assertEqual(UNLABELLED_CHAPTERS, text)
        self.assertIn(('toc.ncx', 'missing_or_malformed_navigation'), navigation_sources(report))


class ShiftJisNavigationTests(unittest.TestCase):
    """#2451: a valid Shift_JIS nav supplies its labels like the UTF-8 nav."""

    def test_a_shift_jis_navigation_document_supplies_its_chapter_labels(self):
        for nav_in_spine in (True, False):
            for include_ncx in (False, True):
                for encoding in ('shift_jis', 'utf-8'):
                    with self.subTest(encoding=encoding, nav_in_spine=nav_in_spine,
                                      include_ncx=include_ncx):
                        text, report = extract(navigation_epub(
                            nav_body=japanese_nav(encoding), nav_in_spine=nav_in_spine,
                            include_ncx=include_ncx))
                        self.assertEqual(JAPANESE_CHAPTERS, text)
                        # The nav is preferred to an adjacent NCX, which is
                        # never consulted once the nav supplies entries.
                        self.assertEqual([('nav.xhtml', 'selected_epub3_navigation')],
                                         navigation_sources(report))
                        spine = [row['reason'] for row in report['rows']
                                 if row['kind'] == 'spine']
                        expected = ['included', 'included']
                        if nav_in_spine:
                            expected.insert(0, 'navigation_document')
                        self.assertEqual(expected, spine)

    def test_shift_jis_targets_and_fragments_resolve_like_utf8(self):
        entries = {}
        for encoding in ('shift_jis', 'utf-8'):
            raw = navigation_epub(nav_body=japanese_nav(
                encoding, first_href='sub/../one.xhtml#part%201'))
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                manifest = {'nav': {'path': 'nav.xhtml', 'properties': 'nav'}}
                entries[encoding], decisions = _get_epub3_toc_entries(
                    archive, manifest)
            self.assertEqual([('nav.xhtml', 'selected_epub3_navigation')], decisions)
        self.assertEqual([('one.xhtml', 'part 1', '第一章'), ('two.xhtml', None, '第二章')],
                         entries['shift_jis'])
        self.assertEqual(entries['utf-8'], entries['shift_jis'])

    def test_optional_fragment_selects_only_its_own_anchor_in_import_and_export(self):
        def clock(ms):
            return f'00:00:{ms // 1000:02d}.{ms % 1000:03d}'

        bodies = ['Story begins.', 'Snow falls.', 'Story ends.']
        # Replacement decoding, decoding as Shift_JIS, and dropping the
        # fragment would each find a real (but wrong) position in this book.
        one = ('<html xmlns="http://www.w3.org/1999/xhtml"><body>'
               '<p><span id="�"><span id="��">Story begins.</span></span></p>\n\n'
               '<p><span id="雪">Snow falls.</span></p></body></html>')
        two = ('<html xmlns="http://www.w3.org/1999/xhtml"><body>'
               '<p><span id="月">Story ends.</span></p></body></html>')
        for encoding in ('utf-8', 'shift_jis'):
            for suffix, title_index in (('', 0), ('#%EF%BF%BD', 0), ('#%E9%9B%AA', 1),
                                        ('#%FF', None), ('#%90%E1', None)):
                with self.subTest(encoding=encoding, suffix=suffix):
                    raw = navigation_epub(nav_body=japanese_nav(
                        encoding, first_href='one.xhtml' + suffix, second_href='two.xhtml#%E6%9C%88'))
                    raw = _put_member(_put_member(raw, 'one.xhtml', one), 'two.xhtml', two)
                    expected = [*bodies[:2], '第二章', bodies[2]]
                    if title_index is not None:
                        expected.insert(title_index, '第一章')
                    text, _ = extract(raw)
                    self.assertEqual(expected, text.split('\n\n'))
                    for qwen in (False, True):
                        for rows in (bodies, text.split('\n\n')):
                            output, report = _build(raw, rows, qwen=qwen)
                            # Both links remain in the retained navigation document.
                            self.assertEqual(2, report['toc_entries'])
                            clips = []
                            for name in ('one', 'two'):
                                chapter_clips, _ = _clips(output, name + '.smil', name + '.xhtml')
                                clips.extend(chapter_clips)
                            # Each body has 0.500 s of tokens in a 0.550 s chunk.
                            # A standalone spoken title shifts later bodies by 0.400 s.
                            starts = {None: (0, 650, 1700), 0: (400, 1050, 2100),
                                      1: (0, 1050, 2100)}
                            start_ms = (0, 650, 1300) if rows == bodies else starts[title_index]
                            self.assertEqual(
                                [(body, clock(ms), clock(ms + (500 if qwen else 550)))
                                 for body, ms in zip(bodies, start_ms)],
                                [clip[1:] for clip in clips])
                        if title_index is None:
                            with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization'):
                                _build(raw, ['第一章', *expected], qwen=qwen)

    def test_retained_navigation_recovers_path_independently_of_optional_anchor(self):
        for encoding in ('utf-8', 'shift_jis'):
            for declared in ('one.xhtml', 'ONE.xhtml'):
                for suffix, use_title in (('#%ff', False), ('#%ff%2500', False),
                                          ('#%E6%9C%88', True), ('', True)):
                    with self.subTest(encoding=encoding, declared=declared, suffix=suffix):
                        raw = navigation_epub(nav_body=japanese_nav(
                            encoding, first_href=declared + suffix))
                        with zipfile.ZipFile(io.BytesIO(raw)) as source:
                            opf = source.read('book.opf').replace(b'one.xhtml', declared.encode())
                            one = source.read('one.xhtml').replace(b'<p>', '<p id="月">'.encode())
                        raw = _put_member(_put_member(raw, 'book.opf', opf), 'one.xhtml', one)
                        text, _ = extract(raw)
                        rows = ['Story begins.', '第二章', 'Story ends.']
                        if use_title:
                            rows.insert(0, '第一章')
                        self.assertEqual(rows, text.split('\n\n'))
                        for qwen in (False, True):
                            built, _ = _build(raw, rows, qwen=qwen)
                            with zipfile.ZipFile(io.BytesIO(built)) as archive:
                                nav = ET.fromstring(archive.read('nav.xhtml'))
                                links = [(a.get('href'), a.text) for a in nav.iter(
                                    '{http://www.w3.org/1999/xhtml}a')]
                            self.assertEqual([('one.xhtml' + suffix, '第一章'),
                                              ('two.xhtml', '第二章')], links)
                            clips, _ = _clips(built, 'two.smil', 'two.xhtml')
                            start, end = ('01.450', '01.950' if qwen else '02.000') if use_title else (
                                '01.050', '01.550' if qwen else '01.600')
                            self.assertEqual([('Story ends.', '00:00:' + start, '00:00:' + end)],
                                             [clip[1:] for clip in clips])

    def test_control_bytes_refuse_even_when_another_fragment_byte_is_undecodable(self):
        for encoding in ('utf-8', 'shift_jis'):
            for fragment in ('%00', '%ff%00', '%09%ff', '%ff%1f', '%7f%ff',
                             '%ff&#9;', '&#10;%ff', '%ff&#13;'):
                with self.subTest(encoding=encoding, fragment=fragment):
                    raw = navigation_epub(nav_body=japanese_nav(
                        encoding, first_href='one.xhtml#' + fragment))
                    with self.assertRaisesRegex(ValueError, 'Invalid URI in nav href'):
                        _build(raw, ['Story begins.', 'Story ends.'])

    def test_undecodable_anchors_do_not_switch_the_selected_navigation_source(self):
        for encoding in ('utf-8', 'shift_jis'):
            raw = navigation_epub(nav_body=japanese_nav(
                encoding, first_href='one.xhtml#%FF', second_href='two.xhtml#%90%E1'),
                include_ncx=True)
            text, report = extract(raw)
            with self.subTest(encoding=encoding):
                self.assertEqual(UNLABELLED_CHAPTERS, text)
                self.assertEqual([('nav.xhtml', 'selected_epub3_navigation')],
                                 navigation_sources(report))
                for qwen in (False, True):
                    _build(raw, text.split('\n\n'), qwen=qwen)

    def test_undecodable_shift_jis_navigation_is_malformed_not_repaired(self):
        # 0xA0 is unassigned in Shift_JIS and 0x81 0x20 is a lead byte with an
        # invalid trail. The decode is strict: no U+FFFD label reaches the
        # script, and the book falls back to the NCX, then to the body.
        for invalid in (b'\xa0', b'\x81\x20'):
            nav_body = japanese_nav('shift_jis').replace(
                '第一章'.encode('shift_jis'), invalid)
            for nav_in_spine in (True, False):
                with self.subTest(invalid=invalid, nav_in_spine=nav_in_spine):
                    text, report = extract(navigation_epub(
                        nav_body=nav_body, nav_in_spine=nav_in_spine))
                    self.assertEqual(UNLABELLED_CHAPTERS, text)
                    self.assertNotIn('�', text)
                    self.assertEqual([('nav.xhtml', 'missing_or_malformed_navigation'),
                                      (None, 'epub3_unavailable_or_empty_try_epub2'),
                                      (None, 'no_epub2_navigation')],
                                     navigation_sources(report))
            with self.subTest(invalid=invalid, include_ncx=True):
                text, report = extract(navigation_epub(nav_body=nav_body, include_ncx=True))
                self.assertEqual(CHAPTERS, text)
                self.assertEqual([('nav.xhtml', 'missing_or_malformed_navigation'),
                                  (None, 'epub3_unavailable_or_empty_try_epub2'),
                                  ('toc.ncx', 'selected_epub2_navigation')],
                                 navigation_sources(report))

    def test_a_private_use_label_is_malformed_under_every_japanese_label(self):
        # #2707 review 2 M1: Python's cp932 reads the user-defined pairs
        # 0xF040-0xF9FC as U+E000-U+E757 and 0xA0 as U+F8F0. A label made of
        # one became a chapter heading of a private-use character, which the
        # speech text then drops. Every Japanese label refuses it, as main
        # refused it under shift_jis, and the book falls back to the body.
        for label in ('Shift_JIS', 'x-sjis', 'windows-31j', 'cp932', 'MS932'):
            for invalid in (b'\xf0\x40', b'\xf5\x9e', b'\xf9\xfc', b'\xa0'):
                nav_body = japanese_nav('cp932', declaration=(
                    f'<?xml version="1.0" encoding="{label}"?>')).replace(
                        '第一章'.encode('cp932'), invalid)
                for nav_in_spine in (True, False):
                    with self.subTest(label=label, invalid=invalid,
                                      nav_in_spine=nav_in_spine):
                        text, report = extract(navigation_epub(
                            nav_body=nav_body, nav_in_spine=nav_in_spine))
                        self.assertEqual(UNLABELLED_CHAPTERS, text)
                        self.assertEqual(
                            [('nav.xhtml', 'missing_or_malformed_navigation'),
                             (None, 'epub3_unavailable_or_empty_try_epub2'),
                             (None, 'no_epub2_navigation')],
                            navigation_sources(report))
        # The same nav with its labels intact is selected under every label.
        for label in ('Shift_JIS', 'x-sjis', 'windows-31j', 'cp932', 'MS932'):
            with self.subTest(label=label, invalid=None):
                text, report = extract(navigation_epub(nav_body=japanese_nav(
                    'cp932', declaration=f'<?xml version="1.0" encoding="{label}"?>')))
                self.assertIn('第一章', text)
                self.assertEqual(('nav.xhtml', 'selected_epub3_navigation'),
                                 navigation_sources(report)[0])

    def test_a_shift_jis_declaration_keeps_the_shared_refusals(self):
        declaration = '<?xml version="1.0" encoding="shift_jis"?>'
        valid = japanese_nav('shift_jis')
        cases = {
            # A U+0000 is illegal XML whatever the codec.
            'embedded_nul': valid.replace('第二章'.encode('shift_jis'), b'\x00'),
            # UTF-32 markup is refused before any declaration is read.
            'utf_32': japanese_nav('utf-32', declaration=declaration),
            # A declaration after a comment is malformed, not a codec to honour.
            'misplaced': japanese_nav('shift_jis', declaration='<!-- c -->' + declaration),
            # A declaration still open at the read limit is malformed.
            'unterminated': japanese_nav('shift_jis', declaration=(
                '<?xml version="1.0" encoding="shift_jis"'
                + ' ' * (EPUB_XML_DECL_MAX_BYTES + 1) + '?>')),
            # A UTF-16 codec over Shift_JIS bytes conflicts with the bytes.
            'utf_16_declared': valid.replace(b'encoding="shift_jis"',
                                             b'encoding="utf-16-le"'),
        }
        for name, nav_body in cases.items():
            for nav_in_spine in (True, False):
                with self.subTest(case=name, nav_in_spine=nav_in_spine):
                    text, report = extract(navigation_epub(
                        nav_body=nav_body, nav_in_spine=nav_in_spine))
                    self.assertEqual(UNLABELLED_CHAPTERS, text)
                    self.assertIn(('nav.xhtml', 'missing_or_malformed_navigation'),
                                  navigation_sources(report))

    def test_readaloud_aligns_the_labels_a_shift_jis_nav_inserts(self):
        # Read-aloud reads the same nav for optional titles, so a script that
        # now speaks the Shift_JIS labels still synchronises; a script
        # imported before #2451, without them, keeps aligning too.
        def script_entries(paragraphs):
            return [{'index': index, 'prepared_text': text,
                     'start_frame': index * 12240, 'end_frame': index * 12240 + 12000,
                     'sample_rate': 24000}
                    for index, text in enumerate(paragraphs)]

        for nav_in_spine in (True, False):
            raw = navigation_epub(nav_body=japanese_nav('shift_jis'),
                                  nav_in_spine=nav_in_spine)
            text, _report = extract(raw)
            for name, paragraphs in (('labelled', text.split('\n\n')),
                                     ('unlabelled', UNLABELLED_CHAPTERS.split('\n\n'))):
                with self.subTest(script=name, nav_in_spine=nav_in_spine):
                    built, report = build_epub_readaloud(
                        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
                        audio_filename='audiobook.mp3',
                        script_entries=script_entries(paragraphs))
                    self.assertEqual(2, report['spine_documents'])
                    self.assertEqual(2, report['toc_entries'])
                    self.assertEqual(2, validate_epub_readaloud(built)['smil_files'])


class ShiftJisNavigationUploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_an_uploaded_shift_jis_navigation_book_keeps_its_labels(self):
        for encoding in ('shift_jis', 'utf-8'):
            with self.subTest(encoding=encoding):
                async with upload_client() as client:
                    response = await client.post(
                        '/api/upload', params={'select_active': 'false'},
                        files={'file': ('book.epub',
                                        navigation_epub(nav_body=japanese_nav(encoding)),
                                        'application/epub+zip')})
                    self.assertEqual(200, response.status_code, response.text)
                    stored = Path(script.UPLOADS_DIR) / response.json()['stored_filename']
                    self.assertEqual(JAPANESE_CHAPTERS, stored.read_text(encoding='utf-8'))


class NavigationOnlyImportTests(unittest.IsolatedAsyncioTestCase):
    async def post(self, client, raw):
        return await client.post('/api/upload', params={'select_active': 'false'},
                                 files={'file': ('book.epub', raw, 'application/epub+zip')})

    async def test_corrupt_bzip2_is_a_bad_upload_but_storage_errors_are_retryable(self):
        from tests.test_qwen_final_epub_repairs import _with_compression_method
        raw = _with_compression_method(navigation_epub(), 'one.xhtml', zipfile.ZIP_BZIP2)
        async with upload_client() as client:
            response = await self.post(client, raw)
            self.assertEqual(400, response.status_code, response.text)
            if zipfile.bz2:
                self.assertEqual('error.upload.epub_corrupt', response.json()['message_key'])
                self.assertIn('corrupt', response.json()['detail'])
            read = zipfile.ZipExtFile.read

            def fail_on_chapter(stream, size=-1):
                if stream.name == 'one.xhtml':
                    raise OSError(5, 'I/O error')
                return read(stream, size)

            with patch.object(zipfile.ZipExtFile, 'read', fail_on_chapter):
                response = await self.post(client, raw if zipfile.bz2 else navigation_epub())
            self.assertEqual(503, response.status_code, response.text)
            self.assertIn('temporarily unavailable', response.json()['detail'])
            self.assertEqual([], list(Path(script.UPLOADS_DIR).iterdir()))

    async def test_every_corrupt_archive_gets_the_same_keyed_refusal(self):
        # #2684: the corrupt-archive class has one answer, whichever layer
        # (ZIP structure, DEFLATE, LZMA or BZIP2 stream) found the damage.
        from tests.test_qwen_final_epub_repairs import _corrupt_lzma_metadata_member

        def deflated_member(damage):
            output = io.BytesIO()
            with zipfile.ZipFile(io.BytesIO(navigation_epub())) as source, \
                    zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
                for info in source.infolist():
                    archive.writestr(info.filename, source.read(info))
            raw = bytearray(output.getvalue())
            with zipfile.ZipFile(io.BytesIO(bytes(raw))) as archive:
                info = archive.getinfo('one.xhtml')
            name_len, extra_len = (int.from_bytes(raw[info.header_offset + 26 + n:
                                                      info.header_offset + 28 + n], 'little')
                                   for n in (0, 2))
            start = info.header_offset + 30 + name_len + extra_len
            damage(raw, start, info.compress_size)
            return bytes(raw)

        def zero(raw, start, size):
            raw[start:start + size] = b'\x00' * size

        def flip_first(raw, start, size):
            raw[start] ^= 0xFF

        whole = navigation_epub()
        cases = {'deflate zeroed': deflated_member(zero),
                 'deflate flipped': deflated_member(flip_first),
                 'truncated': whole[:len(whole) // 2],
                 'not a zip': b'not a zip',
                 'empty': b''}
        if zipfile.lzma:
            cases['lzma zeroed'] = _corrupt_lzma_metadata_member(whole, 'one.xhtml')
        async with upload_client() as client:
            for name, raw in cases.items():
                with self.subTest(damage=name):
                    response = await self.post(client, raw)
                    self.assertEqual(400, response.status_code, response.text)
                    self.assertEqual('error.upload.epub_corrupt',
                                     response.json().get('message_key'))
                    self.assertEqual([], list(Path(script.UPLOADS_DIR).iterdir()))

    async def test_invalid_opf_character_reference_has_a_keyed_refusal(self):
        async with upload_client() as client:
            response = await self.post(client, navigation_epub(nav_properties='scripted&#12;nav'))
        self.assertEqual(400, response.status_code)
        self.assertEqual('error.upload.epub_corrupt', response.json().get('message_key'))

    async def test_a_navigation_only_book_names_the_skipped_navigation_document(self):
        for options in ({'chapter_in_spine': False},
                        {'chapter_in_spine': False, 'cover': True}):
            with self.subTest(options=options):
                async with upload_client() as client:
                    response = await self.post(client, navigation_epub(**options))
                self.assertEqual(400, response.status_code, response.text)
                body = response.json()
                self.assertEqual('error.upload.epub_navigation_only', body['message_key'])
                self.assertIn('navigation document', body['detail'])
                self.assertIn('contents page', body['detail'])

    async def test_a_navigation_only_refusal_uses_the_single_extraction_pass(self):
        # The refusal must come from the classification the extractor already
        # made, not from a second extraction of the same bytes.
        async with upload_client() as client:
            with patch_family(SCRIPT_ROUTER_FAMILY, 'extract_epub_text',
                              wraps=script.extract_epub_text) as extractor:
                response = await self.post(client, navigation_epub(chapter_in_spine=False))
        self.assertEqual(400, response.status_code, response.text)
        self.assertEqual('error.upload.epub_navigation_only',
                         response.json()['message_key'])
        self.assertEqual(1, extractor.call_count)

    async def test_a_navigation_document_missing_from_the_archive_is_not_a_spine_refusal(self):
        # The nav member was never in the archive. It is advisory, so this is
        # not a missing-spine refusal; with no other text document the book
        # reaches main's generic empty refusal, not the navigation-only
        # message (nothing was actually skipped).
        async with upload_client() as client:
            response = await self.post(client, navigation_epub(
                chapter_in_spine=False, omit_nav_member=True))
        self.assertEqual(400, response.status_code, response.text)
        body = response.json()
        self.assertEqual('error.upload.epub_empty', body['message_key'])
        self.assertNotIn('Missing EPUB spine resource', body['detail'])
        self.assertNotEqual('error.upload.epub_navigation_only', body.get('message_key'))

    async def test_a_book_with_a_non_navigation_text_document_keeps_the_generic_refusal(self):
        # Two declared chapters whose bodies and anchors are empty: nothing is
        # spoken, but the book is not navigation-only, so the generic refusal
        # stands. This is the over-claim guard for the navigation-only message.
        nav_body = ('<html xmlns="http://www.w3.org/1999/xhtml" '
                    'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    '<nav epub:type="toc"><a href="one.xhtml#missing">A Cold Morning</a>'
                    '<a href="two.xhtml#missing">The Bridge</a>'
                    '</nav></body></html>')
        async with upload_client() as client:
            response = await self.post(client, navigation_epub(
                empty_body=True, nav_body=nav_body))
        self.assertEqual(400, response.status_code, response.text)
        body = response.json()
        self.assertEqual('error.upload.epub_empty', body['message_key'])
        self.assertEqual('No readable text content found in EPUB.', body['detail'])


if __name__ == '__main__':
    unittest.main()
