import io
import random
import stat
import time
import unittest
from unittest.mock import patch
import warnings
import xml.etree.ElementTree as ET
import zipfile

import alexandria_alignment
import archive_utils
import nanahoshi_epub_navigation_text
import epub_package
from epub_package import (EpubAmbiguousResourceError, EpubNavigationEvidence,
                          EpubResourceResolver, MAX_EPUB_XML_MEMBER_BYTES,
                          MAX_PACKAGE_XML_BYTES, _get_epub2_toc_entries,
                          _get_epub3_toc_entries, get_epub_package,
                          get_epub_toc_entries, is_html_document,
                          is_ncx_document, preflight_retained_members)


class EpubPackageTests(unittest.TestCase):
    def archive(self, package='<package/>', *, path='book.opf', roots=None,
                container=None, duplicate=None):
        if container is None:
            roots = roots if roots is not None else [path]
            container = ('<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                         '<rootfiles>' + ''.join(f'<rootfile full-path="{name}"/>' for name in roots)
                         + '</rootfiles></container>')
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, 'w') as archive:
            archive.writestr('META-INF/container.xml', container)
            archive.writestr(path, package)
            if duplicate is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', UserWarning)
                    archive.writestr(path, duplicate)
        return zipfile.ZipFile(io.BytesIO(raw.getvalue()))

    def test_package_preserves_epub2_and_epub3_namespaces(self):
        for namespace in ('', ' xmlns="http://www.idpf.org/2007/opf"'):
            with self.subTest(namespace=namespace), self.archive(
                    f'<package{namespace}><metadata><title>Fixture title</title></metadata></package>') as archive:
                path, package = get_epub_package(archive, max_xml_bytes=4096, require_unique=True)
                self.assertEqual('book.opf', path)
                self.assertEqual('Fixture title', next(iter(next(iter(package)))).text)

    def test_only_known_sigil_fragment_is_repaired(self):
        with self.archive('<package><meta property="identifier" refines">"#pub-i">Fixture</meta></package>') as archive:
            self.assertEqual('Fixture', get_epub_package(archive)[1][0].text)
            self.assertTrue(get_epub_package(archive, include_details=True)[2]['narrow_refines_repair_applied'])
        with self.archive('<package><meta broken">Fixture</meta></package>') as archive:
            with self.assertRaises(ET.ParseError):
                get_epub_package(archive)

    def test_text_extraction_first_root_is_preserved_but_review_refuses_ambiguity(self):
        with self.archive(roots=['book.opf', 'alternative.opf']) as archive:
            self.assertEqual('book.opf', get_epub_package(archive)[0])
            self.assertEqual({'rootfile_count': 2, 'selected_rootfile_index': 0,
                              'narrow_refines_repair_applied': False},
                             get_epub_package(archive, include_details=True)[2])
            with self.assertRaisesRegex(ValueError, 'ambiguous publication'):
                get_epub_package(archive, max_xml_bytes=4096, require_unique=True)

    def test_an_unknown_declared_encoding_is_a_value_error(self):
        # #2375: ET.fromstring raises LookupError (not ET.ParseError) for an
        # unknown declared encoding, escaping both parse sites.
        container = ('<?xml version="1.0" encoding="bogus"?>'
                     '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                     '<rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
        with self.archive(container=container) as archive:
            with self.assertRaisesRegex(ValueError, 'unknown encoding'):
                get_epub_package(archive)
        with self.archive('<?xml version="1.0" encoding="bogus"?><package/>') as archive:
            with self.assertRaisesRegex(ValueError, 'unknown encoding'):
                get_epub_package(archive)

    def test_a_multibyte_declared_encoding_is_a_value_error(self):
        # E2: expat refuses a declaration it cannot stream with
        # ValueError('multi-byte encodings are not supported'), not
        # LookupError. Both parse sites must map it to the documented refusal.
        for codec in ('shift_jis', 'utf-16-le', 'utf-16-be', 'utf-32-le'):
            declaration = f'<?xml version="1.0" encoding="{codec}"?>'
            container = (declaration +
                         '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                         '<rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
            with self.subTest(site='container', codec=codec), \
                    self.archive(container=container) as archive:
                with self.assertRaisesRegex(ValueError, 'unknown encoding'):
                    get_epub_package(archive)
            with self.subTest(site='opf', codec=codec), \
                    self.archive(declaration + '<package/>') as archive:
                with self.assertRaisesRegex(ValueError, 'unknown encoding'):
                    get_epub_package(archive)

    def test_unusable_python_codec_declarations_are_value_errors(self):
        # #2370/#2375: Expat hands ``punycode``/``idna``/``undefined`` to
        # Python's codec, which raises UnicodeError (not LookupError or the
        # multi-byte ValueError). The shared unusable-codec decision refuses
        # the declaration before that raw codec text can escape.
        for codec in ('punycode', 'idna', 'undefined'):
            declaration = f'<?xml version="1.0" encoding="{codec}"?>'
            container = (declaration +
                         '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                         '<rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
            with self.subTest(site='container', codec=codec), \
                    self.archive(container=container) as archive:
                with self.assertRaisesRegex(ValueError, 'unknown encoding'):
                    get_epub_package(archive)
            with self.subTest(site='opf', codec=codec), \
                    self.archive(declaration + '<package/>') as archive:
                with self.assertRaisesRegex(ValueError, 'unknown encoding'):
                    get_epub_package(archive)

    def test_utf32_container_and_opf_are_refused_by_name(self):
        # L1 rev1: the package readers share the one UTF-32 decision, so a
        # UTF-32 container or OPF is named as UTF-32, not reported as a bare
        # Expat parse error (#2448).
        container = ('<container xmlns="urn:oasis:names:tc:opendocument:'
                     'xmlns:container"><rootfiles><rootfile full-path="book.opf"/>'
                     '</rootfiles></container>')
        with self.assertRaisesRegex(
                ValueError, r'UTF-32.*META-INF/container\.xml'), \
                self.archive(container=container.encode('utf-32')) as archive:
            get_epub_package(archive)
        with self.assertRaisesRegex(
                ValueError, r'UTF-32.*book\.opf'), \
                self.archive('<package/>'.encode('utf-32')) as archive:
            get_epub_package(archive)

    def test_a_stylesheet_pi_before_the_declaration_is_a_named_refusal(self):
        # #2452 N1 / review 3 N5: a real declaration after a PI is malformed
        # XML. Expat's XML_ERROR_XML_DECL is mapped to the named refusal, not a
        # bare ParseError; the PI's bogus encoding is not what decides it.
        self._assert_misplaced_declaration_refused('<?xml-stylesheet type="text/xsl" '
                                                   'href="s.xsl" encoding="idna"?>')

    def test_a_comment_before_the_declaration_is_a_named_refusal(self):
        # Review 3 N5: Expat code 17 also covers a declaration after a comment,
        # so the message must name the position, not an unknown encoding.
        self._assert_misplaced_declaration_refused('<!--lead-->')

    def test_a_doctype_before_the_declaration_is_a_named_refusal(self):
        # Review 3 N5: and after a DOCTYPE.
        self._assert_misplaced_declaration_refused('<!DOCTYPE html>')

    def _assert_misplaced_declaration_refused(self, leading):
        for declaration in ('<?xml version="1.0" encoding="utf-8"?>',
                            '<?xml version="1.0" encoding="idna"?>'):
            container = (leading + declaration +
                         '<container xmlns="urn:oasis:names:tc:opendocument:'
                         'xmlns:container"><rootfiles><rootfile '
                         'full-path="book.opf"/></rootfiles></container>')
            with self.subTest(site='container', leading=leading,
                              declaration=declaration), \
                    self.archive(container=container) as archive:
                with self.assertRaisesRegex(
                        ValueError,
                        'XML declaration is not at the start of the document'):
                    get_epub_package(archive)
            with self.subTest(site='opf', leading=leading,
                              declaration=declaration), \
                    self.archive(leading + declaration + '<package/>') as archive:
                with self.assertRaisesRegex(
                        ValueError,
                        'XML declaration is not at the start of the document'):
                    get_epub_package(archive)

    def test_a_stylesheet_pi_without_a_declaration_is_not_refused(self):
        # Guard the #2452 fix from overreach: a PI alone is not the XML
        # declaration, so its encoding pseudo-attribute cannot refuse a
        # well-formed package.
        pi = ('<?xml-stylesheet type="text/xsl" href="s.xsl" '
              'encoding="idna"?>')
        container = (pi + '<container xmlns="urn:oasis:names:tc:opendocument:'
                     'xmlns:container"><rootfiles><rootfile '
                     'full-path="book.opf"/></rootfiles></container>')
        with self.archive(container=container) as archive:
            self.assertEqual('book.opf', get_epub_package(archive)[0])

    def test_a_utf16_document_with_a_python_only_declaration_is_refused(self):
        # The declaration bytes are UTF-16, so only a prolog decoded with the
        # BOM/signature encoding can name the codec; the same shared decision
        # still refuses it before Expat hands it to Python (Rule 15).
        from epub_package import EpubXmlEncodingError, parse_epub_xml
        for codec in ('punycode', 'idna', 'undefined'):
            raw = (f'<?xml version="1.0" encoding="{codec}"?>'
                   '<package/>').encode('utf-16')
            with self.subTest(codec=codec), \
                    self.assertRaises(EpubXmlEncodingError):
                parse_epub_xml(raw)

    def test_padded_python_codec_declarations_are_value_errors(self):
        # Gate-2 B1: XML allows arbitrary whitespace before ``encoding=``, and
        # the old 256/512-byte prolog window could not see a declaration padded
        # past it, so punycode/idna/undefined escaped to Expat and Python. The
        # UTF-8 BOM overrides even a padded declaration. Without the BOM
        # the classifier must still find and refuse the unusable codec.
        for codec in ('punycode', 'idna', 'undefined'):
            for pad in (230, 1000, 10000):
                declaration = ('<?xml version="1.0"'.encode('ascii')
                               + b' ' * pad + f' encoding="{codec}"?>'.encode('ascii'))
                container = (declaration +
                             b'<container xmlns="urn:oasis:names:tc:opendocument:'
                             b'xmlns:container"><rootfiles><rootfile '
                             b'full-path="book.opf"/></rootfiles></container>')
                with self.subTest(site='container', codec=codec, pad=pad), \
                        self.archive(container=container) as archive:
                    with self.assertRaisesRegex(ValueError, 'unknown encoding'):
                        get_epub_package(archive)
                with self.subTest(site='container_bom', codec=codec, pad=pad), \
                        self.archive(container=b'\xef\xbb\xbf' + container) as archive:
                    self.assertEqual('book.opf', get_epub_package(archive)[0])
                with self.subTest(site='opf', codec=codec, pad=pad), \
                        self.archive(declaration + b'<package/>') as archive:
                    with self.assertRaisesRegex(ValueError, 'unknown encoding'):
                        get_epub_package(archive)
                with self.subTest(site='opf_bom', codec=codec, pad=pad), \
                        self.archive(b'\xef\xbb\xbf' + declaration + b'<package/>') as archive:
                    self.assertEqual('package', get_epub_package(archive)[1].tag)

    def test_a_declaration_beyond_the_read_limit_is_malformed(self):
        # The declaration is read up to its closing ``?>`` with a 64 KiB cap.
        # Beyond the cap the declaration is malformed, not silently handed to
        # Expat with an unclassified codec: both sites take the documented
        # refusal.
        from epub_package import EpubXmlEncodingError, parse_epub_xml
        declaration = (b'<?xml version="1.0" encoding="utf-8"'
                       + b' ' * (64 * 1024) + b'?>')
        for bom in (b'', b'\xef\xbb\xbf'):
            with self.subTest(bom=bom), self.assertRaises(EpubXmlEncodingError):
                parse_epub_xml(bom + declaration + b'<package/>')
        container = (declaration +
                     b'<container xmlns="urn:oasis:names:tc:opendocument:'
                     b'xmlns:container"><rootfiles><rootfile '
                     b'full-path="book.opf"/></rootfiles></container>')
        with self.archive(container=container) as archive:
            with self.assertRaisesRegex(ValueError, 'unknown encoding'):
                get_epub_package(archive)

    def test_a_missing_container_is_not_reported_as_an_encoding_problem(self):
        # #2375: read_member's KeyError is a LookupError too, so the encoding
        # handler must not absorb a missing META-INF/container.xml.
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, 'w') as archive:
            archive.writestr('mimetype', 'application/epub+zip')
        with zipfile.ZipFile(io.BytesIO(raw.getvalue())) as archive:
            with self.assertRaises(KeyError):
                get_epub_package(archive)

    def test_missing_rootfile_fails_in_both_modes(self):
        with self.archive(roots=[]) as archive:
            for options in ({}, {'max_xml_bytes': 4096, 'require_unique': True}):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'no rootfile'):
                    get_epub_package(archive, **options)

    def test_review_bounds_container_and_opf_without_changing_default_parser(self):
        cases = [{'package': '<package><metadata>' + 'x' * 5000 + '</metadata></package>'},
                 {'container': '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                               '<rootfile full-path="book.opf"/>' + ' ' * 5000 + '</container>'}]
        for options in cases:
            with self.subTest(options=list(options)), self.archive(**options) as archive:
                self.assertEqual('book.opf', get_epub_package(archive)[0])
                with self.assertRaisesRegex(ValueError, 'review limit'):
                    get_epub_package(archive, max_xml_bytes=4096, require_unique=True)

    def test_review_refuses_duplicate_selected_member_instead_of_guessing(self):
        with self.archive(duplicate='<package><title>Last entry</title></package>') as archive:
            self.assertEqual('Last entry', get_epub_package(archive)[1][0].text)
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                get_epub_package(archive, max_xml_bytes=4096, require_unique=True)

    def test_root_alias_member_is_refused_before_parsing_in_both_modes(self):
        for member in ('.', '..', '/', '//'):
            for strict in (False, True):
                with self.subTest(member=member, strict=strict), self.archive(path=member) as archive:
                    self.assertIn(member, archive.namelist())
                    with self.assertRaisesRegex(ValueError, 'Unsafe'):
                        get_epub_package(archive, max_xml_bytes=4096, require_unique=strict)
        with self.archive(path='OPS/book.opf') as archive:
            for strict in (False, True):
                self.assertEqual('OPS/book.opf', get_epub_package(
                    archive, max_xml_bytes=4096, require_unique=strict)[0])

        with self.archive(path='OPS/book.opf') as archive:
            archive.getinfo('OPS/book.opf').file_size += 1
            with self.assertRaisesRegex(ValueError, 'changed'):
                get_epub_package(archive, max_xml_bytes=4096, require_unique=True)

    def test_review_confines_package_member_names_without_extracting(self):
        for path in ('../book.opf', '/book.opf', 'C:/book.opf', 'dir\\book.opf', './book.opf'):
            with self.subTest(path=path), self.archive(path=path) as archive:
                if path in archive.namelist():
                    self.assertEqual(path, get_epub_package(archive)[0])
                else:
                    self.assertEqual('dir\\book.opf', path)
                    self.assertIn('dir/book.opf', archive.namelist())
                    with self.assertRaises(KeyError):
                        get_epub_package(archive)
                with self.assertRaisesRegex(ValueError, 'Unsafe'):
                    get_epub_package(archive, max_xml_bytes=4096, require_unique=True)


class EpubResourceResolverTests(unittest.TestCase):
    def test_exact_match_is_unchanged_even_when_case_variant_also_exists(self):
        resolver = EpubResourceResolver(['OPS/one.xhtml', 'OPS/One.xhtml', 'OPS/two.xhtml'])
        self.assertEqual(('OPS/one.xhtml', False), resolver.resolve('OPS/one.xhtml', spine_index=0))
        self.assertEqual(('OPS/two.xhtml', False), resolver.resolve('OPS/two.xhtml', spine_index=1))

    def test_unique_case_difference_on_full_path_is_recovered(self):
        resolver = EpubResourceResolver(['OPS/one.xhtml', 'OPS/Two.xhtml', 'OPS/Sub/Three.xhtml'])
        self.assertEqual(('OPS/Two.xhtml', True), resolver.resolve('OPS/two.xhtml', spine_index=1))
        self.assertEqual(('OPS/Sub/Three.xhtml', True), resolver.resolve('ops/sub/three.xhtml', spine_index=2))

    def test_different_folder_same_filename_is_not_recovered(self):
        resolver = EpubResourceResolver(['OPS/one.xhtml', 'OPS/chapters/two.xhtml'])
        self.assertEqual((None, False), resolver.resolve('OPS/two.xhtml', spine_index=1))
        self.assertEqual((None, False), resolver.resolve('', spine_index=0))
        self.assertEqual((None, False), resolver.resolve(None, spine_index=0))

    def test_ambiguous_case_matches_refuse_with_details(self):
        resolver = EpubResourceResolver(['OPS/Two.xhtml', 'OPS/TWO.xhtml'])
        with self.assertRaises(EpubAmbiguousResourceError) as ctx:
            resolver.resolve('OPS/two.xhtml', spine_index=2)
        message = str(ctx.exception)
        self.assertIn('spine index 2', message)
        self.assertIn("'OPS/two.xhtml'", message)
        self.assertIn("'OPS/TWO.xhtml'", message)
        self.assertIn("'OPS/Two.xhtml'", message)

    def test_navigation_context_names_the_message_and_keeps_the_spine_index(self):
        resolver = EpubResourceResolver(['OPS/Two.xhtml', 'OPS/TWO.xhtml'])
        with self.assertRaises(EpubAmbiguousResourceError) as ctx:
            resolver.resolve('OPS/two.xhtml', spine_index=1,
                             context='navigation target')
        message = str(ctx.exception)
        self.assertIn('Ambiguous EPUB navigation target:', message)
        self.assertNotIn('spine index', message)
        self.assertEqual(1, ctx.exception.spine_index)

    def test_duplicate_member_names_resolve_to_the_exact_name(self):
        # Identical names are not an ambiguity: zipfile reads the last copy,
        # which is main's behaviour. The duplicate is named for the report.
        resolver = EpubResourceResolver(
            ['OPS/one.xhtml', 'OPS/one.xhtml', 'OPS/One.xhtml'])
        self.assertEqual(('OPS/one.xhtml', False),
                         resolver.resolve('OPS/one.xhtml', spine_index=0))
        self.assertEqual((('OPS/one.xhtml', 2),), resolver.duplicate_members)

    def test_nfc_nfd_names_match_in_both_directions(self):
        nfd = 'OPS/Cafe\u0301.xhtml'
        nfc = 'OPS/Caf\u00e9.xhtml'
        self.assertEqual((nfd, True), EpubResourceResolver([nfd]).resolve(nfc))
        self.assertEqual((nfc, True), EpubResourceResolver([nfc]).resolve(nfd))

    def test_dotted_capital_i_and_broader_casefold_are_documented(self):
        # 'İ'.casefold() is 'i' + U+0307, not a plain 'i': unrecovered.
        self.assertEqual((None, False),
                         EpubResourceResolver(['OPS/istanbul.xhtml']).resolve(
                             'OPS/\u0130STANBUL.xhtml'))
        # casefold also folds ß: one candidate recovers, two still refuse.
        self.assertEqual(('OPS/Stra\u00dfe.xhtml', True),
                         EpubResourceResolver(['OPS/Stra\u00dfe.xhtml']).resolve(
                             'OPS/STRASSE.xhtml'))
        with self.assertRaises(EpubAmbiguousResourceError):
            EpubResourceResolver(['OPS/Stra\u00dfe.xhtml',
                                  'OPS/Strasse.xhtml']).resolve('OPS/STRASSE.xhtml')


    def test_ncx_media_type_predicate_tolerates_case_and_parameters(self):
        # RFC 6838 type/subtype is case-insensitive and parameters are not
        # part of it; one predicate serves extraction and read-aloud (Rule 15).
        for media_type in ('application/x-dtbncx+xml',
                           'Application/X-DTBNCX+XML',
                           'application/x-dtbncx+xml; charset=utf-8',
                           '  application/x-dtbncx+xml  '):
            with self.subTest(media_type=media_type):
                self.assertTrue(is_ncx_document(media_type))
        for media_type in ('application/xhtml+xml', 'text/x-dtbncx+xml',
                           'application/x-dtbncx+xml.bak', '', None):
            with self.subTest(media_type=media_type):
                self.assertFalse(is_ncx_document(media_type))

    def test_html_media_type_predicate_tolerates_case_and_parameters(self):
        # The one HTML/non-HTML decision for spine admission and the in-spine
        # navigation document. RFC 6838 case-insensitivity and parameters must
        # hold, otherwise a `TEXT/HTML; charset=utf-8` nav would be classified
        # differently from its canonical spelling (Rule 15).
        for media_type in ('text/html',
                           'TEXT/HTML; charset=utf-8',
                           'application/xhtml+xml',
                           'APPLICATION/XHTML+XML; charset=utf-8',
                           '  application/xhtml+xml  '):
            with self.subTest(media_type=media_type):
                self.assertTrue(is_html_document(media_type))
        for media_type in ('image/png', 'text/css', 'application/xml',
                           'application/x-dtbncx+xml', '', None,
                           # "html" only in a parameter is not the subtype.
                           'image/svg+xml; profile=html'):
            with self.subTest(media_type=media_type):
                self.assertFalse(is_html_document(media_type))

    def test_a_recovery_candidate_that_is_another_items_declared_file_is_missing(self):
        # #2324 gate blocker: item `two` declares `OPS/ONE.xhtml` (absent),
        # while `OPS/one.xhtml` is item `one`'s exact file. Reading the latter
        # as chapter two would read chapter one twice; it must stay missing.
        resolver = EpubResourceResolver(
            ['OPS/one.xhtml', 'OPS/three.xhtml'],
            declared_paths=['OPS/one.xhtml', 'OPS/ONE.xhtml', 'OPS/three.xhtml'])
        self.assertEqual((None, False),
                         resolver.resolve('OPS/ONE.xhtml', spine_index=1))

    def test_two_missing_declared_paths_sharing_one_member_refuse_as_ambiguous(self):
        # Two absent manifest hrefs folding onto the same undeclared member
        # must not both read it: neither may claim a shared file.
        resolver = EpubResourceResolver(
            ['OPS/two.xhtml'],
            declared_paths=['OPS/Two.xhtml', 'OPS/TWO.xhtml'])
        for href, other in (('OPS/Two.xhtml', 'OPS/TWO.xhtml'),
                            ('OPS/TWO.xhtml', 'OPS/Two.xhtml')):
            with self.subTest(href=href):
                with self.assertRaises(EpubAmbiguousResourceError) as ctx:
                    resolver.resolve(href, spine_index=1)
                message = str(ctx.exception)
                self.assertIn(
                    f"resource at spine index 1: {href!r} and {other!r} "
                    "both match ['OPS/two.xhtml']",
                    message)
                self.assertEqual(['OPS/two.xhtml'], list(ctx.exception.candidates))
                self.assertEqual(1, ctx.exception.spine_index)

    def test_three_missing_declared_paths_sharing_one_member_name_all_three(self):
        # Three or more missing declared paths on one member must name every
        # one of them, with "and" before the last and "all match".
        resolver = EpubResourceResolver(
            ['OPS/two.xhtml'],
            declared_paths=['OPS/Two.xhtml', 'OPS/TWO.XHTML', 'OPS/tWo.xhtml'])
        with self.assertRaises(EpubAmbiguousResourceError) as ctx:
            resolver.resolve('OPS/Two.xhtml', spine_index=1)
        self.assertIn(
            "resource at spine index 1: 'OPS/Two.xhtml', 'OPS/TWO.XHTML' and "
            "'OPS/tWo.xhtml' all match ['OPS/two.xhtml']",
            str(ctx.exception))
        self.assertNotIn('both match', str(ctx.exception))
        self.assertNotIn("' and 'OPS/TWO.XHTML',", str(ctx.exception))

    def test_an_undeclared_unique_fold_candidate_still_recovers(self):
        # The B1 repair must not stop the decided single-candidate recovery.
        resolver = EpubResourceResolver(
            ['OPS/Two.xhtml'], declared_paths=['OPS/two.xhtml'])
        self.assertEqual(('OPS/Two.xhtml', True),
                         resolver.resolve('OPS/two.xhtml', spine_index=1))

    def test_reserved_ocf_members_are_never_recovery_candidates(self):
        # #2461 gate 2 blocker: ``mimetype``, every ``META-INF/`` member and the
        # package document are not manifest items, so the declared-path guard
        # does not cover them. A missing chapter that declares a case variant
        # of one must stay missing instead of narrating that file.
        archive_names = ['OPS/content.opf', 'mimetype',
                         'META-INF/container.xml', 'OPS/one.xhtml']
        resolver = EpubResourceResolver(archive_names,
                                        package_path='OPS/content.opf')
        for declared in ('OPS/CONTENT.OPF', 'Content.opf', 'MIMETYPE',
                         'meta-inf/CONTAINER.XML', '../META-INF/Container.xml'):
            with self.subTest(declared=declared):
                self.assertEqual((None, False),
                                 resolver.resolve(declared, spine_index=1))
        # An exact reference to a reserved member still resolves exactly, as
        # main read it; only recovery is excluded.
        for exact in ('OPS/content.opf', 'mimetype', 'META-INF/container.xml'):
            with self.subTest(exact=exact):
                self.assertEqual((exact, False),
                                 resolver.resolve(exact, spine_index=1))

    def test_reserved_meta_inf_prefix_is_matched_by_the_shared_key(self):
        # The reserved prefix is compared through get_epub_resource_key, the
        # same NFC-then-casefold rule as every other path: a `Meta-Inf/`
        # folder in the archive is still the reserved OCF directory.
        resolver = EpubResourceResolver(['Meta-Inf/Container.XML'])
        self.assertEqual((None, False),
                         resolver.resolve('META-INF/CONTAINER.XML'))
        self.assertEqual(('Meta-Inf/Container.XML', False),
                         resolver.resolve('Meta-Inf/Container.XML'))

    def test_reserved_ocf_package_document_is_never_recovered(self):
        # The OPF half of the reserved-member guard is unconditional: a caller
        # that supplies only ``declared_paths`` still cannot recover the
        # package document, whatever case the missing item declared. Exact
        # references to it remain readable because ``resolve`` checks the exact
        # name first.
        resolver = EpubResourceResolver(
            ['OPS/content.opf', 'mimetype', 'OPS/one.xhtml'],
            declared_paths=['OPS/one.xhtml', 'OPS/CONTENT.OPF'])
        self.assertEqual((None, False), resolver.resolve('MIMETYPE'))
        self.assertEqual((None, False),
                         resolver.resolve('OPS/CONTENT.OPF'))
        self.assertEqual((None, False),
                         resolver.resolve('opS/Content.opf'))
        self.assertEqual(('OPS/content.opf', False),
                         resolver.resolve('OPS/content.opf'))
        # A case variant of a package document outside the manifest is not
        # recovered either, even with no package path and no declarations.
        bare = EpubResourceResolver(['content.opf'])
        self.assertEqual((None, False), bare.resolve('Content.opf'))
        # The explicit package path still reserves a package member whose name
        # does not end ``.opf``.
        packaged = EpubResourceResolver(
            ['OPS/pkg.xml'], package_path='OPS/pkg.xml')
        self.assertEqual((None, False), packaged.resolve('OPS/PKG.XML'))


def _patch_zip_entry_header(raw, entry_index, *, flag_or=0, compress_type=None):
    """Mutate local and central headers of the N-th ZIP entry (0-indexed)."""
    data = bytearray(raw)
    lpos = -1
    cpos = -1
    for _ in range(entry_index + 1):
        lpos = data.find(b'PK\x03\x04', lpos + 1)
        cpos = data.find(b'PK\x01\x02', cpos + 1)
    assert lpos >= 0 and cpos >= 0
    if flag_or:
        data[lpos + 6] |= flag_or
        data[cpos + 8] |= flag_or
    if compress_type is not None:
        encoded = compress_type.to_bytes(2, 'little')
        data[lpos + 8:lpos + 10] = encoded
        data[cpos + 10:cpos + 12] = encoded
    return bytes(data)


class EpubPackageHardeningTests(unittest.TestCase):
    """Regression tests for #4166 (H4, H5, H7) in app/epub_package.py."""

    def _build_zip(self, entries):
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, 'w') as zf:
            for name, payload, ctype, mode in entries:
                zi = zipfile.ZipInfo(name)
                zi.compress_type = ctype
                if mode:
                    zi.external_attr = mode << 16
                zf.writestr(zi, payload)
        return raw.getvalue()

    def _minimal_package_zip(self, *, container=None, package=b'<package/>',
                             container_mode=0, package_mode=0,
                             compress=zipfile.ZIP_DEFLATED):
        if container is None:
            container = (
                b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                b'<rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>'
            )
        return self._build_zip([
            ('META-INF/container.xml', container, compress, container_mode),
            ('OEBPS/book.opf', package, compress, package_mode),
        ])

    def test_get_epub_package_default_bounds_oversize_xml_and_rejects_bad_limits(self):
        self.assertEqual(2 * 1024**2, MAX_PACKAGE_XML_BYTES)
        big_container = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            b'<!-- ' + b'A' * (3 * 1024**2) + b' -->'
            b'<rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>'
        )
        raw = self._minimal_package_zip(container=big_container)
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            with self.assertRaisesRegex(ValueError, 'review limit'):
                get_epub_package(zf)
            with self.assertRaisesRegex(ValueError, 'review limit'):
                get_epub_package(zf, max_xml_bytes=None)

        # Exact boundary at MAX_PACKAGE_XML_BYTES passes; +1 byte fails.
        prefix = b'<package><!-- '
        suffix = b' --></package>'
        limit = 512
        exact_pkg = prefix + b'x' * (limit - len(prefix) - len(suffix)) + suffix
        self.assertEqual(limit, len(exact_pkg))
        with patch.object(epub_package, 'MAX_PACKAGE_XML_BYTES', limit):
            with zipfile.ZipFile(io.BytesIO(self._minimal_package_zip(package=exact_pkg))) as zf:
                self.assertEqual('OEBPS/book.opf', get_epub_package(zf)[0])
            with zipfile.ZipFile(io.BytesIO(self._minimal_package_zip(package=exact_pkg + b' '))) as zf:
                with self.assertRaisesRegex(ValueError, 'review limit'):
                    get_epub_package(zf)

        with zipfile.ZipFile(io.BytesIO(self._minimal_package_zip())) as zf:
            for bad_limit in (0, -1, True, False, 1.5, '1024'):
                with self.subTest(bad_limit=bad_limit), self.assertRaisesRegex(ValueError, 'positive integer'):
                    get_epub_package(zf, max_xml_bytes=bad_limit)

    def test_get_epub_package_rejects_encrypted_unsupported_compression_symlink_and_special_modes(self):
        base = self._minimal_package_zip()
        for idx, label in ((0, 'container'), (1, 'opf')):
            enc = _patch_zip_entry_header(base, idx, flag_or=0x1)
            with self.subTest(case='encrypted', target=label), zipfile.ZipFile(io.BytesIO(enc)) as zf:
                with self.assertRaisesRegex(ValueError, 'encrypted'):
                    get_epub_package(zf)
            enc_strong = _patch_zip_entry_header(base, idx, flag_or=0x40)
            with self.subTest(case='strong_encrypted', target=label), zipfile.ZipFile(io.BytesIO(enc_strong)) as zf:
                with self.assertRaisesRegex(ValueError, 'encrypted'):
                    get_epub_package(zf)
            u99 = _patch_zip_entry_header(base, idx, compress_type=99)
            with self.subTest(case='compress99', target=label), zipfile.ZipFile(io.BytesIO(u99)) as zf:
                with self.assertRaisesRegex(ValueError, 'unsupported or unavailable') as caught:
                    get_epub_package(zf)
                self.assertIsInstance(caught.exception.__cause__, NotImplementedError)

        # Runtime-missing optional codecs (bz2/lzma) raise ValueError chained from RuntimeError.
        for method, mod_name in ((zipfile.ZIP_BZIP2, 'bz2'), (zipfile.ZIP_LZMA, 'lzma')):
            if getattr(zipfile, mod_name, None) is None:
                continue
            codec_zip = self._minimal_package_zip(compress=method)
            with self.subTest(missing_codec=mod_name), zipfile.ZipFile(io.BytesIO(codec_zip)) as zf:
                with patch.object(zipfile, mod_name, None):
                    with self.assertRaisesRegex(ValueError, 'unsupported or unavailable') as caught:
                        get_epub_package(zf)
                self.assertIsInstance(caught.exception.__cause__, RuntimeError)
                self.assertNotIsInstance(caught.exception.__cause__, NotImplementedError)

        for mode, pattern in (
            (stat.S_IFLNK | 0o777, 'symlink'),
            (stat.S_IFDIR | 0o755, 'directory'),
            (stat.S_IFIFO | 0o600, 'regular file'),
            (stat.S_IFCHR | 0o600, 'regular file'),
            (stat.S_IFBLK | 0o600, 'regular file'),
            (stat.S_IFSOCK | 0o600, 'regular file'),
        ):
            for kw in ({'container_mode': mode}, {'package_mode': mode}):
                with self.subTest(mode=oct(mode), target=next(iter(kw))):
                    raw = self._minimal_package_zip(**kw)
                    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                        with self.assertRaisesRegex(ValueError, pattern):
                            get_epub_package(zf)

        # Trailing-slash directory as OPF target is refused even without Unix mode bits.
        dir_container = (
            b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            b'<rootfiles><rootfile full-path="OEBPS/"/></rootfiles></container>'
        )
        dir_zip = self._build_zip([
            ('META-INF/container.xml', dir_container, zipfile.ZIP_STORED, 0),
            ('OEBPS/', b'', zipfile.ZIP_STORED, 0),
        ])
        with zipfile.ZipFile(io.BytesIO(dir_zip)) as zf:
            with self.assertRaisesRegex(ValueError, 'directory'):
                get_epub_package(zf)

        # Spoofed smaller declared file_size is refused by CRC check without
        # decompressing past the declared byte count.
        spoof_payload = (
            b'<package><!-- '
            + random.Random(1).randbytes(8 * 1024).hex().encode('ascii')
            + b' --></package>'
        )
        spoof_zip = self._minimal_package_zip(package=spoof_payload)
        with zipfile.ZipFile(io.BytesIO(spoof_zip)) as zf:
            zf.getinfo('OEBPS/book.opf').file_size = 2
            with self.assertRaises(zipfile.BadZipFile):
                get_epub_package(zf)

        # Spoofed larger declared file_size is also refused.
        with zipfile.ZipFile(io.BytesIO(base)) as zf:
            zf.getinfo('OEBPS/book.opf').file_size += 1
            with self.assertRaisesRegex(ValueError, 'changed'):
                get_epub_package(zf)

        # Negative declared size (file_size or compress_size) is refused cleanly.
        with zipfile.ZipFile(io.BytesIO(base)) as zf:
            zf.getinfo('OEBPS/book.opf').file_size = -1
            with self.assertRaisesRegex(ValueError, 'invalid size'):
                get_epub_package(zf)
        with zipfile.ZipFile(io.BytesIO(base)) as zf:
            zf.getinfo('OEBPS/book.opf').compress_size = -1
            with self.assertRaisesRegex(ValueError, 'invalid size'):
                get_epub_package(zf)

        # NotImplementedError and missing-codec RuntimeError from archive.open map to ValueError.
        with zipfile.ZipFile(io.BytesIO(base)) as zf:
            with patch.object(zf, 'open', side_effect=NotImplementedError('method')):
                with self.assertRaisesRegex(ValueError, 'unsupported or unavailable') as caught:
                    get_epub_package(zf)
                self.assertIsInstance(caught.exception.__cause__, NotImplementedError)
            with patch.object(zf, 'open', side_effect=RuntimeError('missing codec')):
                with self.assertRaisesRegex(ValueError, 'unsupported or unavailable') as caught:
                    get_epub_package(zf)
                self.assertIsInstance(caught.exception.__cause__, RuntimeError)

    def test_toc_fallback_readers_enforce_bounds_and_member_checks(self):
        nav = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            b'<body><nav epub:type="toc"><ol><li><a href="ch1.xhtml">One</a></li></ol></nav></body></html>'
        )
        ncx = (
            b'<?xml version="1.0" encoding="utf-8"?>'
            b'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">'
            b'<navMap><navPoint id="n1"><navLabel><text>One</text></navLabel>'
            b'<content src="ch1.xhtml"/></navPoint></navMap></ncx>'
        )
        opf = ET.fromstring(
            '<package xmlns="http://www.idpf.org/2007/opf"><spine toc="ncx">'
            '<itemref idref="ch1"/></spine></package>'
        )
        opf_ns = '{http://www.idpf.org/2007/opf}'
        nav_manifest = {'nav': {'path': 'OEBPS/nav.xhtml', 'media_type': 'application/xhtml+xml', 'properties': 'nav'}}
        ncx_manifest = {'ncx': {'path': 'OEBPS/toc.ncx', 'media_type': 'application/x-dtbncx+xml', 'properties': ''}}

        # Encrypted nav and NCX raise ValueError instead of raw RuntimeError.
        nav_zip = self._build_zip([('OEBPS/nav.xhtml', nav, zipfile.ZIP_DEFLATED, 0)])
        with zipfile.ZipFile(io.BytesIO(_patch_zip_entry_header(nav_zip, 0, flag_or=0x1))) as zf:
            with self.assertRaisesRegex(ValueError, 'encrypted'):
                _get_epub3_toc_entries(zf, nav_manifest)
        ncx_zip = self._build_zip([('OEBPS/toc.ncx', ncx, zipfile.ZIP_DEFLATED, 0)])
        with zipfile.ZipFile(io.BytesIO(_patch_zip_entry_header(ncx_zip, 0, flag_or=0x1))) as zf:
            with self.assertRaisesRegex(ValueError, 'encrypted'):
                _get_epub2_toc_entries(zf, opf, opf_ns, ncx_manifest)

        # Symlink and unsupported compression on nav via get_epub_toc_entries.
        sym_zip = self._build_zip([('OEBPS/nav.xhtml', nav, zipfile.ZIP_STORED, stat.S_IFLNK | 0o777)])
        with zipfile.ZipFile(io.BytesIO(sym_zip)) as zf:
            resolver = EpubResourceResolver(zf.namelist())
            with self.assertRaisesRegex(ValueError, 'symlink'):
                get_epub_toc_entries(zf, opf, opf_ns, nav_manifest, resolver=resolver)
        with zipfile.ZipFile(io.BytesIO(_patch_zip_entry_header(nav_zip, 0, compress_type=99))) as zf:
            resolver = EpubResourceResolver(zf.namelist())
            with self.assertRaisesRegex(ValueError, 'unsupported or unavailable'):
                get_epub_toc_entries(zf, opf, opf_ns, nav_manifest, resolver=resolver)

        # Oversize nav refused when exceeding MAX_EPUB_XML_MEMBER_BYTES.
        self.assertEqual(8 * 1024**2, MAX_EPUB_XML_MEMBER_BYTES)
        with patch.object(epub_package, 'MAX_EPUB_XML_MEMBER_BYTES', 32):
            with zipfile.ZipFile(io.BytesIO(nav_zip)) as zf:
                resolver = EpubResourceResolver(zf.namelist())
                with self.assertRaisesRegex(ValueError, '32-byte limit'):
                    get_epub_toc_entries(zf, opf, opf_ns, nav_manifest, resolver=resolver)

        # Default EpubNavigationEvidence reader in get_epub_toc_entries handles an
        # encrypted chapter cleanly as ValueError instead of raw RuntimeError.
        dual_nav = (
            '<?xml version="1.0" encoding="GBK"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            '<body><nav epub:type="toc"><ol><li><a href="ch1.xhtml">尾聲</a></li></ol></nav></body></html>'
        ).encode('utf-8')
        dual_zip = self._build_zip([
            ('OEBPS/nav.xhtml', dual_nav, zipfile.ZIP_DEFLATED, 0),
            ('OEBPS/ch1.xhtml', b'<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>x</h2></body></html>',
             zipfile.ZIP_DEFLATED, 0),
        ])
        dual_manifest = {
            'nav': {'path': 'OEBPS/nav.xhtml', 'media_type': 'application/xhtml+xml', 'properties': 'nav'},
            'ch1': {'path': 'OEBPS/ch1.xhtml', 'media_type': 'application/xhtml+xml', 'properties': ''},
        }
        with zipfile.ZipFile(io.BytesIO(_patch_zip_entry_header(dual_zip, 1, flag_or=0x1))) as zf:
            resolver = EpubResourceResolver(zf.namelist())
            entries, _ = get_epub_toc_entries(zf, opf, opf_ns, dual_manifest, resolver=resolver)
            self.assertEqual(1, len(entries))

    def test_preflight_retained_members_rejects_expansion_ratio_and_cumulative_bombs(self):
        # Exact H4 repro: 20 MiB whitespace XHTML bomb (ratio > 1000).
        bomb = b' ' * (20 * 1024 * 1024)
        raw = self._build_zip([
            ('mimetype', b'application/epub+zip', zipfile.ZIP_STORED, 0),
            ('OEBPS/bomb.xhtml', bomb, zipfile.ZIP_DEFLATED, 0),
        ])
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            with self.assertRaisesRegex(ValueError, 'expansion ratio'):
                preflight_retained_members(zf.infolist())

        # Exact boundary at EPUB_MAX_EXPANSION_RATIO passes; +1 byte refuses.
        at_limit = zipfile.ZipInfo('OEBPS/ok.xhtml')
        at_limit.compress_size = 10
        at_limit.file_size = 10 * alexandria_alignment.EPUB_MAX_EXPANSION_RATIO
        self.assertEqual([], preflight_retained_members([at_limit]))

        over_limit = zipfile.ZipInfo('OEBPS/bad.xhtml')
        over_limit.compress_size = 10
        over_limit.file_size = 10 * alexandria_alignment.EPUB_MAX_EXPANSION_RATIO + 1
        with self.assertRaisesRegex(ValueError, 'expansion ratio'):
            preflight_retained_members([over_limit])

        # Zero compress_size: empty member passes, > ratio fails.
        empty_ok = zipfile.ZipInfo('OEBPS/empty.xhtml')
        empty_ok.file_size = 0
        empty_ok.compress_size = 0
        self.assertEqual([], preflight_retained_members([empty_ok]))
        zero_csize_bomb = zipfile.ZipInfo('OEBPS/zero.xhtml')
        zero_csize_bomb.file_size = alexandria_alignment.EPUB_MAX_EXPANSION_RATIO + 1
        zero_csize_bomb.compress_size = 0
        with self.assertRaisesRegex(ValueError, 'expansion ratio'):
            preflight_retained_members([zero_csize_bomb])

        # Cumulative decompressed bytes across low-ratio members > 256 MiB refused.
        parts = []
        for i in range(10):
            zi = zipfile.ZipInfo(f'OEBPS/part{i}.bin')
            zi.file_size = 30 * 1024 * 1024
            zi.compress_size = 30 * 1024 * 1024
            parts.append(zi)
        with self.assertRaisesRegex(ValueError, 'archive limit'):
            preflight_retained_members(parts)

        # Exact cumulative limit passes; +1 byte refuses.
        exact_total = zipfile.ZipInfo('OEBPS/full.bin')
        exact_total.file_size = alexandria_alignment.EPUB_MAX_EXPANDED_BYTES
        exact_total.compress_size = alexandria_alignment.EPUB_MAX_EXPANDED_BYTES
        self.assertEqual([], preflight_retained_members([exact_total]))
        extra_one = zipfile.ZipInfo('OEBPS/one.bin')
        extra_one.file_size = 1
        extra_one.compress_size = 1
        with self.assertRaisesRegex(ValueError, 'archive limit'):
            preflight_retained_members([exact_total, extra_one])

        # Member count enforces the tighter of archive_utils and alexandria_alignment limits.
        two = [zipfile.ZipInfo(f'OEBPS/f{i}.xhtml') for i in range(2)]
        three = two + [zipfile.ZipInfo('OEBPS/f2.xhtml')]
        with patch.object(alexandria_alignment, 'EPUB_MAX_MEMBERS', 2):
            self.assertEqual([], preflight_retained_members(two))
            with self.assertRaisesRegex(ValueError, 'too many members'):
                preflight_retained_members(three)
        with patch.object(archive_utils, 'MAX_ARCHIVE_MEMBERS', 2):
            self.assertEqual([], preflight_retained_members(two))
            with self.assertRaisesRegex(ValueError, 'too many members'):
                preflight_retained_members(three)

        # Negative size (file_size or compress_size), empty filename, encryption,
        # special Unix modes, and unsupported compression are refused cleanly.
        neg = zipfile.ZipInfo('OEBPS/neg.xhtml')
        neg.file_size = -10
        with self.assertRaisesRegex(ValueError, 'invalid size'):
            preflight_retained_members([neg])
        neg_comp = zipfile.ZipInfo('OEBPS/negc.xhtml')
        neg_comp.compress_size = -1
        with self.assertRaisesRegex(ValueError, 'invalid size'):
            preflight_retained_members([neg_comp])
        for enc_flag in (0x1, 0x40):
            enc_info = zipfile.ZipInfo('OEBPS/enc.xhtml')
            enc_info.flag_bits = enc_flag
            with self.subTest(enc_flag=hex(enc_flag)), self.assertRaisesRegex(ValueError, 'encrypted'):
                preflight_retained_members([enc_info])
        for ok_mode in (stat.S_IFREG | 0o644, stat.S_IFDIR | 0o755):
            ok_info = zipfile.ZipInfo('OEBPS/ok.xhtml')
            ok_info.external_attr = ok_mode << 16
            self.assertEqual([], preflight_retained_members([ok_info]))
        for bad_mode in (stat.S_IFIFO, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFSOCK):
            bad_info = zipfile.ZipInfo('OEBPS/sp.xhtml')
            bad_info.external_attr = (bad_mode | 0o600) << 16
            with self.subTest(bad_mode=oct(bad_mode)), self.assertRaisesRegex(ValueError, 'regular file or directory'):
                preflight_retained_members([bad_info])
        empty_name = zipfile.ZipInfo('')
        with self.assertRaisesRegex(ValueError, 'Invalid EPUB archive member'):
            preflight_retained_members([empty_name], omitted_nav={''})
        bad_comp = zipfile.ZipInfo('OEBPS/c99.xhtml')
        bad_comp.compress_type = 99
        with self.assertRaisesRegex(ValueError, 'unsupported or unavailable') as caught:
            preflight_retained_members([bad_comp])
        self.assertIsInstance(caught.exception.__cause__, NotImplementedError)
        for method, mod_name in ((zipfile.ZIP_BZIP2, 'bz2'), (zipfile.ZIP_LZMA, 'lzma')):
            opt_info = zipfile.ZipInfo(f'OEBPS/{mod_name}.xhtml')
            opt_info.compress_type = method
            with self.subTest(preflight_missing_codec=mod_name), patch.object(zipfile, mod_name, None):
                with self.assertRaisesRegex(ValueError, 'unsupported or unavailable') as caught:
                    preflight_retained_members([opt_info])
                self.assertIsInstance(caught.exception.__cause__, RuntimeError)
                self.assertNotIsInstance(caught.exception.__cause__, NotImplementedError)

    def _make_evidence(self, pages):
        spine_xml = ''.join(f'<itemref idref="c{i}"/>' for i in range(len(pages)))
        spine = ET.fromstring(f'<spine>{spine_xml}</spine>')
        manifest = {
            f'c{i}': {'path': path, 'media_type': 'application/xhtml+xml'}
            for i, path in enumerate(pages)
        }
        resolver = EpubResourceResolver(
            list(pages), list(pages), package_path='OEBPS/content.opf')
        return EpubNavigationEvidence(
            read_member=lambda path: pages[path],
            resolver=resolver,
            manifest=manifest,
            spine=spine,
        )

    def test_heading_choice_bounds_nested_headings_and_fragment_targets(self):
        pairs = [(('甲乙', 'ch1.xhtml#part', True), ('丙丁', 'ch1.xhtml#part', True))]
        for tag in ('h2', 'span id="part"'):
            for depth, expected in ((8, 'utf-8'), (9, None)):
                with self.subTest(tag=tag, depth=depth):
                    nested = f'<{tag}>' * depth + '甲乙' + f'</{tag.split()[0]}>' * depth
                    page = f'<html><body><p>Intro</p>{nested}</body></html>'.encode()
                    ev = self._make_evidence({'OEBPS/ch1.xhtml': page})
                    self.assertEqual(expected, ev.get_heading_choice('OEBPS/nav.xhtml', pairs))

    def test_deep_chapter_evidence_still_spends_its_text_budget(self):
        pairs = [(('甲乙', 'ch1.xhtml#part', True), ('丙丁', 'ch1.xhtml#part', True))]
        inline = '<b>' * 70 + '甲乙' + '</b>' * 70
        page = (f'<html><head><title id="part">丙丁</title></head><body><p>Intro</p>'
                f'<h2 id="part">{inline}</h2>Outside<aside>Notes</aside></body></html>')
        evidence = self._make_evidence({'OEBPS/ch1.xhtml': page.encode()})
        # The heading and the fragment each read 71 elements and two characters.
        for budget, expected in ((146, 'utf-8'), (145, None)):
            with self.subTest(budget=budget), patch.object(nanahoshi_epub_navigation_text, '_MAX_NAVIGATION_TEXT_WORK', budget):
                self.assertEqual(expected, evidence.get_heading_choice('OEBPS/nav.xhtml', pairs))

    def test_over_budget_chapter_prevents_a_choice_based_on_partial_evidence(self):
        pairs = [(('甲乙', 'one.xhtml', True), ('丙丁', 'one.xhtml', True)),
                 (('戊己', 'two.xhtml', True), ('庚辛', 'two.xhtml', True))]
        first = '<html><body><h2>甲乙</h2></body></html>'.encode()
        second = '<html><body><h2>庚辛</h2></body></html>'.encode()
        pages = {'OEBPS/one.xhtml': first, 'OEBPS/two.xhtml': second}
        with patch.object(nanahoshi_epub_navigation_text, '_MAX_NAVIGATION_TEXT_WORK', 3):
            evidence = self._make_evidence(pages)
            self.assertEqual('utf-8', evidence.get_heading_choice('OEBPS/nav.xhtml', pairs[:1]))
            self.assertIsNone(evidence.get_heading_choice('OEBPS/nav.xhtml', pairs))
            pages['OEBPS/two.xhtml'] = second.replace(b'<h2>', b'<h2> ')
            self.assertIsNone(self._make_evidence(pages).get_heading_choice('OEBPS/nav.xhtml', pairs))

    def test_oversized_first_contents_list_allows_a_second_navigation_document(self):
        nav = b'<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">'
        first = nav + b'<a href="one.xhtml">' * 9 + b'Ignore' + b'</a>' * 9 + b'</nav>'
        second = nav + b'<a href="two.xhtml">River</a></nav>'
        raw = self._build_zip([('first.xhtml', first, zipfile.ZIP_STORED, 0),
                               ('second.xhtml', second, zipfile.ZIP_STORED, 0)])
        manifest = {name: {'path': name, 'properties': 'nav'} for name in ('first.xhtml', 'second.xhtml')}
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries, decisions = _get_epub3_toc_entries(archive, manifest)
        self.assertEqual([('two.xhtml', None, 'River')], entries)
        self.assertEqual([('first.xhtml', 'missing_or_malformed_navigation'),
                          ('second.xhtml', 'selected_epub3_navigation')], decisions)

    def test_navigation_work_counts_repeated_text_tails_and_siblings(self):
        # The root, two outer links and their two inner links cost seven
        # visits. Each inner label has four characters and a three-letter tail.
        link = '<a href="one"><a href="two">Core</a>end</a>'
        nav = f'<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">{link * 2}</nav>'
        manifest = {'nav': {'path': 'nav.xhtml', 'properties': 'nav'}}
        raw = self._build_zip([('nav.xhtml', nav.encode(), zipfile.ZIP_STORED, 0)])
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            with patch.object(nanahoshi_epub_navigation_text, '_MAX_NAVIGATION_TEXT_WORK', 29):
                entries, _ = _get_epub3_toc_entries(archive, manifest)
                self.assertEqual([('one', None, 'Coreend'), ('two', None, 'Core')] * 2, entries)
            with patch.object(nanahoshi_epub_navigation_text, '_MAX_NAVIGATION_TEXT_WORK', 28):
                entries, decisions = _get_epub3_toc_entries(archive, manifest)
                self.assertIsNone(entries)
                self.assertEqual([('nav.xhtml', 'missing_or_malformed_navigation')], decisions)

    def test_heading_choice_bounds_adversarial_200x200_and_anagram_dos(self):
        # Exact H7 audit repro: 200 headings x 200 pairs.
        headings = ''.join(f"<h2>{'章' * 190}{i:010d}</h2>" for i in range(200))
        ch = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{headings}</body></html>'
        ).encode('utf-8')
        ev = self._make_evidence({'OEBPS/ch1.xhtml': ch})
        pairs = [
            ((f"{'節' * 190}{i:010d}", 'ch1.xhtml', True),
             (f"{'文' * 190}{i:010d}", 'ch1.xhtml', True))
            for i in range(200)
        ]
        t0 = time.perf_counter()
        self.assertIsNone(ev.get_heading_choice('OEBPS/nav.xhtml', pairs))
        self.assertLess(time.perf_counter() - t0, 1.0)

        # Distinct 199-char 5-char-pool anagrams bypass dedup, length, and multiset bounds.
        rng = random.Random(123)
        pool = [chr(0x4e00 + i) for i in range(5)]
        ana_headings = ''.join(
            f"<h2>{''.join(rng.choice(pool) for _ in range(199))}</h2>"
            for _ in range(200)
        )
        ch_ana = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{ana_headings}</body></html>'
        ).encode('utf-8')
        ev_ana = self._make_evidence({'OEBPS/ch1.xhtml': ch_ana})
        ana_pairs = [
            ((''.join(rng.choice(pool) for _ in range(199)), 'ch1.xhtml', True),
             (''.join(rng.choice(pool) for _ in range(199)), 'ch1.xhtml', True))
            for _ in range(200)
        ]
        t0 = time.perf_counter()
        self.assertIsNone(ev_ana.get_heading_choice('OEBPS/nav.xhtml', ana_pairs))
        self.assertLess(time.perf_counter() - t0, 1.0)

    def test_heading_choice_preserves_exact_fuzzy_anchor_and_budget_semantics(self):
        # Exact match in chapter 2 beats fuzzy match in chapter 1.
        ch1 = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>第一章开始！</h2></body></html>'
        ).encode('utf-8')
        ch2 = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>终章</h2></body></html>'
        ).encode('utf-8')
        ev = self._make_evidence({'OEBPS/ch1.xhtml': ch1, 'OEBPS/ch2.xhtml': ch2})
        self.assertEqual(
            'declared',
            ev.get_heading_choice(
                'OEBPS/nav.xhtml',
                [
                    (('第一章开始', 'ch1.xhtml', True), ('完全不同', 'ch1.xhtml', True)),
                    (('错误标题', 'ch2.xhtml', True), ('终章', 'ch2.xhtml', True)),
                ],
            ),
        )

        # Fragment-specific anchor fuzzy matching works when headings do not match.
        ch_anchor = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<h2>序幕</h2>'
            '<p id="a1">第一章开始！</p>'
            '<p id="a2">第二章结束！</p>'
            '</body></html>'
        ).encode('utf-8')
        ev_anchor = self._make_evidence({'OEBPS/ch1.xhtml': ch_anchor})
        self.assertEqual(
            'utf-8',
            ev_anchor.get_heading_choice(
                'OEBPS/nav.xhtml',
                [(('Chapter 1 第一章开始', 'ch1.xhtml#a1', True),
                  ('Chapter 1 完全不同', 'ch1.xhtml#a1', True))],
            ),
        )

        # Exact _TITLE_PRESENT_RATIO (0.75 = 2*3/(3+5)) boundary passes in both length directions.
        ch_bound = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>甲乙丙丁戊</h2></body></html>'
        ).encode('utf-8')
        ev_bound = self._make_evidence({'OEBPS/ch1.xhtml': ch_bound})
        self.assertEqual(
            'utf-8',
            ev_bound.get_heading_choice(
                'OEBPS/nav.xhtml',
                [(('甲乙丙', 'ch1.xhtml', True), ('完全不匹配', 'ch1.xhtml', True))],
            ),
        )
        ch_short_heading = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>甲乙丙</h2></body></html>'
        ).encode('utf-8')
        ev_short_heading = self._make_evidence({'OEBPS/ch1.xhtml': ch_short_heading})
        self.assertEqual(
            'utf-8',
            ev_short_heading.get_heading_choice(
                'OEBPS/nav.xhtml',
                [(('甲乙丙丁戊', 'ch1.xhtml', True), ('完全不匹配', 'ch1.xhtml', True))],
            ),
        )

        # Anchor-only fuzzy loop enforces all four budgets without returning a biased winner.
        # Leading 1-char paragraph keeps a1 and a2 out of heading_texts and outside bisect window.
        ch_anchor_budget = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<p>序</p>'
            '<p id="a1">甲乙丙丁戊己庚辛</p>'
            '<p id="a2">壬癸子丑寅卯辰巳</p>'
            '</body></html>'
        ).encode('utf-8')
        ev_anchor_budget = self._make_evidence({'OEBPS/ch1.xhtml': ch_anchor_budget})
        anchor_asym_pairs = [
            (('甲乙丙丁戊己庚!', 'ch1.xhtml#a1', True), ('壬癸子丑寅卯!!', 'ch1.xhtml#a2', True)),
        ]
        self.assertEqual('utf-8', ev_anchor_budget.get_heading_choice('OEBPS/nav.xhtml', anchor_asym_pairs))
        for attr, limit in (
            ('_MAX_FUZZY_HEADING_COMPARISONS', 1),
            ('_MAX_FUZZY_HEADING_CHECKS', 1),
            ('_MAX_FUZZY_HEADING_CHECK_WORK', 10),
            ('_MAX_FUZZY_HEADING_WORK', 1),
        ):
            with self.subTest(anchor_budget=attr), patch.object(epub_package, attr, limit):
                self.assertIsNone(ev_anchor_budget.get_heading_choice('OEBPS/nav.xhtml', anchor_asym_pairs))

        # Exhausting the fuzzy comparison budget returns None instead of a biased winner.
        ch_budget = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<h2>甲乙丙丁戊己庚辛</h2><h2>壬癸子丑寅卯辰巳</h2>'
            '</body></html>'
        ).encode('utf-8')
        ev_budget = self._make_evidence({'OEBPS/ch1.xhtml': ch_budget})
        budget_pairs = [
            (('甲乙丙丁戊己庚!', 'ch1.xhtml', True), ('壬癸子丑寅卯辰!', 'ch1.xhtml', True)),
        ]
        # With full budget, both score equal (tie -> None); asymmetric pair picks utf-8.
        asym_pairs = [
            (('甲乙丙丁戊己庚!', 'ch1.xhtml', True), ('壬癸子丑寅卯!!', 'ch1.xhtml', True)),
        ]
        self.assertEqual('utf-8', ev_budget.get_heading_choice('OEBPS/nav.xhtml', asym_pairs))
        for attr, limit in (
            ('_MAX_FUZZY_HEADING_COMPARISONS', 1),
            ('_MAX_FUZZY_HEADING_CHECKS', 2),
            ('_MAX_FUZZY_HEADING_CHECK_WORK', 14),
            ('_MAX_FUZZY_HEADING_WORK', 1),
        ):
            with self.subTest(budget=attr), patch.object(epub_package, attr, limit):
                self.assertIsNone(ev_budget.get_heading_choice('OEBPS/nav.xhtml', asym_pairs))
        self.assertIsNone(ev_budget.get_heading_choice('OEBPS/nav.xhtml', budget_pairs))

        # Multiset upper bound caps overlap by min(count, other), avoiding wasted SequenceMatcher calls.
        ch_bag = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><h2>甲丁戊己</h2></body></html>'
        ).encode('utf-8')
        ev_bag = self._make_evidence({'OEBPS/ch1.xhtml': ch_bag})
        with patch.object(epub_package.difflib, 'SequenceMatcher',
                          side_effect=AssertionError('multiset upper bound should skip')):
            self.assertIsNone(ev_bag.get_heading_choice(
                'OEBPS/nav.xhtml',
                [(('甲甲甲丙', 'ch1.xhtml', True), ('壬癸子丑', 'ch1.xhtml', True))],
            ))

        # Legitimate 100-section single-file EPUB with fuzzy UTF-8 labels keeps base parity.
        rng = random.Random(20261225)
        cjk = list('甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥第一章第二节终序幕尾聲前後外傳')
        sec_tags = []
        sec_pairs = []
        for idx in range(100):
            title = f'第{cjk[idx % 10]}{cjk[(idx // 10) % 10]}章' + ''.join(rng.choice(cjk) for _ in range(8))
            sec_tags.append(f'<h2 id="s{idx}">{title}</h2>')
            sec_pairs.append((
                (f'Part {idx} {title[:-1]}', f'ch1.xhtml#s{idx}', True),
                ('乱码' + ''.join(rng.choice(cjk) for _ in range(10)), f'ch1.xhtml#s{idx}', True),
            ))
        ch_single = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<html xmlns="http://www.w3.org/1999/xhtml"><body>{"".join(sec_tags)}</body></html>'
        ).encode('utf-8')
        ev_single = self._make_evidence({'OEBPS/ch1.xhtml': ch_single})
        self.assertEqual('utf-8', ev_single.get_heading_choice('OEBPS/nav.xhtml', sec_pairs))


if __name__ == '__main__':
    unittest.main()
