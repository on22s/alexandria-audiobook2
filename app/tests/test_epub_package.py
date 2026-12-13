import io
import unittest
import warnings
import xml.etree.ElementTree as ET
import zipfile

from epub_package import (EpubAmbiguousResourceError, EpubResourceResolver,
                          get_epub_package, is_html_document, is_ncx_document)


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


if __name__ == '__main__':
    unittest.main()
