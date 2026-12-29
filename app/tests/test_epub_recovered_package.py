"""Recovered EPUB packages and their source text stay usable within the same limits."""
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import alexandria_alignment as alignment
import epub_package
from tests import test_alignment_dos_safety as fixtures
from tools.fuzz import _common


class RecoveredPackageTests(unittest.TestCase):
    def setUp(self):
        self.books = fixtures.PackageNamespaceDosTests()

    def test_container_limit_precedes_both_readers_and_accepts_exact_size(self):
        with zipfile.ZipFile(io.BytesIO(self.books.make_epub())) as archive:
            xml = archive.read('META-INF/container.xml')
        exact = xml.ljust(2 * 1024**2)
        with patch.object(alignment, 'check_epub_package_namespaces',
                          wraps=alignment.check_epub_package_namespaces) as check:
            self.assertEqual('Prose.', self.books.load(self.books.make_epub(container=exact)))
            check.assert_called_with(exact, 'META-INF/container.xml')
        # Only the container gets this treatment, even if a chapter sorts before it.
        with zipfile.ZipFile(io.BytesIO(), 'w') as archive:
            archive.writestr('META-INF/container.xml', xml)
            archive.writestr('A.xhtml', b'<p>Chapter</p>')
            reader = alignment._NavigationReader('unused')
            reader.zf = archive
            self.assertEqual(b'<p>Chapter</p>', reader.read_file('A.xhtml'))
        oversized = self.books.make_epub(container=exact + b' ')
        for read in (alignment._validate_epub_package_manifest_ids, alignment.read_epub_book,
                     alignment.load_epub):
            with self.subTest(reader=read.__name__), \
                    patch.object(alignment, 'check_epub_package_namespaces') as check, \
                    self.assertRaisesRegex(ValueError, '^EPUB package XML exceeds the size limit$'):
                try:
                    read(io.BytesIO(oversized))
                except ValueError as error:
                    check.assert_not_called()
                    self.assertTrue(_common.is_expected_load_epub_value_error(error))
                    raise

    def test_short_container_read_stays_a_size_refusal(self):
        raw = self.books.make_epub()
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            size = archive.getinfo('META-INF/container.xml').file_size
        for read in (alignment._validate_epub_package_manifest_ids, alignment.read_epub_book):
            with self.subTest(reader=read.__name__), \
                    patch.object(epub_package, 'read_epub_member_chunk', return_value=b'<container/>') as chunk:
                with self.assertRaisesRegex(ValueError, 'package XML exceeds the size limit or changed'):
                    read(io.BytesIO(raw))
                self.assertEqual('META-INF/container.xml', chunk.call_args.args[1].filename)
                self.assertEqual(size + 1, chunk.call_args.args[2])

    def test_empty_rootfile_path_is_an_expected_refusal(self):
        with zipfile.ZipFile(io.BytesIO(self.books.make_epub())) as archive:
            container = archive.read('META-INF/container.xml').replace(b'book.opf', b'')
        try:  # assertRaises would drop the traceback that names the refusing function.
            alignment.load_epub(io.BytesIO(self.books.make_epub(container=container)))
        except ValueError as error:
            self.assertEqual('Unsafe EPUB package member: ', str(error))
            self.assertTrue(_common.is_expected_load_epub_value_error(error))
        else:
            self.fail('empty path accepted as an OPF')

    def test_directory_rootfile_is_classified_only_at_the_package_path_check(self):
        raw = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(self.books.make_epub())) as source, zipfile.ZipFile(raw, 'w') as target:
            target.writestr('dir/', b'')
            target.writestr('META-INF/container.xml',
                            source.read('META-INF/container.xml').replace(b'book.opf', b'dir/'))
        message = 'Unsafe EPUB package member: dir/'
        try:
            alignment.load_epub(raw)
        except ValueError as error:
            self.assertEqual(message, str(error))
            self.assertTrue(_common.is_expected_load_epub_value_error(error))
            self.assertFalse(_common.is_expected_load_epub_value_error(
                ValueError('Unsafe EPUB archive member: dir/').with_traceback(error.__traceback__)))
        else:
            self.fail('directory accepted as an OPF')
        try:
            raise ValueError(message)
        except ValueError as wrong_site:
            self.assertFalse(_common.is_expected_load_epub_value_error(wrong_site))

    def test_missing_or_empty_manifest_href_is_an_expected_refusal(self):
        # #4569: manifest items lacking href (or with href="") and unsafe
        # manifest member reads must be classified as expected refusals only
        # from their real refusal sites.
        if not alignment.EPUB_AVAILABLE:
            return
        base = self.books.make_epub()
        with zipfile.ZipFile(io.BytesIO(base)) as archive:
            opf = archive.read('book.opf').decode('utf-8')
        for item_xml in (
            '<item id="x" media-type="application/xhtml+xml"/>',
            '<item id="x" href="" media-type="application/xhtml+xml"/>',
        ):
            modified_opf = opf.replace('</manifest>', item_xml + '</manifest>').encode('utf-8')
            raw = self.books.make_epub(package=modified_opf)
            with self.subTest(item_xml=item_xml):
                try:
                    alignment.load_epub(io.BytesIO(raw))
                except alignment.EpubMarkupRefusal as error:
                    self.assertEqual("Invalid EPUB: manifest item is missing href: 'book.opf'", str(error))
                    self.assertTrue(_common.is_expected_load_epub_value_error(error))
                else:
                    self.fail(f'load_epub accepted {item_xml}')
        # _NavigationReader.read_file refusing an empty or escaping member name
        # is classified as expected at read_file, never from another site.
        with zipfile.ZipFile(io.BytesIO(base)) as archive:
            reader = alignment._NavigationReader('unused')
            reader.opf_file = 'book.opf'
            reader.zf = archive
            for bad_name in ('', '../escape.xhtml'):
                try:
                    reader.read_file(bad_name)
                except ValueError as error:
                    self.assertEqual(f'Unsafe EPUB archive member: {bad_name}', str(error))
                    self.assertTrue(_common.is_expected_load_epub_value_error(error))
                else:
                    self.fail(f'read_file accepted {bad_name!r}')
        for msg in ("Invalid EPUB: manifest item is missing href: 'book.opf'",
                    'Unsafe EPUB archive member: ',
                    'Unsafe EPUB archive member: ../escape.xhtml'):
            try:
                raise ValueError(msg)
            except ValueError as wrong_site:
                self.assertFalse(_common.is_expected_load_epub_value_error(wrong_site))

    def test_metadata_naming_skips_page_list_construction_with_and_without_a_toc(self):
        from zanoba_preparer_dataset import extract_metadata_for_naming

        toc = '<nav epub:type="toc"><ol><li><a href="c.xhtml">Chapter</a></li></ol></nav>'
        pages = '<nav epub:type="page-list"><ol>{}<li><a href="c.xhtml">7</a></li></ol></nav>'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'book.epub'
            for contents in (toc, ''):
                for item in ('<p:x/>', '<li><ol>' * 90 + '<li/>' + '</ol></li>' * 90, ''):
                    nav = ('<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                           f'<body>{contents}{pages.format(item)}</body></html>')
                    path.write_bytes(self.books.make_epub('<dc:creator>Ada</dc:creator>', nav=nav))
                    with self.subTest(toc=bool(contents), item=item[:8]), \
                            patch.object(alignment, 'load_epub', wraps=alignment.load_epub) as validate, \
                            patch.object(alignment.epub.EpubReader, '_parse_nav', autospec=True,
                                         side_effect=alignment.epub.EpubReader._parse_nav) as parse:
                        self.assertEqual(('Synthetic', 'Ada'), extract_metadata_for_naming(str(path)))
                        parse.assert_not_called()
                        self.assertEqual(int(bool(item)), validate.call_count)
                book = alignment.read_epub_book(str(path))
                self.assertEqual(['7'], [page.title for page in book.pages])
            reader = alignment._NavigationReader(io.BytesIO(self.books.make_page_list()))
            self.assertEqual(['7'], [page.title for page in reader.load().pages])

            # Naming still validates the spine for a recovered list. A
            # legacy menu must not take priority over an explicit page list.
            menu = '<nav class="page-list"/>'
            other = '<nav type="page-list"><ol/></nav>'
            nested = pages.format('<li><ol/></li>')
            for markup, checks in ((menu, 1), (menu + pages.format(''), 0), (nested, 1), ('', 0),
                                   ('<div class="page-list"/>', 0), (menu + other, 1), (other + menu, 0)):
                nav = ('<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                       f'<body>{toc}{markup}</body></html>')
                path.write_bytes(self.books.make_epub(nav=nav))
                with self.subTest(markup=markup), patch.object(alignment, 'load_epub', wraps=alignment.load_epub) as load:
                    self.assertEqual(('Synthetic', None), extract_metadata_for_naming(str(path)))
                    self.assertEqual(checks, load.call_count)

    def test_recovered_namespace_declarations_share_the_per_element_budget(self):
        names = ''.join(f' xmlns:p{i}="urn:x"' for i in range(2049))
        for prefix in ('<!x [', '<!x "', '<!DOCTYPE x [', "<=='", '<=="', '<?>', '<? >',
                       '<?\n', '<?-->', '<?]]>', '</a '):
            raw = self.books.make_epub(f'{prefix}<meta{names}/>')
            for read in (alignment._validate_epub_package_manifest_ids, alignment.read_epub_book,
                         alignment.load_epub):
                with self.subTest(prefix=prefix, read=read.__name__), \
                        self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
                    read(io.BytesIO(raw))

    def test_namespace_counts_include_redeclarations_but_not_inherited_bindings(self):
        root = alignment.parse_string(
            b'<a xmlns="urn:a" xmlns:p="urn:b"><b x="1" y="2"/><c xmlns:p="urn:b" z="3"/></a>').getroot()
        with patch.object(alignment, '_MAX_OPF_ATTRIBUTES_PER_ELEMENT', 2), \
                patch.object(alignment, '_MAX_OPF_ATTRIBUTES', 6):
            alignment._check_opf_tree_attributes(root, 'book.opf')
            with patch.object(alignment, '_MAX_OPF_ATTRIBUTES', 5), \
                    self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
                alignment._check_opf_tree_attributes(root, 'book.opf')
            root[-1].set('extra', '4')
            with patch.object(alignment, '_MAX_OPF_ATTRIBUTES', 7), \
                    self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
                alignment._check_opf_tree_attributes(root, 'book.opf')

    def test_entity_references_do_not_read_the_dtd_again(self):
        # Each reference led the walker through every later node of the DTD.
        count = 40_000
        for node in ('<!---->', '<?p?>'):
            root = alignment.parse_string((f'<!DOCTYPE a [<!ENTITY x "y">{node * count}]>'
                                           f'<a>{"&x;" * count}<b c="1"/></a>').encode()).getroot()
            self.assertEqual(count + 1, len(root))
            with self.subTest(node=node), patch.object(alignment, '_MAX_OPF_ATTRIBUTES', 0):
                start = time.process_time()
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
                    alignment._check_opf_tree_attributes(root, 'book.opf')  # It still reaches <b>.
                self.assertLess(time.process_time() - start, 1.0)

    def test_declaration_count_stops_at_the_limit(self):
        names = ''.join(f' xmlns:p{i}="urn:x"' for i in range(5000))
        root = alignment.parse_string(f'<a><b{names}/></a>'.encode()).getroot()
        with patch.object(alignment, '_check_opf_attribute_budget',
                          wraps=alignment._check_opf_attribute_budget) as check, \
                self.assertRaises(alignment.EpubMarkupRefusal):
            alignment._check_opf_tree_attributes(root, 'book.opf')
        self.assertEqual(alignment._MAX_OPF_ATTRIBUTES_PER_ELEMENT + 1, check.call_args.args[0])

    def test_total_limit_accepts_its_exact_size_and_stops_at_the_next_declaration(self):
        names = ''.join(f' xmlns:p{i}="urn:x"' for i in range(2048))
        exact = f'<b{names}/>' * 32
        root = alignment.parse_string(f'<a>{exact}</a>'.encode()).getroot()
        alignment._check_opf_tree_attributes(root, 'book.opf')  # 65,536 names pass.
        root = alignment.parse_string(
            f'<a>{exact}<c xmlns:q="urn:x" xmlns:r="urn:x"/></a>'.encode()).getroot()
        with patch.object(alignment, '_check_opf_attribute_budget',
                          wraps=alignment._check_opf_attribute_budget) as check, \
                self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
            alignment._check_opf_tree_attributes(root, 'book.opf')
        # It stops before the second declaration of <c>.
        self.assertEqual((1, 65_537), check.call_args.args[:2])

    def test_utf16_recovery_keeps_the_correct_start_tag_offsets(self):
        def utf16(xml):
            return xml.replace('utf-8', 'utf-16').encode('utf-16')

        attrs = ''.join(f' a{i}="v"' for i in range(2048))
        for before, inside in (('', ' quoted="<"'), ('<!-->-->', ' x="v"'), ('<?><?>', ' x="v"')):
            # Force the fallback even when a parser accepts the short comment.
            raw = self.books.make_epub(f'&unknown;{before}<meta{inside}{attrs}/>', change=utf16)
            with self.subTest(before=before):
                self.books.assert_opf_refused_before_parse(raw, 'too many attributes')
        for start, end in (('<!-->', '-->'), ('<?>', '?>')):
            # The '>' overlaps the opener. It cannot end this region.
            raw = utf16(f'<?xml version="1.0" encoding="utf-8"?><a>&unknown;{start}'
                        f'<ignored{attrs} extra="v"/>{end}<b/></a>')
            with self.subTest(start=start):
                alignment._check_opf_names(raw, 'book.opf')

    def test_sigil_repair_reports_the_same_package_error_as_the_initial_parse(self):
        marker = ' refines">"#pub-i"'
        unknown = 'Invalid EPUB: package document declares an unknown encoding'
        misplaced = 'Invalid EPUB: package document: XML declaration is not at the start of the document'
        for xml, message in (
                ('<?xml version="1.0" encoding="idna"?><package/>', unknown),
                ('<?xml version="1.0" encoding="shift_jis"?><package/>', unknown),
                ('<?xml ' + ' ' * 70000, unknown),
                ('<package><?xml version="1.0"?></package>', misplaced)):
            for prefix in ('', marker):
                with self.subTest(prefix=prefix, xml=xml[:50]), \
                        zipfile.ZipFile(io.BytesIO(self.books.make_epub(package=prefix + xml))) as archive:
                    with self.assertRaises(ValueError) as caught:
                        epub_package.get_epub_package(archive)
                    self.assertIs(type(caught.exception), ValueError)
                    self.assertEqual(message, str(caught.exception))
                    self.assertIsInstance(caught.exception.__cause__, epub_package.EpubXmlEncodingError)
        for prefix, changed in (('', False), (marker, True)):
            xml = f'<package{prefix} id="book"/>'
            raw = self.books.make_epub(package=xml)
            with zipfile.ZipFile(io.BytesIO(raw)) as archive, \
                    patch.object(epub_package, 'parse_epub_xml', wraps=epub_package.parse_epub_xml) as parse:
                path, package, details = epub_package.get_epub_package(archive, include_details=True)
                self.assertEqual('book.opf', path)
                self.assertEqual('book', package.get('id'))
                self.assertIs(changed, details['narrow_refines_repair_applied'])
                expected = [xml.encode()] + ([b'<package id="book"/>'] if changed else [])
                self.assertEqual([(data, path, True) for data in expected],
                                 [(call.args[0], call.args[1], call.kwargs.get('package'))
                                  for call in parse.call_args_list[1:]])
        # Equal bytes mean no repair even if the helper returns a fresh copy.
        raw = self.books.make_epub(package='<package broken"/>')
        with zipfile.ZipFile(io.BytesIO(raw)) as archive, \
                patch.object(epub_package, 'repair_sigil_opf_identifier', side_effect=lambda data: bytes(bytearray(data))), \
                patch.object(epub_package, 'parse_epub_xml', wraps=epub_package.parse_epub_xml) as parse:
            with self.assertRaises(ET.ParseError):
                epub_package.get_epub_package(archive)
            self.assertEqual(2, parse.call_count)

    def test_silent_characters_do_not_change_emphasis_or_display_offsets(self):
        for silent in ('\u00ad', '\u2060', '\u00ad\u2060'):
            for source, display, words in (
                    (f'a*{silent}*b', [f'a*{silent}*', 'b'], ['a', 'b']),
                    (f'a*{silent}*b*c*', [f'a*{silent}*', 'b*c*'], ['a', 'bc']),
                    (f'a{silent}*b*c&d', [f'a{silent}*b*c', '&', 'd'], ['abc', 'and', 'd'])):
                with self.subTest(source=source):
                    self.assertEqual((display, words), alignment.get_source_word_lists(source))
