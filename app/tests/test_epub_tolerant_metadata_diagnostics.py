"""Metadata naming and EPUB diagnostics tolerate unsupported navigation shapes.

EbookLib 0.20 selects the toc nav with an exact whole-attribute XPath and
indexes it. A multi-token ``epub:type="landmarks toc"`` or an absent toc nav
makes that read raise IndexError. Metadata and the diagnostic tools never
read ``book.toc`` (#2371, #2482). A toc or page-list nav without a direct
``<ol>`` makes EbookLib raise AttributeError instead (#2556).
"""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import re
import tempfile
import unittest
from zipfile import ZipFile
from unittest.mock import patch

import alexandria_alignment as alignment
from experiments import compare_epub_extractors as comparison
from experiments import epub_structural as structural
from tests import test_preparer_run_state as support
from tests.test_epub_navigation_document import navigation_epub

preparer = support.preparer


def tolerant_navigation_book(nav_type):
    nav = (
        f'<nav epub:type="{nav_type}"><ol>'
        '<li><a href="one.xhtml">A Cold Morning</a></li>'
        '<li><a href="two.xhtml">The Bridge</a></li>'
        '</ol></nav>'
    ) if nav_type is not None else ''
    nav_body = (
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
        f'{nav}</body></html>'
    )
    return navigation_epub(nav_body=nav_body, title='Tolerant Title',
                           author='Ada Author')


def ordinary_navigation_book():
    nav_body = (
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
        '<nav epub:type="toc"><ol>'
        '<li><a href="one.xhtml">A Cold Morning</a></li>'
        '<li><a href="two.xhtml">The Bridge</a></li>'
        '</ol></nav></body></html>'
    )
    return navigation_epub(nav_body=nav_body, title='Ordinary Title',
                           author='Ordinary Author')


class TolerantMetadataNamingTests(unittest.TestCase):
    def write_book(self, raw, name='book.epub'):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / name
        path.write_bytes(raw)
        return path

    def test_multi_token_and_toc_less_navigation_supply_production_naming(self):
        for nav_type in ('landmarks toc', 'landmarks', None):
            with self.subTest(nav_type=nav_type):
                path = self.write_book(tolerant_navigation_book(nav_type))
                with patch.object(alignment, '_TolerantEpubReader',
                                  wraps=alignment._TolerantEpubReader) as tolerant:
                    metadata = preparer.extract_metadata_for_naming(str(path))
                if nav_type == 'landmarks toc':
                    tolerant.assert_not_called()
                else:
                    tolerant.assert_called_once_with(unittest.mock.ANY, options={'ignore_ncx': True})
                    self.assertEqual(str(path), tolerant.call_args.args[0].name)
                self.assertEqual(('Tolerant Title', 'Ada Author'), metadata)
                self.assertEqual(
                    'Tolerant_Title_Ada_Author.zip',
                    preparer.generate_zip_filename(str(path), *metadata),
                )

    def test_ordinary_metadata_keeps_the_plain_reader_path(self):
        path = self.write_book(ordinary_navigation_book())
        with patch.object(alignment, '_NavigationReader',
                          wraps=alignment._NavigationReader) as plain:
            metadata = preparer.extract_metadata_for_naming(str(path))
        self.assertEqual(('Ordinary Title', 'Ordinary Author'), metadata)
        self.assertEqual(1, plain.call_count)

    def test_missing_malformed_and_non_epub_inputs_keep_the_none_fallback(self):
        malformed = self.write_book(b'not an EPUB archive')
        missing = malformed.with_name('missing.epub')
        self.assertEqual((None, None),
                         preparer.extract_metadata_for_naming(str(missing)))
        self.assertEqual((None, None), preparer.extract_metadata_for_naming(
            str(malformed)))
        self.assertEqual((None, None), preparer.extract_metadata_for_naming(
            str(self.write_book(b'plain text', name='book.txt'))))


class TolerantDiagnosticReaderTests(unittest.TestCase):
    def test_ordinary_diagnostics_use_one_plain_read(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ordinary.epub'
            path.write_bytes(ordinary_navigation_book())
            for read in (comparison.ebooklib_soup, structural.flat_text, structural.structural):
                with self.subTest(read=read.__name__), \
                        patch.object(alignment, '_NavigationReader',
                                     wraps=alignment._NavigationReader) as plain, \
                        patch.object(alignment, '_load_tolerant_epub',
                                     wraps=alignment._load_tolerant_epub) as tolerant:
                    read(str(path))
                    plain.assert_called_once_with(str(path), options={'ignore_ncx': True})
                    tolerant.assert_not_called()

    def test_non_navigation_read_failure_does_not_retry(self):
        with patch.object(alignment, '_NavigationReader', side_effect=ValueError('bad package')), \
                patch.object(alignment, '_load_tolerant_epub') as tolerant:
            with self.assertRaisesRegex(ValueError, 'bad package'):
                alignment.read_epub_book('book.epub')
            tolerant.assert_not_called()

    def test_extractor_comparison_baseline_reads_both_navigation_shapes(self):
        for nav_type in ('landmarks toc', 'landmarks'):
            with self.subTest(nav_type=nav_type):
                directory = tempfile.TemporaryDirectory()
                self.addCleanup(directory.cleanup)
                path = Path(directory.name) / 'book.epub'
                path.write_bytes(tolerant_navigation_book(nav_type))
                text = comparison.ebooklib_soup(str(path))
                self.assertIn('Story begins.', text)
                self.assertIn('Story ends.', text)

    def test_structural_diagnostic_reads_both_navigation_shapes(self):
        for nav_type in ('landmarks toc', 'landmarks'):
            with self.subTest(nav_type=nav_type):
                directory = tempfile.TemporaryDirectory()
                self.addCleanup(directory.cleanup)
                path = Path(directory.name) / 'book.epub'
                path.write_bytes(tolerant_navigation_book(nav_type))

                flat = structural.flat_text(str(path))
                self.assertIn('Story begins.', flat)
                self.assertIn('Story ends.', flat)

                chapters = structural.structural(str(path))
                self.assertEqual(['one.xhtml', 'two.xhtml'],
                                 [chapter['name'] for chapter in chapters])
                self.assertIn('Story begins.',
                              [line for chapter in chapters
                               for line in chapter['paragraphs']])

    def test_diagnostic_cli_entry_points_report_no_navigation_parser_error(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'book.epub'
        path.write_bytes(tolerant_navigation_book('landmarks toc'))

        output = Path(directory.name) / 'comparison.json'
        with patch('sys.argv', ['comparison', '--out', str(output), str(path)]), \
                redirect_stdout(io.StringIO()):
            comparison.main()
        rows = json.loads(output.read_text(encoding='utf-8'))['results']
        for measurement in rows[0]['extractors'].values():
            self.assertNotIn('error', measurement)

        with patch('sys.argv', ['structural', '--epubs', str(path)]), \
                redirect_stdout(io.StringIO()) as log:
            structural.main()
        self.assertNotIn('FAILED', log.getvalue())
        self.assertIn('Story begins.', structural.flat_text(str(path)))


ONE_LINK = '<a href="one.xhtml">One</a>'
ONE_ITEM = f'<ol><li>{ONE_LINK}</li></ol>'
# A navigation document whose toc or page-list nav has no direct ``<ol>``
# child. EbookLib 0.21 calls ``iterchildren`` on the missing list (#2556).
NAVS_WITHOUT_ORDERED_LIST = {
    'toc_without_ol': f'<nav epub:type="toc">{ONE_LINK}</nav>',
    'toc_ol_inside_div': f'<nav epub:type="toc"><div>{ONE_ITEM}</div></nav>',
    'page_list_without_ol': (f'<nav epub:type="toc">{ONE_ITEM}</nav>'
                             f'<nav epub:type="page-list">{ONE_LINK}</nav>'),
    # EbookLib 0.21 finds the type among several words, as EPUB 3 allows.
    'page_list_token_without_ol': (f'<nav epub:type="toc">{ONE_ITEM}</nav>'
                                   f'<nav epub:type="page-list other">{ONE_LINK}</nav>'),
    'page_list_spaced_ul': (f'<nav epub:type="toc">{ONE_ITEM}</nav>'
                            f'<nav epub:type=" page-list "><ul><li>{ONE_LINK}</li></ul></nav>'),
    'typed_page_list_after_a_page_list_class': (
        f'<nav epub:type="toc">{ONE_ITEM}</nav><nav class="page-list">{ONE_ITEM}</nav>'
        f'<nav epub:type="page-list">{ONE_LINK}</nav>'),
}
# EbookLib reads a nested page list into tuples and then asks them for ``href``.
NAVS_WITH_NESTED_PAGE_LIST = {
    f'nested_{name}': (f'<nav epub:type="toc">{ONE_ITEM}</nav>'
                       f'<nav epub:type="{kind}"><ol><li><span>Part</span>{ONE_ITEM}</li></ol></nav>')
    for name, kind in (('page_list', 'page-list'), ('page_list_token', 'other page-list'))}
UNREADABLE_NAVS = {**NAVS_WITHOUT_ORDERED_LIST, **NAVS_WITH_NESTED_PAGE_LIST}


def nav_book(nav):
    return navigation_epub(
        nav_body=('<html xmlns="http://www.w3.org/1999/xhtml" '
                  'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                  f'{nav}</body></html>'),
        title='Synthetic Title', author='Synthetic Author')


class NavigationWithoutOrderedListTests(unittest.TestCase):
    """#2556: the OPF metadata and spine are intact; only the nav is invalid."""

    def write_book(self, nav, name='book.epub'):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / name
        path.write_bytes(nav_book(nav))
        return path

    def test_fixtures_still_break_the_plain_ebooklib_reader(self):
        # Keeps the shapes below discriminating: if EbookLib stops failing on
        # them, these tests no longer exercise the fallback.
        for name, nav in UNREADABLE_NAVS.items():
            with self.subTest(name=name):
                path = self.write_book(nav)
                with self.assertRaisesRegex(AttributeError, 'iterchildren|href'):
                    alignment.epub.read_epub(str(path), options={'ignore_ncx': True})

    def test_metadata_naming_recovers_the_opf_title_and_author(self):
        for name, nav in UNREADABLE_NAVS.items():
            with self.subTest(name=name):
                path = self.write_book(nav, name=f'{name}.epub')
                with patch.object(alignment, 'load_epub', wraps=alignment.load_epub) as validate:
                    metadata = preparer.extract_metadata_for_naming(str(path))
                validate.assert_called_once()
                source = validate.call_args.args[0]
                self.assertEqual(str(path), source.name)
                self.assertTrue(source.closed)
                self.assertEqual(('Synthetic Title', 'Synthetic Author'), metadata)
                self.assertEqual(
                    str(path.parent / 'Synthetic_Title_Synthetic_Author.zip'),
                    preparer.maybe_autoname_output(
                        str(path.parent / 'alexandria_dataset.zip'), str(path), *metadata))

    def test_alignment_reads_the_same_spine_text_as_the_valid_neighbor(self):
        valid = self.write_book(f'<nav epub:type="toc">{ONE_ITEM}</nav>', name='valid.epub')
        expected = alignment.load_source(str(valid))
        self.assertIn('Story begins.', expected)
        self.assertIn('Story ends.', expected)
        for name, nav in UNREADABLE_NAVS.items():
            with self.subTest(name=name):
                path = self.write_book(nav, name=f'{name}.epub')
                self.assertEqual(expected, alignment.load_source(str(path)))
                self.assertEqual(expected, alignment.load_epub(str(path)))

    def test_valid_navigation_keeps_its_parsed_toc_and_pages(self):
        path = self.write_book(f'<nav epub:type="toc">{ONE_ITEM}</nav>'
                               f'<nav epub:type="page-list">{ONE_ITEM}</nav>')
        plain = alignment.epub.read_epub(str(path), options={'ignore_ncx': True})
        tolerant = alignment._load_tolerant_epub(str(path), options={'ignore_ncx': True})
        for book in (plain, tolerant):
            self.assertEqual([('One', 'one.xhtml')],
                             [(link.title, link.href) for link in book.toc])
            self.assertEqual([('One', 'one.xhtml')],
                             [(link.title, link.href) for link in book.pages])

    def test_only_the_invalid_nav_is_dropped(self):
        for name, nav in UNREADABLE_NAVS.items():
            if name.startswith('toc_'):
                continue
            with self.subTest(name=name):
                path = self.write_book(nav)
                book = alignment.read_epub_book(str(path), options={'ignore_ncx': True})
                self.assertEqual([('One', 'one.xhtml')],
                                 [(link.title, link.href) for link in book.toc])
                self.assertEqual([], book.pages)

    def test_only_recovered_names_require_a_readable_spine(self):
        for nav, expected in ((f'<nav epub:type="toc">{ONE_ITEM}</nav>',
                               'Synthetic_Title_Synthetic_Author.zip'),
                              (NAVS_WITHOUT_ORDERED_LIST['toc_without_ol'], 'book.zip')):
            with self.subTest(nav=nav):
                path = self.write_book(nav)
                with ZipFile(path) as archive:
                    members = {name: archive.read(name) for name in archive.namelist()}
                members['one.xhtml'] = members['one.xhtml'].decode().encode('utf-32')
                with ZipFile(path, 'w') as archive:
                    for name, content in members.items():
                        archive.writestr(name, content)
                metadata = preparer.extract_metadata_for_naming(str(path))
                self.assertEqual(expected, preparer.generate_zip_filename(str(path), *metadata))

    def test_after_read_callback_failure_is_observed_once(self):
        path = self.write_book(NAVS_WITHOUT_ORDERED_LIST['toc_without_ol'])
        with ZipFile(path) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        with ZipFile(path, 'w') as archive:
            for name, content in members.items():
                if name.endswith('.opf'):
                    content = content.replace(
                        b'href="one.xhtml" media-type="application/xhtml+xml"',
                        b'href="one.xhtml" media-type="text/html" properties="scripted"')
                archive.writestr(name, content)
        plugin = unittest.mock.Mock(spec=['after_read'])
        def inspect_properties(book):
            self.assertEqual(['scripted'], book.get_item_with_id('one').properties)

        plugin.after_read.side_effect = inspect_properties
        alignment.read_epub_book(str(path), options={'plugins': [plugin]},
                                 recover_manifest_properties=True)
        plugin.after_read.assert_called_once()
        plugin.after_read.reset_mock()
        plugin.after_read.side_effect = [AttributeError('callback failure'), None]
        with self.assertRaisesRegex(AttributeError, 'callback failure'):
            alignment.read_epub_book(str(path), options={'plugins': [plugin]},
                                     recover_manifest_properties=True)
        plugin.after_read.assert_called_once()

    def test_non_navigation_attribute_error_still_raises(self):
        path = self.write_book(f'<nav epub:type="toc">{ONE_ITEM}</nav>')
        with patch.object(alignment.epub.EpubReader, '_load_spine',
                          side_effect=AttributeError('spine failure')), \
                patch.object(alignment, '_load_tolerant_epub',
                             wraps=alignment._load_tolerant_epub) as tolerant:
            with self.assertRaisesRegex(AttributeError, 'spine failure'):
                alignment.read_epub_book(str(path))
            with self.assertRaisesRegex(AttributeError, 'spine failure'):
                alignment.load_epub(str(path))
            self.assertEqual((None, None), preparer.extract_metadata_for_naming(str(path)))
        tolerant.assert_not_called()

    def test_extraction_text_matches_the_valid_neighbor(self):
        from routers.script import extract_epub_text
        valid = extract_epub_text('book.epub', archive_bytes=nav_book(
            f'<nav epub:type="toc">{ONE_ITEM}</nav>'))
        for name, nav in UNREADABLE_NAVS.items():
            with self.subTest(name=name):
                self.assertEqual(valid, extract_epub_text(
                    'book.epub', archive_bytes=nav_book(nav)))


class DamagedOpfPackageElementTests(unittest.TestCase):
    """#4348: missing or damaged required OPF elements refuse cleanly."""

    def rewrite_opf(self, transform):
        raw = ordinary_navigation_book()
        with ZipFile(io.BytesIO(raw)) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        opf_name = next(name for name in members if name.endswith('.opf'))
        members[opf_name] = transform(members[opf_name])
        out = io.BytesIO()
        with ZipFile(out, 'w') as archive:
            for name, content in members.items():
                archive.writestr(name, content)
        return opf_name, out.getvalue()

    def test_missing_or_damaged_manifest_metadata_and_spine_raise_refusal(self):
        import importlib.util
        common_path = Path(__file__).parent.parent.parent / 'tools' / 'fuzz' / '_common.py'
        spec = importlib.util.spec_from_file_location('aa2_fuzz_common_opf', common_path)
        fuzz_common = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fuzz_common)

        cases = (
            ('missing_manifest', 'manifest',
             lambda opf: opf.replace(b'<manifest>', b'<xmanifest>').replace(b'</manifest>', b'</xmanifest>')),
            ('nul_in_manifest_tag', 'manifest',
             lambda opf: opf.replace(b'<manifest>', b'<man\x00fest>', 1)),
            ('non_utf8_in_manifest_tag', 'manifest',
             lambda opf: opf.replace(b'<manifest>', b'<man\xe9fest>', 1)),
            ('missing_metadata', 'metadata',
             lambda opf: opf.replace(b'<metadata', b'<xmetadata').replace(b'</metadata>', b'</xmetadata>')),
            ('damaged_opf_namespace', 'metadata',
             lambda opf: opf.replace(b'2007/opf', b'2007/op\xe9', 1)),
            ('missing_spine', 'spine',
             lambda opf: opf.replace(b'<spine', b'<xspine').replace(b'</spine>', b'</xspine>')),
            ('nul_before_package', 'metadata',
             lambda opf: b'<?xml version="1.0"?>\x00' + opf.split(b'?>', 1)[-1]),
            ('xml_declaration_only', 'metadata',
             lambda _opf: b'<?xml version="1.0" encoding="utf-8"?>'),
            ('comment_only_opf', 'metadata',
             lambda _opf: b'<!-- damaged package -->'),
        )
        for label, missing_element, transform in cases:
            with self.subTest(case=label):
                opf_name, raw = self.rewrite_opf(transform)
                expected = (
                    rf'Invalid EPUB: package document is missing {missing_element}: '
                    + re.escape(repr(opf_name))
                )
                try:
                    alignment.read_epub_book(io.BytesIO(raw), recover_manifest_properties=True)
                except alignment.EpubMarkupRefusal as exc:
                    self.assertRegex(str(exc), expected)
                    self.assertTrue(fuzz_common.is_expected_load_epub_value_error(exc))
                else:
                    self.fail(f'read_epub_book did not refuse {label}')
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / f'{label}.epub'
                    path.write_bytes(raw)
                    try:
                        alignment.load_epub(str(path))
                    except alignment.EpubMarkupRefusal as exc:
                        self.assertRegex(str(exc), expected)
                        self.assertTrue(fuzz_common.is_expected_load_epub_value_error(exc))
                    else:
                        self.fail(f'load_epub did not refuse {label}')

    def test_rootless_container_raises_refusal(self):
        # #4362: EbookLib searched a document without a root and raised AssertionError.
        import importlib.util
        common_path = Path(__file__).parent.parent.parent / 'tools' / 'fuzz' / '_common.py'
        spec = importlib.util.spec_from_file_location('aa2_fuzz_common_container', common_path)
        fuzz_common = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fuzz_common)
        with ZipFile(io.BytesIO(ordinary_navigation_book())) as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'book.epub'
            path.write_bytes(ordinary_navigation_book())
            self.assertTrue(alignment.load_epub(str(path)))
        for label, container in (('declaration', b'<?xml version="1.0" encoding="utf-8"?>'),
                                 ('comment', b'<!-- damaged -->'), ('whitespace', b' \n\t '),
                                 ('instruction', b'<?damaged container?>'), ('text', b'damaged')):
            members['META-INF/container.xml'] = container
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'book.epub'
                with ZipFile(path, 'w') as archive:
                    for name, content in members.items():
                        archive.writestr(name, content)
                for read in (alignment.read_epub_book, alignment.load_epub):
                    with self.subTest(container=label, reader=read.__name__):
                        with self.assertRaisesRegex(
                                alignment.EpubMarkupRefusal,
                                'Invalid EPUB: META-INF/container.xml has no root element'):
                            try:
                                read(str(path))
                            except ValueError as error:
                                self.assertTrue(fuzz_common.is_expected_load_epub_value_error(error))
                                raise
                self.assertEqual((None, None), preparer.extract_metadata_for_naming(str(path)))

    def test_recover_manifest_properties_refuses_missing_manifest(self):
        opf_name, raw = self.rewrite_opf(lambda opf: opf)
        reader = alignment._NavigationReader(io.BytesIO(raw))
        reader.load()
        opf = f"{{{alignment.epub.NAMESPACES['OPF']}}}"
        root = reader.container.getroot()
        root.remove(root.find(f'{opf}manifest'))
        with self.assertRaisesRegex(
                alignment.EpubMarkupRefusal,
                rf'Invalid EPUB: package document is missing manifest: {opf_name!r}'):
            reader.recover_manifest_properties()

    def test_metadata_naming_returns_none_for_missing_manifest(self):
        _opf_name, raw = self.rewrite_opf(
            lambda opf: opf.replace(b'<manifest>', b'<man\x00fest>', 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'damaged.epub'
            path.write_bytes(raw)
            self.assertEqual((None, None), preparer.extract_metadata_for_naming(str(path)))


if __name__ == '__main__':
    unittest.main()
