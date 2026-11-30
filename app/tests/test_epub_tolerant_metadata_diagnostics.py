"""Metadata naming and EPUB diagnostics tolerate unsupported navigation shapes.

EbookLib 0.20 selects the toc nav with an exact whole-attribute XPath and
indexes it. A multi-token ``epub:type="landmarks toc"`` or an absent toc nav
makes that read raise IndexError. Metadata and the diagnostic tools never
read ``book.toc`` (#2371, #2482).
"""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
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
                tolerant.assert_called_once_with(str(path), options={'ignore_ncx': True})
                self.assertEqual(('Tolerant Title', 'Ada Author'), metadata)
                self.assertEqual(
                    'Tolerant_Title_Ada_Author.zip',
                    preparer.generate_zip_filename(str(path), *metadata),
                )

    def test_ordinary_metadata_keeps_the_plain_reader_path(self):
        path = self.write_book(ordinary_navigation_book())
        with patch.object(preparer.alignment.epub, 'read_epub',
                          wraps=preparer.alignment.epub.read_epub) as plain:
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
                        patch.object(alignment.epub, 'read_epub',
                                     wraps=alignment.epub.read_epub) as plain, \
                        patch.object(alignment, '_load_tolerant_epub',
                                     wraps=alignment._load_tolerant_epub) as tolerant:
                    read(str(path))
                    plain.assert_called_once_with(str(path), options={'ignore_ncx': True})
                    tolerant.assert_not_called()

    def test_non_navigation_read_failure_does_not_retry(self):
        with patch.object(alignment.epub, 'read_epub', side_effect=ValueError('bad package')), \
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


if __name__ == '__main__':
    unittest.main()
