"""The Sigil marker is damage only in a tag, never in text that quotes it (#4648)."""
from functools import partial
import io
import unittest
import xml.etree.ElementTree as ET
import zipfile

from hypothesis import given, strategies as st

import alexandria_alignment as alignment
import epub_package
from tests import hypothesis_profile  # noqa: F401 - install the shared deterministic profile
from tests.test_epub_readaloud import _put_member
from tests.test_epub_readaloud_conformance import make_epub3
from tests.test_issue_18d_load_epub_parity import _MARKER, _OPF, _SIGIL, _read_opf, _ReaderCase

_FAULT = '<dc:creator>a & b</dc:creator>'
# A quoted marker in each place where XML does not read tags.
_QUOTED = {
    'attribute': "<meta name='note' content='Literal{} text'/>",
    'attribute after a tag end': "<meta name=\"a>b\" content = 'meta property=\"x\"{}>15'/>",
    'comment': '<!-- <meta property="x"{}>15</meta> -->',
    'CDATA': '<dc:description><![CDATA[<meta property="x"{}>15</meta>]]></dc:description>',
    'instruction': '<?note <meta property="x"{}>15</meta> ?>',
    'text': '<dc:description>Literal{} text</dc:description>',
}


def _with_encoding(raw, encoding):
    opf = _read_opf(raw).decode().replace('encoding="UTF-8"', f'encoding="{encoding}"')
    return _put_member(raw, _OPF, opf.encode(encoding))


class SigilMarkerPlaceTests(_ReaderCase):
    def assert_reads_like_neutral_text(self, template, change=lambda raw: raw):
        """Only the marker differs between the two books, and EbookLib recovers both."""
        books = []
        for marker in (_MARKER, ' neutral'):
            raw = change(make_epub3(extra_metadata=template.format(marker)))
            books.append((alignment.load_epub(io.BytesIO(raw)), alignment.read_epub_book(io.BytesIO(raw))))
        (words, book), (expected, neutral) = books
        self.assertIn('Final synthetic paragraph.', words)
        self.assertEqual(expected, words)
        self.assertEqual(neutral.spine, book.spine)
        self.assertEqual([item.id for item in neutral.get_items()], [item.id for item in book.get_items()])

    def test_a_quoted_marker_after_another_fault_does_not_stop_the_book(self):
        for place, template in _QUOTED.items():
            for metadata in (_FAULT + template, template + _FAULT):
                with self.subTest(place=place, metadata=metadata):
                    self.assert_reads_like_neutral_text(metadata)

    def test_a_quoted_marker_in_an_encoding_that_expat_cannot_read(self):
        for encoding, word in (('shift_jis', '朝ソ表'), ('gb18030', '早晨'), ('big5', '功許蓋')):
            for place, template in _QUOTED.items():
                with self.subTest(encoding=encoding, place=place):
                    self.assert_reads_like_neutral_text(
                        f'<dc:creator>{word}</dc:creator>' + template, partial(_with_encoding, encoding=encoding))

    def test_a_damaged_tag_after_another_fault_names_the_package(self):
        # A quoted marker or ">" before the damage must not hide it.
        for tag in (_SIGIL, f'<meta property="a>b"{_MARKER}>15</meta>', f"<meta property='a>b'\n id = \"x\"{_MARKER}>15</meta>",
                    *(template.format(_MARKER) + _SIGIL for template in _QUOTED.values())):
            for metadata in (_FAULT + tag, tag + _FAULT):
                with self.subTest(metadata=metadata):
                    self.assert_both_refuse(make_epub3(extra_metadata=metadata), alignment.EpubPackageXmlError,
                                            "package document is not well-formed XML: 'OEBPS/content.opf'")

    def test_a_damaged_tag_alone_is_still_repaired(self):
        for tag in (f"<meta property='a>b'{_MARKER}>15</meta>", f'<meta{_MARKER}>15</meta>',
                    *(template.format(_MARKER) + _SIGIL for template in _QUOTED.values())):
            with self.subTest(tag=tag):
                self.assert_same_chapters(make_epub3(extra_metadata=tag))

    def test_a_marker_in_the_document_type_is_not_a_tag(self):
        doctype = f"<!DOCTYPE package [<!-- <a{_MARKER}> --><!NOTATION n SYSTEM '<meta{_MARKER}>'>]>"
        self.assertFalse(alignment._is_sigil_damage(f'{doctype}<package>&</package>'.encode()))
        self.assertTrue(alignment._is_sigil_damage(f'{doctype}<package><meta{_MARKER}>1</meta></package>'.encode()))

    def test_the_scan_reads_the_declared_encoding(self):
        # The two bytes of this character are "<?" in ISO-2022-JP.
        opf = f'<?xml version="1.0" encoding="iso-2022-jp"?><package><a>漆&</a>{_SIGIL}</package>'.encode('iso2022_jp')
        self.assertIn(b'<?\x1b', opf)
        self.assertTrue(alignment._is_sigil_damage(opf))

    def test_an_open_comment_or_value_ends_the_scan(self):
        for start in ('<!-- ', '<![CDATA[', '<?x ', "<meta a='"):
            with self.subTest(start=start):
                self.assertFalse(alignment._is_sigil_damage(f'<package>{start}<meta{_MARKER}>1</meta>'.encode()))

    def test_half_of_the_marker_is_not_damage(self):
        for part in ('<dc:title>"#pub-i"</dc:title>', '<meta property="x refines">15</meta>', "<meta refines='x'>\"#pub-i\"</meta>"):
            with self.subTest(part=part):
                self.assertFalse(alignment._is_sigil_damage(f'<package>{part}&</package>'.encode()))

    @given(parts=st.lists(st.sampled_from([
        '<dc:title>T</dc:title>', _FAULT, '<item id="a" href="b>c"/>', f"<item id='<meta{_MARKER}>1</meta>'/>", '\n', '</x>', '<!-- " \' -->',
        *(template.format(_MARKER) for template in _QUOTED.values())]), max_size=8), damaged=st.booleans(),
        position=st.integers(0, 8))
    def test_only_a_damaged_tag_counts(self, parts, damaged, position):
        parts = parts[:position] + [_SIGIL] * damaged + parts[position:]
        raw = ('<package>' + ''.join(parts) + '</package>').encode()
        self.assertIs(damaged, alignment._is_sigil_damage(raw))


class SigilUploadTests(unittest.TestCase):
    def test_import_repairs_the_tag_and_still_refuses_other_faults(self):
        for name, metadata, error in (('damage', _SIGIL, None), ('two faults', _SIGIL + _FAULT, ET.ParseError)):
            with self.subTest(name=name), zipfile.ZipFile(io.BytesIO(make_epub3(extra_metadata=metadata))) as book:
                if error is None:
                    self.assertTrue(epub_package.get_epub_package(book, include_details=True)[2]['narrow_refines_repair_applied'])
                else:
                    self.assertRaises(error, epub_package.get_epub_package, book)


if __name__ == '__main__':
    unittest.main()
