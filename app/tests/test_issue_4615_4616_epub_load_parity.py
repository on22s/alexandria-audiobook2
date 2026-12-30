"""Alignment and text import agree on stripped assets and Sigil metadata."""

import io
import unicodedata
import unittest
from unittest.mock import patch
from urllib.parse import quote
import xml.etree.ElementTree as ET
import zipfile

from hypothesis import example, given, strategies as st

import alexandria_alignment as alignment
import epub_package
from ruijerd_epub_text_import import extract_epub_text
from tests import hypothesis_profile
from tests.test_epub_navigation_document import navigation_epub
from tests.test_epub_readaloud import _put_member
from tests.test_epub_readaloud_conformance import make_epub3

assert hypothesis_profile.ACTIVE_SETTINGS is not None

_OPF = 'OEBPS/content.opf'
_SIGIL = '<meta refines="#id" property="identifier-type" refines">"#pub-i">15</meta>'
_SCRIPT = '<item id="script" href="js/extra.js" media-type="application/javascript"/>'
_READERS = (alignment.read_epub_book, alignment.load_epub)


def _replace_opf(raw, before, after, path=_OPF):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        opf = archive.read(path)
    assert before in opf
    return _put_member(raw, path, opf.replace(before, after))


class EpubLoadParityTests(unittest.TestCase):
    def assert_chapters(self, raw):
        expected = extract_epub_text('book.epub', archive_bytes=raw)
        self.assertIn('Hello synthetic world.', expected)
        self.assertIn('Final synthetic paragraph.', expected)
        self.assertEqual(expected.split(), alignment.load_epub(io.BytesIO(raw)).split())
        book = alignment.read_epub_book(io.BytesIO(raw))
        self.assertEqual([('c1', 'yes'), ('c2', 'yes')], book.spine)
        self.assertEqual(['Chapter One', 'Chapter Two'], [link.title for link in book.toc])
        self.assertIn(b'Hello synthetic world.', book.get_item_with_id('c1').content)
        self.assertIn(b'Final synthetic paragraph.', book.get_item_with_id('c2').content)
        return book

    def test_only_missing_assets_disappear_from_the_book(self):
        image = '<item id="image" href="images/cover.jpg" media-type="image/jpeg"/>'
        for assets in (_SCRIPT, image, _SCRIPT + image):
            with self.subTest(assets=assets):
                book = self.assert_chapters(make_epub3(extra_manifest=assets))
                self.assertEqual(['nav', 'c1', 'c2', 'cover'], [item.id for item in book.get_items()])

    def test_parent_relative_asset_resolves_from_the_package_directory(self):
        for href in ('../js/extra.js', '%2e%2e/js/extra.js'):
            with self.subTest(href=href):
                raw = make_epub3(extra_manifest=_SCRIPT.replace('js/extra.js', href))
                self.assertIsNone(self.assert_chapters(raw).get_item_with_id('script'))
                present = _put_member(raw, 'JS/Extra.js', b'script bytes')
                self.assertEqual(b'script bytes', self.assert_chapters(present).get_item_with_id('script').content)

    def test_parent_relative_spine_member_is_required(self):
        raw = _replace_opf(make_epub3(), b'href="ch2.xhtml"', b'href="../Text/ch2.xhtml"')
        for read in _READERS:
            with self.subTest(read=read.__name__), self.assertRaisesRegex(KeyError, 'Text/ch2.xhtml'):
                read(io.BytesIO(raw))

    def test_only_unambiguous_local_file_references_are_optional(self):
        for href in ('https://example.invalid/a.js', '//example.invalid/a.js',
                     '../js/extra.js?version=1', '../js/extra.js#part', 'C%3A/extra.js', './'):
            raw = make_epub3(extra_manifest=_SCRIPT.replace('js/extra.js', href))
            for read in _READERS:
                with self.subTest(href=href, read=read.__name__), self.assertRaises((ValueError, KeyError)):
                    read(io.BytesIO(raw))

    @given(name=st.text(alphabet='abcéΩ 1#%', min_size=1, max_size=12), present=st.booleans())
    @example(name='cover', present=False)
    @example(name='Café 1', present=False)
    @example(name='Café 1', present=True)
    def test_resolved_assets_keep_their_bytes(self, name, present):
        item = f'<item id="image" href="./images/{quote(name)}.jpg" media-type="image/jpeg"/>'
        raw = make_epub3(extra_manifest=_SCRIPT + item)
        if present:
            member = unicodedata.normalize('NFD', f'OEBPS/Images/{name}.jpg')
            raw = _put_member(raw, member, b'image bytes')
        book = alignment.read_epub_book(io.BytesIO(raw))
        self.assertIsNone(book.get_item_with_id('script'))
        image = book.get_item_with_id('image')
        if present:
            self.assertEqual(b'image bytes', image.content)
        else:
            self.assertIsNone(image)

    def test_a_missing_asset_cannot_hide_duplicate_ids_or_dangling_references(self):
        duplicate = make_epub3(extra_manifest=_SCRIPT.replace('id="script"', 'id="cover"'))
        dangling = _replace_opf(make_epub3(extra_manifest=_SCRIPT), b'</spine>',
                                b'<itemref idref="ghost" linear="no"/></spine>')
        for raw, reason in ((duplicate, "duplicate manifest id 'cover'"), (dangling, 'missing document: ghost')):
            for read in _READERS:
                with self.subTest(reason=reason, read=read.__name__), self.assertRaisesRegex(ValueError, reason):
                    read(io.BytesIO(raw))

    def test_missing_assets_do_not_promote_a_second_ncx(self):
        raw = navigation_epub(omit_nav_member=True, include_ncx=True)
        raw = _replace_opf(raw, b'toc.ncx', b'missing.ncx', 'book.opf')
        second = b'<item id="other" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
        raw = _replace_opf(raw, b'</manifest>', _SCRIPT.encode() + second + b'</manifest>', 'book.opf')
        book = alignment.read_epub_book(io.BytesIO(raw))
        self.assertIsNotNone(book.get_item_with_id('other'))
        self.assertEqual([], book.toc)
        self.assertEqual('Story begins. Story ends.', ' '.join(alignment.load_epub(io.BytesIO(raw)).split()))

    def test_spine_members_remain_required_even_when_non_linear(self):
        for media in ('application/xhtml+xml', 'image/jpeg', 'application/javascript'):
            for linear in ('yes', 'no'):
                item = f'<item id="extra" href="gone" media-type="{media}"/>'
                ref = f'<itemref idref="extra" linear="{linear}"/>'
                raw = _replace_opf(make_epub3(extra_manifest=item), b'</spine>', ref.encode() + b'</spine>')
                for read in _READERS:
                    with self.subTest(media=media, linear=linear, read=read.__name__), \
                            self.assertRaisesRegex(KeyError, 'OEBPS/gone'):
                        read(io.BytesIO(raw))

    def test_unsafe_or_ambiguous_assets_are_not_missing(self):
        for href in ('../../gone', '%2e%2e/%2e%2e/gone', '/gone', '%2Fgone', 'x%5Cgone', 'a%00b',
                     '../../escape.js', '/etc/passwd'):
            item = f'<item id="image" href="{href}" media-type="image/jpeg"/>'
            raw = make_epub3(extra_manifest=item)
            for read in _READERS:
                with self.subTest(href=href, read=read.__name__), \
                        self.assertRaisesRegex(ValueError, 'Unsafe EPUB archive member'):
                    read(io.BytesIO(raw))
        raw = make_epub3(extra_manifest=_SCRIPT)
        for spelling in ('Extra.js', 'EXTRA.js'):
            raw = _put_member(raw, 'OEBPS/js/' + spelling, b'script')
        for read in _READERS:
            with self.subTest(read=read.__name__), self.assertRaises(epub_package.EpubAmbiguousResourceError):
                read(io.BytesIO(raw))

    def test_sigil_repair_keeps_the_metadata_and_chapters(self):
        raw = make_epub3(extra_metadata=_SIGIL, extra_manifest=_SCRIPT)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            _, _, details = epub_package.get_epub_package(archive, include_details=True)
            self.assertTrue(details['narrow_refines_repair_applied'])
        book = self.assert_chapters(raw)
        valid = make_epub3(extra_metadata='<meta refines="#id" property="identifier-type">15</meta>')
        self.assertEqual(alignment.read_epub_book(io.BytesIO(valid)).metadata, book.metadata)

    def test_valid_text_that_mentions_the_marker_stays_intact(self):
        text = 'Literal refines">"#pub-i" text'
        raw = make_epub3(extra_metadata=f'<dc:description>{text}</dc:description>')
        with patch.object(epub_package, 'repair_sigil_opf_identifier', side_effect=AssertionError):
            book = self.assert_chapters(raw)
        self.assertEqual(text, book.get_metadata('DC', 'description')[0][0])

    def test_repair_does_not_accept_other_broken_metadata(self):
        other = '<meta property="identifier-type" refines"#pub-id">15</meta>'
        for metadata, error in ((other, alignment.EpubMarkupRefusal), (_SIGIL + '<extra>', ET.ParseError)):
            raw = make_epub3(extra_metadata=metadata)
            for read in _READERS:
                with self.subTest(metadata=metadata, read=read.__name__), self.assertRaises(error):
                    read(io.BytesIO(raw))
