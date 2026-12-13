"""Non-linear EPUB spine documents are skipped by every narration path (#2350).

Synthetic prose only. Extraction, ``alexandria_alignment.load_epub`` and
read-aloud must make the same decision about a ``linear="no"`` spine document:
it is outside the primary reading order, so it is never narrated, and the
extraction report names the skip reason. A stale script saved from a prior
import still contains that text; read-aloud must fail closed rather than place
the audio against the wrong document.
"""
import io
from pathlib import Path
import tempfile
import unittest
import zipfile
import xml.etree.ElementTree as ET

from tests.test_epub_readaloud import _put_member

from epub_package import (EpubAmbiguousResourceError, EpubMissingSpineResourceError,
                          is_linear_spine_item)
import alexandria_alignment
from epub_readaloud import build_epub_readaloud, get_spine_documents
from routers.script import extract_epub_text


PROSE = {
    'one': 'Alpha chapter walks here.',
    'two': 'Beta notes stay outside.',
    'three': 'Gamma chapter closes.',
    'note': 'Delta manifest-only words.',
}


def _epub(*, spine_refs=None, omit=(), extra_members=None, nav_in_spine=False,
          nav_linear=None, extra_manifest=''):
    """Synthetic EPUB 3 under OPS/ with navigation labels equal to the prose.

    Matching labels keep extraction from inserting a title, so the extracted
    text is exactly the body prose of the narrated documents.
    """
    if spine_refs is None:
        spine_refs = ['<itemref idref="one"/>', '<itemref idref="two"/>',
                      '<itemref idref="three"/>']
    nav_member = 'OPS/nav.xhtml'
    nav = ('<html xmlns="http://www.w3.org/1999/xhtml" '
           'xmlns:epub="http://www.idpf.org/2007/ops"><body><nav epub:type="toc"><ol>'
           + ''.join(f'<li><a href="{name}.xhtml">{PROSE[name]}</a></li>'
                     for name in ('one', 'two', 'three'))
           + '</ol></nav></body></html>')
    manifest = ('<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" '
                'properties="nav"/>'
                '<item id="one" href="one.xhtml" media-type="application/xhtml+xml"/>'
                '<item id="two" href="two.xhtml" media-type="application/xhtml+xml"/>'
                '<item id="three" href="three.xhtml" media-type="application/xhtml+xml"/>'
                + extra_manifest)
    spine = ''
    if nav_in_spine:
        linear = f' linear="{nav_linear}"' if nav_linear is not None else ''
        spine += f'<itemref idref="nav"{linear}/>'
    spine += ''.join(spine_refs)
    package = ('<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
               'unique-identifier="uid"><metadata '
               'xmlns:dc="http://purl.org/dc/elements/1.1/">'
               '<dc:identifier id="uid">urn:test:2350</dc:identifier>'
               '<dc:title>Synthetic</dc:title><dc:language>en</dc:language>'
               f'</metadata><manifest>{manifest}</manifest><spine>{spine}</spine></package>')
    members = {
        'OPS/one.xhtml': ('<html xmlns="http://www.w3.org/1999/xhtml"><head>'
                          '<title>One</title></head><body><p>'
                          + PROSE['one'] + '</p></body></html>'),
        'OPS/two.xhtml': ('<html xmlns="http://www.w3.org/1999/xhtml"><head>'
                          '<title>Two</title></head><body><p>'
                          + PROSE['two'] + '</p></body></html>'),
        'OPS/three.xhtml': ('<html xmlns="http://www.w3.org/1999/xhtml"><head>'
                            '<title>Three</title></head><body><p>'
                            + PROSE['three'] + '</p></body></html>'),
        nav_member: nav,
    }
    omit = set(omit)
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as archive:
        archive.writestr('mimetype', 'application/epub+zip')
        archive.writestr(
            'META-INF/container.xml',
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr('OPS/content.opf', package)
        for name, data in members.items():
            if name not in omit:
                archive.writestr(name, data)
        for name, data in (extra_members or {}).items():
            archive.writestr(name, data)
    return output.getvalue()


def _extract(raw):
    return extract_epub_text('synthetic.epub', archive_bytes=raw,
                             include_report=True)


def _script_entries(texts):
    entries = []
    for index, text in enumerate(texts):
        entries.append({'index': index, 'prepared_text': text,
                        'start_frame': index * 24000,
                        'end_frame': (index + 1) * 24000,
                        'sample_rate': 24000})
    return entries


def _build(raw, texts):
    return build_epub_readaloud(
        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbx',
        audio_filename='audiobook.mp3', script_entries=_script_entries(texts))


NON_LINEAR_SPINE = ['<itemref idref="one"/>',
                    '<itemref idref="two" linear="no"/>',
                    '<itemref idref="three"/>']


class EpubNonLinearSpineTests(unittest.TestCase):
    def test_non_linear_document_is_skipped_and_reported(self):
        text, report = _extract(_epub(spine_refs=NON_LINEAR_SPINE))
        self.assertIn(PROSE['one'], text)
        self.assertIn(PROSE['three'], text)
        self.assertNotIn(PROSE['two'], text)
        self.assertLess(text.index(PROSE['one']), text.index(PROSE['three']))
        spine = [row for row in report['rows'] if row['kind'] == 'spine']
        self.assertEqual(['included', 'non_linear_spine_item', 'included'],
                         [row['reason'] for row in spine])
        self.assertEqual('OPS/two.xhtml', spine[1]['resource'])
        targets = [row for row in report['rows']
                   if row['kind'] == 'navigation_target'
                   and row.get('resource') == 'OPS/two.xhtml']
        self.assertTrue(targets)
        self.assertEqual({'non_linear_spine_item'},
                         {row['reason'] for row in targets})

    def test_missing_explicit_and_malformed_linear_values_are_narrated(self):
        # Only the exact EPUB value ``no`` leaves the reading order. A missing
        # attribute defaults to ``yes``; explicit ``yes`` is linear; every
        # other value is outside the EPUB vocabulary and keeps the historic
        # "narrate" outcome in both paths.
        for attribute in (None, 'yes', '', 'maybe', 'No', 'NO', ' no '):
            with self.subTest(linear=attribute):
                ref = ('<itemref idref="two" linear="%s"/>' % attribute
                       if attribute is not None else '<itemref idref="two"/>')
                raw = _epub(spine_refs=['<itemref idref="one"/>', ref, '<itemref idref="three"/>'])
                text, report = _extract(raw)
                with tempfile.TemporaryDirectory() as tmp:
                    source = Path(tmp) / 'linear.epub'
                    source.write_bytes(raw)
                    self.assertIn(PROSE['two'], alexandria_alignment.load_epub(str(source)))
                self.assertIn(PROSE['two'], text)
                two = next(row for row in report['rows']
                           if row['kind'] == 'spine' and row['item_id'] == 'two')
                self.assertEqual('included', two['reason'])

    def test_is_linear_spine_item_is_the_one_shared_rule(self):
        for itemref, expected in (({}, True), ({'linear': 'yes'}, True),
                                  ({'linear': 'no'}, False),
                                  ({'linear': 'No'}, True),
                                  ({'linear': ''}, True)):
            with self.subTest(itemref=itemref):
                self.assertEqual(expected, is_linear_spine_item(itemref))

    def test_spine_order_and_manifest_membership_are_preserved(self):
        # Nav links follow the body order, but the spine puts THREE first and
        # the manifest lists an unspined ``note`` item. Only spine order and
        # membership decide narration.
        raw = _epub(
            extra_manifest='<item id="note" href="note.xhtml" '
                           'media-type="application/xhtml+xml"/>',
            extra_members={'OPS/note.xhtml': (
                '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>'
                + PROSE['note'] + '</p></body></html>')},
            spine_refs=['<itemref idref="three"/>',
                        '<itemref idref="two" linear="no"/>',
                        '<itemref idref="one"/>'])
        text, report = _extract(raw)
        self.assertLess(text.index(PROSE['three']), text.index(PROSE['one']))
        self.assertNotIn(PROSE['two'], text)
        self.assertNotIn(PROSE['note'], text)
        self.assertFalse(any(row.get('item_id') == 'note'
                             for row in report['rows'] if row['kind'] == 'spine'))

    def test_in_spine_navigation_with_linear_no_keeps_the_navigation_reason(self):
        raw = _epub(spine_refs=NON_LINEAR_SPINE, nav_in_spine=True, nav_linear='no')
        text, report = _extract(raw)
        _, built = _build(raw, [PROSE['one'], PROSE['three']])
        self.assertEqual(['OPS/two.xhtml'], [item['resource'] for item in built['skipped_spine_items']])
        self.assertNotIn(PROSE['two'], text)
        nav_row = next(row for row in report['rows']
                       if row['kind'] == 'spine' and row['item_id'] == 'nav')
        self.assertEqual('navigation_document', nav_row['reason'])

    def test_a_missing_non_linear_member_still_refuses(self):
        raw = _epub(spine_refs=NON_LINEAR_SPINE, omit=('OPS/two.xhtml',))
        with self.assertRaises(EpubMissingSpineResourceError) as extracted:
            _extract(raw)
        self.assertIn('spine index 1', str(extracted.exception))
        self.assertIn("'OPS/two.xhtml'", str(extracted.exception))
        with self.assertRaises(EpubMissingSpineResourceError):
            _build(raw, [PROSE['one'], PROSE['three']])

    def test_an_ambiguous_non_linear_member_still_refuses(self):
        raw = _epub(
            spine_refs=NON_LINEAR_SPINE, omit=('OPS/two.xhtml',),
            extra_members={'OPS/Two.xhtml': b'<html/>', 'OPS/TWO.xhtml': b'<html/>'})
        with self.assertRaises(EpubAmbiguousResourceError):
            _extract(raw)
        with self.assertRaises(EpubAmbiguousResourceError):
            _build(raw, [PROSE['one'], PROSE['three']])

    def test_extraction_alignment_and_readaloud_agree_on_narrated_chapters(self):
        raw = _epub(spine_refs=NON_LINEAR_SPINE)
        text, _report = _extract(raw)
        chapters = [part for part in text.split('\n\n') if part]
        self.assertEqual([PROSE['one'], PROSE['three']], chapters)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'non-linear.epub'
            source.write_bytes(raw)
            aligned = alexandria_alignment.load_source(str(source))
        self.assertIn(PROSE['one'], aligned)
        self.assertIn(PROSE['three'], aligned)
        self.assertNotIn(PROSE['two'], aligned)
        self.assertLess(aligned.index('Alpha'), aligned.index('Gamma'))

        epub_bytes, report = _build(raw, chapters)
        self.assertEqual(2, report['spine_documents'])
        self.assertIn('non_linear_spine_item', _report['content_policy'])
        self.assertEqual([('OPS/two.xhtml', 'non_linear_spine_item')],
                         [(item['resource'], item['reason']) for item in report['skipped_spine_items']])
        with zipfile.ZipFile(io.BytesIO(epub_bytes)) as archive:
            names = set(archive.namelist())
            # Export may add XHTML declarations. The content and spine
            # attribute survive, and only narrated documents get overlays.
            self.assertIn(PROSE['two'], archive.read('OPS/two.xhtml').decode())
            opf = ET.fromstring(archive.read('OPS/content.opf'))
            self.assertEqual('no', opf.find(".//{*}itemref[@idref='two']").get('linear'))
            self.assertIsNone(opf.find(".//{*}item[@id='two']").get('media-overlay'))
            self.assertIn('OPS/two.xhtml', names)
            self.assertNotIn('OPS/two.smil', names)
            self.assertEqual({'OPS/one.smil', 'OPS/three.smil'},
                             {name for name in names if name.endswith('.smil')})

    def test_a_stale_script_from_a_prior_import_fails_closed(self):
        # Prior imports narrated the non-linear document into the saved script.
        # Read-aloud now skips it; the saved text no longer has a document to
        # map against, so the build refuses instead of placing its audio on the
        # wrong chapter.
        for auxiliary in ('one', 'two', 'three'):
            with self.subTest(auxiliary=auxiliary):
                refs = [f'<itemref idref="{key}" linear="no"/>' if key == auxiliary
                        else f'<itemref idref="{key}"/>' for key in ('one', 'two', 'three')]
                raw = _epub(spine_refs=refs)
                reason = ('outside spine coverage' if auxiliary == 'three'
                          else 'No unambiguous synchronization')
                with self.assertRaisesRegex(ValueError, reason):
                    _build(raw, [PROSE['one'], PROSE['two'], PROSE['three']])

    def test_itemref_outside_spine_is_ignored(self):
        raw = _epub(spine_refs=['<itemref idref="one"/>'])
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            package = archive.read('OPS/content.opf')
        raw = _put_member(raw, 'OPS/content.opf', package.replace(
            b'</metadata>', b'<itemref idref="two"/></metadata>'))
        self.assertEqual(PROSE['one'], _extract(raw)[0])
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'stray.epub'
            source.write_bytes(raw)
            aligned = alexandria_alignment.load_epub(str(source))
            self.assertIn(PROSE['one'], aligned)
            self.assertNotIn(PROSE['two'], aligned)
        self.assertEqual(['one'], [row['idref'] for row in get_spine_documents(raw)[4]])
        _build(raw, [PROSE['one']])

    def test_a_nav_plus_only_a_non_linear_chapter_is_not_navigation_only(self):
        # The non-linear chapter is a declared text document even though it is
        # not narrated. The import is empty, but it is not a navigation-only
        # book, so the generic empty refusal (not the navigation-only message)
        # is the truthful outcome.
        text, report, navigation_only = extract_epub_text(
            'synthetic.epub', archive_bytes=_epub(
                spine_refs=['<itemref idref="two" linear="no"/>'],
                nav_in_spine=True),
            include_report=True, include_navigation_only=True)
        self.assertEqual('', text)
        self.assertFalse(navigation_only)

    def test_a_normal_book_without_linear_attributes_is_unchanged(self):
        raw = _epub()
        text, report = _extract(raw)
        self.assertIn(PROSE['one'], text)
        self.assertIn(PROSE['two'], text)
        self.assertIn(PROSE['three'], text)
        self.assertEqual(['included', 'included', 'included'],
                         [row['reason'] for row in report['rows']
                          if row['kind'] == 'spine'])
        _epub_bytes, built = _build(
            raw, [PROSE['one'], PROSE['two'], PROSE['three']])
        self.assertEqual(3, built['spine_documents'])

    def test_readaloud_spine_carries_the_shared_linear_decision(self):
        _opf, _package, _namespace, _manifest, spine, _meta = get_spine_documents(
            _epub(spine_refs=NON_LINEAR_SPINE))
        self.assertEqual([True, False, True],
                         [item['linear'] for item in spine])


if __name__ == '__main__':
    unittest.main()
