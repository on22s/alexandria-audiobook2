"""#2561: extraction and read-aloud agree that XHTML ``<head>`` is not spoken.

Read-aloud never narrates an XHTML ``head`` (a reading system parses the
document as XML and does not render it). Extraction used to narrate any text
in it other than ``<title>``, so a stray ``<p>`` in the head became audio the
read-along export could not place and the export refused the book. These
fixtures check the text both sides produce, and that the export builds from
the extracted script, for every shape the head can take - including the
older-book fallback where the only body sits inside the head - plus the
controls that must stay narrated or unchanged.

Synthetic CPU-only fixtures.
"""
import unittest

from epub_readaloud import build_epub_readaloud, get_xhtml_segments, validate_epub_readaloud
from generate_script import split_into_chunks
from routers.script import (_get_epub_toc_title_decisions, extract_epub_text,
                            get_epub_resource_text_with_anchors)
from tests.test_epub_readaloud_multibody import XHTML_NS, _aligned_rows, _make_epub, _script_entries


X = XHTML_NS


def _extract(raw):
    return extract_epub_text('synthetic.epub', archive_bytes=raw)


def _export(raw, extracted):
    """Build and validate the read-along export from the extracted script."""
    chunks = split_into_chunks(extracted)
    for qwen in (False, True):
        result, _report = build_epub_readaloud(
            retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=_script_entries(chunks),
            aligned_rows=_aligned_rows(chunks) if qwen else None)
        validate_epub_readaloud(result)


class StrayHeadContentTests(unittest.TestCase):
    """Text inside an XHTML head is never narrated, wherever the head is."""

    CASES = (
        # The issue's reproduction.
        ('paragraph', f'<html xmlns="{X}"><head><p>STRAY</p></head>'
                      '<body><p>Alpha.</p></body></html>', 'Alpha.', 'Alpha.'),
        ('bare-text', f'<html xmlns="{X}"><head>STRAY<title>T</title>'
                      '<meta charset="utf-8"/></head><body><p>Alpha.</p></body></html>',
         'Alpha.', 'Alpha.'),
        ('div-beside-link', f'<html xmlns="{X}"><head><div>STRAY</div>'
                            '<link rel="stylesheet" href="s.css"/></head>'
                            '<body><p>Alpha.</p></body></html>', 'Alpha.', 'Alpha.'),
        ('nested-in-body', f'<html xmlns="{X}"><body><div><head><p>STRAY</p></head></div>'
                           '<p>Alpha.</p></body></html>', 'Alpha.', 'Alpha.'),
        ('inline-in-paragraph', f'<html xmlns="{X}"><body>'
                                '<p>Alpha <head>STRAY</head>beta.</p></body></html>',
         'Alpha beta.', 'Alpha beta.'),
        ('prefixed-xhtml', f'<h:html xmlns:h="{X}"><h:head><h:p>STRAY</h:p></h:head>'
                           '<h:body><h:p>Alpha.</h:p></h:body></h:html>', 'Alpha.', 'Alpha.'),
    )

    def test_extraction_omits_head_text_and_the_export_builds(self):
        for name, document, expected, toc in self.CASES:
            with self.subTest(case=name):
                raw = _make_epub(document, toc_label=toc)
                extracted = _extract(raw)
                self.assertEqual(expected, extracted)
                _root, _segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(expected, full)
                _export(raw, extracted)


class BodyInsideHeadTests(unittest.TestCase):
    """Older books can put their only body inside the head.

    Read-aloud narrates that body only when nothing outside the head speaks,
    and then only that body; extraction must choose the same text.
    """

    CASES = (
        ('stray-beside-body', f'<html xmlns="{X}"><head><p>STRAY</p>'
                              '<body><p>Alpha.</p></body></head></html>'),
        ('head-root-stray', f'<head xmlns="{X}"><p>STRAY</p>'
                            '<body><p>Alpha.</p></body></head>'),
        ('spoken-flow-wins', f'<html xmlns="{X}"><head><body><p>STRAY</p></body></head>'
                             '<p>Alpha.</p></html>'),
        ('second-body-in-head', f'<html xmlns="{X}"><head><body><p>Alpha.</p></body>'
                                '<body><p>STRAY</p></body></head></html>'),
        ('hidden-body-skipped', f'<html xmlns="{X}"><head><body hidden=""><p>STRAY</p></body>'
                                '<body><p>Alpha.</p></body></head></html>'),
        ('body-under-hidden-wrapper', f'<html xmlns="{X}"><head><div hidden="">'
                                      '<body><p>STRAY</p></body></div>'
                                      '<body><p>Alpha.</p></body></head></html>'),
        # Control: already agreed before #2561.
        ('only-body', f'<html xmlns="{X}"><head><title>Metadata</title>'
                      '<body><p>Alpha.</p></body></head></html>'),
    )

    def test_extraction_takes_the_body_read_aloud_falls_back_to(self):
        for name, document in self.CASES:
            with self.subTest(case=name):
                # A label the body does not say, so an empty extraction shows
                # as the bare label instead of being papered over by it.
                raw = _make_epub(document, toc_label='Chapter One')
                extracted = _extract(raw)
                self.assertEqual('Chapter One\n\nAlpha.', extracted)
                _root, _segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual('Alpha.', full)
                _export(raw, extracted)


class NavigationLabelTests(unittest.TestCase):
    def test_head_text_no_longer_stands_in_for_a_missing_title(self):
        # The label used to count as "already present" because the head said
        # it, so it was never inserted and the export could not place it.
        document = (f'<html xmlns="{X}"><head><p>Chapter One</p></head>'
                    '<body><p>Alpha.</p></body></html>')
        # The decision read-aloud also asks when it maps inserted titles.
        text, anchors, _counts, _stats = get_epub_resource_text_with_anchors(
            document.encode('utf-8'), 'OEBPS/ch1.xhtml', 'application/xhtml+xml', set())
        self.assertEqual('Alpha.', text)
        decisions = _get_epub_toc_title_decisions(text, anchors, [(None, 'Chapter One')])
        self.assertEqual(['insert_navigation_label'], [row['reason'] for row in decisions])
        raw = _make_epub(document, toc_label='Chapter One')
        extracted = _extract(raw)
        self.assertEqual('Chapter One\n\nAlpha.', extracted)
        _export(raw, extracted)

    def test_a_label_missing_from_the_body_is_still_inserted(self):
        raw = _make_epub(f'<html xmlns="{X}"><head><title>T</title></head>'
                         '<body><p>Alpha.</p></body></html>', toc_label='Chapter One')
        self.assertEqual('Chapter One\n\nAlpha.', _extract(raw))


class NotHeadMetadataControls(unittest.TestCase):
    """Shapes that must keep being narrated exactly as before."""

    def test_head_outside_the_xhtml_namespace_is_narrated(self):
        for name, inner in (('foreign-default', '<head xmlns="urn:fiction">rises</head>'),
                            ('uppercase', '<HEAD>rises</HEAD>')):
            with self.subTest(case=name):
                # The real head engages the XML pass, which must still keep
                # these two.
                raw = _make_epub(f'<html xmlns="{X}"><head><title>T</title></head><body>'
                                 f'<p>Creek {inner} now.</p></body></html>',
                                 toc_label='Creek rises now.')
                extracted = _extract(raw)
                self.assertEqual('Creek rises now.', extracted)
                _root, _segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(extracted, full)
                _export(raw, extracted)

    def test_text_html_extraction_is_unchanged(self):
        # An HTML parser renders stray head flow content in the body, so the
        # legacy text/html extractor keeps narrating it (as for `hidden`).
        raw = _make_epub(f'<html xmlns="{X}"><head><p>STRAY</p></head>'
                         '<body><p>Alpha.</p></body></html>',
                         media_type='text/html', toc_label='Alpha.')
        self.assertEqual('STRAY\n\nAlpha.', _extract(raw))

    def test_malformed_xhtml_is_narrated_as_before_not_refused(self):
        raw = _make_epub(f'<html xmlns="{X}"><head><p>STRAY</p></head>'
                         '<body><p>Alpha.<br></p></body></html>', toc_label='Alpha.')
        self.assertEqual('STRAY\n\nAlpha.', _extract(raw))


if __name__ == '__main__':
    unittest.main()
