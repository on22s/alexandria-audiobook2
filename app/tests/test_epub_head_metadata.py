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
import io
import unittest
import zipfile

from epub_readaloud import build_epub_readaloud, get_xhtml_segments, validate_epub_readaloud
from generate_script import split_into_chunks
from routers.script import (_get_epub_toc_title_decisions, extract_epub_text,
                            get_epub_resource_text_with_anchors)
from tests.test_epub_readaloud_multibody import XHTML_NS, _aligned_rows, _make_epub, _script_entries


X = XHTML_NS


def _extract(raw):
    return extract_epub_text('synthetic.epub', archive_bytes=raw)


def _make_epub_to(document, fragment, label='Chapter One'):
    """The synthetic book with its one TOC entry pointing at ``#fragment``."""
    raw = _make_epub(document, toc_label=label)
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as source, \
            zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == 'OEBPS/nav.xhtml':
                data = data.replace(b'href="ch1.xhtml"',
                                    f'href="ch1.xhtml#{fragment}"'.encode('utf-8'))
            target.writestr(info, data)
    return buffer.getvalue()


def _report_rows(raw, *kinds):
    text, report = extract_epub_text('synthetic.epub', archive_bytes=raw, include_report=True)
    return text, [row for row in report['rows'] if row['kind'] in kinds]


def _resource(document, anchor_ids=()):
    return get_epub_resource_text_with_anchors(
        document.encode('utf-8'), 'OEBPS/ch1.xhtml', 'application/xhtml+xml', set(anchor_ids))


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


H = f'<html xmlns="{X}">'
# An external DTD lets Expat accept ``&nbsp;``, which ElementTree (and so
# read-aloud) refuses as an undefined entity: the one shape where read-aloud
# has no decision for extraction to share.
DTD = ('<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
       '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">')


class HeadAnchorTests(unittest.TestCase):
    """A TOC target inside an omitted head resolves where the head was (F1)."""

    START_CASES = (
        ('empty-anchor', H + '<head><title>T</title><a id="c1"/></head>'
                         '<body><p>Alpha.</p></body></html>'),
        ('text-anchor', H + '<head><p id="c1">Chapter One</p></head>'
                        '<body><p>Alpha.</p></body></html>'),
        ('anchor-on-head', H + '<head id="c1"><title>T</title></head>'
                           '<body><p>Alpha.</p></body></html>'),
        ('name-anchor', H + '<head><a name="c1"/></head><body><p>Alpha.</p></body></html>'),
        ('prefixed-head', f'<h:html xmlns:h="{X}"><h:head><h:a id="c1"/></h:head>'
                          '<h:body><h:p>Alpha.</h:p></h:body></h:html>'),
        ('fallback-anchor-before-body', H + '<head><a id="c1"/>'
                                        '<body><p>Alpha.</p></body></head></html>'),
        ('fallback-anchor-on-html', f'<html xmlns="{X}" id="c1"><head>'
                                    '<body><p>Alpha.</p></body></head></html>'),
        ('fallback-nested-head', H + '<head><body><head><a id="c1"/></head>'
                                 '<p>Alpha.</p></body></head></html>'),
    )

    def test_the_label_is_inserted_at_the_cut_point_and_the_export_builds(self):
        for name, document in self.START_CASES:
            with self.subTest(case=name):
                raw = _make_epub_to(document, 'c1')
                extracted, rows = _report_rows(raw, 'navigation_target')
                self.assertEqual('Chapter One\n\nAlpha.', extracted)
                self.assertEqual([('c1', 0, 'insert_navigation_label')],
                                 [(row['fragment'], row['position'], row['reason']) for row in rows])
                _root, _segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual('Alpha.', full)
                _export(raw, extracted)

    def test_a_head_anchor_resolves_like_a_body_anchor_at_the_cut_point(self):
        # The same insertion main made; what the export does with a label in
        # mid-text is the existing behaviour for any anchor there.
        pairs = (
            ('mid-body', H + '<head><title>T</title></head><body><p>Alpha.</p>'
                         '<head><a id="c1"/></head><p>Beta.</p></body></html>',
             H + '<head><title>T</title></head><body><p>Alpha.</p>'
                 '<a id="c1"/><p>Beta.</p></body></html>'),
            ('second-head', H + '<head><a id="c0"/></head><body><p>Alpha.</p></body>'
                            '<head><a id="c1"/></head></html>',
             H + '<head/><body><p>Alpha.</p></body><a id="c1"/></html>'),
            ('fallback-anchor-after-body', H + '<head><body><p>Alpha.</p></body>'
                                           '<a id="c1"/></head></html>',
             H + '<head/><body><p>Alpha.</p><a id="c1"/></body></html>'),
            ('fallback-anchor-outside-after', H + '<head><body><p>Alpha.</p></body>'
                                              '</head><p id="c1">…</p></html>',
             H + '<head/><body><p>Alpha.</p><a id="c1"/></body></html>'),
        )
        for name, document, ordinary in pairs:
            with self.subTest(case=name):
                text, positions, counts, _stats = _resource(document, {'c1'})
                expected_text, expected_positions, _counts, _ = _resource(ordinary, {'c1'})
                self.assertEqual((expected_text, expected_positions), (text, positions))
                self.assertEqual({'c1': 1}, counts)

    def test_hidden_and_skipped_head_anchors_keep_their_reasons(self):
        cases = (
            ('hidden-in-head', H + '<head><p hidden="" id="c1">x</p></head>'
                               '<body><p>Alpha.</p></body></html>', 'target_in_hidden_subtree'),
            ('in-head-title', H + '<head><title id="c1">T</title></head>'
                              '<body><p>Alpha.</p></body></html>', 'unresolved_anchor'),
            ('in-head-script', H + '<head><script id="c1">x</script></head>'
                               '<body><p>Alpha.</p></body></html>', 'unresolved_anchor'),
            ('missing', H + '<head><title>T</title></head>'
                        '<body><p>Alpha.</p></body></html>', 'unresolved_anchor'),
        )
        for name, document, reason in cases:
            with self.subTest(case=name):
                raw = _make_epub_to(document, 'c1')
                extracted, rows = _report_rows(raw, 'navigation_target')
                self.assertEqual('Alpha.', extracted)
                self.assertEqual([reason], [row['reason'] for row in rows])

    def test_repeated_anchor_keeps_the_first_position_and_every_count(self):
        text, positions, counts, _ = _resource(
            H + '<head><a id="c1"/></head><body><p>Alpha.</p><p id="c1">Beta.</p></body></html>',
            {'c1'})
        # Main's exact output: the raw resource text keeps the separator
        # before the first paragraph; extract_epub_text strips it.
        self.assertEqual(('\n\nAlpha.\n\nBeta.', {'c1': 0}, {'c1': 2}), (text, positions, counts))

    def test_a_relocated_anchor_id_survives_markup_characters(self):
        for anchor in ('q"&<x', "it's"):
            with self.subTest(anchor=anchor):
                escaped = anchor.replace('&', '&amp;').replace('<', '&lt;').replace('"', '&quot;')
                text, positions, counts, _ = _resource(
                    H + f'<head><a id="{escaped}"/></head><body><p>Alpha.</p></body></html>',
                    {anchor})
                self.assertEqual(('\n\nAlpha.', {anchor: 0}, {anchor: 1}), (text, positions, counts))


class HeadBodyHiddenReportTests(unittest.TestCase):
    """Hidden content in a head body is reported as in an ordinary body (F2)."""

    def test_hidden_content_row_matches_an_ordinary_body(self):
        fallback = _make_epub(H + '<head><body><p hidden="">Secret.</p><p>Alpha.</p>'
                              '</body></head></html>', toc_label='Chapter One')
        ordinary = _make_epub(H + '<head/><body><p hidden="">Secret.</p><p>Alpha.</p>'
                              '</body></html>', toc_label='Chapter One')
        fallback_text, fallback_rows = _report_rows(fallback, 'hidden_content')
        ordinary_text, ordinary_rows = _report_rows(ordinary, 'hidden_content')
        self.assertEqual('Chapter One\n\nAlpha.', fallback_text)
        self.assertEqual(ordinary_text, fallback_text)
        self.assertEqual(1, len(ordinary_rows))
        self.assertEqual(ordinary_rows, fallback_rows)
        _export(fallback, fallback_text)

    def test_hidden_target_in_a_head_body_is_named(self):
        for name, document in (
                ('fallback', H + '<head><body><p>Alpha.</p><p hidden="" id="c1">x</p>'
                             '<p>Beta.</p></body></head></html>'),
                ('ordinary', H + '<head/><body><p>Alpha.</p><p hidden="" id="c1">x</p>'
                             '<p>Beta.</p></body></html>')):
            with self.subTest(case=name):
                raw = _make_epub_to(document, 'c1')
                extracted, rows = _report_rows(raw, 'navigation_target', 'hidden_content')
                self.assertEqual('Alpha.\n\nBeta.', extracted)
                self.assertEqual(['target_in_hidden_subtree', 'html_hidden_attribute'],
                                 [row['reason'] for row in rows])

    def test_hidden_content_in_a_stray_head_is_still_reported(self):
        raw = _make_epub(H + '<head><p hidden="">S</p><p>STRAY</p></head>'
                         '<body><p>Alpha.</p></body></html>', toc_label='Chapter One')
        extracted, rows = _report_rows(raw, 'hidden_content')
        self.assertEqual('Chapter One\n\nAlpha.', extracted)
        self.assertEqual([(1, 'line 1, <p>')],
                         [(row['omitted_elements'], row['first_location']) for row in rows])

    def test_hidden_content_outside_a_head_body_is_still_reported(self):
        raw = _make_epub(H + '<head><body><p>Alpha.</p></body></head>'
                         '<p hidden="">Secret.</p></html>', toc_label='Chapter One')
        extracted, rows = _report_rows(raw, 'hidden_content')
        self.assertEqual('Chapter One\n\nAlpha.', extracted)
        self.assertEqual([1], [row['omitted_elements'] for row in rows])


class HeadBodyDecisionTests(unittest.TestCase):
    """Extraction takes read-aloud's head-body decision (F3, F4)."""

    AGREE = (
        # The ornament has no words; the label is not in the body, so an
        # extraction that kept the ornament instead of the body shows.
        ('ornament-after', H + '<head><title/><body><p>Rail arrives.</p></body></head>'
                           '<p>…</p></html>', 'Rail arrives.'),
        ('ornament-before', H + '<p>…</p><head><body><p>Alpha.</p></body></head></html>',
         'Alpha.'),
        ('outer-body-first', H + '<body><p>Alpha.</p></body>'
                             '<head><body><p>Inner.</p></body></head></html>', 'Alpha.'),
        ('prefixed-script-outside', f'<html xmlns="{X}" xmlns:x="{X}"><head><body><p>Alpha.</p>'
                                    '</body></head><x:script>code</x:script></html>', 'Alpha.'),
        ('loose-text-outside', H + '<head><body><p>Alpha.</p></body></head>Loose words</html>',
         'Alpha.'),
        ('svg-title-outside', H + '<head><body><p>Alpha.</p></body></head><svg '
                              'xmlns="http://www.w3.org/2000/svg"><title>Fig</title></svg></html>',
         'Alpha.'),
    )

    def test_extraction_and_read_aloud_choose_the_same_text(self):
        for name, document, spoken in self.AGREE:
            with self.subTest(case=name):
                raw = _make_epub(document, toc_label='Chapter One')
                extracted = _extract(raw)
                self.assertEqual(f'Chapter One\n\n{spoken}', extracted)
                _root, _segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(spoken, full)
                _export(raw, extracted)

    def test_prefixed_script_beside_spoken_flow_is_unchanged(self):
        # Leftover: extraction still narrates <x:script>; the fallback must
        # not make it worse by dropping the flow.
        raw = _make_epub(f'<html xmlns="{X}" xmlns:x="{X}"><head><body><p>Inner.</p></body>'
                         '</head><p>Alpha.</p><x:script>code</x:script></html>',
                         toc_label='Chapter One')
        self.assertEqual('Chapter One\n\nAlpha.code', _extract(raw))

    def test_without_a_read_aloud_tree_the_extracted_words_decide(self):
        # Read-aloud refuses these documents (undefined entity), so there is
        # no decision to share; extraction keeps narrating the chapter.
        cases = (
            ('silent-flow', DTD + H + '<head><body><p>Alpha&nbsp;one.</p></body></head></html>',
             'Chapter One\n\nAlpha one.'),
            ('spoken-flow', DTD + H + '<head><body><p>Inner.</p></body></head>'
                            '<p>Alpha&nbsp;one.</p></html>', 'Chapter One\n\nAlpha one.'),
            ('outer-silent-body-first', DTD + H + '<body><p>&nbsp;</p></body>'
                                        '<head><body><p>Inner.</p></body></head></html>',
             'Chapter One'),
            ('label-not-said', DTD + H + '<head><body><p>Alpha&nbsp;one.</p></body></head>'
                               '<p>&nbsp;…</p></html>', 'Chapter One\n\nAlpha one.'),
        )
        for name, document, expected in cases:
            with self.subTest(case=name):
                raw = _make_epub(document, toc_label='Chapter One')
                self.assertEqual(expected, _extract(raw))
                with self.assertRaisesRegex(ValueError, 'malformed'):
                    get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')


class OmittedHeadTextReportTests(unittest.TestCase):
    """Text dropped as XHTML head metadata gets its own report row (N2)."""

    def _rows(self, document):
        raw = _make_epub(document, toc_label='Chapter One')
        return _report_rows(raw, 'omitted_content', 'spine')

    def test_dropped_head_text_is_reported(self):
        cases = (
            ('stray', H + '<head><p>STRAY</p></head><body><p>Alpha.</p></body></html>',
             'Chapter One\n\nAlpha.', 'line 1', False, 'included'),
            ('head-only', H + '<head><p>Only words.</p></head></html>',
             'Chapter One', 'line 1', False, 'navigation_label_only'),
            ('later-line', H + '\n<head>\n<title>T</title>\n<p>STRAY</p></head>\n'
                           '<body><p>Alpha.</p></body></html>',
             'Chapter One\n\nAlpha.', 'line 4', False, 'included'),
            ('outside-head-body', H + '<head><body><p>Alpha.</p></body></head>'
                                  'Loose words</html>',
             'Chapter One\n\nAlpha.', 'line 1', True, 'included'),
        )
        for name, document, expected, location, head_body_only, spine in cases:
            with self.subTest(case=name):
                text, rows = self._rows(document)
                self.assertEqual(expected, text)
                self.assertEqual([('omitted_content', 'xhtml_head_not_spoken', location,
                                   head_body_only), ('spine', spine)],
                                 [(row['kind'], row['reason'], row['first_location'],
                                   row['head_body_only']) if row['kind'] == 'omitted_content'
                                  else (row['kind'], row['reason']) for row in rows])

    def test_heads_without_spoken_text_have_no_row(self):
        cases = (
            ('title-only', H + '<head><title>T</title><meta charset="utf-8"/></head>'
                           '<body><p>Alpha.</p></body></html>'),
            ('script-style', H + '<head><script>x</script><style>p{}</style></head>'
                             '<body><p>Alpha.</p></body></html>'),
            ('hidden-only', H + '<head><p hidden="">S</p></head><body><p>Alpha.</p></body></html>'),
            ('head-body-only', H + '<head><title>T</title><body><p>Alpha.</p></body>'
                               '</head></html>'),
            ('no-head', H + '<body><p>Alpha.</p></body></html>'),
        )
        for name, document in cases:
            with self.subTest(case=name):
                text, rows = self._rows(document)
                self.assertEqual('Chapter One\n\nAlpha.', text)
                self.assertEqual(['spine'], [row['kind'] for row in rows])


class HeadHintTests(unittest.TestCase):
    """The XML pass is engaged by a head element name, not by prose (N1)."""

    def test_prose_containing_head_does_not_change_extraction(self):
        # An internal DTD subset leaks ']>' on the tolerant path (a
        # pre-existing leftover). Whether it leaks must not depend on prose.
        outputs = []
        for word in ('ahead', 'on'):
            raw = _make_epub(f'<!DOCTYPE html [<!ENTITY e "x">]>{H}<body><p>Go {word}.</p>'
                             '</body></html>', toc_label='Chapter One')
            outputs.append(_extract(raw).replace(word, 'WORD'))
        self.assertEqual(outputs[0], outputs[1])

    def test_every_spelling_of_a_head_start_tag_engages_the_cut(self):
        for name, document in (
                ('newline', H + '<head\nid="h"><p>STRAY</p></head><body><p>Alpha.</p></body></html>'),
                ('tab', H + '<head\t><p>STRAY</p></head><body><p>Alpha.</p></body></html>'),
                ('prefixed', f'<html xmlns="{X}" xmlns:h="{X}"><h:head><h:p>STRAY</h:p></h:head>'
                             '<body><p>Alpha.</p></body></html>'),
                ('self-closing-then-nested', H + '<head/><body><div><head><p>STRAY</p></head>'
                                             '</div><p>Alpha.</p></body></html>')):
            with self.subTest(case=name):
                text, _positions, _counts, _stats = _resource(document)
                self.assertEqual('Alpha.', text)


class PostFreezeMutantTests(unittest.TestCase):
    """Added after the round-2 freeze: each kills a mutant the frozen file let survive."""

    def test_an_anchor_nested_in_hidden_head_content_is_named_hidden(self):
        raw = _make_epub_to(H + '<head><div hidden=""><span><a id="c1"/>x</span></div></head>'
                            '<body><p>Alpha.</p></body></html>', 'c1')
        extracted, rows = _report_rows(raw, 'navigation_target', 'hidden_content')
        self.assertEqual('Alpha.', extracted)
        self.assertEqual([('navigation_target', 'target_in_hidden_subtree'),
                          ('hidden_content', 'html_hidden_attribute')],
                         [(row['kind'], row['reason']) for row in rows])

    def test_the_first_dropped_line_is_reported(self):
        raw = _make_epub(H + '<head>\n<p>One</p>\n<p>Two</p>\n</head>'
                         '<body><p>Alpha.</p></body></html>', toc_label='Chapter One')
        _text, rows = _report_rows(raw, 'omitted_content')
        self.assertEqual(['line 2'], [row['first_location'] for row in rows])


if __name__ == '__main__':
    unittest.main()
