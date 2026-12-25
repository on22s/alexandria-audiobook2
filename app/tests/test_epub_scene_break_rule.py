"""EPUB scene-break rules (#2328): extraction marker, pause and narration.

An EPUB scene break written as ``<hr/>`` used to become an ordinary paragraph
break, so the two scenes ran together. Extraction now writes the canonical
scene-break marker (``speech_policy.SCENE_BREAK_MARKER``) where the rule is a
real break, and the existing speech pipeline turns that marker into a pause
instead of narrating it.

The tests use synthetic XHTML.
"""
import io
import unittest
import zipfile

import epub_readaloud as er
from chunk_quality import validate_chunk_quality
from project import (EXPLICIT_SILENCE_MS, get_speakable_entries,
                     group_into_chunks, split_on_unspeakable)
from routers.script import extract_epub_text
from speech_policy import SCENE_BREAK_MARKER
from speech_text import get_speech_preparation
from tests.test_epub_hidden_attribute import make_epub

CONTAINER = (
    '<container version="1.0" '
    'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
    '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles>'
    '</container>')
PACKAGE = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" '
    'unique-identifier="id">'
    '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
    '<dc:identifier id="id">urn:test:2328</dc:identifier>'
    '<dc:title>Synthetic Scene Breaks</dc:title>'
    '<dc:creator>Test Author</dc:creator>'
    '<dc:language>en</dc:language></metadata>'
    '<manifest>'
    '{nav_item}'
    '<item id="ch" href="ch.xhtml" media-type="{media_type}"/>'
    '</manifest><spine><itemref idref="ch"/></spine></package>')
NAV = (
    '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml" '
    'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title>'
    '</head><body><nav epub:type="toc"><ol>'
    '<li><a href="ch.xhtml#later">Later Title</a></li>'
    '</ol></nav></body></html>')


def epub(body, *, media_type='application/xhtml+xml', navigation=False):
    """One-spine synthetic EPUB whose chapter body is ``body``."""
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('mimetype', 'application/epub+zip',
                         compress_type=zipfile.ZIP_STORED)
        archive.writestr('META-INF/container.xml', CONTAINER)
        archive.writestr('OEBPS/content.opf', PACKAGE.format(
            media_type=media_type,
            nav_item=('<item id="nav" href="nav.xhtml" '
                      'media-type="application/xhtml+xml" properties="nav"/>'
                      if navigation else '')))
        if navigation:
            archive.writestr('OEBPS/nav.xhtml', NAV)
        archive.writestr('OEBPS/ch.xhtml',
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops"><head>'
            '<title>Chapter One</title></head><body>' + body +
            '</body></html>')
    return raw.getvalue()


def extract(body, **kwargs):
    return extract_epub_text('scene-break.epub',
                             archive_bytes=epub(body, **kwargs))


def annotate(text):
    """One narrator entry per blank-line paragraph, as the annotator returns."""
    return [{'speaker': 'NARRATOR', 'text': paragraph, 'instruct': ''}
            for paragraph in text.split('\n\n') if paragraph.strip()]


def whole_entry(text):
    return {'speaker': 'NARRATOR', 'text': text, 'instruct': ''}


def pauses(parts):
    return [part.get('pause_after') for part in parts if part.get('pause_after')]


class SceneBreakExtractionTests(unittest.TestCase):
    def test_rule_between_paragraphs_becomes_one_marker_paragraph(self):
        self.assertEqual(
            'Scene one.\n\n' + SCENE_BREAK_MARKER + '\n\nScene two.',
            extract('<p>Scene one.</p><hr/><p>Scene two.</p>'))

    def test_text_html_chapter_gets_the_same_rule(self):
        self.assertEqual(
            'Scene one.\n\n' + SCENE_BREAK_MARKER + '\n\nScene two.',
            extract('<p>Scene one.</p><hr/><p>Scene two.</p>',
                    media_type='text/html'))

    def test_leading_rule_is_ignored(self):
        self.assertEqual('Scene one.', extract('<hr/><p>Scene one.</p>'))

    def test_trailing_rule_is_ignored(self):
        self.assertEqual('Scene one.', extract('<p>Scene one.</p><hr/>'))

    def test_consecutive_rules_are_one_break(self):
        text = extract('<p>Scene one.</p><hr/><hr/><hr/><p>Scene two.</p>')
        self.assertEqual(1, text.count(SCENE_BREAK_MARKER))

    def test_separate_rules_in_nested_blocks_each_make_a_marker(self):
        text = extract('<section><div><p>Scene one.</p><hr/></div>'
                       '<blockquote><p>Scene two.</p><hr/>'
                       '<p>Scene three.</p></blockquote></section>')
        self.assertEqual(
            ('\n\n' + SCENE_BREAK_MARKER + '\n\n').join(
                ('Scene one.', 'Scene two.', 'Scene three.')),
            text)

    def test_explicit_dividers_keep_words_without_scene_pauses(self):
        for divider in ('<hr epub:type="pagebreak"/>', '<hr role="doc-pagebreak"/>',
                        '<hr epub:type="other section-divider"/>',
                        '<div role="doc-pagebreak"><div></div><hr/></div>',
                        '<div role="doc-pagebreak"><br/><hr/><hr/></div>',
                        '<div epub:type="pagebreak"><p>Notes.</p><hr/></div>',
                        '<section epub:type="chapter"><hr/></section>',
                        '<hr/><section epub:type="part"><p>Notes.</p></section>',
                        '<hr/><section epub:type="section"><p>Notes.</p></section>',
                        '<hr/><section epub:type="backmatter"><h4>Notes.</h4></section>',
                        '<hr/><p class="footnote">Notes.</p>'):
            with self.subTest(divider=divider):
                text = extract('<p>Alpha.</p>' + divider + '<p>Beta.</p>')
                expected = 'Alpha.\n\n' + ('Notes.\n\n' if 'Notes.' in divider else '') + 'Beta.'
                self.assertEqual(expected, text)
                self.assertEqual([], pauses(get_speakable_entries(annotate(text))))

    def test_page_marker_beside_a_scene_rule_keeps_the_pause(self):
        for body in ('<p>Alpha.</p><hr/><span role="doc-pagebreak" id="p2"/><p>Beta.</p>',
                     '<p>Alpha.</p><span epub:type="pagebreak"/><hr/><p>Beta.</p>',
                     '<p>Alpha.</p><hr/><p><span epub:type="pagebreak"/>Beta.</p>',
                     '<p>Alpha.<span epub:type="pagebreak"/></p><hr/><p>Beta.</p>',
                     '<p>Alpha.</p><div role="doc-pagebreak"><hr/></div><hr/><p>Beta.</p>'):
            for media in ('application/xhtml+xml', 'text/html'):
                with self.subTest(body=body, media=media):
                    text = extract(body, media_type=media)
                    self.assertEqual(f'Alpha.\n\n{SCENE_BREAK_MARKER}\n\nBeta.', text)
                    self.assertEqual(1, len(pauses(get_speakable_entries(annotate(text)))))

        # Omit head metadata so malformed XHTML takes the tolerant text path.
        for broken in ('<p>One.<span epub:type="pagebreak"></p>',
                       '<div role="doc-pagebreak"><span>One.</div>'):
            with self.subTest(broken=broken):
                doc = ('<html xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                       f'{broken}<p>Mid.</p><hr/><p>Two.</p></body></html>')
                raw = make_epub('', raw_document=doc, toc_links=[])
                text = extract_epub_text('s.epub', archive_bytes=raw)
                self.assertEqual(f'One.\n\nMid.\n\n{SCENE_BREAK_MARKER}\n\nTwo.', text)
                self.assertEqual(1, len(pauses(get_speakable_entries(annotate(text)))))

    def test_scene_rule_survives_inline_notes_and_hidden_ornaments(self):
        for following in ('<p class="heading">Beta.</p>',
                          '<p><span class="footnote">Beta.</span></p>',
                          '<p aria-hidden="true">* * *</p><p>Beta.</p>',
                          '<div aria-hidden="true">Star</div><p>Beta.</p>'):
            with self.subTest(following=following):
                text = extract('<p>Alpha.</p><hr/>' + following)
                self.assertEqual(f'Alpha.\n\n{SCENE_BREAK_MARKER}\n\nBeta.', text)
                self.assertEqual(1, len(pauses(get_speakable_entries(annotate(text)))))

    def test_rule_under_a_heading_is_not_a_break(self):
        for body in ('<h2>Chapter Two</h2><hr/><p>Body text.</p>',
                     '<h2>Chapter Two</h2><p></p><hr/><p>Body text.</p>',
                     '<h2>Chapter Two</h2><p> </p><hr/><p>Body text.</p>'):
            with self.subTest(body=body):
                self.assertNotIn(SCENE_BREAK_MARKER, extract(body))

    def test_rule_after_the_heading_paragraph_is_a_break(self):
        text = extract('<h2>Chapter Two</h2><p>Intro words.</p><hr/>'
                       '<p>Body text.</p>')
        self.assertEqual(1, text.count(SCENE_BREAK_MARKER))
        self.assertLess(text.index('Intro words.'), text.index(SCENE_BREAK_MARKER))

    def test_rule_above_a_footnote_section_is_not_a_break(self):
        for attributes in ('epub:type="footnotes"',
                           'epub:type="endnotes"',
                           'role="doc-endnotes"',
                           'class="footnotes"',
                           'class="calibre footnote"'):
            with self.subTest(attributes=attributes):
                body = ('<p>Scene one.</p><hr/>'
                        '<div ' + attributes + '><p>1. A note.</p></div>')
                self.assertNotIn(SCENE_BREAK_MARKER, extract(body))

    def test_rule_inside_a_footnote_section_is_not_a_break(self):
        body = ('<div epub:type="footnotes"><p>1. First note.</p><hr/>'
                '<p>2. Second note.</p></div>')
        self.assertNotIn(SCENE_BREAK_MARKER, extract(body))

    def test_rule_beside_a_printed_scene_break_ornament_adds_no_marker(self):
        for ornament in ('* * *', '◆ ◆ ◆', '•••', '───', '❦ ❦ ❦', '✿ ✿', '—<br/>❦<br/>—'):
            with self.subTest(ornament=ornament):
                self.assertNotIn(
                    SCENE_BREAK_MARKER,
                    extract('<p>Scene one.</p><hr/><p>' + ornament +
                            '</p><p>Scene two.</p>'))
                self.assertNotIn(
                    SCENE_BREAK_MARKER,
                    extract('<p>Scene one.</p><p>' + ornament +
                            '</p><hr/><p>Scene two.</p>'))

    def test_rule_beside_a_silent_glyph_ornament_keeps_its_pause(self):
        # These non-ornament glyphs still need the rule's marker to pause in a single entry
        # (❦ and ✿ are now printed scene-break ornaments per #3834, covered above).
        for ornament in ('—', '†', '—<br/>†<br/>—'):
            with self.subTest(ornament=ornament):
                text = extract('<p>Scene one.</p><hr/><p>' + ornament +
                               '</p><p>Scene two.</p>')
                self.assertEqual(
                    1, text.count(SCENE_BREAK_MARKER),
                    'a silent ornament must not swallow the rule')
                parts = get_speakable_entries(annotate(text))
                self.assertEqual(1, len(pauses(parts)))
                whole, _ = split_on_unspeakable(whole_entry(text),
                                                EXPLICIT_SILENCE_MS)
                self.assertEqual(1, len(pauses(whole)))

    def test_ornament_between_two_rules_gets_one_pause(self):
        for ornament in ('❦ ❦ ❦', '—', '* * *'):
            with self.subTest(ornament=ornament):
                text = extract('<p>Scene one.</p><hr/><p>' + ornament +
                               '</p><hr/><p>Scene two.</p>')
                parts = get_speakable_entries(annotate(text))
                self.assertEqual(1, len(pauses(parts)))
                whole, _ = split_on_unspeakable(whole_entry(text),
                                                EXPLICIT_SILENCE_MS)
                self.assertEqual(1, len(pauses(whole)))

    def test_rule_beside_a_folded_glyph_run_in_prose_keeps_its_marker(self):
        prose = '<p>He saw 🐉 🐉 🐉 then ran.</p>'
        for before, after in ((prose, '<p>Next scene.</p>'),
                              ('<p>Previous scene.</p>', prose)):
            with self.subTest(before=before):
                self.assertEqual(1, extract(before + '<hr/>' + after).count(SCENE_BREAK_MARKER))

    def test_rule_followed_by_a_word_ornament_paragraph_is_a_break(self):
        # The ornament glyph is its own paragraph, so it cannot also claim the
        # rule's pause: dropping the marker would lose the scene break.
        text = extract('<p>Scene one.</p><hr/><p>❦ The next scene.</p>')
        self.assertEqual(1, text.count(SCENE_BREAK_MARKER))


class SceneBreakPauseTests(unittest.TestCase):
    def test_rule_gets_the_printed_ornament_pause(self):
        rule = extract('<p>Scene one.</p><hr/><p>Scene two.</p>')
        ornament = extract('<p>Scene one.</p><p>* * *</p><p>Scene two.</p>')
        self.assertEqual(
            [(part['text'], part.get('pause_after'))
             for part in split_on_unspeakable(whole_entry(ornament),
                                              EXPLICIT_SILENCE_MS)[0]],
            [(part['text'], part.get('pause_after'))
             for part in split_on_unspeakable(whole_entry(rule),
                                              EXPLICIT_SILENCE_MS)[0]])
        self.assertEqual(
            [(part['text'], part.get('pause_after'))
             for part in get_speakable_entries(annotate(ornament))],
            [(part['text'], part.get('pause_after'))
             for part in get_speakable_entries(annotate(rule))])

    def test_decorated_ornament_beside_a_rule_keeps_the_printed_pause(self):
        for ornament in ('(* * *)', '[◆]', '— ◆ —',
                         '—<br/>◆<br/>—', '(<br/>* * *<br/>)'):
            left = '<p>Scene one.</p>'
            divider = f'<p>{ornament}</p>'
            right = '<p>Scene two.</p>'
            printed = extract(left + divider + right)
            expected, _ = split_on_unspeakable(whole_entry(printed),
                                                EXPLICIT_SILENCE_MS)
            by_paragraph = get_speakable_entries(annotate(printed))
            self.assertEqual([EXPLICIT_SILENCE_MS], pauses(expected))
            self.assertEqual(1, len(pauses(by_paragraph)))
            for middle in ('<hr/>' + divider, divider + '<hr/>'):
                with self.subTest(ornament=ornament, middle=middle):
                    text = extract(left + middle + right)
                    parts, _ = split_on_unspeakable(whole_entry(text),
                                                    EXPLICIT_SILENCE_MS)
                    self.assertEqual(expected, parts)
                    self.assertEqual(printed, text)
                    self.assertEqual(by_paragraph,
                                     get_speakable_entries(annotate(text)))

    def test_lone_rule_paragraph_makes_no_entry_of_its_own(self):
        parts = get_speakable_entries(
            annotate(extract('<p>Scene one.</p><hr/><p>Scene two.</p>')))
        self.assertEqual(['Scene one.', 'Scene two.'], [p['text'] for p in parts])
        self.assertEqual(1, len(pauses(parts)))

    def test_printed_ornament_beside_the_rule_keeps_one_pause(self):
        before = get_speakable_entries(annotate(
            extract('<p>Scene one.</p><p>❦ ❦ ❦</p><hr/><p>Scene two.</p>')))
        after = get_speakable_entries(annotate(
            extract('<p>Scene one.</p><hr/><p>❦ ❦ ❦</p><p>Scene two.</p>')))
        self.assertEqual(1, len(pauses(before)))
        self.assertEqual(1, len(pauses(after)))
        self.assertEqual(['Scene one.', 'Scene two.'],
                         [part['text'] for part in after])

    def test_only_rules_adjacent_to_an_edge_ornament_share_its_pause(self):
        left, right = '<p>Scene one.</p>', '<p>Scene two.</p>'
        for ornament in ('* * *', '◆ ◆ ◆', '— ◆ —',
                         '—<br/>◆<br/>—', '(<br/>* * *<br/>)'):
            leading = f'<p>{ornament}<br/>Prose.</p>'
            trailing = f'<p>Prose.<br/>{ornament}</p>'
            for middle, count in (
                    ('<hr/>' + leading, 1), (leading + '<hr/>', 2),
                    ('<hr/>' + trailing, 2), (trailing + '<hr/>', 1)):
                with self.subTest(ornament=ornament, middle=middle):
                    text = extract(left + middle + right)
                    whole, _ = split_on_unspeakable(
                        whole_entry(text), EXPLICIT_SILENCE_MS)
                    entries = annotate(text)
                    for parts in (whole, get_speakable_entries(entries),
                                  group_into_chunks(entries)):
                        self.assertEqual(count, len(pauses(parts)), parts)
                        spoken = ' '.join(part['text'] for part in parts)
                        self.assertIn('Scene one.', spoken)
                        self.assertIn('Prose.', spoken)
                        self.assertIn('Scene two.', spoken)
                        self.assertIsNone(parts[-1].get('pause_after'))

    def test_trailing_silent_parts_after_a_break_do_not_create_a_chunk(self):
        for text in (
                'Scene one. ■ —\n\n* * *\n\nScene two.',
                extract('<p>Scene one.<br/>—<br/>◆<br/>—</p>'
                        '<p>* * *</p><p>Scene two.</p>')):
            with self.subTest(text=text):
                whole, _ = split_on_unspeakable(
                    whole_entry(text), EXPLICIT_SILENCE_MS)
                entries = annotate(text)
                for parts in (whole, get_speakable_entries(entries),
                              group_into_chunks(entries)):
                    self.assertEqual(1, len(pauses(parts)), parts)
                    self.assertEqual(2, len(parts))
                    self.assertIn('Scene one.', parts[0]['text'])
                    self.assertEqual('Scene two.', parts[1]['text'])

    def test_saved_scene_break_chunks_keep_audio_during_scope_and_retry(self):
        from delivery_review import get_delivery_retry_chunks
        from project_scope_partition import get_scope_partition

        entries = annotate('Scene one. ■ —\n\n* * *\n\nScene two.')
        stored = group_into_chunks(
            entries, include_source_indices=True, coalesce_scene_breaks=False)
        self.assertEqual(['Scene one.', '—', 'Scene two.'],
                         [chunk['text'] for chunk in stored])
        self.assertEqual([1000, 500], pauses(stored))
        for index, chunk in enumerate(stored):
            chunk.update(id=index, uid=f'old-{index}', status='done',
                         audio_path=f'{index}.wav')

        self.assertEqual(stored, get_delivery_retry_chunks(entries, entries, stored))
        scope = get_scope_partition(entries, stored, 2)
        self.assertEqual(2, scope['chunk_start'])
        self.assertEqual([[0]], scope['source_entry_indices'])

    def test_pre_marked_marker_beside_an_ornament_keeps_one_pause(self):
        for ornament in ('* * *', '◆ ◆ ◆', '— ◆ —'):
            with self.subTest(ornament=ornament):
                text = ('Scene one.\n\n' + SCENE_BREAK_MARKER + '\n\n'
                        + ornament + '\n\nScene two.')
                whole, _ = split_on_unspeakable(
                    whole_entry(text), EXPLICIT_SILENCE_MS)
                by_paragraph = get_speakable_entries(annotate(text))
                self.assertEqual(1, len(pauses(whole)))
                self.assertEqual(1, len(pauses(by_paragraph)))
                self.assertEqual('Scene one.', whole[0]['text'])
                self.assertIn('Scene two.', whole[-1]['text'])
                self.assertEqual(['Scene one.', 'Scene two.'],
                                 [part['text'] for part in by_paragraph])

    def test_prose_between_pre_marked_breaks_keeps_both_pauses(self):
        text = ('Scene one.\n\n' + SCENE_BREAK_MARKER + '\n\nMiddle.\n\n'
                + SCENE_BREAK_MARKER + '\n\nScene two.')
        whole, _ = split_on_unspeakable(whole_entry(text), EXPLICIT_SILENCE_MS)
        self.assertEqual(2, len(pauses(whole)))
        self.assertEqual(['Scene one.', 'Middle.', 'Scene two.'],
                         [part['text'] for part in whole])

    def test_glyph_run_embedded_in_prose_keeps_the_rules_pause(self):
        # The control for the coalescing above: a run embedded in one prose
        # line is its own divider, not an edge ornament, so it must not remove
        # the rule's marker. Both independent breaks keep their pauses.
        for run in ('🐉 🐉 🐉', '* * *'):
            for body in (
                    '<p>Scene one.</p><hr/><p>He ran. ' + run
                    + ' She stayed.</p><p>Scene two.</p>',
                    '<p>Scene one.</p><p>He ran. ' + run
                    + ' She stayed.</p><hr/><p>Scene two.</p>'):
                with self.subTest(run=run, body=body):
                    text = extract(body)
                    self.assertEqual(1, text.count(SCENE_BREAK_MARKER))
                    whole, _ = split_on_unspeakable(
                        whole_entry(text), EXPLICIT_SILENCE_MS)
                    self.assertEqual(2, len(pauses(whole)))
                    spoken = ' '.join(part['text'] for part in whole)
                    self.assertIn('He ran.', spoken)
                    self.assertIn('She stayed.', spoken)


class SceneBreakNarrationTests(unittest.TestCase):
    def test_marker_never_reaches_chunk_or_prepared_text(self):
        text = extract('<p>Scene one.</p><hr/><p>Scene two.</p>')
        entries = annotate(text)
        chunks = group_into_chunks(entries)
        for chunk in chunks:
            self.assertNotIn(SCENE_BREAK_MARKER, chunk['text'])
            prepared = get_speech_preparation(chunk.get('text', ''),
                                              chunk.get('instruct'))
            self.assertNotIn(SCENE_BREAK_MARKER, prepared['text'])
        self.assertIn('Scene one.', ' '.join(chunk['text'] for chunk in chunks))
        self.assertIn('Scene two.', ' '.join(chunk['text'] for chunk in chunks))

    def test_scene_break_keeps_the_two_scenes_in_separate_chunks(self):
        text = extract('<p>Scene one.</p><hr/><p>Scene two.</p>')
        chunks = group_into_chunks(annotate(text))
        self.assertEqual(['Scene one.', 'Scene two.'],
                         [chunk['text'] for chunk in chunks])

    def test_pass1_source_recall_counts_the_rule_and_the_ornament_alike(self):
        rule = extract('<p>Scene one.</p><hr/><p>Scene two.</p>')
        ornament = extract('<p>Scene one.</p><p>* * *</p><p>Scene two.</p>')
        for text in (rule, ornament):
            quality = validate_chunk_quality(text, annotate(text))
            self.assertEqual(1.0, quality['metrics']['source_token_recall'])
            self.assertEqual(1.0, quality['metrics']['ordered_trigram_recall'])
            self.assertNotIn('low_source_token_recall',
                             {finding['code'] for finding in quality['findings']})

    def test_readaloud_maps_the_paragraphs_on_both_sides_of_the_rule(self):
        raw = epub('<p>Scene one.</p><hr/><p>Scene two.</p>')
        text = extract_epub_text('scene-break.epub', archive_bytes=raw)
        chunks = group_into_chunks(annotate(text))
        script_entries = []
        for index, chunk in enumerate(chunks):
            prepared = get_speech_preparation(chunk.get('text', ''),
                                              chunk.get('instruct'))['text']
            self.assertNotIn(SCENE_BREAK_MARKER, prepared)
            script_entries.append({'index': index, 'prepared_text': prepared,
                                   'start_frame': index * 24000,
                                   'end_frame': (index + 1) * 24000,
                                   'sample_rate': 24000})
        _root, segments, _full = er.get_xhtml_segments(
            raw, 'OEBPS/ch.xhtml', media_type='application/xhtml+xml')
        self.assertEqual(['Scene one.', 'Scene two.'],
                         [segment['text'] for segment in segments])
        mapping, cursor, _consumed = er.map_spine_to_chunks(
            segments, script_entries, allow_span=True,
            require_full_coverage=True)
        self.assertEqual([0, 1], [row['segment_index'] for row in mapping])
        self.assertEqual([[0], [1]], [row['chunk_indexes'] for row in mapping])
        self.assertEqual(len(script_entries), cursor)

    def test_navigation_label_lands_after_the_marker(self):
        raw = epub('<p>Scene one.</p><hr/><p id="later">Scene two.</p>',
                   navigation=True)
        text = extract_epub_text('scene-break.epub', archive_bytes=raw)
        self.assertEqual(
            'Scene one.\n\n' + SCENE_BREAK_MARKER + '\n\nLater Title\n\n'
            'Scene two.', text)

    def test_extraction_report_still_hashes_the_marker_text(self):
        text, report = extract_epub_text(
            'scene-break.epub',
            archive_bytes=epub('<p>Scene one.</p><hr/><p>Scene two.</p>'),
            include_report=True)
        self.assertIn(SCENE_BREAK_MARKER, text)
        spine_rows = [row for row in report['rows'] if row.get('kind') == 'spine']
        self.assertEqual(['included'], [row.get('reason') for row in spine_rows])
        self.assertIn('resource_sha256', spine_rows[0])


if __name__ == '__main__':
    unittest.main()
