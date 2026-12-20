"""One script chunk spanning several EPUB blocks (#1844), synthetic EPUB only.

A heading and the paragraph after it often share one audio chunk. CPU
(chunk-timed) mode highlights them together as one wrapper block for the
chunk's real frames; Qwen mode times each block from aligned tokens. No
frame inside a chunk is invented, and mismatches still refuse.
"""
import io
import zipfile
import unittest
import xml.etree.ElementTree as ET

from epub_readaloud import (_apply_span_group_wrappers, build_epub_readaloud,
                            get_xhtml_segments, map_spine_to_chunks,
                            validate_epub_readaloud)
from tests.test_epub_readaloud_multibody import _make_epub, _script_entries
from tests.test_epub_readaloud_title_prefix import _build, _chapter, _clips
from tests.test_epub_readaloud_sentences import SMIL, XHTML, _source_epub

BODY = '<h2>Chapter 3: River Survey (2)</h2><p>The test began at dawn.</p>'
SPANNING = [{"index": 0,
             "prepared_text": "Chapter 3: River Survey (2). The test began at dawn.",
             "start_frame": 0, "end_frame": 96000, "sample_rate": 24000}]


def _spine(*texts):
    return [{"fragment": None, "text": text} for text in texts]


def _par_clips(smil):
    return [(par.find(SMIL + "text").get("src"),
             par.find(SMIL + "audio").get("clipBegin"),
             par.find(SMIL + "audio").get("clipEnd"))
            for par in smil.iter(SMIL + "par")]


class StructuredChunkTests(unittest.TestCase):
    """#3303: one real clip on an intact table or list, or a useful refusal."""

    def _export(self, body, chunks, *, media='application/xhtml+xml', qwen=False):
        raw = _make_epub(_chapter(body), media_type=media, toc_label='A')
        return _clips(_build(raw, chunks, qwen=qwen)[0])

    def _check_targets(self, body, chunks, tags, *, target_texts=None, **options):
        try:
            clips, root = self._export(body, chunks, **options)
        except ValueError as error:
            self.fail(f'Expected a complete target: {error}')
        expected = [(tag, text, f"00:00:{entry['start_frame'] / 24000:06.3f}",
                     f"00:00:{entry['end_frame'] / 24000:06.3f}")
                    for tag, text, entry in zip(tags, target_texts or chunks, _script_entries(chunks), strict=True)]
        self.assertEqual(expected, clips)
        # Ignore only new fragment ids. No inserted div, moved tail, lost
        # attributes or split list item is admissible inside the structure.
        original = ET.fromstring(_chapter(body))
        self.assertEqual([el.tag for el in original.iter()], [el.tag for el in root.iter()])
        for source, result in zip(original.iter(), root.iter(), strict=True):
            self.assertEqual((source.text, source.tail), (result.text, result.tail))
            for key, value in source.items():
                self.assertEqual(value, result.get(key))
        return root.find(XHTML + 'body')

    def test_whole_lists_and_table_keep_their_structure(self):
        for tag, content in (
                ('ul', '<li>A</li><li>B</li>'),
                ('ol', '<li>A</li><li>B</li>'),
                ('dl', '<dt>A</dt><dd>B</dd>'),
                ('table', '<tr><th>A</th></tr><tr><td>B</td></tr>')):
            with self.subTest(tag=tag):
                body = self._check_targets(f'<{tag} id="group">{content}</{tag}>', ['A B'], [tag])
                self.assertEqual('group', body[0].get('id'))

    def test_rows_reuse_xml_id_and_avoid_collisions(self):
        body = self._check_targets(
            '<table id="aa2-g-0001"><tr xml:id="head"><th>A</th><th>B</th></tr>'
            '<tr><td>C</td><td>D</td></tr><tr><td>E</td><td>F</td></tr></table>',
            ['A B', 'C D', 'E F'], ['tr', 'tr', 'tr'])
        self.assertEqual(['head', 'aa2-g-0002', 'aa2-g-0003'], [row.get('id') for row in body[0]])

    def test_row_groups_caption_and_cells(self):
        self._check_targets(
            '<table><caption><p>A</p><p>B</p></caption>'
            '<thead><tr><th>C</th></tr><tr><th>D</th></tr></thead>'
            '<tbody><tr><td>E</td></tr><tr><td>F</td></tr></tbody>'
            '<tfoot><tr><td>G</td></tr><tr><td>H</td></tr></tfoot></table>',
            ['A B', 'C D', 'E F', 'G H'], ['caption', 'thead', 'tbody', 'tfoot'])
        self._check_targets(
            '<table><tr><th><p>A</p><p>B</p></th><td><p>C</p><p>D</p></td></tr></table>',
            ['A B', 'C D'], ['th', 'td'])

    def test_nested_structures_choose_the_smallest_complete_target(self):
        self._check_targets(
            '<ol><li><ul><li>A</li><li>B</li></ul></li>'
            '<li><table><tr><td>C</td></tr><tr><td>D</td></tr></table></li>'
            '<li><p>E</p><p>F</p></li></ol>',
            ['A B', 'C D', 'E F'], ['ul', 'table', 'li'])
        self._check_targets('<dl><dt><p>A</p><p>B</p></dt><dd><p>C</p><p>D</p></dd></dl>',
                            ['A B', 'C D'], ['dt', 'dd'])

    def test_empty_and_hidden_cells_do_not_add_clips(self):
        body = self._check_targets(
            '<table><tr><td>A</td><td hidden="">H</td><td/>'
            '<td aria-hidden="true">I</td><td>B</td></tr></table>',
            ['A B'], ['tr'], target_texts=['A H I B'])
        row = body[0][0]
        self.assertEqual(5, len(row))
        self.assertIn('hidden', row[1].attrib)
        self.assertEqual('true', row[3].get('aria-hidden'))

    def test_partial_groups_explain_where_to_split(self):
        items = '<ul><li>A</li><li>B</li><li>C</li></ul>'
        table = '<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>'
        for markup, chunks, hint in (
                (items, ['A B', 'C'], 'list items'),
                (items, ['A', 'B C'], 'list items'),
                (items.replace('C', '* * *'), ['A B', '* * *'], 'list items'),
                ('<p>Intro</p>' + items, ['Intro A', 'B C'], 'list items'),
                (table, ['A', 'B C', 'D'], 'table cells'),
                (table, ['A B C', 'D'], 'table cells'),
                ('<p>Intro</p>' + table, ['Intro A B', 'C D'], 'table cells'),
                ('<table><tr><td><p>A</p><p>B</p></td><td>C</td></tr></table>',
                 ['A', 'B C'], 'table cells')):
            with self.subTest(markup=markup, chunks=chunks):
                with self.assertRaisesRegex(ValueError, 'cannot be grouped under one wrapper.*' + hint):
                    self._export(markup, chunks)

    def test_case_policy_and_namespace(self):
        for tag, content in (('OL', '<Li>A</Li><LI>B</LI>'),
                             ('Tr', '<TD>A</TD><Td>B</Td>')):
            body = f'<{tag}>{content}</{tag}>'
            if tag == 'Tr':
                body = f'<Table>{body}</Table>'
            with self.subTest(tag=tag):
                self._check_targets(body, ['A B'], [tag], media='text/html')
                with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization.*(table cells|list items)'):
                    self._export(body, ['A B'])
        for opening, closing in (('<UL>', '</UL>'),
                                 ('<f:ul xmlns:f="urn:foreign">', '</f:ul>'),
                                 ('<f:ul xmlns:f="http://example.org/">', '</f:ul>')):
            with self.assertRaisesRegex(ValueError, 'cannot be grouped under one wrapper'):
                self._export(opening + '<li>A</li><li>B</li>' + closing, ['A B'])

    def test_mismatch_names_the_audio_chunk_and_only_relevant_structures(self):
        table = ' Split the chunk between table cells.'
        items = ' Split the chunk between list items.'
        for markup, suffix in (
                (None, ''),
                ('<p>A</p>', ''),
                ('<td>A</td>', table),
                ('<li>A</li>', items),
                ('<li><table><tr><td>A</td></tr></table></li>', table + items),
                ('<ul xmlns="">A</ul>', ''),
                ('<table xmlns="urn:foreign">A</table>', '')):
            with self.subTest(markup=markup):
                segments = _spine('First', 'Second', 'Third', 'A')
                if markup is not None:
                    segments[-1]['element'] = ET.fromstring(_chapter(markup)).find(XHTML + 'body')[0]
                entries = _script_entries(['First', 'Second', 'Third', 'Wrong'])
                with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization') as caught:
                    map_spine_to_chunks(segments, entries, allow_span=True)
                message = str(caught.exception)
                self.assertTrue(message.endswith('at audio chunk 4 in book order)' + suffix), message)

    def test_combined_row_preserves_chunk_range_text_and_reserved_fragment(self):
        raw = _make_epub(_chapter('<p>Intro</p><ul><li>A</li><li>B C</li></ul>'), toc_label='Intro')
        root, segments, _ = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        entries = _script_entries(['Intro', 'A B', 'C'])
        mapping, _, _ = map_spine_to_chunks(segments, entries, allow_span=True)
        assigned = set()
        rows = _apply_span_group_wrappers(root, segments, mapping, assigned)
        self.assertEqual([mapping[0], {
            'fragment': 'aa2-g-0001', 'text': 'A B C', 'segment_index': 1,
            'chunk_indexes': [1, 2], 'span_group': 1,
            'start_frame': entries[1]['start_frame'], 'end_frame': entries[2]['end_frame'],
        }], rows)
        self.assertEqual({'aa2-g-0001'}, assigned)
        self.assertEqual(rows[1]['fragment'], root.find('.//' + XHTML + 'ul').get('id'))

    def test_mismatched_audio_still_refuses_before_grouping(self):
        with self.assertRaisesRegex(ValueError, 'spans multiple spine segments.*list items'):
            self._export('<ul><li>A</li><li>B</li></ul>', ['A Wrong'])

    def test_qwen_keeps_individual_item_times(self):
        clips, _ = self._export('<ul><li>A</li><li>B</li></ul>', ['A B'], qwen=True)
        self.assertEqual([('li', 'A', '00:00:00.000', '00:00:00.250'),
                          ('li', 'B', '00:00:00.250', '00:00:00.500')], clips)


class SpanMappingTests(unittest.TestCase):
    def test_span_still_refused_without_opt_in(self):
        with self.assertRaisesRegex(ValueError, "spans multiple spine segments"):
            map_spine_to_chunks(_spine("Chapter 3: River Survey (2)", "The test began at dawn."),
                                SPANNING)

    def test_span_group_rows_carry_word_windows(self):
        mapping, cursor, _consumed = map_spine_to_chunks(
            _spine("Chapter 3: River Survey (2)", "The test began at dawn."),
            SPANNING, allow_span=True, require_full_coverage=True)
        self.assertEqual(1, cursor)
        self.assertEqual([0, 1], [row["segment_index"] for row in mapping])
        self.assertEqual([(0, 5), (5, 10)], [row["span_words"] for row in mapping])
        self.assertEqual({0}, {row["span_group"] for row in mapping})
        self.assertEqual([(0, 96000)] * 2, [(r["start_frame"], r["end_frame"]) for r in mapping])

    def test_span_group_spanning_a_later_chunk_boundary(self):
        # Heading + first half of a paragraph in chunk 0, rest in chunk 1.
        entries = [{"index": 0, "prepared_text": "Title. Alpha beta", "start_frame": 0,
                    "end_frame": 1000, "sample_rate": 1000},
                   {"index": 1, "prepared_text": "gamma delta.", "start_frame": 1000,
                    "end_frame": 2000, "sample_rate": 1000}]
        mapping, cursor, _consumed = map_spine_to_chunks(_spine("Title", "Alpha beta gamma delta."),
                                                         entries, allow_span=True)
        self.assertEqual(2, cursor)
        self.assertEqual([[0, 1], [0, 1]], [row["chunk_indexes"] for row in mapping])
        self.assertEqual([(0, 1), (1, 5)], [row["span_words"] for row in mapping])

    def test_changed_word_inside_group_still_refuses(self):
        with self.assertRaises(ValueError):
            map_spine_to_chunks(_spine("Chapter 3: River Survey (2)", "The test began at dusk."),
                                SPANNING, allow_span=True)

    def test_group_that_never_reaches_a_chunk_boundary_refuses(self):
        # The chunk continues past the last block of this spine document.
        with self.assertRaisesRegex(ValueError, "spans multiple spine segments"):
            map_spine_to_chunks(_spine("Chapter 3: River Survey (2)", "The test began"),
                                SPANNING, allow_span=True)


class SpanBuildTests(unittest.TestCase):
    def test_cpu_mode_highlights_group_as_one_block(self):
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(BODY), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=SPANNING)
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            document = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        wrappers = [div for div in document.iter(XHTML + "div") if div.get("id", "").startswith("aa2-g-")]
        self.assertEqual(1, len(wrappers))
        self.assertEqual(["h2", "p"], [child.tag.split("}")[1] for child in wrappers[0]])
        clips = _par_clips(smil)
        self.assertEqual(1, len(clips))
        self.assertTrue(clips[0][0].endswith("#" + wrappers[0].get("id")), clips)

    def _cpu_wrappers(self, body, entries=SPANNING):
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(body), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=entries)
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            document = ET.fromstring(archive.read('OEBPS/ch1.xhtml'))
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        wrappers = [div for div in document.iter(XHTML + "div") if div.get("id", "").startswith("aa2-g-")]
        self.document = document
        return wrappers, _par_clips(smil)

    def test_cpu_mode_groups_heading_nested_in_its_own_container(self):
        # Reported layout shape (#1844): the heading sits in a wrapper of
        # its own, so heading and paragraph are cousins, not siblings.
        for wrap in ("header", "div"):
            with self.subTest(wrap=wrap):
                body = (f'<{wrap} class="t"><h2>Chapter 3: River Survey (2)</h2></{wrap}>'
                        '<p>The test began at dawn.</p>')
                wrappers, clips = self._cpu_wrappers(body)
                self.assertEqual(1, len(wrappers))
                self.assertEqual([wrap, "p"], [child.tag.split("}")[1] for child in wrappers[0]])
                self.assertEqual(1, len(clips))
                self.assertTrue(clips[0][0].endswith("#" + wrappers[0].get("id")), clips)

    def test_cpu_mode_splits_a_container_holding_the_whole_chapter(self):
        # Common web-novel layout: the heading, then one div holding every
        # paragraph. The chunk is heading + first paragraph, so the div is
        # split: its copy keeps the class but not the id.
        body = ('<h2>Chapter 3: River Survey (2)</h2>'
                '<div class="text" id="body-text"><p>The test began at dawn.</p>'
                '<p>Then it rained.</p><p>Nobody minded.</p></div>')
        entries = [dict(SPANNING[0]),
                   {"index": 1, "prepared_text": "Then it rained.",
                    "start_frame": 96000, "end_frame": 120000, "sample_rate": 24000},
                   {"index": 2, "prepared_text": "Nobody minded.",
                    "start_frame": 120000, "end_frame": 144000, "sample_rate": 24000}]
        wrappers, clips = self._cpu_wrappers(body, entries)
        self.assertEqual(1, len(wrappers))
        heading, copy = list(wrappers[0])
        self.assertEqual(["h2", "div"], [heading.tag.split("}")[1], copy.tag.split("}")[1]])
        self.assertEqual("text", copy.get("class"))
        self.assertIsNone(copy.get("id"))
        self.assertEqual(["The test began at dawn."], [p.text for p in copy])
        rest = [div for div in self.document.iter(XHTML + "div") if div.get("id") == "body-text"]
        self.assertEqual(["Then it rained.", "Nobody minded."], [p.text for p in rest[0]])
        self.assertEqual(3, len(clips), clips)
        self.assertTrue(clips[0][0].endswith("#" + wrappers[0].get("id")), clips)

    def test_cpu_mode_splits_a_container_whose_last_block_opens_the_chunk(self):
        # The heading ends a div that also holds the previous chunk's text.
        body = ('<div><p>Before it all.</p><h2>Chapter 3: River Survey (2)</h2></div>'
                '<p>The test began at dawn.</p>')
        entries = [{"index": 0, "prepared_text": "Before it all.", "start_frame": 0,
                    "end_frame": 24000, "sample_rate": 24000},
                   dict(SPANNING[0], index=1, start_frame=24000, end_frame=120000)]
        wrappers, clips = self._cpu_wrappers(body, entries)
        self.assertEqual(["div", "p"], [child.tag.split("}")[1] for child in wrappers[0]])
        self.assertEqual(["h2"], [child.tag.split("}")[1] for child in wrappers[0][0]])
        self.assertEqual(2, len(clips), clips)

    def test_cpu_mode_refusal_names_the_rule_and_the_tag_outline(self):
        # The heading is nested one level deeper inside a div that also holds
        # the previous chunk's text: no split applies, so it still refuses,
        # and the message gives the layout without any book text beyond the
        # first block it already names.
        body = ('<div class="chapter"><p>Before it all.</p>'
                '<div class="title"><h2>Chapter 3: River Survey (2)</h2></div></div>'
                '<p>The test began at dawn.</p>')
        entries = [{"index": 0, "prepared_text": "Before it all.", "start_frame": 0,
                    "end_frame": 24000, "sample_rate": 24000},
                   dict(SPANNING[0], index=1, start_frame=24000, end_frame=120000)]
        with self.assertRaises(ValueError) as caught:
            self._cpu_wrappers(body, entries)
        message = str(caught.exception)
        self.assertIn("a wrapper would also take text from outside this chunk", message)
        self.assertIn("Layout inside body: div.chapter > h2 (holds 2 text blocks, 1 in this chunk) + p",
                      message)
        self.assertNotIn("Before it all", message)
        self.assertNotIn("The test began", message)
        # The foreign block is named by its tag, so the next report pinpoints it.
        self.assertIn("outside this chunk (p)", message)

    def test_cpu_mode_wraps_unspoken_dividers_inside_the_chunk(self):
        # Reported layout (#1844), synthetic text: narration paragraphs, a
        # status box (title + paragraph) and a divider with no spoken words,
        # all in one chunk inside the chapter container. The divider never
        # maps to a chunk, so it is not another chunk's text.
        for divider in ("* * *", "———", "◇◇◇"):
            with self.subTest(divider=divider):
                body = ('<div class="novel-content">'
                        '<p class="narration">Alpha one.</p>'
                        f'<p class="separator">{divider}</p>'
                        '<div class="blue-box"><div class="blue-title">Status</div>'
                        '<p>Level two.</p></div>'
                        '<p class="narration">Beta three.</p>'
                        '<p class="narration">Gamma four.</p></div>')
                entries = [{"index": 0,
                            "prepared_text": "Alpha one. Status. Level two. Beta three.",
                            "start_frame": 0, "end_frame": 96000, "sample_rate": 24000},
                           {"index": 1, "prepared_text": "Gamma four.", "start_frame": 96000,
                            "end_frame": 120000, "sample_rate": 24000}]
                wrappers, clips = self._cpu_wrappers(body, entries)
                self.assertEqual(1, len(wrappers))
                self.assertEqual(["p", "p", "div", "p"],
                                 [child.tag.split("}")[1] for child in wrappers[0]])
                self.assertEqual(divider, wrappers[0][1].text)
                self.assertEqual(2, len(clips), clips)
                self.assertTrue(clips[0][0].endswith("#" + wrappers[0].get("id")), clips)

    def test_cpu_mode_targets_complete_list(self):
        body = '<ul><li>Chapter 3: River Survey (2)</li><li>The test began at dawn.</li></ul>'
        wrappers, clips = self._cpu_wrappers(body)
        self.assertEqual([], wrappers)
        target = self.document.find(XHTML + "body/" + XHTML + "ul")
        self.assertEqual([("ch1.xhtml#" + target.get("id"), "00:00:00.000", "00:00:04.000")], clips)

    def test_qwen_mode_times_each_block_from_its_own_tokens(self):
        words = ["Chapter", "3", "River", "Survey", "2", "The", "test", "began", "at", "dawn"]
        tokens = [{"text": w, "start_time": i * 0.4, "end_time": (i + 1) * 0.4}
                  for i, w in enumerate(words)]
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(BODY), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=SPANNING,
            aligned_rows=[{"tokens": tokens}])
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        clips = _par_clips(smil)
        self.assertEqual(2, len(clips), clips)
        # Heading ends at token 5 (2.0 s); paragraph starts there.
        self.assertNotEqual(clips[0][0], clips[1][0])
        self.assertEqual(clips[0][2], clips[1][1], clips)

    def test_qwen_mode_book_and_script_apostrophe_styles_may_differ(self):
        # EPUB uses a curly apostrophe, the script an ASCII one; the aligner
        # keeps the ASCII one. Both blocks still time from their tokens.
        body = '<h2>Chapter 3</h2><p>It was one’s turn.</p>'
        entries = [{"index": 0, "prepared_text": "Chapter 3. It was one's turn.",
                    "start_frame": 0, "end_frame": 72000, "sample_rate": 24000}]
        words = ["Chapter", "3", "It", "was", "one's", "turn"]
        tokens = [{"text": w, "start_time": i * 0.5, "end_time": (i + 1) * 0.5}
                  for i, w in enumerate(words)]
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(body), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=entries,
            aligned_rows=[{"tokens": tokens}])
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        clips = _par_clips(smil)
        self.assertEqual(2, len(clips), clips)
        self.assertEqual(clips[0][2], clips[1][1], clips)

    def test_qwen_mode_underscore_word_keeps_block_windows(self):
        # The aligner drops "_" ("Lv_3" -> "Lv3"); if the block windows
        # counted it, the heading would claim the paragraph's first token.
        body = '<h2>Skill Lv_3</h2><p>The test began.</p>'
        entries = [{"index": 0, "prepared_text": "Skill Lv_3. The test began.",
                    "start_frame": 0, "end_frame": 72000, "sample_rate": 24000}]
        words = ["Skill", "Lv3", "The", "test", "began"]
        tokens = [{"text": w, "start_time": i * 0.5, "end_time": (i + 1) * 0.5}
                  for i, w in enumerate(words)]
        result, _report = build_epub_readaloud(
            retained_epub_bytes=_source_epub(body), audio_bytes=b'\xff\xfbmp3',
            audio_filename='audiobook.mp3', script_entries=entries,
            aligned_rows=[{"tokens": tokens}])
        validate_epub_readaloud(result)
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            smil = ET.fromstring(archive.read('OEBPS/ch1.smil'))
        clips = _par_clips(smil)
        self.assertEqual(2, len(clips), clips)
        # Heading is tokens 0-1 (ends 1.0 s); paragraph starts there.
        self.assertEqual(clips[0][2], clips[1][1], clips)
        self.assertNotEqual(clips[0][1], clips[1][1], clips)


if __name__ == "__main__":
    unittest.main()
