"""Spine words, printed markup and actual overlay targets on synthetic EPUBs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import epub_readaloud as reader
from alexandria_alignment import get_source_word_lists
from routers.script import extract_epub_text
from tests.test_epub_hidden_attribute import make_epub, _load_bytes
from tests.test_epub_readaloud_title_prefix import _build, _clips
from tests.test_qwen_timing_repair import FAKE, _capability


SVG = 'http://www.w3.org/2000/svg'
XHTML = 'application/xhtml+xml'


class TextReaderTests(unittest.TestCase):
    def check_readers(self, body, expected, media=XHTML):
        raw = make_epub('<p>Alpha.</p>' + body + '<p>Beta.</p>', media_type=media,
                        toc_links=[('ch1.xhtml', 'Alpha')])
        parts = ['Alpha.', *expected, 'Beta.']
        text = extract_epub_text('test.epub', archive_bytes=raw)
        self.assertEqual(parts, [t.strip() for t in text.split('\n\n')])
        expected_text = ' '.join(parts).replace('\n', ' ')
        self.assertEqual(expected_text, ' '.join(_load_bytes(raw).split()))
        full = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2]
        self.assertEqual(expected_text, ' '.join(full.split()))
        return raw, parts

    def check_builds(self, raw, parts):
        builds = []
        for chunks in (parts, ' '.join(parts).split()):
            for aligned in (False, True):
                with self.subTest(chunks=chunks, aligned=aligned):
                    output, _ = _build(raw, chunks, qwen=aligned)
                    rows, tree = _clips(output)
                    self.assertEqual('00:00:00.000', rows[0][2])
                    self.assertTrue(all(a[3] <= b[2] for a, b in zip(rows, rows[1:], strict=False)))
                    builds.append((rows, tree))
        return builds

    def test_inline_words_and_graphic_labels(self):
        for body, expected in (
                ('<s:script xmlns:s="urn:x">Gamma</s:script><s:style xmlns:s="urn:x">Two</s:style>.', 'Gamma Two.'),
                ('Al<em>ph</em>a.', 'Alpha.'),
                ('Al<s:title xmlns:s="urn:x">ph</s:title>a.', 'Alpha.'),
                (f'<svg xmlns="{SVG}"><text>Al<tspan>ph</tspan>a</text>'
                 '<text>Bay</text></svg>.', 'Alpha Bay.'),
                (f'<svg xmlns="{SVG}"><title>A</title></svg>'
                 f'<svg xmlns="{SVG}"><title>B</title></svg>.', 'A B.'),
                ('a<math xmlns="http://www.w3.org/1998/Math/MathML">'
                 '<mi>b</mi><mo>+</mo><mi>c</mi></math>d.', 'ab + cd.')):
            with self.subTest(body=body):
                raw, parts = self.check_readers('<p>See ' + body + '</p>', ['See ' + expected])
                for _, tree in self.check_builds(raw, parts):
                    self.assertIn(expected.replace(' ', ''), ''.join(tree.itertext()).replace(' ', ''))

    def test_html_svg_title_and_labels(self):
        for gap in ('', ' '):
            with self.subTest(gap=gap):
                raw, parts = self.check_readers(
                    f'<svg xmlns="{SVG}"><title>T</title>{gap}<desc>D</desc>{gap}'
                    '<text>T<tspan>x</tspan></text></svg>', ['T D Tx'], 'text/html')
                for rows, tree in self.check_builds(raw, parts):
                    self.assertEqual(['Alpha.', 'T D T x', 'Beta.'], [r[1] for r in rows])
                    self.assertEqual('T', tree.find(f'.//{{{SVG}}}title').text)

    def test_html_foreign_tag_case(self):
        for root, labels, expected in (
                ('svg', '<title>T</title><text>B</text>', 'See T B.'),
                ('svg', '<text>A<TSPAN>B</TSPAN>C</text><text>D</text>', 'See ABC D.'),
                ('svg', '<text>A<textPath>B</textPath>C</text>', 'See ABC.'),
                ('math', '<mi>T</mi><mi>B</mi>', 'See TB.')):
            for tag in (root, root.title(), root.upper()):
                with self.subTest(tag=tag, labels=labels):
                    raw, parts = self.check_readers(
                        f'<p>See <{tag}>{labels}</{tag}>.</p>', [expected], 'text/html')
                    _, segments, _ = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                    events = reader._inline_events(segments[1]['element'], reader._EXCLUDE_METADATA)
                    self.assertEqual(expected, ''.join(v if k == 'text' else ' '
                                                       for k, v in events if k in ('text', 'space')))
                    for rows, tree in self.check_builds(raw, parts):
                        self.assertEqual(3, len(rows))
                        self.assertEqual(1, len(tree.findall(f'.//{{*}}{tag}')))

    def test_xml_graphic_names_stay_case_sensitive(self):
        self.check_readers(
            f'<p>See <svg xmlns="{SVG}"><text>A<TSPAN>B</TSPAN>C</text></svg>.</p>',
            ['See A B C.'])

    def test_standalone_html_graphic_stays_one_target(self):
        for tag in ('svg', 'Svg', 'SVG'):
            with self.subTest(tag=tag):
                raw, parts = self.check_readers(
                    f'<p><{tag}><text>One.</text><text>Two.</text></{tag}></p>',
                    ['One. Two.'], 'text/html')
                rows, tree = _clips(_build(raw, parts, qwen=True)[0])
                self.assertEqual(parts, [row[1] for row in rows])
                self.assertEqual(1, len(tree.findall(f'.//{{*}}{tag}')))

    def test_prose_beside_svg_keeps_its_sentence_target(self):
        for body in (f'First. <svg xmlns="{SVG}"><text>Last.</text></svg>',
                     f'<svg xmlns="{SVG}"><text>First.</text></svg> Last.'):
            with self.subTest(body=body):
                raw, parts = self.check_readers(f'<p>{body}</p>', ['First. Last.'])
                rows, _ = _clips(_build(raw, parts, qwen=True)[0])
                self.assertEqual(['First.', 'Last.'], [row[1] for row in rows[1:-1]])

    def test_html_svg_entities_and_label_gaps(self):
        self.check_readers('<p>See <svg><title>A &amp; B &amp;lt;</title></svg>.</p>',
                           ['See A & B &lt;.'], 'text/html')
        self.check_readers('<p><svg><text>A</text></svg>x<svg><text>B</text></svg>.</p>',
                           ['AxB.'], 'text/html')
        self.check_readers('<p><svg><text>A</text></svg><svg><text>B</text></svg>.</p>',
                           ['A B.'], 'text/html')
        self.check_readers('<p><svg><text>A<ruby>B<rt>b</rt></ruby>C</text></svg>.</p>',
                           ['ABC.'], 'text/html')

    def test_svg_title_in_html_head_stays_metadata(self):
        from alexandria_alignment import HtmlFlowParser
        head = '<head><svg><title>Metadata</title></svg></head>'
        self.assertEqual(head, HtmlFlowParser.get_visible_markup(head))

    def test_break_and_mixed_flow_targets(self):
        for body, paragraphs, targets in (
                ('<p>Line one<br/>Line two</p>', ['Line one\nLine two'], ['Line one Line two']),
                ('<ul><li>Lead <p>Para.</p></li></ul>', ['Lead', 'Para.'], ['Lead Para.']),
                ('<table><tr><td>Lead <p>Para.</p></td></tr></table>', ['Lead', 'Para.'], ['Lead Para.']),
                ('<x:div xmlns:x="urn:x">Lead <p>Para.</p></x:div>', ['Lead', 'Para.'], ['Lead Para.']),
                ('Lead <script>x</script>more.<p>Para.</p>', ['Lead more.', 'Para.'], ['Lead more.', 'Para.'])):
            with self.subTest(body=body):
                raw, _ = self.check_readers(body, paragraphs)
                _, segments, _ = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(targets, [s['text'] for s in segments[1:-1]])

    def test_unclosed_ruby_fallback_keeps_the_base(self):
        from ruby_text import RubyCollector
        ruby = RubyCollector()
        ruby.add('Base')
        ruby.start_tag('rp')
        ruby.add('(')
        self.assertEqual('Base', ruby.finish())

    def test_wordless_planning_refusals(self):
        from readalong_export import collect_aligned_rows
        from qwen_align import MAX_TEXT_CHARS
        # Reuse the same punctuation string. Each row fits, but together they exceed 10 MiB.
        oversized = ['.' * MAX_TEXT_CHARS] * (10 * 1024 * 1024 // MAX_TEXT_CHARS + 1)
        for texts, n_bounds, reason in (
                (['…', '?!'], 2, 'book has no alignable words'),
                (['…', 'Beta.'], 1, 'missing row bounds'),
                ([' '], 1, 'row 0 has no sentences'),
                (oversized, len(oversized), 'book exceeds its size limit')):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                data = dict(layout=(1, 24000, 2), pcm_path=str(Path(tmp) / 'unused.pcm'),
                            bounds=[(i * 24000, (i + 1) * 24000) for i in range(n_bounds)],
                            timeline=[({'text': text}, None, 0) for text in texts])
                with self.assertRaisesRegex(ValueError, reason):
                    collect_aligned_rows(data, 'English', _capability(tmp), lambda: False,
                                         Path(tmp), prepared_texts=texts)

    def test_loose_text_after_closed_blocks(self):
        for media in (XHTML, 'text/html'):
            for tag in ('p', 'div', 'li', 'blockquote', 'section', 'h2'):
                for tail in ('Two', '<span>Two</span>'):
                    with self.subTest(media=media, tag=tag, tail=tail):
                        raw, parts = self.check_readers(
                            f'<{tag}>One.</{tag}>{tail}', ['One.', 'Two'], media)
                        for rows, _ in self.check_builds(raw, parts):
                            self.assertEqual(parts, [r[1] for r in rows])

    def test_ampersand_matches_prepared_and_literal_rows(self):
        for literal in ('Smith & Co. went home.', 'The R&D team.'):
            raw, parts = self.check_readers('<p>' + literal.replace('&', '&amp;') + '</p>', [literal])
            prepared = reader.get_spoken_text(literal)
            self.assertEqual(get_source_word_lists(literal)[1], reader.get_normalized_words(prepared))
            for text in (literal, prepared):
                for _, tree in self.check_builds(raw, [parts[0], text, parts[-1]]):
                    self.assertIn(literal, ''.join(tree.itertext()))
            with self.assertRaises(ValueError):
                _build(raw, ['Alpha.', literal.replace('&', ' or '), 'Beta.'])

    def test_invisible_characters_keep_source_and_prepared_words(self):
        for mark in '\u200b\u200c\u200d\ufeff\u00ad\u2060':
            for word in ('a' + mark + 'b', 'می' + mark + 'روم', '東' + mark + '京'):
                with self.subTest(word=word):
                    expected = word.replace(mark, '') + '.'
                    # Source offsets keep discretionary break hints (#2316).
                    printed = word + '.' if mark in '\u00ad\u2060' else expected
                    raw, parts = self.check_readers(f'<p>{word}.</p>', [printed])
                    prepared = reader.get_spoken_text(parts[1])
                    self.assertEqual(expected, prepared)
                    self.assertEqual(([printed], [expected[:-1]]), get_source_word_lists(printed))
                    for text in (printed, prepared):
                        for _, tree in self.check_builds(raw, [parts[0], text, parts[-1]]):
                            self.assertIn(word, ''.join(tree.itertext()))
        self.assertEqual((['a\u00adb', '&', 'c\u2060d.'], ['ab', 'and', 'cd']),
                         get_source_word_lists('a\u00adb&c\u2060d.'))
        raw, parts = self.check_readers(
            f'<p>See<ruby><svg xmlns="{SVG}"><title>Q&#x200B;end</title>'
            '<text>One.</text></svg><rt/></ruby>end.</p>', ['SeeQendOne.end.'])
        for _, tree in self.check_builds(raw, parts):
            self.assertIn('Q\u200bend', ''.join(tree.itertext()))

    def test_wordless_paragraph_uses_recorded_frames(self):
        for mark in ('…', ',', '—', '?!', '“…”'):
            with self.subTest(mark=mark):
                raw, parts = self.check_readers(f'<p>{mark}</p>', [mark])
                for rows, _ in self.check_builds(raw, parts):
                    self.assertEqual(parts, [r[1] for r in rows])
                    self.assertEqual(('00:00:00.400', '00:00:00.450'), rows[1][2:])
                for rows, _ in self.check_builds(raw, list(map(reader.get_spoken_text, parts))):
                    self.assertEqual(parts, [r[1] for r in rows])

    def test_worker_receives_only_alignable_rows(self):
        from readalong_export import collect_aligned_rows
        texts = ['Alpha.', '…', 'Beta.']
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / 'stage'
            pcm = Path(tmp) / 'audio.pcm'
            pcm.write_bytes(b'\0\0' * 72000)
            data = dict(layout=(1, 24000, 2), bounds=[(i*24000, (i+1)*24000) for i in range(3)],
                        timeline=[({'text': text}, None, 0) for text in texts], pcm_path=str(pcm))
            with patch('qwen_runtime.get_qwen_worker_command', return_value=[sys.executable, str(FAKE)]):
                rows, report = collect_aligned_rows(data, 'English', _capability(tmp),
                                                    lambda: False, stage, prepared_texts=texts)
            jobs = json.loads((stage / 'qwen/job.json').read_text())['rows']
            self.assertEqual(['r0', 'r2'], [j['id'] for j in jobs])
            self.assertEqual([['Alpha'], [], ['Beta']],
                             [[token['text'] for token in row['tokens']] for row in rows])
            self.assertEqual(3, report['rows'])
            self.assertEqual(2, report['windows'])
            self.assertEqual(3, len(rows))

    def test_separate_loose_run_and_caption_targets(self):
        for tag, intro, spoken in (
                ('div', 'Intro.', 'Intro.'), ('blockquote', 'He said.', 'He said.'),
                ('div', f'<svg xmlns="{SVG}"><text>Fig. 2.</text>'
                 '<text>Harbour</text></svg>', 'Fig. 2. Harbour')):
            with self.subTest(tag=tag, intro=intro):
                raw, parts = self.check_readers(
                    f'<{tag}>{intro} <p id="cap">Then left.</p></{tag}>', [spoken, 'Then left.'])
                for rows, tree in self.check_builds(raw, parts):
                    self.assertEqual('Then left.', rows[-2][1])
                    self.assertEqual(1, len(tree.findall('.//*[@id="cap"]')))
                    self.assertEqual(int('svg' in intro), len(tree.findall(f'.//{{{SVG}}}svg')))

    def test_nested_ruby_uses_one_outer_reading(self):
        for markup, spoken in (
                ('A<ruby>B<rt>b</rt></ruby><rt>outer</rt>', 'AB'),
                ('A<ruby>B<rt>い</rt></ruby><rt>あ</rt>', 'あ'),
                ('A<ruby>B<rt aria-hidden="true">b</rt></ruby><rt>とう</rt>', 'とう'),
                ('<ruby>東<rt>とう</rt>京<rt>きょう</rt></ruby><rt>Tokyo</rt>', 'とうきょう'),
                ('A<rp>(<rt>あ</rt>)</rp>B<rt>gloss</rt>', 'AB'),
                ('A<rt>あ<!--ignore-->い</rt>', 'あい'),
                ('A<rt><ruby>東<rt>とう</rt></ruby>き</rt>', 'とうき')):
            with self.subTest(markup=markup):
                raw, parts = self.check_readers(f'<p>See <ruby>{markup}</ruby> end.</p>', [f'See {spoken} end.'])
                original = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[0]
                for _, tree in self.check_builds(raw, parts):
                    self.assertEqual(''.join(original.itertext()), ''.join(tree.itertext()))

    def test_nested_ruby_keeps_one_graphic_gap(self):
        self.check_readers(
            f'<p><svg xmlns="{SVG}"><foreignObject><span xmlns="{reader.XHTML_NS}">'
            '<ruby>A<ruby>B</ruby><rt> </rt></ruby></span></foreignObject>'
            '<text>Z</text></svg></p>', ['AB Z'])
        raw, parts = self.check_readers(
            f'<p><svg xmlns="{SVG}"><foreignObject><span xmlns="{reader.XHTML_NS}">'
            '<ruby>A<ruby>B </ruby><rt>あ</rt></ruby></span></foreignObject>'
            '<text>Z</text></svg></p>', ['あ Z'])
        _, segments, _ = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        events = reader._inline_events(segments[1]['element'], reader._XHTML_BODY_EXCLUDE)
        self.assertEqual('AB あ Z', ''.join(v if k == 'text' else ' '
                                          for k, v in events if k in ('text', 'space')))
        for _, tree in self.check_builds(raw, parts):
            self.assertEqual(2, len(tree.findall(f'.//{{{reader.XHTML_NS}}}ruby')))

    def test_ampersand_in_one_chunk_across_paragraphs(self):
        raw, parts = self.check_readers('<p>R&amp;D.</p>', ['R&D.'])
        for text in ('Alpha. R&D. Beta.', 'Alpha. R and D. Beta.'):
            rows, _ = _clips(_build(raw, [text], qwen=True)[0])
            self.assertEqual(parts, [row[1] for row in rows])
            self.assertEqual('00:00:00.750' if '&' in text else '00:00:01.000', rows[2][2])

    def test_html_svg_inherits_html_graphic_context(self):
        raw, parts = self.check_readers(
            '<svg><title>Map</title><desc>West</desc><text>Bay</text></svg>',
            ['Map West Bay'], 'text/html')
        for rows, _ in self.check_builds(raw, parts):
            self.assertEqual(parts, [row[1] for row in rows])

    def test_bad_tokens_still_refuse(self):
        from tests.test_epub_readaloud_title_prefix import _aligned_rows, _script_entries
        raw, parts = self.check_readers('<p>…</p>', ['…'])
        for index, tokens in ((0, []), (1, _aligned_rows(['False'])[0]['tokens'])):
            aligned = _aligned_rows(parts)
            aligned[index]['tokens'] = tokens
            with self.subTest(index=index), self.assertRaises(ValueError):
                reader.build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3', audio_filename='demo.mp3',
                    script_entries=_script_entries(parts), aligned_rows=aligned)
