"""#2560: a navigation label that shares its audio chunk with the chapter text.

Extraction inserts a TOC label before a chapter body that has no matching
heading. When the chunker joins that label to a short paragraph, the first
chunk is ``Chapter One\\n\\nAlpha. Bare tail.``; the spine text starts at
``Alpha.``. Read-along export used to accept the label only as a chunk of its
own. It now also accepts it as the exact leading words of the chunk at that
label's own segment, provided the rest of the chunks cover the source text
exactly. Anything else still refuses.

Synthetic CPU-only fixtures.
"""
import io
import re
import unittest
import zipfile
import xml.etree.ElementTree as ET

import epub_readaloud
from epub_readaloud import (
    SMIL_NS,
    build_epub_readaloud,
    validate_epub_readaloud,
)
from routers.script import extract_epub_text
from tests.test_epub_readaloud import _make_single_chapter_epub


XHTML_NS = 'http://www.w3.org/1999/xhtml'
REPRO_CHAPTER = (
    f'<html xmlns="{XHTML_NS}"><head><title>Chapter One</title></head>'
    '<body><p>Alpha. Bare tail.</p></body></html>')


def _make_epub(documents, links, *, media_type='application/xhtml+xml'):
    """EPUB 3 with ``documents`` {name: markup} in spine order and nav ``links``."""
    buffer = io.BytesIO()
    items = ''.join(f'<item id="c{n}" href="{name}" media-type="{media_type}"/>'
                    for n, name in enumerate(documents))
    itemrefs = ''.join(f'<itemref idref="c{n}"/>' for n in range(len(documents)))
    nav_links = ''.join(f'<li><a href="{href}">{label}</a></li>' for href, label in links)
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('mimetype', 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        archive.writestr(
            'META-INF/container.xml',
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>')
        archive.writestr(
            'OEBPS/content.opf',
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="id">urn:test:2560</dc:identifier>'
            '<dc:title>Synthetic</dc:title><dc:language>en</dc:language></metadata>'
            '<manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" '
            f'properties="nav"/>{items}</manifest><spine>{itemrefs}</spine></package>')
        archive.writestr(
            'OEBPS/nav.xhtml',
            f'<?xml version="1.0"?><html xmlns="{XHTML_NS}" '
            'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title></head>'
            f'<body><nav epub:type="toc"><ol>{nav_links}</ol></nav></body></html>')
        for name, markup in documents.items():
            archive.writestr(f'OEBPS/{name}', markup)
    return buffer.getvalue()


def _chapter(body):
    return f'<html xmlns="{XHTML_NS}"><head><title>Chapter One</title></head><body>{body}</body></html>'


def _script_entries(texts, rate=24000):
    entries = []
    frame = 0
    for index, text in enumerate(texts):
        words = re.findall(r"[\w']+", text)
        length = int((len(words) * 0.25 + 0.05) * rate)
        entries.append({'index': index, 'prepared_text': text,
                        'start_frame': frame, 'end_frame': frame + length,
                        'sample_rate': rate})
        frame += length + rate // 10
    return entries


def _aligned_rows(texts):
    return [{'tokens': [{'text': word, 'start_time': index * 0.25,
                         'end_time': (index + 1) * 0.25}
                        for index, word in enumerate(re.findall(r"[\w']+", text))]}
            for text in texts]


def get_export_book(book):
    """Return the book that the export maps. Its text/html chapters are XHTML."""
    return epub_readaloud._get_xhtml_book(book) or book


def _build(raw, texts, *, qwen=False):
    output, report = build_epub_readaloud(
        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3', audio_filename='audiobook.mp3',
        script_entries=_script_entries(texts),
        aligned_rows=_aligned_rows(texts) if qwen else None)
    validate_epub_readaloud(output)
    return output, report


def _clips(output, name='OEBPS/ch1.smil', chapter='OEBPS/ch1.xhtml'):
    """[(target element tag, its text, clipBegin, clipEnd)] in SMIL order."""
    with zipfile.ZipFile(io.BytesIO(output)) as archive:
        smil = ET.fromstring(archive.read(name))
        xhtml = ET.fromstring(archive.read(chapter))
    by_id = {element.get('id'): element for element in xhtml.iter() if element.get('id')}
    rows = []
    for par in smil.iter(f'{{{SMIL_NS}}}par'):
        target = by_id[par.find(f'{{{SMIL_NS}}}text').get('src').split('#', 1)[1]]
        audio = par.find(f'{{{SMIL_NS}}}audio')
        rows.append((target.tag.split('}', 1)[1], ' '.join(' '.join(target.itertext()).split()),
                     audio.get('clipBegin'), audio.get('clipEnd')))
    return rows, xhtml


class TitleSharesChunkTests(unittest.TestCase):
    def test_issue_reproduction_extracted_text_exports_and_validates(self):
        raw = _make_single_chapter_epub('application/xhtml+xml', REPRO_CHAPTER)
        extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
        self.assertEqual('Chapter One\n\nAlpha. Bare tail.', extracted)
        output, _report = _build(raw, [extracted])
        rows, xhtml = _clips(output)
        # The paragraph carries the whole chunk: its real frames, title
        # audio included, with no time invented inside the chunk.
        self.assertEqual([('p', 'Alpha. Bare tail.', '00:00:00.000', '00:00:01.300')], rows)
        body = xhtml.find(f'{{{XHTML_NS}}}body')
        self.assertEqual(['p'], [child.tag.split('}', 1)[1] for child in body])
        self.assertNotIn('Chapter One', ''.join(body.itertext()))

    def test_separate_title_chunk_and_body_only_chunk_still_export(self):
        raw = _make_single_chapter_epub('application/xhtml+xml', REPRO_CHAPTER)
        for texts, begin in ((['Chapter One', 'Alpha. Bare tail.'], '00:00:00.650'),
                             (['Alpha. Bare tail.'], '00:00:00.000')):
            with self.subTest(texts=texts):
                rows, _xhtml = _clips(_build(raw, texts)[0])
                self.assertEqual([('p', 'Alpha. Bare tail.')], [row[:2] for row in rows])
                self.assertEqual(begin, rows[0][2])

    def test_title_and_body_across_several_chunks(self):
        raw = _make_single_chapter_epub('application/xhtml+xml', REPRO_CHAPTER)
        rows, _xhtml = _clips(_build(raw, ['Chapter One Alpha.', 'Bare tail.'])[0])
        self.assertEqual([('p', 'Alpha. Bare tail.', '00:00:00.000', '00:00:01.450')], rows)

    def test_qwen_times_sentences_from_tokens_after_the_title(self):
        raw = _make_single_chapter_epub('application/xhtml+xml', REPRO_CHAPTER)
        rows, _xhtml = _clips(_build(raw, ['Chapter One\n\nAlpha. Bare tail.'], qwen=True)[0])
        self.assertEqual([('span', 'Alpha.', '00:00:00.500', '00:00:00.750'),
                          ('span', 'Bare tail.', '00:00:00.750', '00:00:01.250')], rows)

    def test_title_with_several_paragraphs_in_one_chunk(self):
        raw = _make_epub({'ch1.xhtml': _chapter('<p>Alpha.</p><p>Beta gamma.</p>')},
                         [('ch1.xhtml', 'Chapter One')])
        texts = ['Chapter One Alpha. Beta gamma.']
        rows, xhtml = _clips(_build(raw, texts)[0])
        self.assertEqual([('div', 'Alpha. Beta gamma.', '00:00:00.000', '00:00:01.300')], rows)
        wrapper = xhtml.find(f'{{{XHTML_NS}}}body/{{{XHTML_NS}}}div')
        self.assertEqual(2, len(wrapper.findall(f'{{{XHTML_NS}}}p')))
        rows, _xhtml = _clips(_build(raw, texts, qwen=True)[0])
        self.assertEqual([('p', 'Alpha.', '00:00:00.500', '00:00:00.750'),
                          ('p', 'Beta gamma.', '00:00:00.750', '00:00:01.250')], rows)

    def test_label_at_an_anchor_joins_only_its_own_paragraph(self):
        raw = _make_epub({'ch1.xhtml': _chapter('<p>Alpha.</p><p id="two">Beta.</p>')},
                         [('ch1.xhtml#two', 'Chapter Two')])
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                rows, _xhtml = _clips(_build(raw, ['Alpha.', 'Chapter Two Beta.'], qwen=qwen)[0])
                self.assertEqual(['Alpha.', 'Beta.'], [row[1] for row in rows])
        with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization'):
            _build(raw, ['Chapter Two Alpha.', 'Beta.'])

    def test_only_labels_inserted_in_the_extraction_window_can_prefix_audio(self):
        label = 'Northern Gate'
        for body, reason in (
                ('<p>Fog gathers.</p><h1>Northern Gate</h1><p>Mira waits.</p>',
                 'label_already_near_target'),
                ('<p>A map names Northern Gate plainly.</p>', 'label_already_near_target'),
                ('<p>Fog gathers.</p><h1>Northern Gait</h1>', 'label_already_near_target'),
                # Move the last character of the label over the 500-character
                # window edge. Both passages still contain it in the same line.
                (f'<p>{"a" * 486} {label} soon.</p>', 'label_already_near_target'),
                (f'<p>{"a" * 487} {label} soon.</p>', 'insert_navigation_label')):
            raw = _make_epub({'ch1.xhtml': _chapter(body)}, [('ch1.xhtml', label)])
            extracted, report = extract_epub_text('synthetic.epub', archive_bytes=raw, include_report=True)
            decision, = [row for row in report['rows'] if row['kind'] == 'navigation_target']
            self.assertEqual(reason, decision['reason'])
            for qwen in (False, True):
                with self.subTest(body=body, qwen=qwen):
                    output, _ = _build(raw, [extracted], qwen=qwen)
                    rows, _ = _clips(output)
                    self.assertTrue(rows)
                    if reason == 'label_already_near_target':
                        with self.assertRaisesRegex(ValueError, 'synchronization|spans multiple'):
                            _build(raw, [f'{label} {extracted}'], qwen=qwen)
                    else:
                        self.assertEqual('00:00:00.500' if qwen else '00:00:00.000', rows[0][2])

    def test_inline_anchor_must_precede_the_spoken_words_of_its_segment(self):
        label = 'Northern Gate'
        for markup, visible, reason, prefix in (
                ('<em id="pin">Mira</em> waits.', 'Mira waits.', 'insert_navigation_label', True),
                ('<em id="pin"></em>Mira waits.', 'Mira waits.', 'insert_navigation_label', True),
                ('<i hidden="">Quiet</i> <em id="pin"/>Mira waits.', 'Mira waits.',
                 'insert_navigation_label', True),
                ('Fog <em id="pin">gathers.</em>', 'Fog gathers.', 'insert_navigation_label', True),
                ('Fog gathers.<em id="pin"/>', 'Fog gathers.', 'insert_navigation_label', False),
                ('<i hidden=""><em id="pin"/></i>Mira waits.', 'Mira waits.',
                 'target_in_hidden_subtree', False)):
            raw = _make_epub({'ch1.xhtml': _chapter(f'<p>Rain.</p><p>{markup}</p><p>Snow.</p>')},
                             [('ch1.xhtml#pin', label)])
            extracted, report = extract_epub_text('synthetic.epub', archive_bytes=raw, include_report=True)
            decision, = [row for row in report['rows'] if row['kind'] == 'navigation_target']
            self.assertEqual(reason, decision['reason'])
            chunks = ['Rain.', f'{label} {visible}', 'Snow.']
            for qwen in (False, True):
                with self.subTest(markup=markup, qwen=qwen):
                    if prefix:
                        self.assertEqual(''.join(''.join(chunks).split()), ''.join(extracted.split()))
                        rows, _ = _clips(_build(raw, chunks, qwen=qwen)[0])
                        self.assertEqual(['Rain.', visible, 'Snow.'],
                                         [' '.join(row[1].replace('Quiet', '').split()) for row in rows])
                        self.assertEqual(('00:00:00.900', '00:00:01.400') if qwen else
                                         ('00:00:00.400', '00:00:01.450'), rows[1][2:])
                    else:
                        with self.assertRaisesRegex(ValueError, 'synchronization|spans multiple'):
                            _build(raw, chunks, qwen=qwen)

    def test_cdata_keeps_the_title_at_its_spoken_boundary(self):
        for markup, target, start, chunks in (
                ('<p><![CDATA[… ]]>Rain falls.</p>', '', '', ['Northern Gate Rain falls.']),
                ('<p><![CDATA[… ]]><em id="pin">Rain</em> falls.</p>', '#pin', '',
                 ['Northern Gate Rain falls.']),
                ('<p>Ice thaws<![CDATA[…]]></p><p id="pin">… Rain falls.</p>', '#pin', 'Ice thaws',
                 ['Ice thaws', 'Northern Gate Rain falls.']),
                ('<p>… <em id="pin">Rain</em> falls.</p>', '#pin', '',
                 ['Northern Gate Rain falls.']),
                ('<p><![CDATA[… ]]>Rain falls.</p>', '', '', ['Rain falls.'])):
            raw = _make_epub({'ch1.xhtml': _chapter(markup)}, [('ch1.xhtml' + target, 'Northern Gate')])
            extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
            self.assertEqual((start + '…\n\n' if start else '') +
                             'Northern Gate\n\n… Rain falls.', extracted)
            for qwen in (False, True):
                with self.subTest(markup=markup, chunks=chunks, qwen=qwen):
                    output, _ = _build(raw, chunks, qwen=qwen)
                    rows, _ = _clips(output)
                    self.assertEqual('… Rain falls.', rows[-1][1])
                    entry = _script_entries(chunks)[-1]
                    begin = entry['start_frame'] / entry['sample_rate']
                    end = entry['end_frame'] / entry['sample_rate']
                    if qwen:
                        if chunks[-1].startswith('Northern Gate'):
                            begin += 0.5
                        end = begin + 0.5
                    self.assertEqual((f'00:00:{begin:06.3f}', f'00:00:{end:06.3f}'), rows[-1][2:])

    def test_cdata_cannot_change_speech_or_move_the_title(self):
        for markup, chunks in (
                ('<p><![CDATA[Mist ]]><i id="pin"/>Rain falls.</p>', ['Northern Gate Rain falls.']),
                ('<p>Mist <i id="pin"/>Rain falls.</p>', ['Mist Northern Gate Rain falls.']),
                ('<p id="pin">Rain<![CDATA[…]]>fall slows.</p>', ['Northern Gate Rainfall slows.']),
                ('<p><![CDATA[… ]]>Rain.</p><p id="pin">Snow.</p>', ['Northern Gate Rain.', 'Snow.'])):
            raw = _make_epub({'ch1.xhtml': _chapter(markup)}, [('ch1.xhtml#pin', 'Northern Gate')])
            extracted, report = extract_epub_text('synthetic.epub', archive_bytes=raw, include_report=True)
            decision, = [row for row in report['rows'] if row['kind'] == 'navigation_target']
            self.assertEqual('insert_navigation_label', decision['reason'])
            self.assertNotEqual(" ".join(extracted.split()), " ".join(chunks))
            for qwen in (False, True):
                with self.subTest(markup=markup, qwen=qwen):
                    with self.assertRaisesRegex(ValueError, 'synchronization|spans multiple'):
                        _build(raw, chunks, qwen=qwen)

    def test_title_after_scene_break_uses_the_actual_inline_offset(self):
        raw = _make_epub({'ch1.xhtml': _chapter('<p>Rain.</p><hr/><p><a id="pin"/>Cold rain.</p>')},
                         [('ch1.xhtml#pin', 'Northern Gate')])
        extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
        self.assertEqual('Rain.\n\n■\n\nNorthern Gate\n\nCold rain.', extracted)
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                rows, _ = _clips(_build(raw, ['Rain.', 'Northern Gate Cold rain.'], qwen=qwen)[0])
                self.assertEqual(['Rain.', 'Cold rain.'], [row[1] for row in rows])

    def test_standalone_and_joined_titles_require_two_insertions(self):
        for labels in (('Northern Gate',), ('Northern Gate', 'Northern, Gate')):
            raw = _make_epub({'ch1.xhtml': _chapter('<p>Cold rain.</p>')},
                             [('ch1.xhtml', label) for label in labels])
            extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
            self.assertEqual('\n\n'.join((*labels, 'Cold rain.')), extracted)
            for qwen in (False, True):
                with self.subTest(labels=labels, qwen=qwen):
                    texts = ['Northern Gate', 'Northern Gate Cold rain.']
                    if len(labels) == 1:
                        with self.assertRaisesRegex(ValueError, 'synchronization'):
                            _build(raw, texts, qwen=qwen)
                    else:
                        rows, _ = _clips(_build(raw, texts, qwen=qwen)[0])
                        self.assertEqual(['Cold rain.'], [row[1] for row in rows])

    def test_bodyless_paragraphs_accept_only_the_inserted_title(self):
        for title in ('Northern Gate', 'Different'):
            raw = _make_epub({'ch1.xhtml': f'<html xmlns="{XHTML_NS}"><head><title>{title}</title>'
                                          '</head><p>Mira waits.</p><p>Snow falls.</p></html>'},
                             [('ch1.xhtml', 'Northern Gate')])
            extracted = extract_epub_text('synthetic.epub', archive_bytes=raw)
            self.assertEqual('Northern Gate\n\nMira waits.\n\nSnow falls.', extracted)
            for qwen in (False, True):
                with self.subTest(title=title, qwen=qwen):
                    rows, _ = _clips(_build(raw, [extracted], qwen=qwen)[0])
                    if qwen:
                        self.assertEqual(['Mira waits.', 'Snow falls.'], [row[1] for row in rows])
                    else:
                        self.assertEqual('html', rows[0][0])
                    with self.assertRaisesRegex(ValueError, 'synchronization|spans multiple'):
                        _build(raw, ['Wrong title Mira waits. Snow falls.'], qwen=qwen)

    def test_repeated_identical_labels_are_one_candidate(self):
        raw = _make_epub({'ch1.xhtml': _chapter('<p>Alpha. Bare tail.</p>')},
                         [('ch1.xhtml', 'Chapter One'), ('ch1.xhtml', 'CHAPTER ONE')])
        rows, _xhtml = _clips(_build(raw, ['Chapter One Alpha. Bare tail.'])[0])
        self.assertEqual([('p', 'Alpha. Bare tail.', '00:00:00.000', '00:00:01.300')], rows)

    def test_two_labels_that_both_fit_are_refused_as_ambiguous(self):
        raw = _make_epub({'ch1.xhtml': _chapter('<p>Alpha.</p><p>Alpha.</p>')},
                         [('ch1.xhtml', 'Part'), ('ch1.xhtml', 'Part Alpha')])
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                with self.assertRaisesRegex(ValueError, 'More than one navigation label fits'):
                    _build(raw, ['Part Alpha Alpha.'], qwen=qwen)

    def test_refuses_anything_but_the_label_followed_by_the_exact_text(self):
        raw = _make_single_chapter_epub('application/xhtml+xml', REPRO_CHAPTER)
        unlabelled = _make_epub({'ch1.xhtml': REPRO_CHAPTER}, [('ch1.xhtml', 'Different')])
        heading = _make_epub({'ch1.xhtml': _chapter('<h1>Chapter One</h1><p>Alpha. Bare tail.</p>')},
                             [('ch1.xhtml', 'Chapter One')])
        unmatched = 'No unambiguous synchronization'
        for source, texts, refusal in (
                (raw, ['Chapter One Alpha. Bare tail. Extra'], unmatched),
                (raw, ['Chapter One Alpha. Bear tail.'], unmatched),
                (raw, ['Chapter One Extra Alpha. Bare tail.'], unmatched),
                (raw, ['Chapter Two Alpha. Bare tail.'], unmatched),
                (raw, ['Chapter Alpha. Bare tail.'], unmatched),
                (raw, ['Alpha. Chapter One Bare tail.'], unmatched),
                (raw, ['Chapter One Alpha.', 'Bare tail. Extra'], unmatched),
                (raw, ['Chapter One Alpha.'], unmatched),
                (unlabelled, ['Chapter One Alpha. Bare tail.'], unmatched),
                # The heading is in the text, so extraction never inserts
                # the label: a second spoken copy is not the label's audio.
                (heading, ['Chapter One Chapter One Alpha. Bare tail.'],
                 'One script chunk spans multiple spine segments')):
            for qwen in (False, True):
                with self.subTest(texts=texts, qwen=qwen):
                    with self.assertRaisesRegex(ValueError, refusal):
                        _build(source, texts, qwen=qwen)

    def test_source_heading_still_maps_as_text(self):
        raw = _make_epub({'ch1.xhtml': _chapter('<h1>Chapter One</h1><p>Alpha. Bare tail.</p>')},
                         [('ch1.xhtml', 'Chapter One')])
        rows, _xhtml = _clips(_build(raw, ['Chapter One', 'Alpha. Bare tail.'])[0])
        self.assertEqual([('h1', 'Chapter One'), ('p', 'Alpha. Bare tail.')],
                         [row[:2] for row in rows])

    def test_title_chunk_running_into_the_next_document_is_refused(self):
        raw = _make_epub({'ch1.xhtml': _chapter('<p>Alpha.</p>'),
                          'ch2.xhtml': _chapter('<p>Beta.</p>')},
                         [('ch1.xhtml', 'Chapter One')])
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization'):
                    _build(raw, ['Chapter One Alpha. Beta.'], qwen=qwen)

    def test_a_title_before_a_silent_ornament_belongs_to_the_next_text(self):
        for ornament in ('* * *', '♥ ◆ ♥', '❦', '♥♥♥'):
            files = {'ch1.xhtml': _chapter(f'<p>{ornament}</p><p>Alpha.</p>'), 'ch2.xhtml': _chapter(f'<p>{ornament}</p>'),
                     'ch3.xhtml': _chapter('<p>Beta.</p>')}
            raw = _make_epub(files, [('ch1.xhtml', 'Chapter One'), ('ch2.xhtml', 'Interlude'), ('ch3.xhtml', 'Chapter Two')])
            text = extract_epub_text('s.epub', archive_bytes=raw)
            self.assertEqual(['Chapter One', ornament, 'Alpha.', 'Interlude', ornament, 'Chapter Two', 'Beta.'],
                             text.split('\n\n'))
            for texts in (['Chapter One', 'Alpha.', 'Interlude', 'Chapter Two', 'Beta.'],
                          ['Chapter One Alpha.', 'Interlude', 'Chapter Two Beta.']):
                with self.subTest(ornament=ornament, texts=texts):
                    output, _ = _build(raw, texts)
                    self.assertEqual(['Alpha.'], [row[1] for row in _clips(output)[0]])
            with self.assertRaisesRegex(ValueError, 'No unambiguous synchronization'):
                _build(raw, ['Chapter One', 'Alpha.', 'Intermission', 'Chapter Two', 'Beta.'])

    def test_two_titles_around_a_silent_ornament_are_both_spoken(self):
        for ornament in ('* * *', '♥ ◆ ♥', '❦'):
            raw = _make_epub({'ch1.xhtml': _chapter(f'<p>{ornament}</p><p id="two">Alpha.</p><p>Beta.</p>')},
                             [('ch1.xhtml', 'Chapter One'), ('ch1.xhtml#two', 'The Gate')])
            for texts in (['Chapter One', 'The Gate', 'Alpha.', 'Beta.'], ['Chapter One', 'The Gate Alpha.', 'Beta.']):
                with self.subTest(ornament=ornament, texts=texts):
                    output, _ = _build(raw, texts)
                    self.assertEqual(['Alpha.', 'Beta.'], [row[1] for row in _clips(output)[0]])


if __name__ == '__main__':
    unittest.main()
