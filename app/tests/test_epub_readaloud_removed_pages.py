"""#4720: read-along export of a book whose rights, contents or notice pages are not narrated.

Source preparation cuts publisher matter and Project Gutenberg notices from the
narration, but the pages stay in the EPUB. The export used to refuse such a
book at the first cut page. It now leaves out exactly the text that source
preparation cuts from this EPUB, and names the pages in its report. A missing
chapter, a changed word or any other unspoken page still refuses.

Synthetic CPU-only fixtures. Every script comes from the real import and the
real source preparation.
"""
import io
import unittest
import xml.etree.ElementTree as ET
import zipfile
from unittest.mock import patch

from hypothesis import given, strategies as st

import epub_readaloud
import source_normalization
from epub_readaloud import SMIL_NS, build_epub_readaloud, validate_epub_readaloud
from generate_script import get_preprocessed_source
from routers.script import extract_epub_text
from tests import hypothesis_profile  # noqa: F401
from tests.test_epub_readaloud_title_prefix import _make_epub
from tests.test_readaloud_source_normalization import _make_entries_from_texts, _script_chunks_from_normalized

XHTML_NS = 'http://www.w3.org/1999/xhtml'
RIGHTS = ('<p>Copyright © 2019 Tobin Ash</p><p>All rights reserved.</p>'
          '<p>ISBN 978-1-4028-9462-6</p>')
FLAT_CONTENTS = '<p>Chapter 1 • Chapter 2 • Chapter 3</p>'
LISTED_CONTENTS = '<h1>Contents</h1><p>The Lantern</p><p>The Harbour</p><p>The Storm</p>'
CHAPTERS = {
    'ch1.xhtml': '<h1>The Lantern</h1><p>Mara lit the lantern on the quay.</p>'
                 '<p>The boats came home before dark.</p><p>She counted nine of them.</p>',
    'ch2.xhtml': '<h1>The Harbour</h1><p>Tobin mended a net by the wall.</p>'
                 '<p>He did not look up when she passed.</p><p>The tide was already turning.</p>',
    'ch3.xhtml': '<h1>The Storm</h1><p>Rain crossed the harbour at midnight.</p>'
                 '<p>The lantern burned until morning.</p><p>Then the ninth boat came in.</p>',
}
WHOLE, PART = 'removed_from_source', 'partly_removed_from_source'
GUTENBERG_HEADER = (
    '<p>The Project Gutenberg eBook of The Lantern</p>'
    '<p>This eBook is for the use of anyone anywhere in the United States.</p>'
    '<p>Title: The Lantern</p>'
    '<p>*** START OF THE PROJECT GUTENBERG EBOOK THE LANTERN ***</p>')
GUTENBERG_LICENCE = (
    '<p>*** END OF THE PROJECT GUTENBERG EBOOK THE LANTERN ***</p>'
    '<h2>THE FULL PROJECT GUTENBERG LICENSE</h2>'
    '<p>To protect the Project Gutenberg mission of free works, please read this.</p>'
    '<p>This website includes information about Project Gutenberg™, including how to '
    'subscribe to our email newsletter to hear about new eBooks.</p>')


def _page(body):
    return (f'<html xmlns="{XHTML_NS}"><head><title>Page</title></head><body>{body}</body></html>')


def _book(before=(), after=(), *, links=None, chapters=None, **options):
    """EPUB with the pages ``before`` and ``after`` around the three chapters."""
    pages = {f'front{n}.xhtml': body for n, body in enumerate(before)}
    pages.update(chapters or CHAPTERS)
    pages.update({f'back{n}.xhtml': body for n, body in enumerate(after)})
    if links is None:
        links = [('ch1.xhtml', 'The Lantern'), ('ch2.xhtml', 'The Harbour'), ('ch3.xhtml', 'The Storm')]
    return _make_epub({name: _page(body) for name, body in pages.items()}, links, **options)


def _edit(raw, changes, members=()):
    """Replace markup in the package document, and add members to the archive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as source, zipfile.ZipFile(buffer, 'w') as target:
        for name in source.namelist():
            data = source.read(name)
            if name == 'OEBPS/content.opf':
                for old, new in changes:
                    assert old in data.decode(), old
                    data = data.decode().replace(old, new).encode()
            target.writestr(name, data)
        for name, data in members:
            target.writestr(name, data)
    return buffer.getvalue()


def _get_spoken(raw):
    """The audio chunks of a script that the app makes from this EPUB today."""
    text, _report = get_preprocessed_source(extract_epub_text('book.epub', archive_bytes=raw))
    return [chunk['text'] for chunk in _script_chunks_from_normalized(text)]


def _get_lines(raw, *, prepare=True):
    """The same narration with one audio chunk for each paragraph."""
    text = extract_epub_text('book.epub', archive_bytes=raw)
    if prepare:
        text, _report = get_preprocessed_source(text)
    return [line for line in text.splitlines() if line.strip()]


def _build(raw, texts, *, qwen, **options):
    entries, aligned = _make_entries_from_texts(texts)
    output, report = build_epub_readaloud(
        retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3', audio_filename='audiobook.mp3',
        script_entries=entries, aligned_rows=aligned if qwen else None, **options)
    validate_epub_readaloud(output)
    return output, report


def _get_highlights(output):
    """{page: [text of each highlighted element]} from the overlays of the built archive."""
    pages = {}
    with zipfile.ZipFile(io.BytesIO(output)) as archive:
        for name in archive.namelist():
            if not name.endswith('.smil'):
                continue
            page = name[:-len('.smil')] + '.xhtml'
            root = ET.fromstring(archive.read(page))
            by_id = {element.get('id'): element for element in root.iter() if element.get('id')}
            pages[page.rsplit('/', 1)[1]] = [
                ' '.join(''.join(by_id[text.get('src').split('#', 1)[1]].itertext()).split())
                for text in ET.fromstring(archive.read(name)).iter(f'{{{SMIL_NS}}}text')]
    return pages


def _get_skipped(report):
    return [(row['resource'].rsplit('/', 1)[1], row['reason']) for row in report['skipped_spine_items']]


def _get_uncut(text, ranges):
    """The text between these ranges."""
    starts = [0, *(end for _start, end in ranges)]
    ends = [*(start for start, _end in ranges), len(text)]
    return ''.join(text[start:end] for start, end in zip(starts, ends, strict=True))


class RemovedPagesTests(unittest.TestCase):
    """The export leaves out what source preparation cut, in both timing modes."""

    def assert_exports(self, raw, texts, skipped, pages=tuple(CHAPTERS), **options):
        highlights = {}
        for qwen in (False, True):
            with self.subTest(timing='aligned' if qwen else 'chunk'):
                output, report = _build(raw, texts, qwen=qwen, **options)
                self.assertEqual(skipped, _get_skipped(report))
                self.assertEqual(len(pages), report['spine_documents'])
                highlights = _get_highlights(output)
                self.assertEqual(list(pages), list(highlights))
                with zipfile.ZipFile(io.BytesIO(raw)) as source, zipfile.ZipFile(io.BytesIO(output)) as built:
                    for page, reason in skipped:
                        # The reader still shows the page as the publisher made it.
                        before, after = (' '.join(''.join(ET.fromstring(
                            archive.read(f'OEBPS/{page}')).itertext()).split()) for archive in (source, built))
                        self.assertEqual(before, after)
                        self.assertEqual(reason == PART, page in highlights)
        return highlights

    def assert_refuses(self, raw, texts, *words):
        for qwen in (False, True):
            with self.subTest(timing='aligned' if qwen else 'chunk'):
                with self.assertRaises(ValueError) as caught:
                    _build(raw, texts, qwen=qwen)
                for word in words:
                    self.assertIn(word, str(caught.exception))

    def test_a_rights_page_is_left_out_and_reported(self):
        raw = _book([RIGHTS])
        texts = _get_spoken(raw)
        self.assertNotIn('Tobin Ash', ' '.join(texts))
        highlights = self.assert_exports(raw, texts, [('front0.xhtml', WHOLE)])
        for page, body in CHAPTERS.items():
            self.assertEqual(body.count('</p>') + 1, len(highlights[page]))
        _output, report = _build(raw, texts, qwen=False)
        self.assertEqual('Source preparation removed this page, so it is not narrated.',
                         report['skipped_spine_items'][0]['message'])

    def test_a_contents_page_in_one_line_is_left_out(self):
        raw = _book([FLAT_CONTENTS])
        texts = _get_spoken(raw)
        self.assertNotIn('Chapter 2', ' '.join(texts))
        self.assert_exports(raw, texts, [('front0.xhtml', WHOLE)])

    def test_a_contents_list_exports_whatever_part_of_it_was_cut(self):
        # Source preparation cuts the heading alone or the whole list, by version.
        for front in ([LISTED_CONTENTS], [RIGHTS, LISTED_CONTENTS]):
            raw = _book(front)
            texts = _get_spoken(raw)
            self.assertNotIn('Contents', ' '.join(texts))
            listed = texts and 'The Harbour' in ' '.join(texts).split('Mara')[0]
            page = f'front{len(front) - 1}.xhtml'
            skipped = [('front0.xhtml', WHOLE)] * (len(front) - 1) + [(page, PART if listed else WHOLE)]
            with self.subTest(pages=len(front)):
                self.assert_exports(raw, texts, skipped, pages=((page,) if listed else ()) + tuple(CHAPTERS))

    def test_the_title_page_before_the_rights_page_goes_with_it(self):
        raw = _book(['<h1>The Ninth Boat</h1><p>Tobin Ash</p>', RIGHTS, FLAT_CONTENTS])
        texts = _get_spoken(raw)
        self.assertNotIn('The Ninth Boat', ' '.join(texts))
        self.assert_exports(raw, texts, [(f'front{n}.xhtml', WHOLE) for n in range(3)])

    def test_a_title_that_the_narration_starts_with_again_keeps_its_own_page(self):
        # The cut title page has the same words as the page that is narrated.
        title = '<h1>The Ninth Boat</h1>'
        raw = _book([title, RIGHTS, title], links=[('front0.xhtml', 'The Ninth Boat'), ('ch1.xhtml', 'The Lantern')])
        texts = _get_spoken(raw)
        self.assertTrue(' '.join(texts).startswith('The Ninth Boat'))
        self.assert_exports(raw, texts, [('front0.xhtml', WHOLE), ('front1.xhtml', WHOLE)],
                            pages=('front2.xhtml', *CHAPTERS))

    def test_a_closing_page_is_left_out(self):
        raw = _book([RIGHTS], [RIGHTS, '<p>Lantern Press</p><p>First published in 2019</p>'])
        texts = _get_spoken(raw)
        self.assertNotIn('2019', ' '.join(texts))
        self.assert_exports(raw, texts, [('front0.xhtml', WHOLE), ('back0.xhtml', WHOLE), ('back1.xhtml', WHOLE)])

    def test_contact_lines_and_a_closing_newsletter_leave_only_the_chapters(self):
        contacts = ('<p>12 Bay Street</p><p>Port Gray, NY 10001</p><p>Visit us at example.org</p>'
                    '<p>example.org/books</p><p>example.org/news</p>')
        front = RIGHTS.replace('<p>ISBN', contacts + '<p>ISBN')
        advert = '<p>Sign up for our newsletter!</p><p>https://example.org/join</p>'
        raw = _book([front], [RIGHTS, advert])
        texts = _get_spoken(raw)
        self.assertEqual(_get_spoken(_book()), texts)
        self.assert_exports(raw, texts, [('front0.xhtml', WHOLE), ('back0.xhtml', WHOLE), ('back1.xhtml', WHOLE)])

    def test_the_epilogue_keeps_its_newsletter_notice_and_highlights(self):
        epilogue = ('<h1>Epilogue</h1><p>She read the last notice on the door:</p>'
                    '<p>Sign up for our newsletter!</p><p>https://example.org/notice</p>')
        raw = _book(after=[epilogue, RIGHTS])
        texts = _get_spoken(raw)
        self.assertIn('Sign up for our newsletter!', ' '.join(texts))
        highlights = self.assert_exports(raw, texts, [('back1.xhtml', WHOLE)], pages=(*CHAPTERS, 'back0.xhtml'))
        self.assertIn('Sign up for our newsletter!', ' '.join(highlights['back0.xhtml']))

    def test_soft_breaks_in_the_closing_rights_page_do_not_affect_export(self):
        contacts = ''.join(f'https://example.org/publisher/contact/department/{n}<br/>' for n in range(12))
        rights = f'<p>Copyright © 2019 Tobin Ash<br/>{contacts}ISBN 978-1-4028-9462-6</p>'
        advert = '<p>Sign up for our newsletter!</p><p>https://example.org/join</p>'
        for after in ([rights, advert], [advert, rights]):
            with self.subTest(after=after):
                raw = _book(after=after)
                texts = _get_spoken(raw)
                self.assertEqual(_get_spoken(_book()), texts)
                self.assert_exports(raw, texts, [('back0.xhtml', WHOLE), ('back1.xhtml', WHOLE)])

    def test_dash_introduced_notice_keeps_its_highlights(self):
        ending = ('<p>Mara read the notice —</p><p>Harbor Newsletter</p>'
                  '<p>Sign up for our newsletter!</p><p>https://example.org/join</p>')
        raw = _book(after=[ending, RIGHTS])
        texts = _get_spoken(raw)
        self.assertIn('Sign up for our newsletter!', ' '.join(texts))
        highlights = self.assert_exports(raw, texts, [('back1.xhtml', WHOLE)], pages=(*CHAPTERS, 'back0.xhtml'))
        self.assertIn('Sign up for our newsletter!', ' '.join(highlights['back0.xhtml']))

    def test_soft_break_introduced_notice_keeps_its_highlights(self):
        ending = ('<p>Mara read the notice —<br/>Harbor Newsletter</p>'
                  '<p>Sign up for our newsletter!</p><p>https://example.org/join</p>')
        raw = _book(after=[ending, RIGHTS])
        texts = _get_spoken(raw)
        for qwen in (False, True):
            with self.subTest(timing='aligned' if qwen else 'chunk'):
                output, report = _build(raw, texts, qwen=qwen)
                self.assertIn('Sign up for our newsletter!', ' '.join(texts))
                self.assertEqual([('back1.xhtml', WHOLE)], _get_skipped(report))
                self.assertIn('Sign up for our newsletter!', ' '.join(_get_highlights(output)['back0.xhtml']))

    def test_wrapped_notice_title_keeps_invitation_highlights(self):
        invitation = 'Sign up for our newsletter!'
        ending = ('<p>Mara read the notice:<br/>Harbor</p><p>Newsletter</p>'
                  f'<p>{invitation}</p><p>https://example.org/join</p>')
        raw = _book(after=[ending, RIGHTS])
        texts = _get_spoken(raw)
        for qwen in (False, True):
            with self.subTest(timing='aligned' if qwen else 'chunk'):
                output, report = _build(raw, texts, qwen=qwen)
                self.assertIn(invitation, ' '.join(texts))
                self.assertEqual([('back1.xhtml', WHOLE)], _get_skipped(report))
                self.assertIn(invitation, ' '.join(_get_highlights(output)['back0.xhtml']))

    def test_story_text_on_the_same_page_keeps_its_highlight(self):
        for name, front, back, page, kept in (
                ('front', [RIGHTS + '<p>For Ines, who kept the light burning.</p>'], [], 'front0.xhtml',
                 'For Ines, who kept the light burning.'),
                ('back', [], ['<h1>Nobody asked where it had been</h1>' + RIGHTS], 'back0.xhtml',
                 'Nobody asked where it had been')):
            with self.subTest(name):
                raw = _book(front, back)
                texts = _get_spoken(raw)
                self.assertIn(kept, ' '.join(texts))
                self.assertNotIn('reserved', ' '.join(texts))
                pages = (page, *CHAPTERS) if front else (*CHAPTERS, page)
                highlights = self.assert_exports(raw, texts, [(page, PART)], pages=pages)
                self.assertEqual([kept], highlights[page])
                message = _build(raw, texts, qwen=False)[1]['skipped_spine_items'][0]['message']
                self.assertEqual('Source preparation removed part of this page. '
                                 'That part is not narrated and has no highlight.', message)

    def test_project_gutenberg_notices_are_left_out(self):
        chapters = {**CHAPTERS, 'ch1.xhtml': f'<div>{GUTENBERG_HEADER}</div>' + CHAPTERS['ch1.xhtml'],
                    'ch3.xhtml': CHAPTERS['ch3.xhtml'] + f'<div>{GUTENBERG_LICENCE}</div>'}
        for name, raw, skipped in (
                ('own pages', _book([GUTENBERG_HEADER], [GUTENBERG_LICENCE]),
                 [('front0.xhtml', WHOLE), ('back0.xhtml', WHOLE)]),
                ('inside the chapters', _book(chapters=chapters), [('ch1.xhtml', PART), ('ch3.xhtml', PART)])):
            with self.subTest(name):
                texts = _get_spoken(raw)
                self.assertNotIn('Gutenberg', ' '.join(texts))
                highlights = self.assert_exports(raw, texts, skipped)
                self.assertNotIn('Gutenberg', str(highlights))

    def test_a_navigation_label_that_was_cut_with_its_page_is_allowed(self):
        # The import adds the labels of pages that have no such heading, also of a page with a picture only.
        links = [('front0.xhtml', 'Cover'), ('front1.xhtml', 'Copyright Notice'), ('ch1.xhtml', 'The Lantern'),
                 ('back0.xhtml', 'Copyright'), ('back1.xhtml', 'Copyright')]
        raw = _book(['<img alt="" src="cover.png"/>', RIGHTS], [RIGHTS, '<img alt="" src="end.png"/>'], links=links)
        self.assertIn('Copyright Notice', extract_epub_text('book.epub', archive_bytes=raw))
        texts = _get_spoken(raw)
        self.assertNotIn('Copyright', ' '.join(texts))
        self.assert_exports(raw, texts, [('front1.xhtml', WHOLE), ('back0.xhtml', WHOLE)])

    def test_a_label_that_stays_in_the_narration_plays_without_a_highlight(self):
        # The cut starts below the label that the import puts before the closing page.
        links = [('ch1.xhtml', 'The Lantern'), ('back0.xhtml', 'About the Edition')]
        raw = _book([RIGHTS], [RIGHTS], links=links)
        texts = _get_spoken(raw)
        self.assertEqual('About the Edition', texts[-1])
        self.assert_exports(raw, texts, [('front0.xhtml', WHOLE), ('back0.xhtml', WHOLE)])
        for name, changed in (('other words', [*texts[:-1], 'About the Author']), ('twice', [*texts, texts[-1]])):
            with self.subTest(name):
                self.assert_refuses(raw, changed, 'About the')

    def test_a_cut_line_with_the_words_of_the_first_heading_does_not_take_its_audio(self):
        # A contents list with one entry ends with the words that the story starts with.
        raw = _book(['<h1>Contents</h1><p>The Lantern</p>'])
        lines = _get_lines(_book())
        self.assertEqual('The Lantern', lines[0])
        text = extract_epub_text('book.epub', archive_bytes=raw)
        with patch.object(epub_readaloud, '_get_source_texts', return_value=(text, '\n\n'.join(lines))):
            self.assert_exports(raw, lines, [('front0.xhtml', WHOLE)])

    def test_pages_that_nobody_narrates_can_stand_before_the_rights_page(self):
        manifest, spine = '<item id="c0" ', '<itemref idref="c0"/>'
        for name, item, member, skipped in (
                ('navigation', '<itemref idref="nav"/>', None, []),
                ('not linear', '<itemref idref="extra" linear="no"/>',
                 ('application/xhtml+xml', _page('<p>A map of the quay.</p>')),
                 [('extra', 'non_linear_spine_item')]),
                ('picture', '<itemref idref="extra"/>',
                 ('image/svg+xml', '<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>'), [])):
            with self.subTest(name):
                changes, members = [(spine, item + spine)], []
                if member:
                    changes.append((manifest, f'<item id="extra" href="extra" media-type="{member[0]}"/>' + manifest))
                    members.append(('OEBPS/extra', member[1]))
                raw = _edit(_book([RIGHTS]), changes, members)
                for qwen in (False, True):
                    _output, report = _build(raw, _get_spoken(raw), qwen=qwen)
                    self.assertEqual([*skipped, ('front0.xhtml', WHOLE)], _get_skipped(report))

    def test_scene_breaks_and_loose_text_on_the_page_do_not_matter(self):
        breaks = _book(['<p>Copyright © 2019 Tobin Ash</p><hr/><p>All rights reserved.</p>'])
        self.assertIn('\u25a0', extract_epub_text('book.epub', archive_bytes=breaks))
        loose = _make_epub(
            {'front0.xhtml': f'<html xmlns="{XHTML_NS}"><head><title>Page</title></head>Copyright © 2019 Tobin Ash'
                             '<body><p>All rights reserved.</p><p>ISBN 978-1-4028-9462-6</p></body></html>',
             **{name: _page(body) for name, body in CHAPTERS.items()}}, [('ch1.xhtml', 'The Lantern')])
        for name, raw in (('scene break', breaks), ('loose text', loose)):
            with self.subTest(name):
                texts = _get_spoken(raw)
                self.assertNotIn('reserved', ' '.join(texts))
                self.assert_exports(raw, texts, [('front0.xhtml', WHOLE)])

    def test_a_script_from_the_older_ruby_rule_exports_too(self):
        # Versions before #4019 spoke the base of a reading in decomposed kana.
        ruby = '<ruby>額<rt>か\u3099く</rt></ruby>'
        raw = _book([RIGHTS + f'<p>© 2019 {ruby}</p>'], [RIGHTS],
                    chapters={**CHAPTERS, 'ch2.xhtml': f'<h1>The Harbour</h1><p>{ruby}を見た。</p>'})
        lines = _get_lines(raw)
        self.assertIn('\u304cくを見た。', lines)
        for name, texts in (('today', lines), ('older', [line.replace('\u304cく', '額') for line in lines])):
            with self.subTest(name):
                self.assert_exports(raw, texts, [('front0.xhtml', WHOLE), ('back0.xhtml', WHOLE)])

    def test_notices_inside_the_book_are_left_out_too(self):
        # Two joined books leave more than one piece of kept text.
        notices = f'<div>{GUTENBERG_LICENCE}{GUTENBERG_HEADER}</div>'
        chapters = {**CHAPTERS, 'ch2.xhtml': notices + CHAPTERS['ch2.xhtml']}
        raw = _book([GUTENBERG_HEADER], [GUTENBERG_LICENCE], chapters=chapters, links=[('ch1.xhtml', 'The Lantern')])
        lines = _get_lines(raw)
        self.assertNotIn('Gutenberg', ' '.join(lines))
        highlights = self.assert_exports(
            raw, lines, [('front0.xhtml', WHOLE), ('ch2.xhtml', PART), ('back0.xhtml', WHOLE)])
        self.assertNotIn('Gutenberg', str(highlights))
        harbour = lines.index('The Harbour')
        self.assert_refuses(raw, lines[:harbour] + lines[harbour + 1:], 'The Harbour')

    def test_a_cut_between_two_kept_pages_is_left_out(self):
        # Source preparation can keep the title page and cut the contents list below it.
        title = '<h1>The Ninth Boat</h1><p>A story of the quay</p>'
        raw = _book([RIGHTS, title, LISTED_CONTENTS])
        text = extract_epub_text('book.epub', archive_bytes=raw)
        story = ['The Ninth Boat', 'A story of the quay', *_get_lines(_book())]
        contents = ['Contents', 'The Lantern', 'The Harbour', 'The Storm']
        with patch.object(epub_readaloud, '_get_source_texts', return_value=(text, '\n\n'.join(story))):
            highlights = self.assert_exports(
                raw, story, [('front0.xhtml', WHOLE), ('front2.xhtml', WHOLE)], pages=('front1.xhtml', *CHAPTERS))
            self.assertEqual('The Lantern', highlights['ch1.xhtml'][0])
            # A script from an older version can still speak the list.
            self.assert_exports(raw, story[:2] + contents + story[2:], [('front0.xhtml', WHOLE)],
                                pages=('front1.xhtml', 'front2.xhtml', *CHAPTERS))
            for name, changed, words in (
                    ('title page', story[2:], 'The Ninth Boat'), ('subtitle', story[:1] + story[2:], 'A story of'),
                    ('first heading', story[:2] + story[3:], 'The Lantern'),
                    ('part of the list', story[:2] + contents[:2] + story[2:], 'The Lantern')):
                with self.subTest(missing=name):
                    self.assert_refuses(raw, changed, words)

    def test_a_kept_text_with_other_lines_cuts_nothing(self):
        lines = epub_readaloud._get_source_lines
        self.assertEqual([], lines('one\n\ntwo', 'one\n\nthree'))
        self.assertEqual([('one', False), ('two', True), ('three', False)], lines('one\n\ntwo\nthree', 'one\n\nthree'))

    def test_a_gutenberg_notice_cannot_take_the_highlight_from_a_kept_page(self):
        epigraph = ('This website includes information about Project Gutenberg™, including how to '
                    'subscribe to our email newsletter to hear about new eBooks.')
        raw = _book([GUTENBERG_HEADER, f'<p>{epigraph}</p>', GUTENBERG_LICENCE])
        self.assertEqual(2, _get_lines(raw, prepare=False).count(epigraph))
        lines = _get_lines(raw)
        self.assertEqual([epigraph], lines[:1])
        highlights = self.assert_exports(
            raw, lines, [('front0.xhtml', WHOLE), ('front2.xhtml', WHOLE)], pages=('front1.xhtml', *CHAPTERS))
        self.assertEqual([epigraph], highlights['front1.xhtml'])
        self.assert_refuses(raw, lines[1:])

    def test_a_contents_list_cannot_take_the_highlight_from_a_kept_title_page(self):
        # #4694 cuts the list and can keep the title page above it. The last entry is the title.
        title = 'The Ninth Boat'
        contents = LISTED_CONTENTS + f'<p>{title}</p>'

        def cut_list(text, _limit):
            start = text.index('Contents')
            end = text.index(title, start) + len(title)
            return text[:start], text[end:].lstrip(), 0

        def strip(text):
            before, after, _opening = cut_list(text, len(text))
            closing = after.find('Copyright')
            return (before[before.index(title):] + (after[:closing] if closing > 0 else after),
                    {'front_paragraphs': 1, 'back_paragraphs': 3 if closing > 0 else 0})

        for name, before, after in (
                ('no notice', [], []), ('rights at both ends', [RIGHTS], [RIGHTS]),
                ('Project Gutenberg', [GUTENBERG_HEADER], [GUTENBERG_LICENCE])):
            raw = _book([*before, f'<h1>{title}</h1>', contents], after)
            page = f'front{len(before)}.xhtml'
            skipped = [(f'front{number}.xhtml', WHOLE) for number in range(len(before) + 2) if number != len(before)]
            skipped += [('back0.xhtml', WHOLE) for _page in after]
            with (self.subTest(name), patch.object(epub_readaloud, 'strip_publisher_matter', side_effect=strip),
                  patch.object(source_normalization, '_cut_contents_list', cut_list, create=True)):
                text, kept, ranges = epub_readaloud._get_source_texts(raw)
                self.assertEqual(kept, _get_uncut(text, ranges))
                lines = [line for line in kept.splitlines() if line.strip()]
                self.assertEqual([title, 'The Lantern'], lines[:2])
                highlights = self.assert_exports(raw, lines, skipped, pages=(page, *CHAPTERS))
                self.assertEqual([title], highlights[page])
                self.assert_refuses(raw, lines[1:], title)

    def test_the_ranges_leave_exactly_what_source_preparation_keeps(self):
        # The real source preparation. If it learns to cut in another way, the ranges must follow.
        title = 'The \u201cNinth\u201d Boat'
        chapters = {f'ch{number}.xhtml': f'<h1>{name}</h1>' + ''.join(
            f'<p>Mara counted boat {number} {row} on the quay.</p>' for row in range(9))
            for number, name in enumerate(('The Lantern', 'The Harbour', 'The Storm', title), 1)}
        listed = [f'<h1>{title}</h1>', LISTED_CONTENTS + f'<p>{title}</p>']
        manifesto = ('<p>Manifesto.</p><p>A note.</p><p>Original Web Novel Chapter - Complete.</p>'
                     '<p>Original Translation by Tobin Ash.</p>')
        for name, before, after, pages in (
                ('nothing', [], [], None), ('rights', [RIGHTS], [], None), ('closing', [], [RIGHTS], None),
                ('both ends', [RIGHTS], [RIGHTS], None), ('fan notes', [manifesto, RIGHTS], [RIGHTS], None),
                ('notices', [GUTENBERG_HEADER], [GUTENBERG_LICENCE], None),
                ('list', listed, [], chapters), ('rights and list', [RIGHTS, *listed], [RIGHTS], chapters),
                ('fan notes and list', [manifesto, *listed], [], chapters),
                ('notices and list', [GUTENBERG_HEADER, *listed], [GUTENBERG_LICENCE], chapters)):
            with self.subTest(name):
                raw = _book([*before], after, chapters=pages)
                text, kept, ranges = epub_readaloud._get_source_texts(raw)
                self.assertEqual(get_preprocessed_source(text)[0], kept)
                self.assertEqual(kept, _get_uncut(text, ranges))
                self.assertEqual(sorted(ranges), list(ranges))
                if pages:
                    title_page = f'front{len(before) - 2}.xhtml'
                    lines = [line for line in kept.splitlines() if line.strip()]
                    self.assertEqual(title, lines[0])
                    for qwen in (False, True):
                        highlights = _get_highlights(_build(raw, lines, qwen=qwen)[0])
                        self.assertEqual([title], highlights[title_page])
                elif before or after:
                    self.assertNotEqual(text, kept)

    def test_a_cut_without_known_ranges_is_found_by_its_lines(self):
        before, listed, after = 'one\n\n', 'list\n\n', 'two\n\nsix\n\nten'
        text = before + listed + after
        for name, kept, closing in (
                ('the list is cut', before + after, 0), ('the title and the list are cut', after, 0),
                ('the list stays', listed + after, 0), ('the list stays, a closing page is cut', listed + after[:-3], 1)):
            with (self.subTest(name),
                  patch.object(source_normalization, '_cut_contents_list', lambda *_: (before, after, 0), create=True)):
                self.assertEqual(kept, _get_uncut(text, epub_readaloud._get_publisher_ranges(text, kept, closing)))
                # The list and a line of the story: no step of source preparation cuts this.
                self.assertEqual((), epub_readaloud._get_publisher_ranges(text, 'one\n\nsix\n\nten', 0))
        self.assertEqual([('one', True), ('two', False), ('six', True), ('ten', False)],
                         epub_readaloud._get_source_lines('one\ntwo\nsix\nten', 'two\nten', [(0, 4)]))
        # The first of two places that fit alike.
        self.assertEqual([('one', False), ('two', True), ('one', True), ('six', True), ('ten', False)],
                         epub_readaloud._get_source_lines('one\ntwo\none\nsix\nten', 'one\nten'))

    def test_a_cut_in_the_prepared_text_goes_around_an_earlier_cut(self):
        # 01[23]4567[8]9 leaves 0145679.
        get_ranges = epub_readaloud._get_original_cut_ranges
        ranges = [(2, 4), (8, 9)]
        for left, right, expected in (
                (0, 0, ranges), (0, 1, [(0, 1), *ranges]), (1, 3, [(1, 2), (2, 4), (4, 5), (8, 9)]),
                (2, 6, [(2, 4), (4, 8), (8, 9)]), (6, 7, [*ranges, (9, 10)]),
                (0, 7, [(0, 2), (2, 4), (4, 8), (8, 9), (9, 10)])):
            with self.subTest(left=left, right=right):
                found = get_ranges(10, ranges, left, right)
                self.assertEqual(expected, found)
                self.assertEqual('0145679'[:left] + '0145679'[right:], _get_uncut('0123456789', found))

    def test_a_repeated_run_must_leave_room_for_the_rest_of_the_book(self):
        self.assertEqual(
            [('one', False), ('cut', True), ('one', False), ('one', False), ('two', False)],
            epub_readaloud._get_source_lines('one\ncut\none\none\ntwo', 'one\none\none\ntwo'))

    def test_surplus_repeated_lines_bound_the_search(self):
        repeats = 256
        text = 'one\ncut\n' * (2 * repeats) + 'two'
        kept = 'one\n' * repeats + 'two'
        takewhile = epub_readaloud.takewhile
        fits = 0

        def count_fit(predicate, pairs):
            nonlocal fits
            fits += 1
            return takewhile(predicate, pairs)

        with patch.object(epub_readaloud, 'takewhile', count_fit):
            rows = epub_readaloud._get_source_lines(text, kept)

        self.assertEqual(kept.splitlines(), [line for line, cut in rows if not cut])
        self.assertLessEqual(fits, 50 * (repeats + 1))

    def test_the_50th_candidate_is_selected_when_it_is_the_best_fit(self):
        # Pin the exact _MAX_FIT_LINES=50 boundary so a cap of 49 fails this test (#4725).
        prefix = ['keep'] * 61
        decoys = ['one', 'bad'] * 49
        text = '\n'.join([*prefix, 'cut', *decoys, 'one', 'target', 'end'])
        kept = '\n'.join([*prefix, 'one', 'target', 'end'])
        rows = epub_readaloud._get_source_lines(text, kept)
        self.assertEqual([(line, False) for line in prefix], rows[:61])
        self.assertEqual([('cut', True), *[(line, True) for line in decoys]], rows[61:62 + len(decoys)])
        self.assertEqual([('one', False), ('target', False), ('end', False)], rows[62 + len(decoys):])

    @given(
        tokens=st.lists(st.sampled_from(['a', 'b', 'c', 'd']), min_size=1, max_size=24),
        mask=st.lists(st.booleans(), min_size=1, max_size=24),
    )
    def test_property_source_lines_preserves_kept_subsequence_within_budget(self, tokens, mask):
        n = min(len(tokens), len(mask))
        pairs = list(zip(tokens[:n], mask[:n], strict=True))
        kept_lines = [line for line, keep in pairs if keep]
        if not kept_lines:
            return
        rows = epub_readaloud._get_source_lines('\n'.join(tokens[:n]), '\n'.join(kept_lines))
        self.assertEqual(kept_lines, [line for line, cut in rows if not cut])
        self.assertEqual(tokens[:n], [line for line, _cut in rows])

    def test_a_long_contents_list_does_not_take_the_first_heading(self):
        # The heading of chapter 1 is more than 50 lines below its entry in the list.
        listed = LISTED_CONTENTS + ''.join(f'<p>Letter {number}</p>' for number in range(60))
        raw = _book([listed])
        text = extract_epub_text('book.epub', archive_bytes=raw)
        story = _get_lines(_book())
        with patch.object(epub_readaloud, '_get_source_texts', return_value=(text, '\n\n'.join(story))):
            highlights = self.assert_exports(raw, story, [('front0.xhtml', WHOLE)])
        self.assertEqual('The Lantern', highlights['ch1.xhtml'][0])

    def test_the_limit_counts_only_the_places_after_the_kept_lines(self):
        story = ['one'] * 60 + ['six']
        rows = epub_readaloud._get_source_lines(
            '\n'.join([*story, 'cut', 'one', 'two', 'one', 'ten']), '\n'.join([*story, 'one', 'ten']))
        self.assertEqual([(line, False) for line in story], rows[:61])
        self.assertEqual([('cut', True), ('one', True), ('two', True), ('one', False), ('ten', False)], rows[61:])

    def test_a_line_that_comes_back_keeps_its_own_page(self):
        # The title stands on two pages, and each page has a cut below it.
        title = '<h1>The Ninth Boat</h1>'
        raw = _book([title, LISTED_CONTENTS, title, RIGHTS],
                    links=[('front1.xhtml', 'Table of Contents'), ('ch1.xhtml', 'The Lantern')])
        text = extract_epub_text('book.epub', archive_bytes=raw)
        self.assertIn('Table of Contents', text)
        story = ['The Ninth Boat', 'The Ninth Boat', *_get_lines(_book())]
        with patch.object(epub_readaloud, '_get_source_texts', return_value=(text, '\n\n'.join(story))):
            self.assert_exports(raw, story, [('front1.xhtml', WHOLE), ('front3.xhtml', WHOLE)],
                                pages=('front0.xhtml', 'front2.xhtml', *CHAPTERS))
            self.assert_refuses(raw, story[1:], 'The Ninth Boat')
        lines = epub_readaloud._get_source_lines
        self.assertEqual([('one', False), ('two', True), ('one', False), ('two', True)],
                         lines('one\ntwo\none\ntwo', 'one\none'))
        self.assertEqual([], lines('one\ntwo', 'one\none'))
        # The list and the story can share more than one line in a row.
        self.assertEqual([True] * 3 + [False] * 3, [cut for _line, cut in lines(
            'Part One\nThe Lantern\nThe Harbour\nPart One\nThe Lantern\nMara lit it.',
            'Part One\nThe Lantern\nMara lit it.')])

    def test_a_sign_without_letters_goes_with_the_text_around_it(self):
        rights = '<p>\u25a0</p><p>Copyright © 2019 Tobin Ash</p><p>\u25a0</p><p>All rights reserved.</p>'
        title = '<p>\u25a0</p><h1>The Ninth Boat</h1><p>\u25a0</p><p>A story of the quay</p>'
        story = ['The Ninth Boat', 'A story of the quay', *_get_lines(_book())]
        for name, pages, removed in (
                ('cut page first', [rights, title, LISTED_CONTENTS], {'front0': [0, 1, 2, 3], 'front2': [0, 1, 2, 3]}),
                ('kept page first', [title, LISTED_CONTENTS, rights], {'front1': [0, 1, 2, 3], 'front2': [0, 1, 2, 3]}),
                ('one page', [rights + title + rights], {'front0': [0, 1, 2, 3, 9, 10, 11]})):
            with self.subTest(name):
                raw = _book(pages)
                text = extract_epub_text('book.epub', archive_bytes=raw)
                with patch.object(epub_readaloud, '_get_source_texts', return_value=(text, '\n\n'.join(story))):
                    ends = epub_readaloud._get_cut_ends(epub_readaloud._get_source_lines(text, '\n\n'.join(story)))
                    found = epub_readaloud._get_removed_segments(raw, ends)
                    self.assertEqual({f'OEBPS/{page}.xhtml': rows for page, rows in removed.items()},
                                     {path: sorted(rows) for path, rows in found.items()})
                    self.assert_exports(raw, story, [
                        (f'{page}.xhtml', PART if name == 'one page' else WHOLE) for page in removed],
                        pages=(*(f'front{n}.xhtml' for n, body in enumerate(pages) if title in body), *CHAPTERS))

    def test_html_pages_are_left_out_too(self):
        raw = _book([RIGHTS], media_type='text/html')
        self.assert_exports(raw, _get_spoken(raw), [('front0.xhtml', WHOLE)])

    def test_a_script_that_speaks_the_pages_exports_them_all(self):
        raw = _book([RIGHTS, FLAT_CONTENTS], [RIGHTS])
        texts = _get_lines(raw, prepare=False)
        self.assertIn('ISBN', ' '.join(texts))
        with patch.object(epub_readaloud, '_get_source_texts') as removed:
            self.assert_exports(raw, texts, [], pages=('front0.xhtml', 'front1.xhtml', *CHAPTERS, 'back0.xhtml'))
        removed.assert_not_called()

    def test_an_older_script_can_speak_some_of_the_pages(self):
        # An earlier version cut fewer pages than source preparation cuts today.
        first, second, last = (f'Chapter {n} • Chapter {n + 1} • Chapter {n + 2}' for n in (1, 4, 7))
        raw = _book([RIGHTS, f'<p>{first}</p>', f'<p>{second}</p>'], [f'<p>{last}</p>', RIGHTS])
        today = _get_spoken(raw)
        self.assertNotIn('Chapter', ' '.join(today))
        self.assert_exports(raw, [second, *today, last], [
            ('front0.xhtml', WHOLE), ('front1.xhtml', WHOLE), ('back1.xhtml', WHOLE)],
            pages=('front2.xhtml', *CHAPTERS, 'back0.xhtml'))
        self.assert_exports(raw, today, [
            *((f'front{n}.xhtml', WHOLE) for n in range(3)), ('back0.xhtml', WHOLE), ('back1.xhtml', WHOLE)])

    def test_an_older_script_can_speak_the_pages_next_to_the_story(self):
        # Each spoken page has two lines, so a script that is read in another order does not fit.
        front, back = ['Lantern Press', 'First published in 2019'], ['First published in 2019', 'Lantern Press']
        before, after = (''.join(f'<p>{line}</p>' for line in lines) for lines in (front, back))
        raw = _book([RIGHTS, before], [after, RIGHTS])
        today = _get_lines(raw)
        self.assertEqual(_get_lines(_book()), today)
        self.assert_exports(raw, [*front, *today, *back], [('front0.xhtml', WHOLE), ('back1.xhtml', WHOLE)],
                            pages=('front1.xhtml', *CHAPTERS, 'back0.xhtml'))
        for name, texts in (('front', [*front[::-1], *today, *back]), ('back', [*front, *today, *back[::-1]])):
            with self.subTest(other_order=name):
                self.assert_refuses(raw, texts)

    def test_a_missing_chapter_still_refuses(self):
        raw = _book([RIGHTS, FLAT_CONTENTS], [RIGHTS])
        lines = _get_lines(raw)
        first, second, third = (lines.index(name) for name in ('The Lantern', 'The Harbour', 'The Storm'))
        self.assertEqual(0, first)
        for name, rest, words in (
                ('first', lines[second:], 'The Lantern'),
                ('middle', lines[:second] + lines[third:], 'The Harbour'),
                ('last', lines[:third], 'The Storm')):
            with self.subTest(missing=name):
                self.assert_refuses(raw, rest, words)

    def test_a_changed_or_missing_story_line_still_refuses(self):
        raw = _book([RIGHTS], [RIGHTS])
        lines = _get_lines(raw)
        for name, changed in (
                ('changed', [line.replace('nine', 'ten') for line in lines]),
                ('missing first', lines[1:]),
                ('missing last', lines[:-1]),
                ('missing middle', [line for line in lines if 'net' not in line]),
                ('added', [*lines, 'A tenth boat came in.']),
                ('added first', ['It was winter.', *lines])):
            with self.subTest(name):
                self.assertNotEqual(lines, changed)
                self.assert_refuses(raw, changed)

    def test_a_page_that_source_preparation_keeps_still_refuses_without_its_words(self):
        rights_in_the_middle = {}
        for name, body in CHAPTERS.items():
            rights_in_the_middle[name] = body
            if name == 'ch1.xhtml':
                rights_in_the_middle['mid.xhtml'] = RIGHTS
        dedication = '<p>For Ines, who kept the light burning.</p>'
        for name, raw, words in (
                ('dedication after the rights page', _book([RIGHTS, dedication]), 'For Ines'),
                ('dedication on the rights page', _book([RIGHTS + dedication]), 'For Ines'),
                ('dedication on the closing page', _book([], [dedication + RIGHTS]), 'For Ines'),
                ('rights page inside the story', _book(chapters=rights_in_the_middle), 'Copyright'),
                ('afterword', _book([], ['<p>The author lives by the sea.</p>']), 'The author lives')):
            with self.subTest(name):
                lines = _get_lines(raw)
                self.assertIn(words, ' '.join(lines))
                left = [line for line in lines if not any(
                    word in line for word in ('For Ines', 'Copyright', 'reserved', 'ISBN', 'The author'))]
                self.assert_refuses(raw, left, words)

    def test_other_paragraph_breaks_do_not_move_the_cut(self):
        # The export also reads a page with the breaks of older versions, which count paragraphs differently.
        joined = '<div><summary>Copyright © 2019 Tobin Ash</summary><summary>All rights reserved.</summary></div>'
        raw = _book([joined + '<p>ISBN 978-1-4028-9462-6</p><p>For Ines.</p><p>She kept the light burning.</p>'])
        lines = _get_lines(raw)
        self.assertEqual(['For Ines.', 'She kept the light burning.'], lines[:2])
        self.assert_exports(raw, lines, [('front0.xhtml', PART)], pages=('front0.xhtml', *CHAPTERS))
        self.assert_refuses(raw, lines[1:], 'For Ines.')

    def test_the_refusal_names_the_story_and_not_the_page_that_was_cut(self):
        raw = _book([RIGHTS])
        lines = _get_lines(raw)
        self.assert_refuses(raw, [line.replace('Mara', 'Nora') for line in lines], "EPUB 'mara', spoken 'nora'")
        # Without its pages the story fits less far here, so the first refusal helps more.
        self.assert_refuses(raw, ['Copyright © 2019 Tobin Ash', 'All wrongs reserved.', *lines],
                            "EPUB 'rights', spoken 'wrongs'")

    def test_a_book_without_cut_pages_keeps_its_refusal(self):
        raw = _book()
        lines = _get_lines(raw)
        real = epub_readaloud._build_epub_readaloud
        with patch.object(epub_readaloud, '_build_epub_readaloud', wraps=real) as build:
            self.assert_refuses(raw, lines[1:], 'The Lantern')
        self.assertEqual(2, build.call_count)  # once for each timing mode

    def test_a_fault_while_reading_the_source_again_keeps_the_refusal(self):
        raw = _book([RIGHTS])
        texts = _get_spoken(raw)
        for error, logged in ((ValueError('unreadable'), False), (LookupError('fault'), True)):
            with self.subTest(type(error).__name__), \
                    patch('routers.script.extract_epub_text', side_effect=error), \
                    patch.object(epub_readaloud.logging.getLogger('AlexandriaUI'), 'exception') as log:
                self.assert_refuses(raw, texts, "spine text: 'Copyright © 2019 Tobin Ash'")
                self.assertEqual(logged, log.called)

    def test_cancelling_while_the_source_is_read_stops_the_export(self):
        raw = _book([RIGHTS])
        texts = _get_spoken(raw)
        cancelled = []

        def extract(*args, **kwargs):
            cancelled.append(True)
            return extract_epub_text(*args, **kwargs)

        with patch('routers.script.extract_epub_text', extract), self.assertRaisesRegex(ValueError, 'cancelled'):
            _build(raw, texts, qwen=False, cancel_check=lambda: bool(cancelled))
        self.assertEqual([True], cancelled)

    def test_the_source_is_read_once_for_all_readings(self):
        # A refused book is tried with each saved sign reading, and each HTML book also as it is.
        raw = _book([RIGHTS], chapters={**CHAPTERS, 'ch2.xhtml': CHAPTERS['ch2.xhtml'] + '<p>Pages 3~5 were wet.</p>'},
                    media_type='text/html')
        lines = _get_lines(raw)[:-1]
        entries, _aligned = _make_entries_from_texts(lines)
        real = epub_readaloud._build_epub_readaloud
        with patch('routers.script.extract_epub_text', wraps=extract_epub_text) as extract, \
                patch.object(epub_readaloud, '_build_epub_readaloud', wraps=real) as build:
            with self.assertRaisesRegex(ValueError, 'Then the ninth boat came in'):
                build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3', audio_filename='audiobook.mp3',
                    script_entries=[{**entry, 'text': line} for entry, line in zip(entries, lines, strict=True)])
        self.assertGreater(build.call_count, 4)
        self.assertEqual(1, extract.call_count)


if __name__ == '__main__':
    unittest.main()
