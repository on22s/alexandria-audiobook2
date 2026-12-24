"""Regression and property tests for EPUB word-extraction parity and speed."""
import re
import time
import unicodedata
import unittest
from unittest.mock import patch

import diagnostics
import epub_readaloud as reader
import literal_fidelity
import script_preflight
from hypothesis import example, given, settings, strategies as st
from alexandria_alignment import HtmlFlowParser, _extract_bs4_visible_text, _parse_html_soup, load_epub
from routers import script
from routers.script import extract_epub_text
from tests.test_epub_hidden_attribute import _load_bytes, make_epub
from tests.test_epub_readaloud_title_prefix import (
    _aligned_rows, _build, _chapter, _clips, _make_epub, _script_entries)
from tests.test_support import keep_html5_helper

setUpModule = keep_html5_helper  # hundreds of books
XHTML = 'application/xhtml+xml'
HTML = 'text/html'


class CutEntityAtEofTests(unittest.TestCase):
    """#3759: import keeps trailing text held behind an incomplete entity at EOF."""

    def test_cut_entity_at_eof_preserves_trailing_words(self):
        cases = (
            (b'<html><body><p>One.</p><p>tail &am', 'One.\n\ntail &am'),
            (b'<html><body><p>One.</p><p>tail &', 'One.\n\ntail &'),
            (b'<html><body><p>One.</p><p>A &amp; tail &am', 'One.\n\nA & tail &am'),
            (b'<html><body><p>One.</p><p>tail &amp', 'One.\n\ntail &'),
            (b'<html><body><p>One.</p><p>tail &#65', 'One.\n\ntail A'),
        )
        for doc, expected in cases:
            with self.subTest(doc=doc):
                raw = make_epub('', media_type=HTML, raw_document=doc, toc_links=[])
                extracted = extract_epub_text('t.epub', archive_bytes=raw)
                self.assertEqual(expected, extracted)
                flow = HtmlFlowParser.read_chapter(doc.decode('utf-8'), omit_hidden=True)
                flow_text = ' '.join(
                    _extract_bs4_visible_text(_parse_html_soup(''.join(flow.parts))).split()
                )
                self.assertEqual(' '.join(expected.split()), flow_text)
                self.assertEqual(
                    ' '.join(expected.split()),
                    ' '.join(_load_bytes(raw).split()),
                )

    def test_cut_entity_inside_hidden_element_stays_hidden(self):
        doc_hidden = b'<html><body><p>One.</p><p hidden="">secret &am'
        raw_hidden = make_epub('', media_type=HTML, raw_document=doc_hidden, toc_links=[])
        self.assertEqual('One.', extract_epub_text('t.epub', archive_bytes=raw_hidden))
        doc_after = b'<html><body><p>One.</p><p hidden="">secret</p><p>tail &am'
        raw_after = make_epub('', media_type=HTML, raw_document=doc_after, toc_links=[])
        self.assertEqual('One.\n\ntail &am', extract_epub_text('t.epub', archive_bytes=raw_after))

    def test_cut_entity_inside_unclosed_ruby_stays_in_ruby(self):
        doc = b'<html><body><p>One.</p><ruby>base &am'
        raw = make_epub('', media_type=HTML, raw_document=doc, toc_links=[])
        self.assertEqual('One.\n\nbase &am', extract_epub_text('t.epub', archive_bytes=raw))

    def test_cut_entity_accessor_and_feed_only_controls(self):
        extractor = script._HTMLTextExtractor(html_rcdata=True)
        extractor.feed('<p>One.</p><p>tail &am')
        self.assertEqual('One.\n\ntail &am', extractor.get_text())
        for doc, expected in (
            (b'<html><body><p>One.</p><p>tail <b', 'One.\n\ntail'),
            (b'<html><body><p>One.</p><!-- secret &am', 'One.'),
        ):
            with self.subTest(doc=doc):
                raw = make_epub('', media_type=HTML, raw_document=doc, toc_links=[])
                self.assertEqual(expected, extract_epub_text('t.epub', archive_bytes=raw))
        raw_script = make_epub(
            '', media_type=HTML, raw_document=b'<html><body><p>One.</p><script>x &am', toc_links=[]
        )
        with self.assertRaisesRegex(ValueError, r'unclosed <script>'):
            extract_epub_text('t.epub', archive_bytes=raw_script)


class TemplateSkippedTests(unittest.TestCase):
    """#3764: <template> content is skipped by import, alignment, and read-along."""

    def test_template_skipped_across_all_readers_html_and_xhtml(self):
        for media in (HTML, XHTML):
            with self.subTest(media=media):
                raw = make_epub(
                    '<p>One.</p><template><p>Model.</p></template><p>Two.</p>',
                    media_type=media,
                    toc_links=[('ch1.xhtml', 'One')],
                )
                self.assertEqual('One.\n\nTwo.', extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual('One. Two.', ' '.join(_load_bytes(raw).split()))
                self.assertEqual('One.\nTwo.', reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
                for qwen in (False, True):
                    output, _ = _build(raw, ['One.', 'Two.'], qwen=qwen)
                    reader.validate_epub_readaloud(output)
                    rows, _ = _clips(output)
                    self.assertEqual(['One.', 'Two.'], [r[1] for r in rows])

    def test_inline_and_nested_template_do_not_split_paragraph_or_leak(self):
        for media in (HTML, XHTML):
            with self.subTest(media=media):
                raw = make_epub(
                    '<p>One <template><p>Outer <template>Inner</template> tail</p></template>two.</p>',
                    media_type=media,
                    toc_links=[('ch1.xhtml', 'One')],
                )
                self.assertEqual('One two.', extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual('One two.', ' '.join(_load_bytes(raw).split()))
                self.assertEqual('One two.', reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
                for qwen in (False, True):
                    output, _ = _build(raw, ['One two.'], qwen=qwen)
                    reader.validate_epub_readaloud(output)

    def test_foreign_template_in_xhtml_stays_narrated_while_html_template_is_skipped(self):
        raw_foreign = make_epub(
            '<p>One <s:template xmlns:s="urn:x">Model</s:template> two.</p>',
            media_type=XHTML,
            toc_links=[],
        )
        self.assertEqual('One Model two.', extract_epub_text('t.epub', archive_bytes=raw_foreign))
        self.assertEqual('One Model two.', ' '.join(_load_bytes(raw_foreign).split()))
        self.assertEqual('One Model two.', reader.get_xhtml_segments(raw_foreign, 'OEBPS/ch1.xhtml')[2])
        raw_hidden_only = make_epub(
            '<p hidden="">Secret.</p><template><p>Model.</p></template>',
            media_type=XHTML,
            toc_links=[],
        )
        with self.assertRaisesRegex(ValueError, r'no readable text after omitting HTML hidden elements'):
            _load_bytes(raw_hidden_only)


class BlockElementsAndHeadingTests(unittest.TestCase):
    """#3702 and #3707: block elements, <option>, and mismatched heading end tags."""

    def test_block_elements_separate_words_across_all_readers(self):
        cases = (
            ('<center>One.</center><center>Two.</center>', ['One.', 'Two.']),
            ('<details><summary>Head</summary>Body.</details>', ['Head', 'Body.']),
            ('<form><fieldset><legend>Title</legend>Input</fieldset></form><search>Find</search>',
             ['Title', 'Input', 'Find']),
            ('<dir>A</dir><menu>B</menu><listing>C</listing>', ['A', 'B', 'C']),
        )
        for media in (HTML, XHTML):
            for body, expected_parts in cases:
                with self.subTest(media=media, body=body):
                    raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', expected_parts[0])])
                    expected_imp = '\n\n'.join(expected_parts)
                    expected_words = ' '.join(expected_parts)
                    self.assertEqual(expected_imp, extract_epub_text('t.epub', archive_bytes=raw))
                    self.assertEqual(expected_words, ' '.join(_load_bytes(raw).split()))
                    self.assertEqual(
                        expected_words,
                        ' '.join(reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2].split()),
                    )
                    for qwen in (False, True):
                        output, _ = _build(raw, expected_parts, qwen=qwen)
                        reader.validate_epub_readaloud(output)

    def test_select_options_separate_words_in_readalong_and_export(self):
        for media in (HTML, XHTML):
            with self.subTest(media=media):
                raw = make_epub(
                    '<select><option>One</option><option>Two</option></select>',
                    media_type=media,
                    toc_links=[('ch1.xhtml', 'One')],
                )
                self.assertEqual('One\nTwo', extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual('One Two', ' '.join(_load_bytes(raw).split()))
                self.assertEqual('One Two', reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
                for qwen in (False, True):
                    output, _ = _build(raw, ['One\nTwo'], qwen=qwen)
                    reader.validate_epub_readaloud(output)

    def test_mismatched_heading_end_tag_closes_open_heading_in_text_html(self):
        cases = (
            ('<h1>One</h2>Two<p>Three</p>', 'One\n\nTwo\n\nThree', 'One Two Three'),
            ('<h3>Alpha</h1>Beta', 'Alpha\n\nBeta', 'Alpha Beta'),
            ('<h2>First</h4>Second<h3>Third</h5>Fourth',
             'First\n\nSecond\n\nThird\n\nFourth', 'First Second Third Fourth'),
        )
        for body, expected_imp, expected_aln in cases:
            with self.subTest(body=body):
                raw = make_epub(body, media_type=HTML, toc_links=[])
                self.assertEqual(expected_imp, extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual(expected_aln, ' '.join(_load_bytes(raw).split()))


class AlignmentXhtmlQuirksTests(unittest.TestCase):
    """#3704, #3705, #3706: load_epub preserves leading body text, inline words, and skips XHTML head."""

    def test_malformed_xhtml_keeps_leading_loose_body_text(self):
        x = reader.XHTML_NS
        cases = (
            (f'<html xmlns="{x}"><body>A & B w1</body></html>', 'A & B w1'),
            (f'<html xmlns="{x}"><body>Loose<br> text.<p>Para.</p></body></html>', 'Loose text. Para.'),
        )
        for doc, expected in cases:
            with self.subTest(doc=doc):
                raw = make_epub('', media_type=XHTML, raw_document=doc.encode('utf-8'), toc_links=[])
                self.assertEqual(expected, ' '.join(extract_epub_text('t.epub', archive_bytes=raw).split()))
                self.assertEqual(expected, ' '.join(_load_bytes(raw).split()))

    def test_adjacent_inline_tags_do_not_split_words_in_alignment(self):
        x = reader.XHTML_NS
        for media in (XHTML, HTML):
            doc = f'<html xmlns="{x}"><body><p><span>O</span><span>nce upon a time.</span></p></body></html>'
            with self.subTest(media=media):
                raw = make_epub('', media_type=media, raw_document=doc.encode('utf-8'), toc_links=[])
                self.assertEqual('Once upon a time.', extract_epub_text('t.epub', archive_bytes=raw))
                self.assertEqual('Once upon a time.', ' '.join(_load_bytes(raw).split()))
                self.assertEqual('Once upon a time.', reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])

    def test_xhtml_head_paragraph_is_omitted_by_alignment_while_head_body_fallback_works(self):
        x = reader.XHTML_NS
        stray = f'<html xmlns="{x}"><head><p>Stray.</p></head><body><p>Alpha.</p></body></html>'
        raw_stray = make_epub('', media_type=XHTML, raw_document=stray.encode('utf-8'), toc_links=[])
        self.assertEqual('Alpha.', extract_epub_text('t.epub', archive_bytes=raw_stray))
        self.assertEqual('Alpha.', ' '.join(_load_bytes(raw_stray).split()))
        self.assertEqual('Alpha.', reader.get_xhtml_segments(raw_stray, 'OEBPS/ch1.xhtml')[2])

        head_body = f'<html xmlns="{x}"><head><p>Stray.</p><body><p>Alpha.</p></body></head></html>'
        raw_hb = make_epub('', media_type=XHTML, raw_document=head_body.encode('utf-8'), toc_links=[])
        self.assertEqual('Alpha.', extract_epub_text('t.epub', archive_bytes=raw_hb))
        self.assertEqual('Alpha.', ' '.join(_load_bytes(raw_hb).split()))
        self.assertEqual('Alpha.', reader.get_xhtml_segments(raw_hb, 'OEBPS/ch1.xhtml')[2])

        raw_html = make_epub(
            '', media_type=HTML,
            raw_document=b'<html><head><p>Stray.</p></head><body><p>Alpha.</p></body></html>',
            toc_links=[],
        )
        self.assertEqual('Stray. Alpha.', ' '.join(extract_epub_text('t.epub', archive_bytes=raw_html).split()))
        self.assertEqual('Stray. Alpha.', ' '.join(_load_bytes(raw_html).split()))


class ReadaloudRefusalSpeedTests(unittest.TestCase):
    """#3763: repetitive read-along refusal hint stays fast without changing normal scores."""

    def test_repetitive_alignment_score_stays_bounded_and_matches_normal_prose(self):
        import difflib

        a250, b250 = ['v'] * 250, ['v', 's'] * 250
        a1000, b1000 = ['v'] * 1000, ['v', 's'] * 1000
        t0 = time.perf_counter()
        s250 = reader.get_word_alignment_score(a250, b250)
        t250 = time.perf_counter() - t0
        t1 = time.perf_counter()
        s1000 = reader.get_word_alignment_score(a1000, b1000)
        t1000 = time.perf_counter() - t1
        self.assertAlmostEqual(2 / 3, s250, places=2)
        self.assertAlmostEqual(2 / 3, s1000, places=2)
        self.assertLess(t250, 0.5)
        self.assertLess(t1000, 0.5)
        # Normal prose keeps the exact difflib autojunk=False ratio.
        for a, b in (
            (
                'it was the best of times it was the worst of times'.split(),
                'it was the best of times it was the age of wisdom'.split(),
            ),
            (
                'the quick brown fox jumps over the lazy dog and the dog sleeps'.split() * 3,
                'the quick brown fox leaps over the sleepy dog while the dog rests'.split() * 3,
            ),
            ([], []),
            (['one'], []),
            (['same', 'words'], ['same', 'words']),
        ):
            expected = 1.0 if (not a and not b) else difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
            self.assertEqual(expected, reader.get_word_alignment_score(a, b))

    def test_repetitive_chapter_refusal_end_to_end_finishes_promptly(self):
        # Exact shape from #3763: repetitive paragraph with hidden words still in script.
        repeats = 300
        body = '<p>' + 'v <b hidden="">s</b> ' * repeats + '</p>'
        raw = make_epub(body, media_type=XHTML, toc_links=[('ch1.xhtml', 'Ch1')])
        stale_script = ['v s ' * repeats]
        t0 = time.perf_counter()
        with self.assertRaisesRegex(ValueError, r'partial hint 0\.67'):
            _build(raw, stale_script, qwen=False)
        self.assertLess(time.perf_counter() - t0, 1.0)


class LinearTextScansTests(unittest.TestCase):
    """#3926: linear-time URL credential redaction, source occurrence lookup, and NFC offsets."""

    def test_diagnostics_url_credentials_linear_and_matches_regex(self):
        legacy = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)[^/\s@?#]+@")
        # 32k token without :// takes ~0.8s under quadratic backtracking and <0.01s linearly.
        long_token = 'a' * 32000
        t0 = time.perf_counter()
        self.assertEqual(long_token, diagnostics.get_redacted_credentials(long_token))
        self.assertLess(time.perf_counter() - t0, 0.1)
        # Adversarial mixed token with trailing URL credential.
        mixed = 'a0' * 16000 + ' https://alice:secret@example.com/p'
        t1 = time.perf_counter()
        self.assertEqual(
            'a0' * 16000 + ' https://[REDACTED]@example.com/p',
            diagnostics.get_redacted_credentials(mixed),
        )
        self.assertLess(time.perf_counter() - t1, 0.1)
        for sample in (
            'https://user:pass@example.com/path',
            '123http://u:p@host/x',
            'foo://bar://u@h',
            'http://a@b://c@d',
            'https://example.com/?q=a@b',
            '://@host',
        ):
            with self.subTest(sample=sample):
                expected = legacy.sub(r'\1' + diagnostics.REDACTED + '@', sample)
                self.assertEqual(expected, diagnostics.get_redacted_credentials(sample))

    @given(
        st.text(
            alphabet=st.sampled_from(list('ab01+-.:/@? #')),
            min_size=0,
            max_size=40,
        )
    )
    @settings(max_examples=120, deadline=None)
    @example('123http://u:p@host')
    @example('a://b://c@d')
    def test_diagnostics_url_redaction_property_matches_legacy_regex(self, sample):
        legacy = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)[^/\s@?#]+@")
        expected = legacy.sub(r'\1' + diagnostics.REDACTED + '@', sample)
        self.assertEqual(expected, diagnostics._redact_url_credentials(sample))

    def test_script_preflight_source_occurrences_avoids_quadratic_calls(self):
        src = script_preflight._normalize_words('alpha beta gamma delta epsilon ' * 40)
        txt = script_preflight._normalize_words('one two ' * 160)
        base_counter = script_preflight.get_source_phrase_counter(src)
        calls = 0

        def counting(phrase):
            nonlocal calls
            calls += 1
            return base_counter(phrase)

        self.assertEqual(0, script_preflight.source_occurrences_for_text(src, txt, count_phrase=counting))
        # Old O(m^3) loop made >50,000 calls here; linear scan with caching makes <=10.
        self.assertLessEqual(calls, 20)

    @given(
        st.lists(st.sampled_from(['a', 'b', 'c', 'd']), min_size=1, max_size=25),
        st.lists(st.sampled_from(['a', 'b', 'c', 'd']), min_size=1, max_size=16),
    )
    @settings(max_examples=100, deadline=None)
    @example(['a', 'b', 'c', 'd', 'a', 'b', 'c', 'd'], ['a', 'b', 'c', 'd', 'a', 'c'])
    def test_script_preflight_source_occurrences_matches_reference(self, src_tokens, txt_tokens):
        src = ' '.join(src_tokens)
        txt = ' '.join(txt_tokens)
        counter = script_preflight.get_source_phrase_counter(src)
        # Brute-force reference matching the original algorithm.
        if len(txt_tokens) < 5:
            expected = counter(txt)
        else:
            expected = 0
            for size in range(len(txt_tokens), 4, -1):
                best = 0
                for start in range(len(txt_tokens) - size + 1):
                    best = max(best, counter(' '.join(txt_tokens[start:start + size])))
                if best:
                    expected = best
                    break
        self.assertEqual(expected, script_preflight.source_occurrences_for_text(src, txt, count_phrase=counter))

    def test_literal_fidelity_combining_marks_linear_normalize_work(self):
        marks = 'a' + '\u0301' * 400
        real_normalize = unicodedata.normalize
        total_chars = 0

        def counting_normalize(form, text):
            nonlocal total_chars
            total_chars += len(text)
            return real_normalize(form, text)

        with patch.object(literal_fidelity.unicodedata, 'normalize', side_effect=counting_normalize):
            normalized, spans = literal_fidelity._normalized_with_offsets(marks)
        self.assertEqual(real_normalize('NFC', marks), normalized)
        self.assertEqual([(0, 401)] * len(normalized), spans)
        # Quadratic loop passed ~80,000 chars to normalize(); linear stays under 2,500.
        self.assertLess(total_chars, 2500)

        # Hangul Jamo composition, Tibetan nonstarter decomposition, and blocked Jamo.
        for sample in ('\u1100\u1161\u11a8', 'e\u0f73', '\u1100\u1161\u0301\u11a8', '\u0301a'):
            with self.subTest(sample=sample):
                norm, _ = literal_fidelity._normalized_with_offsets(sample)
                self.assertEqual(real_normalize('NFC', sample), norm)


class ReaderAgreementTests(unittest.TestCase):
    """Shapes near #3702, #3707, #3759 and #3764 on which the readers disagreed."""

    def _read(self, body, media=HTML, raw_document=None, *, toc_links=(('ch1.xhtml', 'Zz'),)):
        raw = make_epub(body, media_type=media, toc_links=list(toc_links),
                        **({'raw_document': raw_document} if raw_document else {}))
        texts = [extract_epub_text('t.epub', archive_bytes=raw).removeprefix('Zz'), _load_bytes(raw)]
        try:
            texts.append(reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml', media_type=media)[2])
        except ValueError:
            pass
        return raw, [' '.join(text.split()) for text in texts]

    def _assert_reads(self, expected, body, media=HTML, raw_document=None, *, toc_links=(('ch1.xhtml', 'Zz'),)):
        with self.subTest(body=body or raw_document, media=media):
            raw, texts = self._read(body, media, raw_document, toc_links=toc_links)
            self.assertEqual({expected}, set(texts))
            return raw

    def test_tags_in_a_template_end_nothing_outside_it(self):
        for body, expected in (
                ('<ul><li>One <template><li>x</li></template></li><li>two</li></ul>', 'One two'),
                ('<table><tr><td>One<template><tr><td>x</td></tr></template></td><td>two</td></tr></table>', 'One two'),
                ('<select><option>One<template><option>x</option></template></option></select>', 'One'),
                ('<dl><dt>One</dt><dd>two<template><dt>x</dt></template></dd></dl>', 'One two'),
                ('<div>One<template></div><p>x</p></template> two</div>', 'One two'),
                ('<h1>One<template>x</h2>x</template></h1><p>two</p>', 'One two'),
                ('<ul><li hidden="">SEC<template><li>x</template></li><li>two</li></ul>', 'two')):
            raw = self._assert_reads(expected, body)
            if '</template></li>' in body and 'hidden' not in body:
                for qwen in (False, True):
                    _build(raw, ['One', 'two'], qwen=qwen)

    def test_a_template_without_its_end_tag_loses_no_words(self):
        for body, expected in (
                ('<p>One</p><template><p>two</p><p>three</p>', 'One two three'),
                ('<div>One <template>two</div><p>three</p>', 'One two three'),
                ('<template><template>two</template><p>three</p>', 'two three')):
            self._assert_reads(expected, body)
        self._assert_reads('One two &am', '', raw_document=b'<html><body><p>One</p><template>two &am')

    def test_malformed_xhtml_with_a_template_still_imports(self):
        x = reader.XHTML_NS
        self._assert_reads('One two', '', XHTML, (
            f'<html xmlns="{x}"><body><p>One<br></p><template><p>x</p></template><p>two</p></body></html>').encode())

    def test_text_after_the_last_option_stays_apart(self):
        for media in (HTML, XHTML):
            for tail in ('<b>two</b>', '<span>two</span>', 'two', ' <b>two</b>'):
                raw = self._assert_reads('One two', f'<p><select><option>One</option></select>{tail}</p>', media)
                script_text = extract_epub_text('t.epub', archive_bytes=raw).removeprefix('Zz').strip()
                for qwen in (False, True):
                    _build(raw, ['Zz', script_text], qwen=qwen)
            # Empty option at paragraph start and anchor between select and inline tag.
            self._assert_reads('two', '<p><select><option></option></select><b>two</b></p>', media)
            self._assert_reads(
                'One two',
                '<p><select><option>One</option></select><a id="a1"></a><b>two</b></p>',
                media,
                toc_links=[('ch1.xhtml#a1', 'Zz')],
            )

    def test_heading_end_tag_in_a_cell_keeps_the_outer_heading(self):
        self._assert_reads('Out inmore x y',
                           '<h2>Out<table><tr><td>in</h3>more</td></tr></table>x</h2>y')
        self._assert_reads('Out inmore x y',
                           '<h2>Out<table><caption>in</h3>more</caption></table>x</h2>y')

    def test_cut_character_reference_reads_the_same_in_alignment(self):
        for end, expected in (('&amp', 'tail &'), ('&#65', 'tail A'), ('AT&T', 'tail AT&T'), ('caf&eacute', 'tail café')):
            self._assert_reads(expected, '', raw_document=f'<html><body><p>tail {end}'.encode())

    def test_each_new_block_name_separates_its_text(self):
        for tag in ('center', 'details', 'summary', 'dir', 'form', 'legend', 'listing', 'menu', 'search'):
            for media in (HTML, XHTML):
                self._assert_reads('One two three', f'One<{tag}>two</{tag}>three', media)

    def test_one_chunk_over_new_blocks_exports(self):
        for body, texts in (
                ('<details><summary>One</summary> <p>two</p></details>', ['One two']),
                ('<fieldset><legend>One</legend> <p>two</p></fieldset>', ['One two']),
                ('<center><p>One</p> <p>two</p> <p>three</p></center>', ['One two', 'three']),
                ('<form action="x"><p>One</p> <p>two</p> <p>three</p></form>', ['One two', 'three'])):
            for media in (HTML, XHTML):
                with self.subTest(body=body, media=media):
                    raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Zz')])
                    rows, _ = _clips(_build(raw, texts)[0])
                    self.assertEqual(texts, [row[1] for row in rows])

    def test_saved_script_with_legacy_joined_blocks_exports_as_on_main(self):
        cases = (
            ('<center>Chapter One</center><center>Down</center><p>Alice.</p>',
             ['Chapter OneDown', 'Alice.']),
            ('<center>One</center><center>Two. Three.</center>',
             ['OneTwo. Three.']),
            ('<center>Глава</center><center>Первая</center>', ['ГлаваПервая']),
            ('<details><summary>Head</summary>Body.</details>', ['HeadBody.']),
            ('<p><select><option>One</option></select><b>tail</b></p>', ['Onetail']),
            ('<fieldset><legend>One</legend> two <p>Three.</p></fieldset>', ['One two', 'Three.']),
        )
        for body, texts in cases:
            for media in (HTML, XHTML):
                raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Zz')])
                for qwen in (False, True):
                    with self.subTest(body=body, media=media, qwen=qwen):
                        out, _ = _build(raw, texts, qwen=qwen)
                        rows, _ = _clips(out)
                        self.assertTrue(rows)

    def test_saved_script_refuses_non_boundary_joins_and_word_edits(self):
        negatives = (
            ('<p>now here</p>', ['nowhere']),
            ('<p>now <b>here</b></p>', ['nowhere']),
            ('<center>now here</center>', ['nowhere']),
            ('<center>One</center> <center>Two</center>', ['OneTwo']),
            ('<p>One</p><p>Two</p>', ['OneTwo']),
            ('<center>Chapter One</center><center>Down</center><p>Alice.</p>', ['Chapter OneUp', 'Alice.']),
            ('<center>Chapter One</center><center>Down</center><p>Alice.</p>', ['Chapter One', 'Alice.']),
            ('<center>One</center><center>Two</center>', ['Two One']),
            ('<center>One</center><center>Two</center>', ['TwoOne']),
            ('<center>One</center><center>Two</center>', ['One Two three']),
        )
        for body, texts in negatives:
            for media in (HTML, XHTML):
                raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Zz')])
                for qwen in (False, True):
                    with self.subTest(body=body, media=media, texts=texts, qwen=qwen):
                        with self.assertRaises(ValueError):
                            _build(raw, texts, qwen=qwen)
        # Word-break refusal still gets the re-import note; word-change refusal does not.
        raw = make_epub('<center>One</center> <center>two</center><p>three</p>', media_type=HTML,
                        toc_links=[('ch1.xhtml', 'Zz')])
        with self.assertRaisesRegex(ValueError, 'import it again and generate a new script'):
            _build(raw, ['Onetwo', 'three'])
        with self.assertRaises(ValueError) as refusal:
            _build(raw, ['One other', 'three'])
        self.assertNotIn('import it again', str(refusal.exception))

    def test_saved_script_with_an_inserted_title_in_its_first_chunk_exports(self):
        # An older version compared the contents title with the joined text.
        for title, target, body, texts in (
                ('The Riverbank', 'ch1.xhtml', '<center>CHAPTER I</center><center>The River Bank</center><p>The Mole.</p>',
                 ['The Riverbank CHAPTER IThe River Bank The Mole.']),
                ('The Riverbank', 'ch1.xhtml', '<center>CHAPTER I</center> <center>The River Bank</center><p>The Mole.</p>',
                 ['The Riverbank CHAPTER I The River Bank', 'The Mole.']),
                ('Zz', 'ch1.xhtml#c1', '<p>Before.</p><center>CHAPTER I</center><center id="c1">Down</center><p>Alice.</p>',
                 ['Before. Zz CHAPTER IDown Alice.']),
                ('The One', 'ch1.xhtml', '<p><select><option>One</option></select><b>two</b></p><p>Three.</p>',
                 ['The One Onetwo Three.'])):
            for media in (HTML, XHTML):
                raw = make_epub(body, media_type=media, toc_links=[(target, title)])
                for qwen in (False, True):
                    with self.subTest(title=title, body=body, media=media, qwen=qwen):
                        rows, _ = _clips(_build(raw, texts, qwen=qwen)[0])
                        self.assertNotIn(title, ' '.join(row[1] for row in rows))

    def test_new_script_with_an_inserted_title_in_its_first_chunk_exports(self):
        # Only the new reading inserts this title: the joined text already is the title.
        raw = make_epub('<center>One</center><center>Two</center><p>It rained.</p>', toc_links=[('ch1.xhtml', 'OneTwo')])
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                rows, _ = _clips(_build(raw, ['OneTwo One Two It rained.'], qwen=qwen)[0])
                self.assertEqual('One Two It rained.', ' '.join(row[1] for row in rows))

    def test_saved_script_exports_for_each_tag_an_older_version_joined(self):
        # The helper reads a space between the text nodes of one target.
        for tag in ('center', 'details', 'summary', 'dir', 'form', 'legend', 'listing', 'menu', 'search'):
            for media in (HTML, XHTML):
                raw = make_epub(f'<div>One<{tag}>two</{tag}>three</div><p>Four.</p>',
                                media_type=media, toc_links=[('ch1.xhtml', 'Zz')])
                for qwen in (False, True):
                    with self.subTest(tag=tag, media=media, qwen=qwen):
                        rows, _ = _clips(_build(raw, ['Onetwothree', 'Four.'], qwen=qwen)[0])
                        self.assertEqual(['One two three', 'Four.'], [row[1] for row in rows])

    def test_saved_script_keeps_an_option_in_its_old_sentence(self):
        raw = make_epub('<p>Go. One<select><option>two. Six</option></select>seven.</p>',
                        media_type=XHTML, toc_links=[('ch1.xhtml', 'Zz')])
        rows, _ = _clips(_build(raw, ['Go. Onetwo. Sixseven.'], qwen=True)[0])
        self.assertEqual(['Go.', 'One two.', 'Six seven.'], [row[1] for row in rows])

    def test_saved_script_keeps_option_after_period_in_one_sentence(self):
        raw = make_epub(
            '<p>First.<select><option>Second.</option></select>'
            ' Four<select><option>five.</option></select></p>',
            media_type=XHTML, toc_links=[('ch1.xhtml', 'Zz')])
        rows, _ = _clips(_build(raw, ['First.Second. Fourfive.'], qwen=True)[0])
        self.assertEqual(['First. Second.', 'Four five.'], [row[1] for row in rows])

    def test_saved_script_keeps_loose_html_text_glued_to_center(self):
        doc = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml">'
            '<head><title>T</title></head>'
            'Lead<center>Mid</center><body><p>End.</p></body></html>'
        )
        raw = make_epub('', media_type=XHTML, raw_document=doc, toc_links=[('ch1.xhtml', 'Zz')])
        rows, _ = _clips(_build(raw, ['LeadMid', 'End.'], qwen=True)[0])
        self.assertEqual(['Lead Mid', 'End.'], [row[1] for row in rows])

    def test_chunk_spanning_fieldset_with_legend_exports_with_other_new_blocks(self):
        raw = make_epub(
            '<center>Alpha</center><center>Beta</center>'
            '<fieldset><legend>One</legend><p>Two.</p></fieldset>',
            media_type=XHTML, toc_links=[('ch1.xhtml', 'Zz')])
        rows, _ = _clips(_build(raw, ['Alpha', 'Beta', 'One Two.'], qwen=False)[0])
        self.assertEqual(['Alpha', 'Beta', 'One Two.'], [row[1] for row in rows])

    def test_new_script_typo_at_legacy_tag_reports_separated_epub_words(self):
        raw = make_epub('<center>Chapter One</center><center>Down</center><p>Hello.</p>',
                        media_type=XHTML, toc_links=[('ch1.xhtml', 'Zz')])
        with self.assertRaises(ValueError) as refusal:
            _build(raw, ['Chapter Two', 'Down', 'Hello.'], qwen=False)
        self.assertIn("EPUB 'one', spoken 'two'", str(refusal.exception))
        self.assertNotIn('onedown', str(refusal.exception))

    def test_hidden_note_spans_chapter_with_hidden_text_into_plain_next_chapter(self):
        raw = _make_epub({
            'ch1.xhtml': _chapter('<p>One.</p><p hidden="">secret</p>'),
            'ch2.xhtml': _chapter('<p>Two.</p>'),
        }, [('ch1.xhtml', 'Zz')])
        with self.assertRaises(ValueError) as refusal:
            _build(raw, ['One.', 'secret', 'Two.'], qwen=False)
        self.assertIn('The EPUB hides', str(refusal.exception))
        self.assertIn('audio chunk 2', str(refusal.exception))

    def test_saved_script_keeps_the_old_segments_of_nested_blocks(self):
        # Shapes that fail when one part of the old reading uses the new tags.
        for body, texts, expected in (
                ('One<search><p aria-hidden="true">x</p>two.</search>', ['Onetwo.'], None),
                ('<fieldset><listing><center>One!</center> two.</listing>Three!</fieldset> Go!'
                 ' <center>Four! <summary>Five </summary> six.</center>Seven',
                 ['One! two.Three!', 'Go!', 'Four!', 'Five', 'six.Seven'], None),
                ('<h2>End. One<select><option>Two. Three</option></select></h2>', ['End. OneTwo. Three'],
                 ['End.', 'One Two.', 'Three'])):
            raw = make_epub(body, media_type=XHTML, toc_links=[('ch1.xhtml', 'Zz')])
            with self.subTest(body=body):
                rows, _ = _clips(_build(raw, texts, qwen=True)[0])
                if expected:
                    self.assertEqual(expected, [row[1] for row in rows])

    def test_saved_script_chunk_that_runs_into_a_joined_chapter_exports(self):
        raw = _make_epub({'ch1.xhtml': _chapter('<p>One</p>'),
                          'ch2.xhtml': _chapter('<center>two</center><center>three</center><p>Four.</p>')},
                         [('ch1.xhtml', 'Zz')])
        output, _ = _build(raw, ['One twothree', 'Four.'], qwen=True)
        rows, _ = _clips(output, 'OEBPS/ch2.smil', 'OEBPS/ch2.xhtml')
        self.assertEqual(['two three', 'Four.'], [row[1] for row in rows])

    def test_word_break_note_needs_the_letters_from_the_start(self):
        raw = make_epub('<p>One two three</p>', media_type=XHTML, toc_links=[('ch1.xhtml', 'Zz')])
        with self.assertRaises(ValueError) as refusal:
            _build(raw, ['wothr'])
        self.assertNotIn('import it again', str(refusal.exception))

    def test_saved_script_refusal_names_the_place_that_differs(self):
        raw = make_epub('<center>One</center><center>Two</center><p>Three.</p><p>Four five.</p>',
                        media_type=XHTML, toc_links=[('ch1.xhtml', 'Zz')])
        for qwen in (False, True):
            with self.subTest(qwen=qwen), self.assertRaises(ValueError) as refusal:
                _build(raw, ['OneTwo', 'Three.', 'Four six.'], qwen=qwen)
            self.assertIn("EPUB 'five', spoken 'six', at audio chunk 3", str(refusal.exception))
            self.assertNotIn('import it again', str(refusal.exception))

    def test_cancel_during_a_saved_script_export_says_cancelled(self):
        raw = make_epub('<center>One</center><center>Two</center><p>Three.</p>',
                        media_type=XHTML, toc_links=[('ch1.xhtml', 'Zz')])
        texts = ['OneTwo', 'Three.']
        for stop in range(1, 200):
            calls = 0

            def is_cancelled(limit=stop):
                nonlocal calls
                calls += 1
                return calls >= limit

            try:
                reader.build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3', audio_filename='a.mp3',
                    script_entries=_script_entries(texts), aligned_rows=_aligned_rows(texts),
                    cancel_check=is_cancelled)
                break
            except ValueError as error:
                self.assertIn('cancelled', str(error))
        self.assertGreater(stop, 4)

    def test_one_shot_cancel_during_primary_sync_is_not_swallowed_by_fallback(self):
        raw = make_epub('<center>Chapter One</center> <center>Down</center><p>End.</p>',
                        media_type=XHTML, toc_links=[('ch1.xhtml', 'Zz')])
        texts = ['Chapter One Down', 'End.']
        cancelled_points = 0
        for stop in range(1, 200):
            calls = 0

            def is_cancelled(limit=stop):
                nonlocal calls
                calls += 1
                return calls == limit

            try:
                reader.build_epub_readaloud(
                    retained_epub_bytes=raw, audio_bytes=b'\xff\xfbmp3', audio_filename='a.mp3',
                    script_entries=_script_entries(texts), aligned_rows=_aligned_rows(texts),
                    cancel_check=is_cancelled)
                self.assertLess(calls, stop)
                break
            except ValueError as error:
                self.assertIn('cancelled', str(error))
                cancelled_points += 1
        self.assertGreater(cancelled_points, 10)

    def test_legacy_joined_extraction_keeps_hidden_paragraph_closed_at_center(self):
        doc = b'<html><body><p hidden>secret<center>visible</center><p>end</p></body></html>'
        text, _, _, _ = script.get_epub_resource_text_with_anchors(
            doc, 'ch1.html', HTML, set(), joined_tags=reader._LEGACY_JOINED_TAGS)
        self.assertEqual('visible\n\nend', text)

    def test_saved_script_with_joined_words_keeps_the_hidden_words_hint(self):
        # The hint counts paragraphs and words as the old reading does.
        glued = '<center>One</center><center>Two</center><p>Three.</p>'
        for body, texts, chunk in (
                (glued + '<p hidden="">secret words</p><p>Four.</p>', ['OneTwo', 'Three.', 'secret words', 'Four.'], 3),
                (glued + '<template><p>secret words</p></template><p>Four.</p>',
                 ['OneTwo', 'Three.', 'secret words Four.'], 3),
                ('<p>One.</p><div aria-hidden="true">new<menu>here</menu></div><p>Two <search>three.</search></p>',
                 ['One.', 'newhere', 'Two three.'], 2),
                # The old reading has more paragraphs here than the new one.
                ('<listing><div>One</div><div>Two</div><div hidden="">secret</div><div>Three</div></listing>',
                 ['One', 'Two', 'secret', 'Three'], 3)):
            for media in (HTML, XHTML):
                raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Zz')])
                for qwen in (False, True):
                    with self.subTest(body=body, media=media, qwen=qwen):
                        with self.assertRaises(ValueError) as refusal:
                            _build(raw, texts, qwen=qwen)
                        self.assertIn('The EPUB hides', str(refusal.exception))
                        self.assertIn(f'in audio chunk {chunk}', str(refusal.exception))
                        self.assertIn('import it again', str(refusal.exception))

    def test_saved_template_script_refuses_with_hidden_and_reimport_note(self):
        cases = (
            ('<p>One.</p><template><p>two</p></template><p>Three.</p>', ['One.', 'two', 'Three.']),
            ('<p>One.</p><template><p>two</p></template><p>Three.</p>', ['One. two Three.']),
            ('<p>One <template>two</template> three.</p>', ['One two three.']),
        )
        for body, texts in cases:
            for media in (HTML, XHTML):
                raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Zz')])
                for qwen in (False, True):
                    with self.subTest(body=body, media=media, texts=texts, qwen=qwen):
                        with self.assertRaises(ValueError) as refusal:
                            _build(raw, texts, qwen=qwen)
                        msg = str(refusal.exception)
                        self.assertIn('The EPUB hides', msg)
                        self.assertIn('import it again and generate a new script', msg)


class ScanEdgeTests(unittest.TestCase):
    """Edges of the three #3926 scans that a planted mistake passed."""

    def test_a_scheme_needs_a_letter(self):
        self.assertEqual('1://a@b', diagnostics._redact_url_credentials('1://a@b'))

    def test_a_later_window_of_the_same_length_can_occur_more_often(self):
        count = script_preflight.source_occurrences_for_text
        self.assertEqual(2, count('a b c d e x f g h i j x f g h i j', 'a b c d e q f g h i j'))

    def test_the_longest_window_decides_the_count(self):
        count = script_preflight.source_occurrences_for_text
        self.assertEqual(1, count('a b c d e f x a b c d e y', 'a b c d e f q'))

    def test_a_blocked_starter_keeps_its_own_offsets(self):
        self.assertEqual([(0, 3), (0, 3), (3, 4)],
                         literal_fidelity._normalized_with_offsets('\u1100\u1161\u0301\u11a8')[1])

    def test_hint_stays_exact_for_a_long_paragraph(self):
        import difflib
        words = [f'w{i * i % 97}' for i in range(900)]
        changed = words[:400] + ['new'] * 9 + words[400:]
        self.assertEqual(difflib.SequenceMatcher(None, words, changed, autojunk=False).ratio(),
                         reader.get_word_alignment_score(words, changed))

    def test_alignment_score_samples_multiple_windows_on_long_repetitive_text(self):
        # M25: sampling four windows still finds agreement past a differing prefix.
        source = ['alpha'] * 60 + ['same'] * 200
        spoken = ['beta'] * 60 + ['same'] * 200
        self.assertGreater(reader.get_word_alignment_score(source, spoken), 0.5)

    def test_load_epub_keeps_body_tail_out_of_item_content(self):
        # M08: _get_epub_item_content passes with_tail=False for EpubHtml,
        # matching main's EpubHtml.get_content() contract for text after </body>.
        x = reader.XHTML_NS
        doc = f'<html xmlns="{x}"><body><p>One.</p></body>Trailing</html>'.encode()
        raw = make_epub('', media_type=XHTML, raw_document=doc, toc_links=[])
        self.assertEqual('One.', ' '.join(_load_bytes(raw).split()))

    def test_malformed_xhtml_with_valid_doctype_subset_drops_prolog_in_load_epub(self):
        # M13: malformed XHTML with a complete DOCTYPE internal subset must not
        # leak ']>\' into load_epub now that body.text is preserved (#3704).
        x = reader.XHTML_NS
        doc = (f'<!DOCTYPE html [<!ENTITY a "b">]><html xmlns="{x}">'
               f'<body><p>One<br></p></body></html>').encode()
        raw = make_epub('', media_type=XHTML, raw_document=doc, toc_links=[])
        self.assertEqual('One', ' '.join(_load_bytes(raw).split()))

    def test_qwen_sentence_split_separates_text_before_option(self):
        # M15: pre-<option> space in _inline_events keeps a preceding sentence
        # boundary separate from the option text in Qwen sentence alignment.
        for media in (HTML, XHTML):
            with self.subTest(media=media):
                raw = make_epub('<p>First.<select><option>Second.</option></select></p>',
                                media_type=media, toc_links=[('ch1.xhtml', 'Zz')])
                rows, _ = _clips(_build(raw, ['First. Second.'], qwen=True)[0])
                self.assertEqual(['First.', 'Second.'], [row[1] for row in rows])

    def test_template_with_block_child_does_not_split_mixed_flow(self):
        # M17: a skipped <template> holding a block does not mark an inline
        # wrapper or itself as a block boundary in mixed flow.
        for body in (
                '<div><p>Lead</p>One <span><template><p>x</p></template></span> two</div>',
                '<div><p>Lead</p>One <template><p>x</p></template> two</div>'):
            for media in (HTML, XHTML):
                with self.subTest(body=body, media=media):
                    raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Zz')])
                    _, segs, _ = reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml', media_type=media)
                    self.assertEqual(['Lead', 'One two'], [seg['text'] for seg in segs])

    def test_malformed_xhtml_template_inner_tags_do_not_emit_breaks(self):
        # M21: tags inside a skipped <template> in malformed XHTML must not
        # trigger scene breaks or paragraph breaks via _HTMLTextExtractor.on_start.
        x = reader.XHTML_NS
        doc = (f'<html xmlns="{x}"><body>'
               f'<p>One<br><template><hr/><p>x</p></template>two</p></body></html>').encode()
        raw = make_epub('', media_type=XHTML, raw_document=doc, toc_links=[])
        self.assertEqual('One\ntwo', extract_epub_text('t.epub', archive_bytes=raw))

    def test_cut_entity_inside_unclosed_ruby_rt_stays_hidden(self):
        # M24: flushing pending cut-entity text before closing an open <ruby>
        # keeps a cut entity inside <rt> out of the narrated base text.
        doc = b'<html><body><p><ruby>Base<rt>note &am'
        raw = make_epub('', media_type=HTML, raw_document=doc, toc_links=[])
        self.assertEqual('Base', extract_epub_text('t.epub', archive_bytes=raw))


class EpubReadersPropertyTests(unittest.TestCase):
    """Hypothesis properties across import, alignment, and read-along."""

    @given(
        media=st.sampled_from([HTML, XHTML]),
        blocks=st.lists(
            st.sampled_from([
                'p', 'div', 'center', 'details', 'form', 'search', 'listing',
                'inline_split', 'select_options', 'mismatched_heading',
                'template', 'hidden_attr', 'aria_hidden',
            ]),
            min_size=1,
            max_size=6,
        ),
        head_stray=st.booleans(),
        cut_entity=st.booleans(),
    )
    @settings(max_examples=80, deadline=None)
    @example(media=HTML, blocks=['p'], head_stray=False, cut_entity=True)
    @example(media=HTML, blocks=['p', 'template', 'p'], head_stray=False, cut_entity=False)
    @example(media=XHTML, blocks=['p', 'template', 'p'], head_stray=False, cut_entity=False)
    @example(media=HTML, blocks=['center', 'center'], head_stray=False, cut_entity=False)
    @example(media=HTML, blocks=['details', 'form'], head_stray=False, cut_entity=False)
    @example(media=HTML, blocks=['select_options'], head_stray=False, cut_entity=False)
    @example(media=HTML, blocks=['select_options', 'select_options'], head_stray=False, cut_entity=False)
    @example(media=HTML, blocks=['mismatched_heading', 'select_options'], head_stray=False, cut_entity=False)
    @example(media=HTML, blocks=['mismatched_heading', 'p'], head_stray=False, cut_entity=False)
    @example(media=XHTML, blocks=['inline_split'], head_stray=False, cut_entity=False)
    @example(media=XHTML, blocks=['p'], head_stray=True, cut_entity=False)
    def test_visible_hidden_block_inline_and_reader_agreement(
        self, media, blocks, head_stray, cut_entity
    ):
        expected_words = []
        hidden_tokens = []
        parts = []
        vis_idx = 0
        hid_idx = 0

        for kind in blocks:
            if kind in ('template', 'hidden_attr', 'aria_hidden'):
                tok = f'hidtok{hid_idx}'
                hid_idx += 1
                hidden_tokens.append(tok)
                if kind == 'template':
                    parts.append(f'<template><p>{tok}</p></template>')
                elif kind == 'hidden_attr':
                    parts.append(f'<p hidden="">{tok}</p>')
                else:
                    parts.append(f'<p aria-hidden="true">{tok}</p>')
            elif kind == 'inline_split':
                left = f'inla{vis_idx}'
                right = f'inlb{vis_idx}'
                vis_idx += 1
                expected_words.append(left + right)
                parts.append(f'<p><span>{left}</span><span>{right}</span></p>')
            elif kind == 'details':
                w1, w2 = f'vis{vis_idx}a', f'vis{vis_idx}b'
                vis_idx += 1
                expected_words.extend([w1, w2])
                parts.append(f'<details><summary>{w1}</summary>{w2}</details>')
            elif kind == 'form':
                w1, w2 = f'vis{vis_idx}a', f'vis{vis_idx}b'
                vis_idx += 1
                expected_words.extend([w1, w2])
                parts.append(f'<form><fieldset><legend>{w1}</legend>{w2}</fieldset></form>')
            elif kind == 'select_options':
                w1, w2 = f'vis{vis_idx}a', f'vis{vis_idx}b'
                vis_idx += 1
                expected_words.extend([w1, w2])
                parts.append(f'<select><option>{w1}</option><option>{w2}</option></select>')
            elif kind == 'mismatched_heading':
                w1, w2 = f'vis{vis_idx}a', f'vis{vis_idx}b'
                vis_idx += 1
                expected_words.extend([w1, w2])
                if media == HTML:
                    parts.append(f'<h1>{w1}</h2>{w2}')
                else:
                    parts.append(f'<h1>{w1}</h1><p>{w2}</p>')
            else:
                w = f'vis{vis_idx}'
                vis_idx += 1
                expected_words.append(w)
                parts.append(f'<{kind}>{w}</{kind}>')

        # Always keep at least one visible token so hidden-only refusal is not triggered.
        if not expected_words:
            expected_words.append('anchorword')
            parts.append('<p>anchorword</p>')

        body = ''.join(parts)
        if media == HTML and cut_entity:
            expected_words.extend(['tailword', 'am'])
            doc = f'<html><body>{body}<p>tailword &am'.encode('utf-8')
            raw = make_epub('', media_type=HTML, raw_document=doc, toc_links=[])
        elif media == XHTML and head_stray:
            hidden_tokens.append('headstraytok')
            doc = (
                f'<html xmlns="{reader.XHTML_NS}"><head><title>T</title>'
                f'<p>headstraytok</p></head><body>{body}</body></html>'
            ).encode('utf-8')
            raw = make_epub('', media_type=XHTML, raw_document=doc, toc_links=[])
        else:
            raw = make_epub(body, media_type=media, toc_links=[])

        imp_words = reader.get_normalized_words(extract_epub_text('t.epub', archive_bytes=raw))
        aln_words = reader.get_normalized_words(_load_bytes(raw))
        self.assertEqual(expected_words, imp_words)
        self.assertEqual(expected_words, aln_words)
        for hid in hidden_tokens:
            self.assertNotIn(hid, imp_words)
            self.assertNotIn(hid, aln_words)
        try:
            ra_words = reader.get_normalized_words(reader.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
        except ValueError as err:
            self.assertTrue(str(err).strip())
        else:
            self.assertEqual(expected_words, ra_words)
            for hid in hidden_tokens:
                self.assertNotIn(hid, ra_words)


if __name__ == '__main__':
    unittest.main()
