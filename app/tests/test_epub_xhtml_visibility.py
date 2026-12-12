"""Synthetic XHTML chapters, narration and the exported SMIL targets (#2660)."""
import unittest

from epub_readaloud import get_spoken_text, get_xhtml_segments
from routers.script import extract_epub_text
from tests.test_epub_head_metadata import _make_epub_to, _report_rows
from tests.test_epub_readaloud_title_prefix import XHTML_NS, _build, _clips, _make_epub


class XhtmlVisibilityTests(unittest.TestCase):
    def test_visible_words_in_both_overlays(self):
        dtd = '<!DOCTYPE html [<!ENTITY e "Substitute"><!ENTITY copy "Wrong">]>'
        for case, markup, expected in (
                ('svg title', '<body><p>Alpha.</p><svg xmlns="http://www.w3.org/2000/svg">'
                              '<title>Gamma</title></svg></body>', 'Alpha.'),
                ('prefixed script', '<body><p>Alpha.</p><h:script>Gamma</h:script></body>', 'Alpha.'),
                ('uppercase script', '<body><p>Alpha.</p><SCRIPT>Gamma</SCRIPT></body>', 'Alpha.'),
                ('loose text', 'Gamma.<body><p>Alpha.</p></body>Delta.', 'Gamma.\n\nAlpha.\n\nDelta.'),
                ('bare body', 'Before.<body>Alpha.</body>After.', 'Before.\n\nAlpha.\n\nAfter.'),
                ('loose span', '<span>Gamma.</span><body><p>Alpha.</p></body>', 'Gamma.\n\nAlpha.'),
                ('hidden bodies', '<body hidden=""><p>Secret.</p></body><p>Alpha.</p>'
                                  '<div hidden=""><body>Secret.</body></div>', 'Alpha.'),
                ('prefix', '<h:body><h:p>Alpha.</h:p><h:p>Beta.</h:p></h:body>', 'Alpha.\n\nBeta.'),
                ('CDATA', '<body><p><![CDATA[Alpha.]]></p></body>', 'Alpha.'),
                ('literal CDATA', '<body><p><![CDATA[Rain & fog <today>.]]></p></body>', 'Rain & fog <today>.'),
                ('entity', '<body><p>&e; one.</p></body>', '&e; one.'),
                ('entity name', '<body><p>&copy; &amp; two.</p></body>', '&copy; & two.'),
                ('subset', '<body><p>Go on.</p></body>', 'Go on.'),
                ('head title', '<head><title><body>Wrong.</body></title>'
                               '<body><p>Alpha.</p></body></head>', 'Alpha.'),
                ('head script', '<head><h:script><body>Wrong.</body></h:script>'
                                '<body><p>Alpha.</p></body></head>', 'Alpha.')):
            prolog = dtd if case in ('entity', 'entity name', 'subset') else ''
            doc = f'{prolog}<html xmlns="{XHTML_NS}" xmlns:h="{XHTML_NS}">{markup}</html>'
            label = expected.split()[0] if '&' not in expected else expected.split()[-1].strip('<>.')
            raw = _make_epub({'ch1.xhtml': doc}, [('ch1.xhtml', label)])
            with self.subTest(case=case, reader='import'):
                # A matching label must not mask a missing paragraph.
                bare = _make_epub({'ch1.xhtml': doc}, [])
                self.assertEqual(expected, extract_epub_text('test.epub', archive_bytes=bare))
                self.assertEqual(expected, extract_epub_text('test.epub', archive_bytes=raw))
            with self.subTest(case=case, reader='segments'):
                self.assertEqual(expected.split('\n\n'), [
                    row['text'] for row in get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[1]])
            for qwen in (False, True):
                with self.subTest(case=case, qwen=qwen):
                    texts = [get_spoken_text(part) for part in expected.split('\n\n')]
                    clips, _ = _clips(_build(raw, texts, qwen=qwen)[0])
                    if not qwen and case in ('loose text', 'bare body', 'loose span'):
                        self.assertEqual(['html'], [clip[0] for clip in clips])
                        self.assertEqual([' '.join(texts)], [clip[1] for clip in clips])
                    else:
                        self.assertEqual(expected.split('\n\n'), [clip[1] for clip in clips])
                    self.assertTrue(all(clip[2] < clip[3] for clip in clips))
                    if len(texts) > 1:
                        joined, _ = _clips(_build(raw, [' '.join(texts)], qwen=qwen)[0])
                        self.assertEqual(' '.join(texts), ' '.join(clip[1] for clip in joined))
                        self.assertEqual(len(texts) if qwen else 1, len(joined))

    def test_inserted_label_maps_only_to_the_spoken_paragraph(self):
        for bodyless in (False, True):
            markup = '<p>Alpha.</p>' if bodyless else '<body><p>Alpha.</p></body>'
            doc = (f'<html xmlns="{XHTML_NS}"><head><title>T</title><A name="c1"/></head>'
                   f'{markup}</html>')
            raw = _make_epub_to(doc, 'c1')
            text, rows = _report_rows(raw, 'navigation_target')
            self.assertEqual('Chapter One\n\nAlpha.', text)
            self.assertEqual('insert_navigation_label', rows[0]['reason'])
            for qwen in (False, True):
                with self.subTest(bodyless=bodyless, qwen=qwen):
                    separate, _ = _clips(_build(raw, text.split('\n\n'), qwen=qwen)[0])
                    self.assertEqual('00:00:00.650', separate[0][2])
                    clips, _ = _clips(_build(raw, [text], qwen=qwen)[0])
                    # Chunk timing retains the legacy root target with its metadata.
                    target = 'T Alpha.' if bodyless and not qwen else 'Alpha.'
                    self.assertEqual([target], [clip[1] for clip in clips])
                    self.assertEqual('00:00:00.500' if qwen else '00:00:00.000', clips[0][2])
                    with self.assertRaisesRegex(ValueError, 'synchronization|spans multiple'):
                        _build(raw, ['Wrong title Alpha.'], qwen=qwen)
