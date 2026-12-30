"""Synthetic XHTML chapters, narration and the exported SMIL targets (#2660)."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from epub_readaloud import (
    _XHTML_BODY_EXCLUDE, _inline_events, get_spine_documents, get_spoken_text, get_xhtml_segments,
)
from alexandria_alignment import HtmlFlowParser
from routers.script import extract_epub_text
from speech_policy import SCENE_BREAK_MARKER
from tests.test_epub_navigation_document import navigation_epub
from tests.test_epub_head_metadata import _make_epub_to, _report_rows
from tests.test_epub_hidden_attribute import _load_bytes, make_epub
from tests.test_epub_readaloud_title_prefix import XHTML_NS, _build, _clips, _make_epub
from tests.test_support import keep_html5_helper

setUpModule = keep_html5_helper  # hundreds of books


class XhtmlVisibilityTests(unittest.TestCase):
    def test_aria_hidden_and_visible_twins_in_three_readers(self):
        for media in ('application/xhtml+xml', 'text/html'):
            for name, value, hidden in (
                    ('aria-hidden', 'true', True), ('aria-hidden', ' TRUE ', True),
                    ('aria-hidden', 'false', False), ('aria-hidden', '', False),
                    ('ARIA-HIDDEN', 'true', media == 'text/html')):
                with self.subTest(media=media, name=name, value=value):
                    body = (f'<p>Alpha.</p><div {name}="{value}">'
                            '<p aria-hidden="false">Star.</p></div><p>Beta.</p>')
                    raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Alpha')])
                    words = ['Alpha.', 'Beta.'] if hidden else ['Alpha.', 'Star.', 'Beta.']
                    self.assertEqual('\n\n'.join(words), extract_epub_text('a.epub', archive_bytes=raw))
                    self.assertEqual(words, _load_bytes(raw).split())
                    self.assertEqual(words, get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2].split())
                    for aligned in (False, True):
                        rows, _ = _clips(_build(raw, words, qwen=aligned)[0])
                        self.assertEqual(words, [row[1] for row in rows])

        raw = make_epub('<p>A<span aria-hidden="true"> x </span>B</p>', toc_links=[])
        self.assertEqual('AB', extract_epub_text('s.epub', archive_bytes=raw))
        self.assertEqual(['AB'], _load_bytes(raw).split())
        self.assertEqual('AB', get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])

        for name in ('aria-hidden', 'ARIA-HIDDEN', 'Aria-Hidden'):
            with self.subTest(malformed=name):
                malformed = f'<html><body><p>Alpha.</p><p {name}="true">Star.<p>Beta.</body></html>'
                raw = make_epub('', raw_document=malformed, toc_links=[])
                self.assertEqual(['Alpha.', 'Beta.'], extract_epub_text('s.epub', archive_bytes=raw).split())
                self.assertEqual(['Alpha.', 'Beta.'], _load_bytes(raw).split())

        # Neither a head nor a lowercase "hidden" hint triggers the XML check here.
        doc = f'<html xmlns="{XHTML_NS}"><body><p ARIA-HIDDEN="true">Visible.</p></body></html>'
        raw = make_epub('', raw_document=doc, toc_links=[])
        self.assertEqual('Visible.', extract_epub_text('s.epub', archive_bytes=raw))
        self.assertEqual(['Visible.'], _load_bytes(raw).split())

        # Generic HTML properties split on XML whitespace. NBSP stays in
        # the token, so the first item remains story text in spine order.
        doc = (f'<html xmlns="{XHTML_NS}"><body><p>First.</p>'
               '<p aria-hidden="true">Skip.</p></body></html>')
        for space, prefix in (('\t', ''), ('\u00a0', 'First. ')):
            raw = navigation_epub(nav_body=doc, nav_media_type='text/html',
                                  nav_properties='nav' + space + 'cover-image')
            expected = prefix + 'Story begins. Story ends.'
            self.assertEqual(expected, ' '.join(_load_bytes(raw).split()))
            self.assertEqual(expected, ' '.join(extract_epub_text('s.epub', archive_bytes=raw).split()))

    def test_malformed_aria_projection_has_one_gate(self):
        doc = '<html><body><p ARIA-HIDDEN="true">Star.<p>Beta.</body></html>'
        raw = make_epub('', raw_document=doc, toc_links=[])
        for reader in (lambda book: extract_epub_text('s.epub', archive_bytes=book), _load_bytes):
            with self.subTest(reader=reader), mock.patch.object(
                    HtmlFlowParser, 'needs_aria_projection', wraps=HtmlFlowParser.needs_aria_projection) as gate:
                self.assertEqual(['Beta.'], reader(raw).split())
                gate.assert_any_call(doc)

    def test_foreign_children_keep_word_boundaries(self):
        ns = 'http://www.w3.org/2000/svg'
        for gap in ('', ' '):
            for prefix in ('', 's:'):
                with self.subTest(gap=gap, prefix=prefix):
                    xmlns = 'xmlns:s' if prefix else 'xmlns'
                    body = (f'<p>Alpha.</p><{prefix}svg {xmlns}="{ns}">'
                            f'<{prefix}title>Map of the isle</{prefix}title>{gap}'
                            f'<{prefix}desc>Shows the harbour.</{prefix}desc>{gap}'
                            f'<{prefix}text>North.</{prefix}text></{prefix}svg>')
                    raw = make_epub(body, toc_links=[('ch1.xhtml', 'Alpha')])
                    parts = ['Alpha.', 'Map of the isle Shows the harbour. North.']
                    self.assertEqual('\n\n'.join(parts), extract_epub_text('s.epub', archive_bytes=raw))
                    self.assertEqual(' '.join(parts).split(), _load_bytes(raw).split())
                    self.assertEqual(parts, get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2].splitlines())
                    for aligned in (False, True):
                        rows, root = _clips(_build(raw, parts, qwen=aligned)[0])
                        self.assertEqual(parts, [row[1] for row in rows])
                        self.assertEqual(['Map of the isle'], [e.text for e in root.iter(f'{{{ns}}}title')])

        for graphic, words in (
                (f'<svg xmlns="{ns}"><text>Al</text><foreignObject>'
                 f'<span xmlns="{XHTML_NS}">pha</span></foreignObject></svg>', 'Al pha'),
                (f'<svg xmlns="{ns}"><foreignObject><span xmlns="{XHTML_NS}">Al</span>'
                 '</foreignObject><text>pha</text></svg>', 'Al pha'),
                ('<math xmlns="http://www.w3.org/1998/Math/MathML"><mi>x</mi>'
                 f'<mtext><span xmlns="{XHTML_NS}">is</span></mtext></math>', 'x is'),
                (f'<svg xmlns="{ns}"><foreignObject><span xmlns="{XHTML_NS}">'
                 f'<svg xmlns="{ns}"><text>Al</text></svg></span></foreignObject>'
                 '<text>pha</text></svg>', 'Al pha'),
                (f'<svg xmlns="{ns}"><text>A<tspan>B</tspan>C</text></svg>', 'ABC')):
            with self.subTest(graphic=graphic):
                body = f'<p>Alpha.</p><p>See {graphic} here.</p><p>Beta.</p>'
                raw = make_epub(body, toc_links=[('ch1.xhtml', 'Alpha')])
                parts = ['Alpha.', f'See {words} here.', 'Beta.']
                text = extract_epub_text('s.epub', archive_bytes=raw)
                self.assertEqual('\n\n'.join(parts), text)
                self.assertEqual(text.split(), _load_bytes(raw).split())
                self.assertEqual(parts, get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2].splitlines())
                for aligned in (False, True):
                    rows, _ = _clips(_build(raw, text.split('\n\n'), qwen=aligned)[0])
                    printed = 'See A B C here.' if '<tspan>' in graphic else parts[1]
                    self.assertEqual(['Alpha.', printed, 'Beta.'], [row[1] for row in rows])

        # _clips joins printed text nodes with a space.
        # Speech and sentence offsets must preserve the joins outside a graphic.
        def check_graphic(body, spoken, reference, prior=()):
            raw = make_epub(f'<p>Alpha.</p>{body}<p>Beta.</p>', toc_links=[('ch1.xhtml', 'Alpha')])
            text = extract_epub_text('s.epub', archive_bytes=raw)
            parts = ['Alpha.', *prior, spoken, 'Beta.']
            self.assertEqual(parts, text.split('\n\n'))
            self.assertEqual(['Alpha.', *prior, *spoken.split(), 'Beta.'], _load_bytes(raw).split())
            _, segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
            self.assertEqual(parts, full.splitlines())
            element = segments[-2]['element']
            self.assertEqual(f'{{{XHTML_NS}}}p', element.tag)
            events = _inline_events(element, _XHTML_BODY_EXCLUDE)
            flat = ''.join(value if kind == 'text' else ' '
                           for kind, value in events if kind in ('text', 'space'))
            self.assertEqual(spoken, flat)
            for aligned in (False, True):
                output, _ = _build(raw, text.split('\n\n'), qwen=aligned)
                rows, _ = _clips(output)
                # The retained DOM still contains the aria-hidden label.
                target = 'See X A here.' if 'aria-hidden' in body else reference
                self.assertEqual(['Alpha.', *prior, target, 'Beta.'], [row[1] for row in rows])
                self.assertEqual(parts, get_xhtml_segments(output, 'OEBPS/ch1.xhtml')[2].splitlines())

        for graphic, spoken, reference in (
                (f'See<svg xmlns="{ns}"><rect/><text>A</text></svg> here.',
                 'SeeA here.', 'See A here.'),
                (f'See<svg xmlns="{ns}"><title></title><text>A</text></svg> here.',
                 'SeeA here.', 'See A here.'),
                (f'See<svg xmlns="{ns}"><text aria-hidden="true">X</text><text>A</text></svg> here.',
                 'SeeA here.', 'See A here.'),
                (f'See<svg xmlns="{ns}"><g/><g><text>A</text></g></svg> here.',
                 'SeeA here.', 'See A here.'),
                (f'See<svg xmlns="{ns}"><rect/><foreignObject><span xmlns="{XHTML_NS}">A</span>'
                 '</foreignObject></svg> here.', 'SeeA here.', 'See A here.'),
                (f'See <svg xmlns="{ns}"><text>A</text><rect/></svg>here.',
                 'See Ahere.', 'See A here.'),
                ('x<math xmlns="http://www.w3.org/1998/Math/MathML"><mrow/><mi>y</mi></math> z.',
                 'xy z.', 'x y z.'),
                (f'See<svg xmlns="{ns}"><text>A<tspan/>B</text></svg>here.',
                 'SeeABhere.', 'See A B here.'),
                (f'See<svg xmlns="{ns}"><foreignObject><span xmlns="{XHTML_NS}">'
                 f'R<svg xmlns="{ns}"><rect/></svg>S</span></foreignObject></svg>here.',
                 'SeeRShere.', 'See R S here.'),
                (f'<svg xmlns="{ns}"><foreignObject><span xmlns="{XHTML_NS}">'
                 f'R<svg xmlns="{ns}"><rect/></svg></span></foreignObject><text>T</text></svg>',
                 'R T', 'R T'),
                (f'See<svg xmlns="{ns}"><foreignObject><span xmlns="{XHTML_NS}">'
                 f'B<svg xmlns="{ns}"><rect/></svg>C</span></foreignObject></svg>here.',
                 'SeeBChere.', 'See B C here.'),
                (f'See<svg xmlns="{ns}"><foreignObject><span xmlns="{XHTML_NS}">'
                 'B<math xmlns="http://www.w3.org/1998/Math/MathML"><mi>x</mi></math>C'
                 '</span></foreignObject></svg>here.', 'SeeBxChere.', 'See B x C here.'),
                (f'<svg xmlns="{ns}"><text>A</text><foreignObject><span xmlns="{XHTML_NS}">'
                 f'<svg xmlns="{ns}"><text>B</text></svg></span></foreignObject><text>C</text></svg>',
                 'A B C', 'A B C'),
                (f'See<svg xmlns="{ns}"><text>Al</text><foreignObject>'
                 f'<span xmlns="{XHTML_NS}">p<em>ha</em></span></foreignObject></svg>here.',
                 'SeeAl phahere.', 'See Al p ha here.'),
                (f'See<svg xmlns="{ns}"><text>A</text></svg><svg xmlns="{ns}"><text>B</text></svg>.',
                 'SeeA B.', 'See A B .')):
            with self.subTest(graphic=graphic):
                check_graphic(f'<p>{graphic}</p>', spoken, reference)

        # A ruby consumes the gap once, before its opening tag. Sentence
        # offsets and cloned XHTML still include the original annotations.
        start = f'<svg xmlns="{ns}">'
        label = f'<foreignObject><span xmlns="{XHTML_NS}">'
        end = '</span></foreignObject>'
        latin = '<ruby>Tokyo<rp>(</rp><rt>Tōkyō</rt><rp>)</rp></ruby>'
        pair = f'{start}<text>X</text><text>Y</text></svg>'
        math = '<math xmlns="http://www.w3.org/1998/Math/MathML">'
        variables = f'{math}<mi>x</mi><mi>y</mi></math>'
        for body, spoken, source, target in (
                # Inside a ruby base, graphic labels stay in the same spoken run.
                (f'See <ruby>A{pair}<rt>r</rt></ruby> end.',
                 'See AXY end.', 'See AXYr end.', 'See A X Y r end.'),
                (f'See <ruby>A{math}<mi>x</mi><mo>+</mo><mi>y</mi></math><rt>r</rt></ruby> end.',
                 'See Ax+y end.', 'See Ax+yr end.', 'See A x + y r end.'),
                (f'See <ruby>{variables}<rt>ex why</rt></ruby> end.',
                 'See xy end.', 'See xyex why end.', 'See x y ex why end.'),
                (f'See <ruby>{start}<title>X</title><text>Y</text></svg><rp>(</rp><rt>r</rt><rp>)</rp></ruby> end.',
                 'See XY end.', 'See XY(r) end.', 'See X Y ( r ) end.'),
                (f'See <ruby>漢{pair}<rt>kan</rt></ruby> end.',
                 'See 漢XY end.', 'See 漢XYkan end.', 'See 漢 X Y kan end.'),
                (f'See <ruby>A{variables}<rt>r</rt></ruby> end.',
                 'See Axy end.', 'See Axyr end.', 'See A x y r end.'),
                (f'See <em><ruby>A{variables}<rt>r</rt></ruby></em> end.',
                 'See Axy end.', 'See Axyr end.', 'See A x y r end.'),
                (f'See <ruby>A{start}<text>X</text></svg><rt>r</rt></ruby> end.',
                 'See AX end.', 'See AXr end.', 'See A X r end.'),
                (f'See <ruby><rb>A{pair}</rb><rt>r</rt></ruby> end.',
                 'See AXY end.', 'See AXYr end.', 'See A X Y r end.'),
                (f'See{start}{label}X<ruby>R<rt> </rt></ruby>{end}<text>T</text></svg>end.',
                 'SeeXR Tend.', 'SeeXR  Tend.', 'See X R T end.'),
                (f'See{start}{label}X<ruby>R<rt>r</rt><rp> </rp></ruby>{end}<text>T</text></svg>end.',
                 'SeeXR Tend.', 'SeeXRr  Tend.', 'See X R r T end.'),
                (f'See{start}<text>T</text>{label}<ruby><rp>(</rp>R<rt>r</rt></ruby>X{end}</svg>end.',
                 'SeeT RXend.', 'SeeT (RrXend.', 'See T ( R r X end.'),
                (f'See{start}<text>T</text>{label}<ruby><rt>r</rt>R</ruby>X{end}</svg>end.',
                 'SeeT RXend.', 'SeeT rRXend.', 'See T r R X end.'),
                (f'{start}<text>Map</text>{label}<ruby>東京<rt>とうきょう</rt></ruby>駅{end}</svg>',
                 'Map とうきょう駅', 'Map 東京とうきょう駅', 'Map 東京 とうきょう 駅'),
                (f'See{start}<text>Map</text>{label}{latin} station{end}</svg>here.',
                 'SeeMap Tokyo stationhere.',
                 'SeeMap Tokyo(Tōkyō) stationhere.', 'See Map Tokyo ( Tōkyō ) station here.'),
                (f'See{start}{label}The {latin}{end}<text>Map</text></svg>here.',
                 'SeeThe Tokyo Maphere.',
                 'SeeThe Tokyo(Tōkyō) Maphere.', 'See The Tokyo ( Tōkyō ) Map here.'),
                (f'See{latin}here.', 'SeeTokyohere.',
                 'SeeTokyo(Tōkyō)here.', 'See Tokyo ( Tōkyō ) here.')):
            with self.subTest(ruby=body):
                raw = make_epub(f'<p>Alpha.</p><p>{body}</p><p>Beta.</p>', toc_links=[('ch1.xhtml', 'Alpha')])
                parts = ['Alpha.', spoken, 'Beta.']
                text = extract_epub_text('s.epub', archive_bytes=raw)
                self.assertEqual(parts, text.split('\n\n'))
                self.assertEqual(['Alpha.', *spoken.split(), 'Beta.'], _load_bytes(raw).split())
                _, segments, full = get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
                self.assertEqual(parts, full.splitlines())
                events = _inline_events(segments[1]['element'], _XHTML_BODY_EXCLUDE)
                self.assertEqual(source, ''.join(v if k == 'text' else ' ' for k, v in events
                                                  if k in ('text', 'space')))
                index = next(i for i, (k, v) in enumerate(events) if k == 'open' and v.tag == f'{{{XHTML_NS}}}ruby')
                self.assertEqual(events[index - 1][0] == 'space', '<text>' in body.split('<ruby>')[0])
                for chunks in (parts, text.split()):
                    for aligned in (False, True):
                        output, _ = _build(raw, chunks, qwen=aligned)
                        rows, _ = _clips(output)
                        self.assertEqual(['Alpha.', target, 'Beta.'], [row[1] for row in rows])
                        self.assertEqual(parts, get_xhtml_segments(output, 'OEBPS/ch1.xhtml')[2].splitlines())

        # A paragraph in foreignObject or mtext can be its own segment.
        # Import also sees the outer graphic. Its labels must not pad the inner one.
        svg = f'<svg xmlns="{ns}"><foreignObject>'
        svg_end = '</foreignObject></svg>'
        icon = f'<svg xmlns="{ns}"><rect/><text>B</text></svg>'
        para = f'<p xmlns="{XHTML_NS}">'
        block = f'<div xmlns="{XHTML_NS}"><p>One.</p><p>A{icon}c.</p></div>'
        with self.subTest(standalone_paragraph=True):
            check_graphic(f'<div>{svg}{para}A{icon}</p>{svg_end}</div>', 'AB', 'A B')
        for body, spoken, reference in (
                (f'<div>{svg}{para}One.</p>{para}A{icon}c.</p>{svg_end}</div>', 'ABc.', 'A B c.'),
                (f'<div>{svg}{block}{svg_end}</div>', 'ABc.', 'A B c.'),
                (f'<div>{svg}<div xmlns="{XHTML_NS}"><p>One.</p>'
                 f'<p>A{math}<mrow/><mi>b</mi></math>c.</p></div>{svg_end}</div>', 'Abc.', 'A b c.'),
                (f'{svg}{block}{svg_end}', 'ABc.', 'A B c.'),
                (f'<div>{math}<mtext><span xmlns="{XHTML_NS}"><p>One.</p>'
                 f'<p>A{icon}c.</p></span></mtext></math></div>', 'ABc.', 'A B c.')):
            with self.subTest(body=body):
                check_graphic(body, spoken, reference, prior=['One.'])

        # Keep the literal reference once, after the space at the label boundary.
        doc = ('<!DOCTYPE html [<!ENTITY place "secret">]>'
               f'<html xmlns="{XHTML_NS}"><body><p>See <svg xmlns="{ns}">'
               '<text>North</text><text>&place;</text></svg> now.</p></body></html>')
        raw = make_epub('', raw_document=doc, toc_links=[])
        self.assertEqual('See North &place; now.', extract_epub_text('s.epub', archive_bytes=raw))

        # Headless XML with no skipped names still needs namespace resolution.
        doc = (f'<html xmlns="{XHTML_NS}"><body><p>See <svg xmlns="{ns}">'
               '<text>West</text><text>Bay</text></svg>.</p></body></html>')
        raw = make_epub('', raw_document=doc, toc_links=[])
        self.assertEqual('See West Bay.', extract_epub_text('s.epub', archive_bytes=raw))
        self.assertEqual('See West Bay.', get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])

    def test_navigation_titles_skip_hidden_words_and_preserve_link_tails(self):
        """By design, words join when the only space belongs to a hidden span."""
        for attrs, label, spoken in (
                ('', 'One <span aria-hidden="true">Secret</span> Two', 'One Two'),
                ('', 'One <span aria-hidden="false">Visible</span> Two', 'One Visible Two'),
                ('', 'A<span aria-hidden="true"> x </span>B', 'AB'),
                (' aria-hidden="true"', 'Secret', ''),
                ('', '<span aria-hidden="true">Secret</span>', '')):
            with self.subTest(attrs=attrs, label=label):
                nav = (f'<html xmlns="{XHTML_NS}" xmlns:epub="http://www.idpf.org/2007/ops">'
                       f'<body><nav epub:type="toc"><ol><li{attrs}><a href="ch1.xhtml">{label}</a>'
                       '</li></ol></nav></body></html>')
                raw = make_epub('<p>Story.</p>', nav_document=nav)
                parts = [spoken, 'Story.'] if spoken else ['Story.']
                self.assertEqual('\n\n'.join(parts), extract_epub_text('a.epub', archive_bytes=raw))
                self.assertEqual(['Story.'], _load_bytes(raw).split())
                self.assertEqual(parts[:-1], [t['label'] for t in get_spine_documents(raw)[5]['toc']])
                for aligned in (False, True):
                    rows, _ = _clips(_build(raw, parts, qwen=aligned)[0])
                    self.assertEqual(['Story.'], [row[1] for row in rows])

    def test_foreign_body_text_and_ruby_in_spine_order(self):
        for ns in ('http://www.w3.org/2000/svg', 'http://www.w3.org/1998/Math/MathML', 'urn:other'):
            for tag in ('title', 'style', 'script'):
                with self.subTest(ns=ns, tag=tag):
                    body = (f'<p>Alpha.</p><m xmlns="{ns}"><{tag}>Word &amp; more.</{tag}></m>'
                            f'<p xmlns:f="{ns}">Now <f:{tag}>inside.</f:{tag}> Last.</p>'
                            f'<p><f:{tag} xmlns:f="{ns}" aria-hidden="true">Secret.</f:{tag}>'
                            '<ruby>漢字<rp>(</rp><rt>かんじ</rt><rp>)</rp></ruby> '
                            '<ruby>Book<rt>gloss</rt></ruby>.</p>')
                    raw = make_epub(body, toc_links=[('ch1.xhtml', 'Alpha')])
                    if ns == 'http://www.w3.org/2000/svg' and tag in ('style', 'script'):
                        # #3966: inline SVG style and script are skipped by every reader.
                        parts = ['Alpha.', 'Now Last.', 'かんじ Book.']
                        self.assertEqual(
                            'Alpha.\n\nNow  Last.\n\nかんじ Book.',
                            extract_epub_text('s.epub', archive_bytes=raw))
                        self.assertEqual(' '.join(parts), ' '.join(_load_bytes(raw).split()))
                        self.assertEqual(parts, get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2].splitlines())
                        for aligned in (False, True):
                            rows, root = _clips(_build(raw, [get_spoken_text(t) for t in parts],
                                                      qwen=aligned)[0])
                            # <m><style>Word & more.</style></m> produces no SMIL clip;
                            # the inline <f:style> stays in the exported DOM for rendering.
                            self.assertEqual(3, len(rows))
                            self.assertEqual(['Alpha.', 'Now inside. Last.'], [r[1] for r in rows[:2]])
                            self.assertEqual(['Word & more.', 'inside.', 'Secret.'],
                                             [''.join(e.itertext()) for e in root.iter(f'{{{ns}}}{tag}')])
                    else:
                        parts = ['Alpha.', 'Word & more.', 'Now inside. Last.', 'かんじ Book.']
                        self.assertEqual('\n\n'.join(parts), extract_epub_text('s.epub', archive_bytes=raw))
                        self.assertEqual(' '.join(parts),
                                         ' '.join(_load_bytes(raw).split()))
                        self.assertEqual(parts, get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2].splitlines())
                        for aligned in (False, True):
                            rows, root = _clips(_build(raw, [get_spoken_text(t) for t in parts],
                                                      qwen=aligned)[0])
                            self.assertEqual(['Alpha.', 'Word & more.'], [r[1] for r in rows[:2]])
                            self.assertEqual(['Word & more.', 'inside.', 'Secret.'],
                                             [''.join(e.itertext()) for e in root.iter(f'{{{ns}}}{tag}')])

    def test_inline_svg_style_and_script_skipped_with_legacy_export_compatibility(self):
        # #3966: import, alignment, and read-along export agree on skipping CSS
        # and JS inside inline <svg>, keeping <text> and <title>, and still
        # exporting pre-fix saved scripts that contain the SVG CSS line.
        svg_unprefixed = (
            '<p>The mill stood by the river.</p>'
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9">'
            '<style>.wheel { fill: red }</style>'
            '<script>var wheel = 1;</script>'
            '<title>Waterwheel</title>'
            '<text x="1" y="5">Mill</text>'
            '</svg>'
            '<p>The boy walked home.</p>'
        )
        svg_prefixed = (
            '<p>The mill stood by the river.</p>'
            '<s:svg xmlns:s="http://www.w3.org/2000/svg" viewBox="0 0 9 9">'
            '<s:style>.wheel { fill: red }</s:style>'
            '<s:script>var wheel = 1;</s:script>'
            '<s:title>Waterwheel</s:title>'
            '<s:text x="1" y="5">Mill</s:text>'
            '</s:svg>'
            '<p>The boy walked home.</p>'
        )
        expected_parts = ['The mill stood by the river.', 'Waterwheel Mill', 'The boy walked home.']
        legacy_parts = [
            'The mill stood by the river.',
            '.wheel { fill: red } var wheel = 1; Waterwheel Mill',
            'The boy walked home.',
        ]
        for label, body in (('unprefixed', svg_unprefixed), ('prefixed', svg_prefixed)):
            raw = make_epub(body, toc_links=[('ch1.xhtml', 'The mill')])
            with self.subTest(label=label):
                extracted = extract_epub_text('mill.epub', archive_bytes=raw)
                self.assertEqual('\n\n'.join(expected_parts), extracted)
                self.assertNotIn('.wheel', extracted)
                self.assertNotIn('var wheel', extracted)
                loaded = ' '.join(_load_bytes(raw).split())
                self.assertEqual(' '.join(expected_parts), loaded)
                self.assertEqual(expected_parts,
                                 [seg['text'] for seg in get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[1]])
                for qwen in (False, True):
                    rows, root = _clips(_build(raw, [get_spoken_text(p) for p in expected_parts], qwen=qwen)[0])
                    # The exported XHTML keeps <style> and <script> intact for rendering
                    # while SMIL clips map the three spoken segments.
                    self.assertEqual(3, len(rows))
                    self.assertEqual('The mill stood by the river.', rows[0][1])
                    self.assertIn('Waterwheel', rows[1][1])
                    self.assertIn('Mill', rows[1][1])
                    self.assertEqual('The boy walked home.', rows[2][1])
                    self.assertEqual(['.wheel { fill: red }'],
                                     [''.join(e.itertext()) for e in root.iter('{http://www.w3.org/2000/svg}style')])
                    legacy_rows, _ = _clips(_build(raw, [get_spoken_text(p) for p in legacy_parts], qwen=qwen)[0])
                    self.assertEqual(3, len(legacy_rows))
        # A graphic without words of its own: the CSS was the only spoken text,
        # and both timings still export the script that holds it.
        for tag in ('style', 'script'):
            raw = make_epub(
                f'<p>Alpha one.</p><svg xmlns="http://www.w3.org/2000/svg"><{tag}>.wheel {{ fill: red }}</{tag}>'
                '<path d="M0 0h9"/></svg><p>Beta two.</p>', toc_links=[('ch1.xhtml', 'Alpha')])
            for parts in (['Alpha one.', 'Beta two.'], ['Alpha one.', '.wheel { fill: red }', 'Beta two.']):
                for qwen in (False, True):
                    with self.subTest(tag=tag, parts=len(parts), qwen=qwen):
                        rows, _ = _clips(_build(raw, [get_spoken_text(p) for p in parts], qwen=qwen)[0])
                        self.assertEqual(parts, [row[1] for row in rows])
        # Legacy Qwen export still matches a foreign ruby whose base is CSS. The gap
        # that _collect_ruby_element puts before it is in test_issue_19c_epub_cdata_html5.
        ruby_svg = make_epub(
            '<svg xmlns="http://www.w3.org/2000/svg"><text>Alpha</text>'
            f'<ruby xmlns="{XHTML_NS}"><svg xmlns="http://www.w3.org/2000/svg"><style>.wheel {{}}</style></svg>'
            '<rt>Note</rt></ruby><text>Beta</text></svg>',
            toc_links=[('ch1.xhtml', 'Alpha')])
        ruby_legacy_rows, _ = _clips(_build(ruby_svg, [get_spoken_text('Alpha .wheel {} Beta')], qwen=True)[0])
        self.assertEqual(['Alpha .wheel {} Note Beta'], [row[1] for row in ruby_legacy_rows])
        # Headless XHTML with style-only prefixed SVG hits load_epub's
        # un-omitted branch (hidden_scan.omitted is False) and still skips CSS.
        headless_prefixed = (
            f'<html xmlns="{XHTML_NS}"><body><p>Alpha.</p>'
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:s="http://www.w3.org/2000/svg">'
            '<s:style>.wheel { fill: red }</s:style></svg></body></html>'
        )
        raw_headless = make_epub('', raw_document=headless_prefixed, toc_links=[])
        self.assertEqual('Alpha.', extract_epub_text('headless.epub', archive_bytes=raw_headless))
        self.assertEqual('Alpha.', ' '.join(_load_bytes(raw_headless).split()))
        self.assertEqual(['Alpha.'], [seg['text'] for seg in get_xhtml_segments(raw_headless, 'OEBPS/ch1.xhtml')[1]])

    def test_adjacent_blocks_and_loose_words(self):
        for tag in ('aside', 'figcaption', 'figure', 'header', 'footer', 'nav', 'main',
                    'pre', 'address', 'dt', 'dd'):
            for media in ('text/html', 'application/xhtml+xml'):
                with self.subTest(tag=tag, media=media):
                    body = f'<{tag}>Alpha</{tag}><{tag}>Gamma</{tag}>'
                    raw = make_epub(body, media_type=media, toc_links=[('ch1.xhtml', 'Alpha')])
                    self.assertEqual('Alpha\n\nGamma', extract_epub_text('a.epub', archive_bytes=raw))
                    self.assertEqual(['Alpha', 'Gamma'], _load_bytes(raw).split())
                    for aligned in (False, True):
                        rows, _ = _clips(_build(raw, ['Alpha', 'Gamma'], qwen=aligned)[0])
                        self.assertEqual(['Alpha', 'Gamma'], [r[1] for r in rows])
        raw = make_epub('<figure><figcaption>Alpha</figcaption></figure>Gamma', toc_links=[])
        self.assertEqual('Alpha\n\nGamma', extract_epub_text('a.epub', archive_bytes=raw))

    def test_tolerant_optional_ends_restore_visible_siblings(self):
        for fragment, expected in (
                ('<dl><dt>Term<dd>First<dd>Second</dl>', 'Term\n\nFirst\n\nSecond'),
                ('<p aria-hidden="true">Skip<p>Keep', 'Keep'),
                ('<ul><li aria-hidden="true">Skip<li>Keep</ul>', 'Keep'),
                ('<dl><dt aria-hidden="true">Skip<dd>Keep<dt>Next</dl>', 'Keep\n\nNext'),
                ('<table><tr><td aria-hidden="true">Skip<th>Keep<tr><td>Next</table>', 'Keep\n\nNext'),
                ('<table><tr aria-hidden="true"><td>Skip<tr><td>Keep</table>', 'Keep'),
                ('<table><thead aria-hidden="true"><tr><th>Skip<tbody><tr><td>One'
                 '<td>Two<tr><th>Three<tfoot><tr><td>Four</table>', 'One\nTwo\n\nThree\n\nFour'),
                ('<table><caption aria-hidden="true">Skip<colgroup><col><tr><td>Keep</table>', 'Keep'),
                ('<table><colgroup aria-hidden="true"><col><tbody><tr><td>Keep</table>', 'Keep'),
                ('<select><option aria-hidden="true">Skip<option>Keep</select>', 'Keep'),
                ('<select><optgroup aria-hidden="true"><option>Skip<optgroup>'
                 '<option>One<option>Two</select>', 'One\nTwo'),
                ('<ruby>字<rt>じ<rt>あ</ruby>', 'じあ'),
                ('<ruby>字<rp>(<rt>じ<rp>)</ruby>', 'じ'),
                # A new base ends the reading before it, so its text is read.
                ('<ruby><rb>One <rt>x<rb>two <rt>y</ruby>end.', 'One two end.'),
                ('<ruby><rb>One <rp>(<rt>x<rp>)<rb>two <rp>(<rt>y<rp>)</ruby>end.', 'One two end.'),
                ('<ruby><rb>One <rb>two <rtc><rt>x<rt>y<rtc>three </ruby>end.', 'One two three end.'),
                ('<ruby><rb>漢<rt>かん<rb>字<rt>じ</ruby>', 'かんじ'),
                ('<RUBY><RB>漢<RT>かん<RB>字<RT>じ</RUBY>', 'かんじ'),
                ('<ruby><rb>One <rt>x<rb>two </rb></rt></rb></ruby>end.', 'One two end.'),
                ('<ruby><rb aria-hidden="true">Skip<rb>Keep</ruby>', 'Keep'),
                ('<ruby><rb>One <rtc aria-hidden="true">Skip<rb>two</ruby>', 'One two'),
                ('<h1>First<h2>Next</h2><p>Text</p><hr><p>Last</p>',
                 'First\n\nNext\n\nText\n\n' + SCENE_BREAK_MARKER + '\n\nLast'),
                ('<h1 aria-hidden="true">Skip<h2>Keep</h2>', 'Keep'),
                ('<ul><li aria-hidden="true">Skip<ul><li>Nested</ul><li>Keep</ul>', 'Keep')):
            with self.subTest(fragment=fragment):
                raw = make_epub(fragment + '<p>After.</p>', media_type='text/html', toc_links=[])
                self.assertEqual(expected + '\n\nAfter.', extract_epub_text('a.epub', archive_bytes=raw))
                self.assertEqual(expected.replace(SCENE_BREAK_MARKER, '').split() + ['After.'],
                                 _load_bytes(raw).split())

    def test_prefixed_cells_keep_soft_lines_and_cold_alignment_finds_the_body(self):
        for body in ('<table><tr><td>One.</td><td><x:b>Two</x:b> three.</td></tr></table>',
                     '<div>One.</div><br/><x:b>Two</x:b> three.'):
            with self.subTest(body=body):
                raw = make_epub(body, extra_html_attrs=' xmlns:x="urn:book"', toc_links=[])
                self.assertEqual('One.\nTwo three.', extract_epub_text('a.epub', archive_bytes=raw))
        doc = (f'<!DOCTYPE html><html xmlns="{XHTML_NS}"><head><body><p>Story.</p></body>'
               '</head><p>…</p></html>')
        with tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp) / 'cold.epub'
            book.write_bytes(make_epub('', raw_document=doc, toc_links=[]))
            env = os.environ.copy()
            env.pop('PYTHONPATH', None)
            run = subprocess.run(
                [sys.executable, '-c', 'import sys, alexandria_alignment as a; '
                 'print(a.load_epub(sys.argv[1]).strip())', str(book)],
                cwd=Path(__file__).resolve().parents[2], env=env, capture_output=True,
                text=True, timeout=60)
            self.assertEqual(0, run.returncode, run.stderr)
            self.assertEqual('Story.', run.stdout.strip())

    def test_visible_words_in_both_overlays(self):
        dtd = '<!DOCTYPE html [<!ENTITY e "Substitute"><!ENTITY copy "Wrong">]>'
        for case, markup, expected in (
                ('svg title', '<body><p>Alpha.</p><svg xmlns="http://www.w3.org/2000/svg">'
                              '<title>Gamma</title></svg></body>', 'Alpha.\n\nGamma'),
                ('prefixed script', '<body><p>Alpha.</p><h:script>Gamma</h:script></body>', 'Alpha.'),
                ('uppercase script', '<body><p>Alpha.</p><SCRIPT>Gamma</SCRIPT></body>', 'Alpha.'),
                ('foreign script', '<body><p>Alpha.</p><m xmlns="urn:other">'
                                   '<script>Gamma</script></m></body>', 'Alpha.\n\nGamma'),
                ('foreign title', '<body><p>Alpha.</p><m xmlns="urn:other">'
                                  '<title>Gamma</title></m></body>', 'Alpha.\n\nGamma'),
                ('foreign style', '<body><p>Alpha.</p><m xmlns="urn:other">'
                                  '<style>Gamma</style></m></body>', 'Alpha.\n\nGamma'),
                ('foreign prefix', '<body><p>Alpha.</p><x:script xmlns:x="urn:other">'
                                   'Gamma</x:script></body>', 'Alpha.\n\nGamma'),
                ('loose text', 'Gamma.<body><p>Alpha.</p></body>Delta.', 'Gamma.\n\nAlpha.\n\nDelta.'),
                ('bare body', 'Before.<body>Alpha.</body>After.', 'Before.\n\nAlpha.\n\nAfter.'),
                ('loose span', '<span>Gamma.</span><body><p>Alpha.</p></body>', 'Gamma.\n\nAlpha.'),
                ('hidden bodies', '<body hidden=""><p>Secret.</p></body><p>Alpha.</p>'
                                  '<div hidden=""><body>Secret.</body></div>', 'Alpha.'),
                ('prefix', '<h:body><h:p>Alpha.</h:p><h:p>Beta.</h:p></h:body>', 'Alpha.\n\nBeta.'),
                ('prefixed break', '<body><h:p>Alpha.</h:p><h:br/><h:p>Beta.</h:p></body>',
                                   'Alpha.\n\nBeta.'),
                ('CDATA', '<body><p><![CDATA[Alpha.]]></p></body>', 'Alpha.'),
                ('literal CDATA', '<body><p><![CDATA[Rain & fog <today>.]]></p></body>', 'Rain & fog <today>.'),
                ('entity', '<body><p>&e; one.</p></body>', '&e; one.'),
                ('entity name', '<body><p>&copy; &amp; two.</p></body>', '&copy; & two.'),
                ('subset', '<body><p>Go on.</p></body>', 'Go on.'),
                ('head title', '<head><title><body>Wrong.</body></title>'
                               '<body><p>Alpha.</p></body></head>', 'Alpha.'),
                ('foreign head script', '<head><script xmlns="urn:other"><body>Wrong.</body>'
                                        '</script><body><p>Alpha.</p></body></head>', 'Alpha.'),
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
                        self.assertEqual(' '.join(expected.split()), ' '.join(clip[1] for clip in joined))
                        self.assertEqual(len(texts) if qwen else 1, len(joined))

    def test_prefixed_foreign_prose_is_retained_outside_xhtml(self):
        # Import also accepts XML documents read-aloud cannot map. In those
        # documents a foreign prefix can carry a whole readable chapter.
        for root, expected in (('<html>', 'Alpha.\n\nGamma.'),
                               ('<html xmlns="urn:book">', 'Alpha.\n\nGamma.'),
                               (f'<h:html xmlns:h="{XHTML_NS}">', 'Alpha.\n\nGamma.\n\nWrong.')):
            closing = '</h:html>' if root.startswith('<h:') else '</html>'
            doc = (root + '<body><p>Alpha.</p><x:script xmlns:x="urn:book"><p>Gamma.</p>'
                   '</x:script><s:title xmlns:s="http://www.w3.org/2000/svg">Wrong.</s:title>'
                   '</body>' + closing)
            with self.subTest(root=root):
                raw = _make_epub({'ch1.xhtml': doc}, [])
                self.assertEqual(expected, extract_epub_text('test.epub', archive_bytes=raw))

    def test_foreign_text_after_a_paragraph_has_a_boundary(self):
        for root, expected in (('<html>', 'Alpha.\n\nGamma.'),
                               ('<html xmlns="urn:book">', 'Alpha.\n\nGamma.'),
                               (f'<html xmlns="{XHTML_NS}">', 'Alpha.\n\nGamma.')):
            for tag in ('script', 'style', 'title'):
                doc = (root + '<body><p>Al<em>pha</em>.</p>'
                       f'<x:{tag} xmlns:x="urn:book">Gamma.</x:{tag}></body></html>')
                with self.subTest(root=root, tag=tag):
                    raw = make_epub('', raw_document=doc, toc_links=[])
                    self.assertEqual(expected, extract_epub_text('test.epub', archive_bytes=raw))
                    html = make_epub('', raw_document=doc, media_type='text/html', toc_links=[])
                    self.assertEqual(expected, extract_epub_text('test.epub', archive_bytes=html))

    def test_prefixed_prose_after_block_ends_and_inside_words(self):
        for block in ('<h1>Alpha.</h1>', '<h6>Alpha.</h6>', '<div>Alpha.</div>',
                      '<ul><li>Alpha.</li></ul>', '<blockquote>Alpha.</blockquote>',
                      '<section>Alpha.</section>', '<article>Alpha.</article>',
                      '<table><tr><td>Alpha.</td></tr></table>'):
            for namespace in ('', f' xmlns="{XHTML_NS}"'):
                # Whitespace between the block and the prefixed element keeps the paragraph break.
                for gap in ('', '\n'):
                    doc = (f'<html{namespace} xmlns:x="urn:book"><body>{block}{gap}'
                           '<x:t>Gamma.</x:t></body></html>')
                    with self.subTest(block=block, namespace=namespace, gap=gap):
                        raw = make_epub('', raw_document=doc, toc_links=[])
                        self.assertEqual('Alpha.\n\nGamma.',
                                         extract_epub_text('test.epub', archive_bytes=raw))
        for markup, expected in (
                ('Al<x:b>pha</x:b> beta.', 'Alpha beta.'),
                ('Alpha <x:b>beta</x:b>.', 'Alpha beta.'),
                ('<em>Al</em><x:b>pha</x:b> beta.', 'Alpha beta.'),
                ('Alpha<br/><x:b>beta</x:b>.', 'Alpha\nbeta.')):
            with self.subTest(markup=markup):
                doc = f'<html xmlns:x="urn:b"><body><p>One.</p><p>{markup}</p></body></html>'
                raw = make_epub('', raw_document=doc, toc_links=[])
                self.assertEqual('One.\n\n' + expected, extract_epub_text('test.epub', archive_bytes=raw))

    def test_malformed_chapter_omits_only_the_real_subset(self):
        for prolog in ('', '<!DOCTYPE html [<!ENTITY e "x">]>',
                       '<!-- é --> <!DOCTYPE html [<!ENTITY e "x]> y"> <!-- ]> -->]>'):
            doc = prolog + f'<html xmlns="{XHTML_NS}"><body><p hidden="">Go on. ]></body></html>'
            raw = make_epub('', raw_document=doc, toc_links=[])
            with self.subTest(prolog=prolog):
                self.assertEqual('Go on. ]>', extract_epub_text('test.epub', archive_bytes=raw))
                with self.assertRaisesRegex(ValueError, r'Spine document is malformed: OEBPS/ch1\.xhtml'):
                    get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')

    def test_qualified_attributes_survive_both_overlays(self):
        for attrs in ('h:id="x"', 'h:id="x" id="real"', 'h:class="x" class="plain"'):
            raw = make_epub(f'<p {attrs}>Alpha.</p>', extra_html_attrs=f' xmlns:h="{XHTML_NS}"',
                            toc_links=[('ch1.xhtml', 'Alpha')])
            for qwen in (False, True):
                with self.subTest(attrs=attrs, qwen=qwen):
                    rows, root = _clips(_build(raw, ['Alpha.'], qwen=qwen)[0])
                    self.assertEqual([('p', 'Alpha.')], [row[:2] for row in rows])
                    p = root.find(f'.//{{{XHTML_NS}}}p')
                    name = 'class' if 'class' in attrs else 'id'
                    self.assertEqual('x', p.get(f'{{{XHTML_NS}}}{name}'))
                    self.assertEqual('real' if ' id=' in attrs else 'aa2-p-0001', p.get('id'))
                    if name == 'class':
                        self.assertEqual('plain', p.get('class'))

    def test_line_breaks_keep_words_and_original_smil_targets(self):
        for tag, markup, script in (
                ('p', 'Alpha line<br/>Beta line.', 'Alpha line\nBeta line.'),
                ('h1', 'Blue sky<h:br/>Bright stars.', 'Blue sky\nBright stars.'),
                ('p', 'Alpha line<x:br xmlns:x="urn:other"/>age ends now.', 'Alpha lineage ends now.'),
                ('p', 'Dear Lee,<br/><br/>Come home.', 'Dear Lee,\nCome home.'),
                ('p', 'Blue sky<BR/>Bright stars.', 'Blue sky\nBright stars.'),
                ('p', 'Al<em>pha</em> line<br hidden=""/>age ends now.', 'Alpha lineage ends now.')):
            raw = make_epub(f'<{tag}>{markup}</{tag}>', extra_html_attrs=f' xmlns:h="{XHTML_NS}"',
                            toc_links=[('ch1.xhtml', script.split()[0])])
            with self.subTest(markup=markup):
                extracted = extract_epub_text('test.epub', archive_bytes=raw)
                self.assertEqual(script, extracted)
                self.assertEqual(script.replace('\n', ' '), get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
                for qwen in (False, True):
                    rows, root = _clips(_build(raw, [extracted], qwen=qwen)[0])
                    self.assertEqual([tag], [row[0] for row in rows])
                    self.assertEqual('00:00:00.000', rows[0][2])
                    self.assertEqual('00:00:01.000' if qwen else '00:00:01.050', rows[0][3])
                    self.assertEqual(markup.count('<x:br'), len(list(root.iter('{urn:other}br'))))
                    self.assertEqual(markup.count('<br') + markup.count('<h:br'),
                                     len(list(root.iter(f'{{{XHTML_NS}}}br'))))

    def test_line_break_between_sentences_uses_word_times(self):
        raw = make_epub('<p>First<br/>verse.<br id="line"/>Last verse.</p>',
                        toc_links=[('ch1.xhtml', 'First')])
        script = extract_epub_text('test.epub', archive_bytes=raw)
        self.assertEqual('First\nverse.\nLast verse.', script)
        rows, root = _clips(_build(raw, [script], qwen=True)[0])
        self.assertEqual([('span', 'First verse.', '00:00:00.000', '00:00:00.500'),
                          ('span', 'Last verse.', '00:00:00.500', '00:00:01.000')], rows)
        p = root.find(f'.//{{{XHTML_NS}}}p')
        self.assertEqual('Firstverse.Last verse.', ''.join(p.itertext()))
        self.assertEqual([None, 'line'], [br.get('id') for br in p.iter(f'{{{XHTML_NS}}}br')])

    def test_entity_rewrite_preserves_the_spine_error(self):
        dtd = '<!DOCTYPE html [<!ENTITY e "x">]>'
        for case, prolog, body, spoken in (
                ('mismatched', '', '<p>one.', 'One one.'),
                ('mismatched with entity', dtd, '<p>&e; one.', 'One one.'),
                ('unusable encoding', '<?xml version="1.0" encoding="punycode"?>' + dtd,
                 '<p>&e; one.</p>', get_spoken_text('&e; one.'))):
            doc = f'{prolog}<html xmlns="{XHTML_NS}"><body>{body}</body></html>'
            raw = _make_epub({'ch1.xhtml': doc}, [('ch1.xhtml', 'One')])
            with self.subTest(case=case), self.assertRaisesRegex(
                    ValueError, r'^Spine document is malformed: OEBPS/ch1\.xhtml$'):
                _build(raw, [spoken])

    def test_literal_entities_control_the_head_body_fallback(self):
        # The literal reference has a spoken word. Expanding it to an
        # ornament would select the body inside the head instead.
        doc = (f'<!DOCTYPE html [<!ENTITY e "*">]><html xmlns="{XHTML_NS}">'
               '<head><body><p>Wrong.</p></body></head><p>&e;</p></html>')
        raw = _make_epub({'ch1.xhtml': doc}, [])
        self.assertEqual('&e;', extract_epub_text('test.epub', archive_bytes=raw))
        self.assertEqual('&e;', get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])

    def test_utf16_internal_reference_stays_literal_in_both_overlays(self):
        doc = ('<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE html [<!ENTITY e "Sub">]>'
               f'<html xmlns="{XHTML_NS}"><head><title>T</title></head>'
               '<body><p>&e; one.</p></body></html>')
        raw = _make_epub({'ch1.xhtml': doc.encode('utf-16')}, [('ch1.xhtml', 'one')])
        text = extract_epub_text('test.epub', archive_bytes=raw)
        self.assertEqual('&e; one.', text)
        self.assertEqual(text, get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                clips, _ = _clips(_build(raw, [get_spoken_text(text)], qwen=qwen)[0])
                self.assertEqual([text], [clip[1] for clip in clips])

    def test_loose_text_between_bodies_needs_separate_chunk_targets(self):
        doc = (f'<html xmlns="{XHTML_NS}"><body><p>Alpha.</p></body>'
               'Mid.<body><p>Beta.</p></body></html>')
        raw = _make_epub({'ch1.xhtml': doc}, [('ch1.xhtml', 'Alpha.')])
        parts = extract_epub_text('test.epub', archive_bytes=raw).split('\n\n')
        self.assertEqual(['Alpha.', 'Mid.', 'Beta.'], parts)
        clips, _ = _clips(_build(raw, parts)[0])
        self.assertEqual(parts, [clip[1] for clip in clips])
        with self.assertRaisesRegex(ValueError, 'cannot be grouped under one wrapper'):
            _build(raw, [' '.join(parts)])
        clips, _ = _clips(_build(raw, [' '.join(parts)], qwen=True)[0])
        self.assertEqual(parts, [clip[1] for clip in clips])

    def test_only_xhtml_starts_a_paragraph_at_the_body(self):
        doc = f'<html xmlns="{XHTML_NS}">Before.<body>Alpha.</body></html>'
        for media, expected in (('text/html', 'Before.Alpha.'),
                                ('application/xhtml+xml', 'Before.\n\nAlpha.')):
            with self.subTest(media=media):
                raw = make_epub('', raw_document=doc, media_type=media, toc_links=[])
                self.assertEqual(expected, extract_epub_text('test.epub', archive_bytes=raw))

    def test_aligned_sentences_follow_the_spine_media_type(self):
        # HTML has no namespaces, so only XHTML reads a foreign title as text.
        doc = (f'<html xmlns="{XHTML_NS}"><body><p>Alpha. <m xmlns="urn:other"><title>Beta.</title></m>'
               ' Gamma.</p></body></html>')
        for media, spoken, ends in (
                ('text/html', 'Alpha. Gamma.', ['00:00:00.250', '00:00:00.500']),
                ('application/xhtml+xml', 'Alpha. Beta. Gamma.',
                 ['00:00:00.250', '00:00:00.500', '00:00:00.750'])):
            with self.subTest(media=media):
                raw = make_epub('', raw_document=doc, media_type=media)
                self.assertIn(spoken, ' '.join(extract_epub_text('test.epub', archive_bytes=raw).split()))
                self.assertEqual(spoken, get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2])
                clips, _ = _clips(_build(raw, [spoken], qwen=True)[0])
                self.assertEqual(ends, [clip[3] for clip in clips])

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
