"""Chapter, XML and streaming SVG boundaries (#4503, #4510, #4515)."""
import html
from html.parser import HTMLParser
import io
import sys
import unittest
from unittest.mock import Mock, patch
import zipfile

import alexandria_alignment as alignment
import epub_readaloud
import nanahoshi_epub_html_flow as html_flow
import nanahoshi_epub_markup_cleanup as cleanup
import nanahoshi_epub_text_decode as decode
import norn_epub_xml_safety as safety
import norn_readaloud_markup as markup
from routers.script import extract_epub_text
import ruijerd_epub_text_import as text_import
from tools.fuzz import _common


def _page(declarations, body):
    return f'<!DOCTYPE svg [{declarations}]><svg>{body}</svg>'


def _implied(name, count, kind='#IMPLIED'):
    return f'<!ATTLIST {name} ' + ' '.join(f'a{i} CDATA {kind}' for i in range(count)) + '>'


class ChapterLimitTests(unittest.TestCase):
    def test_attribute_expansion_precedes_hidden_and_tolerant_walks(self):
        for declaration, body in (
            ('<!ENTITY e "' + 'x' * 4097 + '">', '<g title="&e;"/>'),
            ('<!ENTITY e "' + 'x' * 1003 + '">', "<g hidden='' title = '\n> &e;&e;&e;&e;&e;'/>"),
            ('<!ENTITY e "x"><!ENTITY f "&e;">', '<g title="&f;"/>'),
            ('<!ATTLIST g title CDATA "' + 'x' * 600 + '">', '<g/>' * 10),
            ('<!ENTITY e "long"><!ATTLIST g title CDATA "&e;">', '<g/>'),
        ):
            doc = _page(declaration, body)
            with self.subTest(declaration=declaration[:24]):
                self.assertFalse(alignment.is_well_formed_xml(doc))
                self.assertFalse(alignment.is_well_formed_xml(doc.encode('utf-16')))
                for read in (alignment.cut_xml_subtrees, alignment.strip_hidden_xml,
                             alignment.get_tolerant_xhtml_markup):
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
                        read(doc)

        # A literal walk keeps text references inert, even when the declaration
        # would be unsafe for a parser that expanded them.
        literal = _page('<!ENTITY e "text"><!ENTITY f "&e;">', '<g>&f;</g>')
        self.assertTrue(alignment.is_well_formed_xml(literal))
        self.assertEqual(literal, alignment.cut_xml_subtrees(literal).visible)
        self.assertEqual(literal, alignment.get_tolerant_xhtml_markup(literal))
        with self.assertRaises(safety.UnsafeXmlEntityError):
            safety._validate_xml_entities(literal)

        # Bytes input with both decode damage and an unsafe DTD still refuses.
        damaged_dtd = (
            b'<!DOCTYPE html [<!ENTITY e "' + b'x' * 4097
            + b'">]><html xmlns="http://www.w3.org/1999/xhtml">'
            + b'<body><p title="&e;">Hi</p><!-- \xff --></body></html>'
        )
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
            alignment.strip_hidden_xml(damaged_dtd)

    def test_attributes_in_entity_markup_count_toward_the_output_limit(self):
        # 100 attributes per reference. The padding allows the byte growth,
        # so the 16,384 attribute limit decides which document can pass.
        declaration = '<!ENTITY e "' + "<g a=''/>" * 100 + '">'
        for count in (163, 164):
            doc = _page(declaration, 'x' * 74000 + '&e;' * count)
            if count == 163:
                root = safety._parse_safe_epub_xml(doc.encode())
                self.assertEqual(16300, sum(len(node.attrib) for node in root))
            else:
                with self.assertRaisesRegex(safety.UnsafeXmlEntityError, 'count'):
                    safety._validate_xml_entities(doc)

    def test_html_keeps_overlong_references_literal(self):
        for token in ('9' * 4500, 'X' + 'A' * 640, 'x' + 'f' * 4500, '0' * 640 + '65'):
            for end in (';', ''):
                ref = '&#' + token + end
                doc = f'<p title="{ref}">{ref} &#65;&#x42;&amp;</p><i hidden>Secret</i>'
                with self.subTest(token=token[:4], end=end), patch.object(html, 'int', wraps=int, create=True) as convert:
                    flow = alignment.HtmlFlowParser.read_chapter(doc, omit_hidden=True)
                    self.assertEqual(f'<p title="{ref}">{ref} AB&</p>', html.unescape(''.join(flow.parts)))
                    self.assertTrue(all(len(call.args[0]) < 640 for call in convert.call_args_list))
        flow = alignment.HtmlFlowParser.read_chapter('<p>&#' + '0' * 637 + '65;</p>', omit_hidden=True)
        self.assertEqual('<p>A</p>', ''.join(flow.parts))
        if alignment.EPUB_AVAILABLE:
            for ref in ('&#' + '9' * 4500 + ';', '&#' + '9' * 4500, '&#' + '0' * 4500 + '65;'):
                soup = html_flow._parse_html_soup(f'<p title="{ref}">A {ref} &#66;.</p>')
                self.assertEqual(f'A {ref} B.', soup.p.get_text())
                self.assertEqual(ref, soup.p['title'])

    def test_names_that_damage_makes_equal_share_one_limit(self):
        # The raw names differ, so the check of the source bytes accepts both
        # pages. The decode marks both bad bytes alike, so the names become one.
        for count, reason in ((64, 'not valid utf-8'), (65, 'revisits too many attributes')):
            declarations = ''.join(
                f'<!ATTLIST g{byte} ' + ' '.join(f'{letter}{i} CDATA #IMPLIED' for i in range(count)) + '>'
                for byte, letter in (('\udcfe', 'a'), ('\udcff', 'b')))
            raw = _page(declarations, '<g\udcfe/><g\udcff/>').encode('utf-8', 'surrogateescape')
            decode.check_epub_xml_dtd(raw)
            # Without EbookLib, only the damage check itself reads the marked DTD.
            for available in (cleanup.EPUB_AVAILABLE, False):
                with self.subTest(count=count, available=available), patch.object(cleanup, 'EPUB_AVAILABLE', available):
                    with self.assertRaisesRegex(alignment.EpubMarkupRefusal, reason):
                        alignment.decode_epub_markup(raw)

    def test_damage_does_not_change_the_check_of_a_partial_read(self):
        # The first read of a stream can stop before a declaration ends.
        for damage in (b'y', b'\xff'):
            cut = b'<!DOCTYPE svg [<!--' + damage + b'--><!ENTITY e "' + b'x' * 4097 + b'"'
            with self.subTest(damage=damage):
                decode.check_epub_xml_dtd(cut, partial=True)
                for raw, partial in ((cut, False), (cut + b'>', True)):
                    with self.assertRaisesRegex(decode.EpubDtdRefusal, 'values exceed'):
                        decode.check_epub_xml_dtd(raw, partial=partial)

    def test_utf16_damage_after_the_body_cannot_hide_declarations(self):
        for codec in ('utf-16-le', 'utf-16-be'):
            for bad in ('\x0b', '\0', '<!--\ud800-->', '<!--\udfff-->'):
                for odd in (b'', b'x'):
                    for declaration in ('<!ENTITY e "' + 'x' * 4097 + '">',
                                        '<!ATTLIST g t CDATA "' + 'x' * 1000 + '">'):
                        page = ' \r\n\t' + _page(declaration, '<g/>' * 10) + bad
                        raw = page.encode(codec, 'surrogatepass') + odd
                        with self.subTest(codec=codec, bad=bad, odd=odd, declaration=declaration[:12]):
                            with self.assertRaisesRegex(safety.UnsafeXmlEntityError, 'example.svg'):
                                safety._validate_raw_xml_entities(raw, 'example.svg')
                            with self.assertRaises(safety.UnsafeXmlEntityError):
                                markup._svg_has_text(io.BytesIO(raw))

    def test_svg_native_limits_allow_the_stream_burst(self):
        parser = Mock()
        safety._tighten_expat_amplification(parser)
        parser.SetBillionLaughsAttackProtectionMaximumAmplification.assert_called_once_with(4.0)
        parser.SetBillionLaughsAttackProtectionActivationThreshold.assert_called_once_with(256 * 1024)
        safety._tighten_expat_amplification(object())  # Older Python builds.

    def test_shared_declaration_limits_and_nested_diagnostic(self):
        entities = ''.join(f'<!ENTITY e{i} "">' for i in range(256))
        for decl in ('<!ENTITY e SYSTEM "unused">', '<!ENTITY % p "<!ENTITY e>">',
                     entities + '<!ENTITY another "">', '<!ENTITY e "' + 'é' * 2048 + 'x">'):
            doc = _page(decl, '<g/>')
            with self.subTest(decl=decl[:24]):
                with self.assertRaises(decode.EpubDtdRefusal):
                    decode.check_epub_xml_dtd(doc)
                with self.assertRaises(safety.UnsafeXmlEntityError):
                    safety._validate_raw_xml_entities(doc.encode())
        for decl in (entities, '<!ENTITY % p "INCLUDE">', '<!ENTITY e "' + 'é' * 2048 + '">'):
            safety._validate_xml_entities(_page(decl, '<g/>'))
        nested = _page('<!ENTITY e "a"><!ENTITY f "&e;">', '&f;')
        with self.assertRaisesRegex(safety.UnsafeXmlEntityError, r'^Nested XML entity references are disallowed\.$'):
            safety._validate_xml_entities(nested)
        late = '<!--' + ' ' * 66000 + '-->' + nested
        with self.assertRaisesRegex(safety.UnsafeXmlEntityError, 'Nested XML entity references are disallowed: page'):
            markup._svg_has_text(io.BytesIO(late.encode()), resource='page')

    def test_growth_boundary_in_each_reader(self):
        declaration = '<!ENTITY e "' + 'v' * 1003 + '">'
        for codec in ('utf-8', 'utf-8-sig', 'utf-16-le', 'utf-16-be', 'iso-8859-1', 'windows-1252'):
            label = 'UTF-16' if codec.startswith('utf-16') else codec.removesuffix('-sig')
            head = f'<?xml version="1.0" encoding="{label}"?>'
            for count in (65, 66):
                doc = head + _page(declaration, '<text>' + '&e;' * count + 'Café' + 'x' * 20000 + '</text>')
                raw = doc.encode(codec)
                with self.subTest(codec=codec, count=count):
                    if count == 65:
                        decode.check_epub_xml_dtd(raw)
                        safety._validate_xml_entities(doc)
                        self.assertEqual('v' * 65195 + 'Café' + 'x' * 20000,
                                         safety._parse_safe_epub_xml(raw).findtext('text'))
                        self.assertTrue(markup._svg_has_text(io.BytesIO(raw)))
                    else:
                        with self.assertRaises(alignment.EpubMarkupRefusal):
                            decode.check_epub_xml_dtd(raw)
                        with self.assertRaises(safety.UnsafeXmlEntityError):
                            safety._validate_xml_entities(doc)
                        with self.assertRaises(safety.UnsafeXmlEntityError):
                            markup._svg_has_text(io.BytesIO(raw))

    def test_late_svg_bursts_use_only_intervening_source_bytes(self):
        pad = '<!--' + ' ' * 66000 + '-->'
        declaration = '<!ENTITY e "' + 'x' * 1003 + '">'
        # Each reference adds 1,000 bytes. Spaces cannot pay down a burst.
        for gap in (' ' * 500, 'v' * 500):
            body = '<text>' + ('&e;' + gap) * 70 + '</text>'
            raw = (pad + _page(declaration, body)).encode()
            safety._validate_raw_xml_entities(raw)
            if gap.isspace():
                with self.assertRaises(safety.UnsafeXmlEntityError):
                    markup._svg_has_text(io.BytesIO(raw))
            else:
                self.assertTrue(markup._svg_has_text(io.BytesIO(raw)))

    def test_implied_declarations_are_bounded_on_reuse_and_across_names(self):
        # A late subset and a late second match exercise the streaming checks too.
        pad = '<!--' + ' ' * 66000 + '-->'
        for kind in ('#IMPLIED', '#REQUIRED'):
            for count, elements, accepted in (
                (4096, 1, True), (4097, 0, False), (1, 2, True), (128, 2, True), (129, 2, False),
                (128, 8192, True), (128, 8193, False),
            ):
                decl = _implied('g', count, kind)
                body = '<g/>' * elements
                if elements >= 8192:
                    decl += _implied('p', count, kind)
                    body = '<g/>' * (elements - 1) + '<p/>'
                page = _page(decl, body)
                with self.subTest(kind=kind, count=count, elements=elements):
                    for doc in (page, pad + page, page.replace('<svg>', '<svg>' + pad)):
                        if accepted:
                            decode.check_epub_xml_dtd(doc)
                            self.assertFalse(markup._svg_has_text(io.BytesIO(doc.encode())))
                        else:
                            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
                                decode.check_epub_xml_dtd(doc)
                            with self.assertRaisesRegex(safety.UnsafeXmlEntityError, 'attributes'):
                                markup._svg_has_text(io.BytesIO(doc.encode()))

    def test_meta_charset_normalization_bounds_overlong_numeric_and_named_references(self):
        seen_unescape_args = []
        real_unescape = safety.unescape

        def recording_unescape(value):
            seen_unescape_args.append(value)
            return real_unescape(value)

        previous_limit = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(640)
        try:
            with patch.object(safety, 'unescape', side_effect=recording_unescape):
                # Exact issue #4551 reproduction (4,500 leading zeroes) and variants.
                zeros = '0' * 4500
                arabic_digits = '\u0661' * 4500
                self.assertEqual('<meta charset="utf-8"/>',
                                 safety._normalize_meta_charset_to_utf8(f'<meta charset="&#{zeros}65;"/>'))
                self.assertEqual('<meta charset="utf-8"/>',
                                 safety._normalize_meta_charset_to_utf8(f'<meta charset="&#{zeros}117;tf-16"/>'))
                self.assertEqual('<meta charset="utf-8"/>',
                                 safety._normalize_meta_charset_to_utf8(f'<meta charset="&#X{zeros}75;tf-16"/>'))

                # Leading-zero UTF-8 references still decode to 'utf-8' and stay untouched.
                utf8_dec = f'<meta charset="&#{zeros}117;tf-8"/>'
                utf8_hex = f'<meta charset="&#x{zeros}75;tf-8"/>'
                self.assertEqual(utf8_dec, safety._normalize_meta_charset_to_utf8(utf8_dec))
                self.assertEqual(utf8_hex, safety._normalize_meta_charset_to_utf8(utf8_hex))

                # Overflow, all-zeros, malformed suffixes, Unicode digits, and overlong named entities.
                for bad_ref in (
                    f'&#{"9" * 4500};',
                    f'&#x{"f" * 4500};',
                    f'&#{zeros};',
                    f'&#x{zeros};',
                    f'&#{zeros}65_foo;',
                    f'&#x{zeros}41g;',
                    f'&#{arabic_digits};',
                    f'&{"a" * 4500};',
                ):
                    with self.subTest(bad_ref=bad_ref[:16]):
                        self.assertEqual('\ufffd', safety._get_markup_char(bad_ref))
                        self.assertEqual('<meta charset="utf-8"/>',
                                         safety._normalize_meta_charset_to_utf8(f'<meta charset="{bad_ref}"/>'))

                # Leading-zero references in http-equiv, content, xmlns, and retained UTF-16 XHTML.
                equiv = (
                    f'<html xmlns="&#{zeros}104;ttp://www.w3.org/1999/xhtml">'
                    f'<meta http-equiv="&#{zeros}99;ontent-Type" '
                    f'content="text/html; &#{zeros}99;harset=&#{zeros}117;tf-16"/></html>'
                )
                expected_equiv = (
                    f'<html xmlns="&#{zeros}104;ttp://www.w3.org/1999/xhtml">'
                    f'<meta http-equiv="&#{zeros}99;ontent-Type" '
                    f'content="text/html; &#{zeros}99;harset=utf-8"/></html>'
                )
                self.assertEqual(expected_equiv, safety._normalize_meta_charset_to_utf8(equiv))

                retained_src = (
                    '<?xml version="1.0" encoding="utf-16"?>'
                    f'<html xmlns="http://www.w3.org/1999/xhtml"><head>'
                    f'<meta charset="&#{zeros}65;"/></head><body/></html>'
                ).encode('utf-16')
                retained_out = safety._normalize_retained_xhtml(retained_src, 'OEBPS/nav.xhtml')
                self.assertIn(b'encoding="utf-8"', retained_out)
                self.assertIn(b'<meta charset="utf-8"/>', retained_out)

                # Exact scalar, Windows-1252 C1, and longest HTML5 named entity boundaries.
                for ref, expected in (
                    ('&#0;', '\ufffd'),
                    ('&#x0;', '\ufffd'),
                    ('&#128;', '\u20ac'),
                    ('&#x80;', '\u20ac'),
                    ('&#1114109;', '\U0010fffd'),
                    ('&#1114111;', '\ufffd'),
                    ('&#1114112;', '\ufffd'),
                    ('&#9999999;', '\ufffd'),
                    ('&#10000000;', '\ufffd'),
                    ('&#x10fffd;', '\U0010fffd'),
                    ('&#x10ffff;', '\ufffd'),
                    ('&#x110000;', '\ufffd'),
                    ('&#x1000000;', '\ufffd'),
                    ('&quot;', '"'),
                    ('&CounterClockwiseContourIntegral;', '\u2233'),
                    ('&' + 'a' * 33 + ';', '\ufffd'),
                ):
                    with self.subTest(ref=ref):
                        self.assertEqual(expected, safety._get_markup_char(ref))
        finally:
            sys.set_int_max_str_digits(previous_limit)

        self.assertTrue(seen_unescape_args)
        for arg in seen_unescape_args:
            self.assertLessEqual(len(arg), 33, arg)
            if arg.startswith(('&#x', '&#X')):
                self.assertLessEqual(len(arg) - 4, 6, arg)
            elif arg.startswith('&#'):
                self.assertLessEqual(len(arg) - 3, 7, arg)

    @staticmethod
    def _make_chapter_epub(body, media_type='application/xhtml+xml'):
        xhtml = 'http://www.w3.org/1999/xhtml'
        page = f'<html xmlns="{xhtml}"><head><title>T</title></head><body>{body}</body></html>'
        opf = (
            '<?xml version="1.0" encoding="utf-8"?><package xmlns="http://www.idpf.org/2007/opf" '
            'version="3.0" unique-identifier="uid"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:identifier id="uid">urn:test:limits</dc:identifier><dc:title>Synthetic</dc:title>'
            '<dc:language>en</dc:language></metadata><manifest>'
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            f'<item id="c1" href="ch1.xhtml" media-type="{media_type}"/></manifest>'
            '<spine><itemref idref="c1"/></spine></package>'
        )
        nav = (
            f'<html xmlns="{xhtml}" xmlns:epub="http://www.idpf.org/2007/ops"><head><title>Nav</title>'
            '</head><body><nav epub:type="toc"><ol></ol></nav></body></html>'
        )
        container = (
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile '
            'full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>'
        )
        out = io.BytesIO()
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('mimetype', 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
            archive.writestr('META-INF/container.xml', container)
            archive.writestr('OEBPS/content.opf', opf)
            archive.writestr('OEBPS/nav.xhtml', nav)
            archive.writestr('OEBPS/ch1.xhtml', page)
        return out.getvalue()

    def test_xhtml_textarea_keeps_overlong_reference_literal_and_decodes_once(self):
        # #4564: XHTML <textarea> must not double-unescape or raise Python's
        # 4300-digit integer string conversion ValueError.
        for ref in ('&#' + '0' * 4299 + '65;', '&#x' + '0' * 4299 + '41;'):
            for media in ('application/xhtml+xml', 'text/html'):
                raw = self._make_chapter_epub(f'<textarea>Seen {ref} one.</textarea><p>Two.</p>', media)
                with self.subTest(ref=ref[:8], media=media):
                    text = extract_epub_text('t.epub', archive_bytes=raw)
                    self.assertIn(ref, text)
                    self.assertTrue(text.endswith('one.\n\nTwo.'))
        short_raw = self._make_chapter_epub('<textarea>T &amp;lt;b&amp;gt; end.</textarea><p>Two.</p>')
        self.assertEqual('T &lt;b&gt; end.\n\nTwo.', extract_epub_text('t.epub', archive_bytes=short_raw))
        if alignment.EPUB_AVAILABLE:
            self.assertEqual('T &lt;b&gt; end. Two.', ' '.join(alignment.load_epub(io.BytesIO(short_raw)).split()))
        # Chunked feeds splitting an overlong reference inside closed or
        # unclosed text/html <textarea> also stay bounded.
        long_ref = '&#' + '0' * 4299 + '65;'
        for suffix in (' one.</textarea>', ' unclosed'):
            extractor = text_import._HTMLTextExtractor(html_rcdata=True)
            extractor.feed('<p>A</p><textarea>Seen &#')
            extractor.feed('0' * 4299 + '65;' + suffix)
            extracted = extractor.get_text()
            self.assertIn(long_ref, extracted)
            self.assertIn(suffix.replace('</textarea>', ''), extracted)
        # Simulated pre-3.10.18 HTMLParser lacking _escapable still decodes
        # text/html <textarea> once.
        extractor = text_import._HTMLTextExtractor(html_rcdata=True)
        extractor.cdata_elem = 'textarea'
        if hasattr(extractor, '_escapable'):
            delattr(extractor, '_escapable')
        extractor.on_text('T &amp;lt;b&amp;gt; ' + long_ref)
        self.assertIn('T &lt;b&gt; ' + long_ref, extractor.get_text())

    def test_html_tag_count_and_nesting_depth_limits(self):
        # #4552: bound tag count and nesting depth on the EPUB text/html path
        # without falsely rejecting unclosed sibling paragraphs.
        with patch.object(html_flow, 'MAX_HTML_TAGS', 64), patch.object(html_flow, 'MAX_HTML_DEPTH', 16):
            # Exact boundary passes; boundary + 1 refuses cleanly.
            at_tags = '<p/>' * 64
            html_flow.HtmlFlowParser.read_chapter(at_tags, omit_hidden=True)
            html_flow.check_epub_html_limits(at_tags)
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'tag count limit'):
                html_flow.HtmlFlowParser.read_chapter('<p/>' * 65, omit_hidden=True)
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'tag count limit'):
                html_flow.check_epub_html_limits('<p/>' * 65)
            html_flow.check_epub_html_limits('</p>' * 64)
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'tag count limit'):
                html_flow.check_epub_html_limits('</p>' * 65)
            at_depth = '<div>' * 16 + 'ok' + '</div>' * 16
            html_flow.HtmlFlowParser.read_chapter(at_depth, omit_hidden=True)
            html_flow.check_epub_html_limits(at_depth)
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'nesting depth limit'):
                html_flow.HtmlFlowParser.read_chapter('<div>' * 17 + 'x' + '</div>' * 17, omit_hidden=True)
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'nesting depth limit'):
                html_flow.check_epub_html_limits('<div>' * 17 + 'x' + '</div>' * 17)
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'nesting depth limit'):
                html_flow.HtmlFlowParser.read_chapter('<template>' * 17 + 'x', omit_hidden=True)
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'tag count limit'):
                html_flow.HtmlFlowParser.read_chapter('<template>' + '<p/>' * 64 + '</template>', omit_hidden=True)
            if alignment.EPUB_AVAILABLE:
                html_flow._parse_html_soup(at_depth)
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'nesting depth limit'):
                    html_flow._parse_html_soup('<div>' * 17 + 'x' + '</div>' * 17)
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'tag count limit'):
                    html_flow._parse_html_soup('<p/>' * 65)
            # Unclosed sibling <p> tags stay at depth 1 (not nesting depth 25).
            sibling_p = '<p>w\n' * 25
            html_flow.check_epub_html_limits(sibling_p)
            if alignment.EPUB_AVAILABLE:
                self.assertIn('w', html_flow._parse_html_soup(sibling_p).get_text())
            # The limits are for text/html. No reader applies them to XHTML.
            raw = self._make_chapter_epub('<p>w</p>' * 65)
            self.assertEqual(65, extract_epub_text('t.epub', archive_bytes=raw).count('w'))
            self.assertEqual(65, epub_readaloud.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')[2].count('w'))
            if alignment.EPUB_AVAILABLE:
                self.assertEqual(65, alignment.load_epub(io.BytesIO(raw)).count('w'))
        # Full-scale 300k <p/> and 5k nested <div> text/html chapters refuse
        # cleanly across extraction, load_epub, and read-aloud segmentation,
        # and fuzz classifiers accept only genuine limit sites.
        for label, body, pattern in (
            ('300k <p/>', '<p/>' * 300_000 + '<p>End.</p>', 'tag count limit'),
            ('300k </p>', '</p>' * 300_000 + '<p>End.</p>', 'tag count limit'),
            ('5k <div>', '<div>' * 5_000 + 'End.' + '</div>' * 5_000, 'nesting depth limit'),
        ):
            raw = self._make_chapter_epub(body, 'text/html')
            with self.subTest(case=label):
                with patch('epub_html5.Html5Reader.get_chapter', side_effect=AssertionError('helper called')):
                    try:
                        extract_epub_text('t.epub', archive_bytes=raw)
                    except ValueError as err:
                        self.assertRegex(str(err), pattern)
                        self.assertTrue(_common.is_expected_epub_extract_value_error(err))
                    else:
                        self.fail(f'extract_epub_text accepted {label}')
                    if alignment.EPUB_AVAILABLE:
                        try:
                            alignment.load_epub(io.BytesIO(raw))
                        except alignment.EpubMarkupRefusal as err:
                            self.assertRegex(str(err), pattern)
                            self.assertTrue(_common.is_expected_load_epub_value_error(err))
                        else:
                            self.fail(f'load_epub accepted {label}')
                with patch('norn_epub_structure._parse_safe_epub_xhtml_chapter',
                           side_effect=AssertionError('xml parser called')), \
                        self.assertRaisesRegex(alignment.EpubMarkupRefusal, pattern):
                    epub_readaloud.get_xhtml_segments(raw, 'OEBPS/ch1.xhtml')
        for msg in ('EPUB HTML chapter exceeds tag count limit',
                    'EPUB HTML chapter exceeds nesting depth limit'):
            try:
                raise alignment.EpubMarkupRefusal(msg)
            except ValueError as wrong_site:
                self.assertFalse(_common.is_expected_load_epub_value_error(wrong_site))
                self.assertFalse(_common.is_expected_epub_extract_value_error(wrong_site))

    def test_malformed_decimal_charref_with_hex_tail_does_not_narrate_markup(self):
        # #4565: Python 3.14 html.parser (and Python 3.10 without a later ';')
        # must not stall on &#1a; and dump subsequent HTML tags as spoken text.
        if not alignment.EPUB_AVAILABLE:
            return
        stalled = '<p>Seen &#1a; one.</p><p hidden="">Secret.</p><p>Seen two.</p>'
        raw = self._make_chapter_epub(stalled, 'application/xhtml+xml; charset=utf-8')
        loaded = ' '.join(alignment.load_epub(io.BytesIO(raw)).split())
        self.assertIn('Secret.', loaded)
        self.assertIn('Seen two.', loaded)
        for tag in ('<p', '</p>', 'hidden=', '</body>', '</html>'):
            self.assertNotIn(tag, loaded)
        for sample in (
            '<p>Seen &#1A; &#12f &#99999999abc; one.</p><p>Two.</p>',
            '<p>Seen &#12f one.</p><p>Two.</p>',
            '<p>Seen &#%s65a; one.</p><p>Two.</p>' % ('0' * 4299),
            '<textarea>&#1a; one.</textarea><p>Two.</p>',
            '<p>Seen &# one &#zz.</p><p>Two.</p>',
        ):
            with self.subTest(sample=sample[:36]):
                text = ' '.join(html_flow._parse_html_soup(sample).get_text().split())
                self.assertIn('Two.', text)
                self.assertNotIn('</p>', text)
                self.assertNotIn('<p>', text)
        # Many such references cost one tokenizer pass, not one pass each.
        for unit in ('&#1a;', '&#x;', '&# '):
            with self.subTest(unit=unit), patch.object(
                    HTMLParser, 'goahead', autospec=True, side_effect=HTMLParser.goahead) as goahead:
                html_flow._parse_html_soup(f'<p>{unit * 500}</p><p>Two.</p>')
                self.assertLessEqual(goahead.call_count, 3)
        # The tokenizer also reads each character a bounded number of times when
        # <textarea>, a literal '<' or a quoted end tag holds the references.
        for before, unit, after in (
            ('<textarea>', 'word &#1a; ', '</textarea>'),
            ('<p>', '<&#1a;', '</p>'),
            ('<script></script x="', '</script >&#1a;', '"></script>'),
        ):
            sample = f'{before}{unit * 500}{after}<p>Two.</p>'
            scanned = []

            def goahead(parser, end, _scanned=scanned, _goahead=HTMLParser.goahead):
                _scanned.append(len(parser.rawdata))
                _goahead(parser, end)

            with self.subTest(unit=unit), patch.object(HTMLParser, 'goahead', goahead):
                self.assertIn('Two.', html_flow._parse_html_soup(sample).get_text())
                self.assertLess(sum(scanned), 8 * len(sample))
        # Before 3.10.19, CPython ends an end tag at its first '>'. Before
        # 3.10.20 it reads <xmp> as markup. Pin those readings too (#4606).
        end_tag_rest = '' if hasattr(HTMLParser, 'RCDATA_CONTENT_ELEMENTS') else '">'
        xmp_is_text = 'xmp' in HTMLParser.CDATA_CONTENT_ELEMENTS
        # Text stays in order, and a comment without its end stays silent.
        for sample, expected in (
            ('<textarea>Seen &# one &#1a; two.</textarea><p>Two.</p>', 'Seen &# one \x01a; two.Two.'),
            ('<textarea>One.</textarea title="&#1a; >"><p>Two &#1a;.</p>', f'One.{end_tag_rest}Two \x01a;.'),
            ('<p>One.</p><!-- secret &#1a; note <p>Two.</p>', 'One.'),
            ('<p>One.</p><!-- secret &# note <p>Two.</p>', 'One.'),
            ('<xmp>&amp&#x;</xmp><p>Two.</p>', '&amp&#x;Two.' if xmp_is_text else '&&#x;Two.'),
        ):
            with self.subTest(sample=sample):
                self.assertEqual(expected, html_flow._parse_html_soup(sample).get_text())
        # Comments, attributes, and raw-text elements (<xmp>, <script>) must
        # keep literal text untouched, while preceding and chunk-split
        # references still decode normally.
        self.assertEqual('After.', html_flow._parse_html_soup('<!-- &#1a; --><p>After.</p>').get_text())
        self.assertEqual("<!-- &#1a; &# -->", str(html_flow._parse_html_soup('<!-- &#1a; &# -->')))
        self.assertEqual('', html_flow._parse_html_soup('<script>&#1a; <p>hidden</p>').get_text().strip())
        self.assertEqual("<script>x = '&#1a; &# ';</script>",
                         str(html_flow._parse_html_soup("<script>x = '&#1a; &# ';</script>")))
        for xmp_body, expected in (
            ('<xmp>Seen &# one.</xmp><p>Two.</p>', 'Seen &# one. Two.'),
            ('<xmp>Seen &#1a; one.</xmp><p>Two.</p>', f"Seen {'&#1a;' if xmp_is_text else chr(1) + 'a;'} one. Two."),
        ):
            raw_xmp = self._make_chapter_epub(xmp_body, 'application/xhtml+xml; charset=utf-8')
            self.assertEqual(expected, ' '.join(alignment.load_epub(io.BytesIO(raw_xmp)).split()))
        attr_soup = html_flow._parse_html_soup('<p title="a > b &#1a; &# ">&#1a;</p><p>Two.</p>')
        self.assertEqual('a > b a; &# ', attr_soup.p['title'])
        self.assertEqual('\x01a;Two.', attr_soup.get_text())
        self.assertEqual('A\x01a;', html_flow._parse_html_soup('<p>&#65&#1a;</p>').get_text())
        self.assertEqual('&\x01a;', html_flow._parse_html_soup('<p>&amp&#1a;</p>').get_text())

        class _ChunkRecorder(html_flow.Html5CommentMixin, HTMLParser):
            def __init__(self):
                super().__init__(convert_charrefs=False)
                self.parts = []

            def handle_data(self, data):
                self.parts.append(data)

            def handle_charref(self, name):
                code = int(name[1:], 16) if name[:1] in 'xX' else int(name)
                self.parts.append(chr(code))

        for chunks, expected in (
            (('<p>&#', '65;</p>'), 'A'),
            (('<p>&#x', '41;</p>'), 'A'),
            (('<p>&#1', 'a;</p><p>Two.</p>'), '\x01a;Two.'),
        ):
            recorder = _ChunkRecorder()
            for chunk in chunks:
                recorder.feed(chunk)
            recorder.close()
            self.assertEqual(expected, ''.join(recorder.parts))
