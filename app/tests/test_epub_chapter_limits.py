"""Chapter, XML and streaming SVG boundaries (#4503, #4510, #4515)."""
import html
import io
import sys
import unittest
from unittest.mock import Mock, patch

import alexandria_alignment as alignment
import nanahoshi_epub_html_flow as html_flow
import nanahoshi_epub_markup_cleanup as cleanup
import nanahoshi_epub_text_decode as decode
import norn_epub_xml_safety as safety
import norn_readaloud_markup as markup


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
