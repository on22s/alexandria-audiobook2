"""Plain OPDS attribute limits must hold before Expat builds a tag (#4539)."""
import codecs
import sys
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch
from xml.parsers import expat

from hypothesis import example, given, strategies as st

import calibre_opds as opds
import xml_namespace_limits as limits
from tests import hypothesis_profile


URL = 'https://example.org/catalog'
WIDE = ''.join(f' a{i}=""' for i in range(opds.MAX_FEED_PLAIN_ATTRS_PER_TAG + 1))


def declare(encoding: str, body: str) -> bytes:
    return f'<?xml version="1.0" encoding="{encoding}"?>{body}'.encode('ascii')


class OpdsAttributeScanTests(unittest.TestCase):
    def assert_refused_before_expat(self, raw, message='plain attribute'):
        with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')), \
                patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
            with self.assertRaisesRegex(opds.OpdsError, message):
                opds.parse_feed(raw, URL)

    def test_declared_codec_cannot_hide_a_wide_tag(self):
        # Expat reads these escapes as text. Decoding them opens a fake comment.
        for encoding, escape in (('unicode_escape', r'\x3c!--'),
                                 ('raw_unicode_escape', r'\u003c!--')):
            with self.subTest(encoding=encoding):
                self.assert_refused_before_expat(
                    declare(encoding, f'<feed><t>{escape}</t><w{WIDE}/></feed>'))

    def test_scan_never_runs_a_codec_named_by_the_feed(self):
        # Enough equals signs to exercise the scanner even with its fast path.
        feed = f'<feed><!--{WIDE}--><title>x</title></feed>'
        for encoding in ('rot13', 'zlib', 'bz2', 'quopri', 'base64', 'x-nope'):
            with self.subTest(encoding=encoding):
                with self.assertRaisesRegex(opds.OpdsError, 'invalid OPDS XML'):
                    opds.parse_feed(declare(encoding, feed), URL)
        with patch.object(codecs, 'getincrementaldecoder', side_effect=AssertionError('ran codec')):
            with self.assertRaisesRegex(opds.OpdsError, 'invalid OPDS XML'):
                opds.parse_feed(declare('punycode', feed), URL)
            for encoding in ('utf-8', 'windows-1252', 'koi8-r'):
                with self.subTest(encoding=encoding):
                    self.assertEqual('x', opds.parse_feed(declare(encoding, feed), URL).title)

    def test_invalid_bytes_do_not_discard_a_wide_tag(self):
        for encoding, bom in (('utf-16-le', b'\xff\xfe'), ('utf-16-be', b'\xfe\xff')):
            for prefix in (bom, b''):
                for body in (f'<!-- \ud800 --><feed{WIDE}/>',
                             f'<!-- \ud800{"x" * 33_000} --><feed{WIDE}/>',
                             f'<feed{WIDE}/>\ud800'):
                    with self.subTest(encoding=encoding, bom=prefix, start=body[:12]):
                        self.assert_refused_before_expat(prefix + body.encode(encoding, 'surrogatepass'))
        self.assert_refused_before_expat(declare('cp1252', f'<feed{WIDE}/>') + b'\x81')

    def test_utf16_comment_terminator_after_a_lone_surrogate(self):
        # Older Expat consumes the next character with the high surrogate.
        # It can miss the first comment terminator and see a tag inside CDATA.
        for encoding in ('utf-16-le', 'utf-16-be'):
            with self.subTest(encoding=encoding):
                body = f'<feed><!-- \ud800--><![CDATA[ --><w{WIDE}/></feed>'
                self.assert_refused_before_expat(body.encode(encoding, 'surrogatepass'), 'invalid OPDS XML')
                valid = f'<feed><!-- \ufffd--><![CDATA[ --><w{WIDE}/>]]></feed>'
                self.assertEqual(URL, opds.parse_feed(valid.encode(encoding), URL).feed_url)

    def test_utf16_declaration_cannot_move_a_wide_tag_to_a_single_byte_codec(self):
        # Expat leaves UTF-16 after such a declaration and reads the rest as single bytes.
        atom = '<feed xmlns="http://www.w3.org/2005/Atom">'
        wide = f'{atom}<title>x</title><w{WIDE}/></feed>'.encode('ascii')
        small = f'{atom}<!--{WIDE}--><title>x</title></feed>'.encode('ascii')
        declarations = [f'<?xml version="1.0" encoding="{name}"?>'
                        for name in ('latin1', 'cp1252', 'koi8-r', 'utf8', 'raw_unicode_escape')]
        declarations += ["<?xml version='1.0'\tencoding = 'LATIN1' standalone='yes' ?>",
                         f'<?xml version="1.0"{" " * 70_000}encoding="latin1"?>']
        for encoding, bom in (('utf-16-le', b'\xff\xfe'), ('utf-16-be', b'\xfe\xff')):
            for prefix in (bom, b''):
                for declaration in declarations:
                    with self.subTest(encoding=encoding, bom=prefix, declaration=declaration[:48]):
                        head = prefix + declaration.encode(encoding)
                        self.assert_refused_before_expat(head + wide)
                        self.assertEqual('x', opds.parse_feed(head + small, URL).title)

    def test_utf16_feed_that_expat_keeps_in_utf16_is_still_scanned_as_utf16(self):
        body = f'<feed xmlns="http://www.w3.org/2005/Atom"><w{WIDE}/></feed>'
        for opening in ('<?xml version="1.0" encoding="UTF-16"?>',
                        '<?xml version="1.0" encoding="utf-16"?>',
                        '<?xml version="1.0"?>',
                        '<?xml-stylesheet href="a.xsl" encoding="latin1"?>',
                        '<?xmlfoo encoding="latin1"?>',
                        '\n'):
            for encoding, bom in (('utf-16-le', b'\xff\xfe'), ('utf-16-be', b'\xfe\xff')):
                for prefix in (bom, b''):
                    with self.subTest(opening=opening, encoding=encoding, bom=prefix):
                        self.assert_refused_before_expat(prefix + (opening + body).encode(encoding))

    def test_odd_aligned_closer_does_not_end_a_utf16_declaration(self):
        # Next to a zero byte, U+3F00 U+3E00 holds the bytes of '?>' at an odd offset.
        declaration = '<?xml version="1.0" \u0100\u3f00\u3e00\u0100 encoding="latin1"?>'
        body = f'<feed><w{WIDE}/></feed>'.encode('ascii')
        for encoding, bom in (('utf-16-le', b'\xff\xfe'), ('utf-16-be', b'\xfe\xff')):
            closer = '?>'.encode(encoding)
            for prefix in (bom, b''):
                with self.subTest(encoding=encoding, bom=prefix):
                    head = prefix + declaration.encode(encoding)
                    self.assertEqual(1, head.find(closer) % 2)
                    self.assertEqual(len(head), limits._find_single_byte_tail(head + body, encoding, len(prefix)))
                    self.assert_refused_before_expat(head + body)
                    unclosed = head.removesuffix(closer) + body
                    self.assertIsNone(limits._find_single_byte_tail(unclosed, encoding, len(prefix)))

    def test_utf16_feed_without_a_declaration_is_not_decoded_to_look_for_one(self):
        for encoding in ('utf-16-le', 'utf-16-be'):
            with self.subTest(encoding=encoding), patch.object(limits, '_XML_DECL_RE', None):
                feed = '<feed><?pi x?></feed>'.encode(encoding)
                self.assertIsNone(limits._find_single_byte_tail(feed, encoding, 0))

    def test_delimiters_split_at_64_kib(self):
        for opener, closer in (('<!--', '-->'), ('<![CDATA[', ']]>'), ('<?pi ', '?>')):
            for split in range(1, len(opener)):
                with self.subTest(opener=opener, split=split):
                    pad = 'x' * (65_536 - len('<feed>') - split)
                    start = f'<feed>{pad}{opener}'
                    benign = f'{start}<fake{WIDE}/>{closer}</feed>'
                    self.assertEqual(URL, opds.parse_feed(benign.encode(), URL).feed_url)
                    self.assert_refused_before_expat(f'{start}ok{closer}<e{WIDE}/></feed>'.encode())
            for split in range(1, len(closer)):
                with self.subTest(closer=closer, split=split):
                    start = f'<feed>{opener}'
                    pad = 'x' * (65_536 - len(start) - split)
                    self.assert_refused_before_expat(f'{start}{pad}{closer}<e{WIDE}/></feed>'.encode())

    def test_whitespace_around_equals(self):
        spaced = WIDE.replace('=', ' \t = \n ')
        self.assert_refused_before_expat(f'<feed{spaced}/>'.encode())

    def test_slash_after_attribute_whitespace_ends_the_tag(self):
        self.assert_refused_before_expat(f'<feed><w a="1" /><w{WIDE}/></feed>'.encode())
        # '/ >' is malformed. Expat stops there and never reads the wide tag.
        with self.assertRaisesRegex(opds.OpdsError, 'not well-formed'):
            opds.parse_feed(f'<feed><w a="1" / ><w{WIDE}/></feed>'.encode(), URL)

    def test_equals_count_skips_only_feeds_within_both_limits(self):
        for data, count in ((b'<feed><!----><?pi x?></feed>', 0),
                            ('<feed a="1"/>', 1), (b'<feed a="1"/>', 1)):
            with self.subTest(data=data), \
                    patch.object(limits, '_iter_xml_chunks', side_effect=AssertionError('scanned')):
                usage = limits.check_xml_names(data, max_plain_attrs_per_tag=count, max_plain_attrs=count)
                self.assertEqual(count, usage.plain_attrs)
        for per_tag, total in ((0, None), (None, 0), (0, 1), (1, 0)):
            for data in (b'<feed a="1"/>', '<feed a="1"/>'):
                with self.subTest(per_tag=per_tag, total=total, data=data), \
                        patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
                    with self.assertRaisesRegex(ValueError, 'plain attribute'):
                        limits.check_xml_names(data, max_plain_attrs_per_tag=per_tag, max_plain_attrs=total)

    @given(
        tag_plain_counts=st.lists(st.integers(0, 8), min_size=1, max_size=6),
        prefixed_count=st.integers(0, 4),
        include_xmlns_extra=st.booleans(),
        ws_before_eq=st.booleans(),
        ws_after_eq=st.booleans(),
        per_tag_limit=st.integers(0, 7),
        total_limit=st.integers(0, 20),
    )
    @example(
        tag_plain_counts=[65],
        prefixed_count=2,
        include_xmlns_extra=True,
        ws_before_eq=True,
        ws_after_eq=True,
        per_tag_limit=64,
        total_limit=40_000,
    )
    @example(
        tag_plain_counts=[4, 4, 4],
        prefixed_count=1,
        include_xmlns_extra=False,
        ws_before_eq=True,
        ws_after_eq=False,
        per_tag_limit=4,
        total_limit=10,
    )
    def test_plain_attribute_limit_matches_elementtree(
        self,
        tag_plain_counts,
        prefixed_count,
        include_xmlns_extra,
        ws_before_eq,
        ws_after_eq,
        per_tag_limit,
        total_limit,
    ):
        eq = (' ' if ws_before_eq else '') + '=' + (' ' if ws_after_eq else '')
        children = []
        for tag_idx, count in enumerate(tag_plain_counts):
            parts = ['xmlns:p="urn:p"', 'xml:lang="en"']
            parts.extend(f'p:k{j}{eq}"{j}"' for j in range(prefixed_count))
            if include_xmlns_extra:
                parts.append(f'xmlns_extra{eq}"1"')
            parts.extend(f'a{j}{eq}"{j}"' for j in range(count))
            children.append(f'<e{tag_idx} ' + ' '.join(parts) + '/>')
        raw = ('<feed xmlns="http://www.w3.org/2005/Atom">' + ''.join(children) + '</feed>').encode('utf-8')
        tree = ET.fromstring(raw)
        per_tag_actual = [
            sum(1 for key in node.attrib if not key.startswith('{'))
            for node in tree.iter()
        ]
        total_actual = sum(per_tag_actual)
        should_reject = max(per_tag_actual) > per_tag_limit or total_actual > total_limit
        if should_reject:
            with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
                with self.assertRaisesRegex(ValueError, 'plain attribute'):
                    limits.check_xml_names(
                        raw,
                        max_plain_attrs_per_tag=per_tag_limit,
                        max_plain_attrs=total_limit,
                    )
        else:
            usage = limits.check_xml_names(
                raw,
                max_plain_attrs_per_tag=per_tag_limit,
                max_plain_attrs=total_limit,
            )
            self.assertEqual(total_actual, usage.plain_attrs)

    @given(
        encoding=st.sampled_from(('utf-16-le', 'utf-16-be')),
        bom=st.booleans(),
        name=st.sampled_from(('latin1', 'cp1252', 'koi8-r', 'utf-16', 'UTF-16')),
        quote=st.sampled_from('"\''),
        space=st.text(' \t\r\n', min_size=1, max_size=4),
        count=st.integers(0, 8),
        limit=st.integers(0, 7),
    )
    @example(encoding='utf-16-le', bom=True, name='latin1', quote='"', space=' ', count=65, limit=64)
    def test_utf16_declaration_limit_matches_elementtree(
        self, encoding, bom, name, quote, space, count, limit,
    ):
        declaration = (f'<?xml{space}version="1.0"{space}encoding{space}={space}'
                       f'{quote}{name}{quote}{space}?>')
        body = '<feed' + ''.join(f' a{i}=""' for i in range(count)) + '/>'
        raw = (('\ufeff' if bom else '') + declaration).encode(encoding)
        raw += body.encode(encoding if name.lower() == 'utf-16' else 'ascii')
        self.assertEqual(count, len(ET.fromstring(raw).attrib))
        if count > limit:
            with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
                with self.assertRaisesRegex(ValueError, 'plain attribute'):
                    limits.check_xml_names(raw, max_plain_attrs_per_tag=limit)
        else:
            self.assertEqual(count, limits.check_xml_names(raw, max_plain_attrs_per_tag=limit).plain_attrs)

    def test_prefixed_and_declaration_single_tag_limits_refuse_before_expat(self):
        self.assertEqual(64, limits.MAX_DECLARATIONS_PER_TAG)
        self.assertEqual(64, limits.MAX_PREFIXED_ATTRS_PER_TAG)
        self.assertEqual(40_000, limits.MAX_PREFIXED_ATTRS)

        # Exact boundary (64) succeeds for both prefixed attributes and xmlns declarations.
        prefixed_64 = ''.join(f' p:a{i}=""' for i in range(62)) + ' xmlns_extra:k="1" abcdefghi:m="2"'
        ns_decls = ' xmlns:p="a" xmlns:xmlns_extra="u" xmlns:abcdefghi="v"'
        raw_pref_ok = f'<feed{ns_decls}{prefixed_64}><title>OK</title></feed>'.encode()
        self.assertEqual('OK', opds.parse_feed(raw_pref_ok, URL).title)
        usage_pref = limits.check_xml_names(raw_pref_ok)
        self.assertEqual(64, usage_pref.prefixed_attrs)
        self.assertEqual(3, usage_pref.declarations)

        decls_64 = ' xmlns="http://www.w3.org/2005/Atom"' + ''.join(f' xmlns:a{i}="u"' for i in range(63))
        raw_decl_ok = f'<feed{decls_64}><title>OK</title></feed>'.encode()
        self.assertEqual('OK', opds.parse_feed(raw_decl_ok, URL).title)
        self.assertEqual(64, limits.check_xml_names(raw_decl_ok).declarations)

        # One over per-tag limit (65) and 2 MB wide single-tag attacks refuse before Expat.
        over_pref_root = f'<feed{ns_decls}{prefixed_64} p:extra=""/>'.encode()
        over_pref_child = f'<feed{ns_decls}><e{prefixed_64} p:extra=""/></feed>'.encode()
        wide_pref_2mb = b'<feed xmlns:p="a"' + b''.join(f' p:a{i}=""'.encode() for i in range(160_000)) + b'/>'
        self.assertLessEqual(len(wide_pref_2mb), opds.Limits().max_feed_bytes)
        for label, raw in (('root_65', over_pref_root), ('child_65', over_pref_child), ('2mb_160k', wide_pref_2mb)):
            with self.subTest(prefixed=label):
                self.assert_refused_before_expat(raw, 'namespace-prefixed attribute')

        over_decl_root = f'<feed{decls_64} xmlns:extra="u"/>'.encode()
        over_decl_child = f'<feed><e{decls_64} xmlns:extra="u"/></feed>'.encode()
        wide_decl_2mb = b'<feed' + b''.join(f' xmlns:a{i}="u"'.encode() for i in range(115_000)) + b'/>'
        self.assertLessEqual(len(wide_decl_2mb), opds.Limits().max_feed_bytes)
        for label, raw in (('root_65', over_decl_root), ('child_65', over_decl_child), ('2mb_115k', wide_decl_2mb)):
            with self.subTest(declarations=label):
                self.assert_refused_before_expat(raw, 'namespace declarations on one tag')

        # Zero caps fail closed before Expat while allowing unaffected attribute kinds.
        self.assertEqual(0, limits.check_xml_names(
            b'<feed xmlns_extra="1" a="2"/>',
            max_prefixed_attrs_per_tag=0,
            max_prefixed_attrs=0,
            max_declarations_per_tag=0,
            max_declarations=0,
        ).prefixed_attrs)
        with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
            with self.assertRaisesRegex(ValueError, 'namespace-prefixed attribute'):
                limits.check_xml_names(b'<feed xml:lang="en"/>', max_prefixed_attrs_per_tag=0)
            with self.assertRaisesRegex(ValueError, 'namespace-prefixed attribute'):
                limits.check_xml_names(b'<feed xml:lang="en"/>', max_prefixed_attrs=0)
            with self.assertRaisesRegex(ValueError, 'namespace declarations on one tag'):
                limits.check_xml_names(b'<feed xmlns="u"/>', max_declarations_per_tag=0)
            with self.assertRaisesRegex(ValueError, 'namespace declarations'):
                limits.check_xml_names(b'<feed xmlns:a="u"/>', max_declarations=0)

    def test_cumulative_prefixed_and_declaration_limits_and_defense_in_depth(self):
        # Cumulative prefixed attributes across elements refuse before Expat at exact cap,
        # while per-tag counts reset on each element.
        raw_pref = b'<feed xmlns:p="a"><e p:a="1" p:b="2"/><e p:c="3" p:d="4"/><e p:e="5"/></feed>'
        self.assertEqual(
            5,
            limits.check_xml_names(
                raw_pref, max_prefixed_attrs_per_tag=2, max_prefixed_attrs=5
            ).prefixed_attrs,
        )
        with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
            with self.assertRaisesRegex(ValueError, 'namespace-prefixed attribute'):
                limits.check_xml_names(raw_pref, max_prefixed_attrs=4)

        # Default 40,000 cumulative prefixed cap blocks multi-tag packing within 2 MB before Expat.
        tag_attrs = ''.join(f' p:a{i}=""' for i in range(64))
        full_tags, rem = divmod(limits.MAX_PREFIXED_ATTRS, 64)
        rem_attrs = ''.join(f' p:a{i}=""' for i in range(rem + 1))
        over_cum_pref = (
            '<feed xmlns:p="a">' + f'<e{tag_attrs}/>' * full_tags + f'<e{rem_attrs}/></feed>'
        ).encode('ascii')
        self.assertLessEqual(len(over_cum_pref), opds.Limits().max_feed_bytes)
        self.assert_refused_before_expat(over_cum_pref, 'namespace-prefixed attribute')

        # Cumulative xmlns declarations across elements refuse before Expat at exact cap,
        # while per-tag declaration counts reset on each element.
        raw_decl = b'<feed xmlns="u"><a xmlns:p="v"/><b xmlns:q="w"/><c xmlns:r="x"/></feed>'
        self.assertEqual(
            4,
            limits.check_xml_names(
                raw_decl, max_declarations_per_tag=1, max_declarations=4
            ).declarations,
        )
        with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
            with self.assertRaisesRegex(ValueError, 'Too many XML namespace declarations$'):
                limits.check_xml_names(raw_decl, max_declarations=3)

        # When max_attributes is supplied without max_prefixed_attrs, max_attributes raises XmlAttributeLimitError.
        with self.assertRaises(limits.XmlAttributeLimitError):
            limits.check_xml_names(raw_pref, max_attributes=4)

        # Defense in depth: Expat-side checks still refuse all four caps if pre-scan is bypassed.
        with patch.object(limits, '_check_plain_attrs_before_expat', lambda *_args: None):
            with self.assertRaisesRegex(ValueError, 'namespace-prefixed attribute'):
                limits.check_xml_names(b'<feed xmlns:p="a" p:x="1" p:y="2"/>', max_prefixed_attrs_per_tag=1)
            with self.assertRaisesRegex(ValueError, 'namespace-prefixed attribute'):
                limits.check_xml_names(raw_pref, max_prefixed_attrs=4)
            with self.assertRaisesRegex(ValueError, 'namespace declarations on one tag'):
                limits.check_xml_names(b'<feed xmlns="u" xmlns:p="v"/>', max_declarations_per_tag=1)
            with self.assertRaisesRegex(ValueError, 'Too many XML namespace declarations$'):
                limits.check_xml_names(raw_decl, max_declarations=3)

    def test_prefixed_and_declaration_prescan_chunk_splits_encodings_sections_and_str_fastpath(self):
        wide_pref = ''.join(f' p:a{i}=""' for i in range(65))
        wide_decl = ''.join(f' xmlns:a{i}="u"' for i in range(65))

        # Benign comments, CDATA, PIs, and quotes carrying fake prefixed/xmlns attributes pass.
        benign = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<?pi {wide_pref}{wide_decl}?>'
            f'<!-- <fake{wide_pref}{wide_decl}/> -->'
            '<feed xmlns="http://www.w3.org/2005/Atom">'
            f'<title>Safe</title><summary><![CDATA[<fake{wide_pref}{wide_decl}/>]]></summary>'
            f'<link href="a" title="{wide_pref.replace(chr(34), chr(39))}"/>'
            '</feed>'
        ).encode('utf-8')
        self.assertEqual('Safe', opds.parse_feed(benign, URL).title)

        # Encodings, UTF-16 single-byte tail, lone surrogates, and unclosed tags refuse before Expat.
        for label, raw, pattern in (
            ('utf8-bom-pref', f'<feed xmlns:p="a"{wide_pref}/>'.encode('utf-8-sig'), 'namespace-prefixed'),
            ('utf16-le-decl', f'<?xml version="1.0" encoding="UTF-16"?><feed{wide_decl}/>'.encode('utf-16-le'), 'namespace declarations'),
            ('utf16-be-pref', f'<?xml version="1.0" encoding="UTF-16"?><feed xmlns:p="a"{wide_pref}/>'.encode('utf-16-be'), 'namespace-prefixed'),
            ('utf16-latin1-tail-decl',
             b'\xff\xfe' + '<?xml version="1.0" encoding="latin1"?>'.encode('utf-16-le') + f'<feed{wide_decl}/>'.encode('ascii'),
             'namespace declarations'),
            ('latin1-pref',
             ('<?xml version="1.0" encoding="ISO-8859-1"?><feed xmlns:p="a"'
              + ''.join(f' p:\xe9{i}=""' for i in range(65)) + '/>').encode('latin-1'),
             'namespace-prefixed'),
            ('unclosed-pref', f'<feed xmlns:p="a"{wide_pref}'.encode('utf-8'), 'namespace-prefixed'),
            ('unclosed-decl', f'<feed{wide_decl}'.encode('utf-8'), 'namespace declarations'),
            ('surrogate-pref',
             f'<feed><!-- \ud800--><![CDATA[ --><w{wide_pref}/></feed>'.encode('utf-16-le', 'surrogatepass'),
             'invalid OPDS XML'),
        ):
            with self.subTest(case=label):
                self.assert_refused_before_expat(raw, pattern)

        # 64 KiB chunk boundary splits inside xmlns, xmlns:, xmlns_extra, and prefixed names.
        for name, expected_decls, expected_pref, expected_plain in (
            ('xmlns', 1, 0, 0),
            ('xmlns:p', 1, 0, 0),
            ('xmlns_extra', 0, 0, 1),
            ('xmlns_extra:k', 0, 1, 0),
            ('abcdefgh:k', 0, 1, 0),
        ):
            for split in range(1, len(name)):
                pad = 'x' * (65_536 - len('<feed><t>') - len('</t><e ') - split)
                raw = f'<feed><t>{pad}</t><e {name}="u"/></feed>'.encode('utf-8')
                with self.subTest(name=name, split=split):
                    usage = limits.check_xml_names(
                        raw,
                        max_plain_attrs_per_tag=expected_plain,
                        max_prefixed_attrs_per_tag=expected_pref,
                        max_declarations_per_tag=expected_decls,
                    )
                    self.assertEqual((expected_decls, expected_pref, expected_plain),
                                     (usage.declarations, usage.prefixed_attrs, usage.plain_attrs))
                    if expected_decls:
                        with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
                            with self.assertRaisesRegex(ValueError, 'namespace declarations on one tag'):
                                limits.check_xml_names(raw, max_declarations_per_tag=0)
                    elif expected_pref:
                        with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
                            with self.assertRaisesRegex(ValueError, 'namespace-prefixed attribute'):
                                limits.check_xml_names(raw, max_prefixed_attrs_per_tag=0)

        # Decoded str wide per-tag fast path skips scanning narrow tags, yet catches wide or cumulative overflows.
        narrow_str = '<feed xmlns:p="a">' + '<e p:a="1" p:b="2"/>' * 600 + '</feed>'
        with patch.object(limits, '_iter_xml_chunks', side_effect=AssertionError('scanned narrow str')):
            usage = limits.check_xml_names(
                narrow_str,
                max_prefixed_attrs_per_tag=1024,
                max_prefixed_attrs=5_000,
                max_declarations_per_tag=1024,
                max_declarations=5_000,
            )
            self.assertEqual(1200, usage.prefixed_attrs)
        with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
            with self.assertRaisesRegex(ValueError, 'namespace-prefixed attribute'):
                limits.check_xml_names(
                    narrow_str,
                    max_prefixed_attrs_per_tag=1024,
                    max_prefixed_attrs=1199,
                    max_declarations_per_tag=1024,
                    max_declarations=5_000,
                )
            # Shortest possible prefixed (7 chars) and plain (5 chars) attributes still trigger the scan.
            wide_pref_str = '<feed xmlns:p="a"' + ''.join(f' p:{chr(0x4E00 + i)}=""' for i in range(1025)) + '/>'
            with self.assertRaisesRegex(ValueError, 'namespace-prefixed attribute'):
                limits.check_xml_names(
                    wide_pref_str,
                    max_prefixed_attrs_per_tag=1024,
                    max_prefixed_attrs=5_000,
                    max_declarations_per_tag=1024,
                    max_declarations=5_000,
                )
            wide_plain_str = '<feed' + ''.join(f' {chr(0x4E00 + i)}=""' for i in range(1025)) + '/>'
            with self.assertRaisesRegex(ValueError, 'plain attribute'):
                limits.check_xml_names(
                    wide_plain_str,
                    max_plain_attrs_per_tag=1024,
                    max_plain_attrs=5_000,
                    max_prefixed_attrs_per_tag=1024,
                    max_prefixed_attrs=5_000,
                    max_declarations_per_tag=1024,
                    max_declarations=5_000,
                )

    @given(
        tag_specs=st.lists(
            st.tuples(
                st.integers(0, 4),  # plain attrs
                st.integers(0, 5),  # prefixed attrs
                st.integers(0, 4),  # xmlns:* declarations
                st.booleans(),      # default xmlns
                st.booleans(),      # long prefix (>7 chars)
            ),
            min_size=1,
            max_size=5,
        ),
        ws_around_eq=st.booleans(),
        pref_per_tag=st.integers(0, 5),
        pref_total=st.integers(0, 14),
        decl_per_tag=st.integers(0, 5),
        decl_total=st.integers(0, 14),
    )
    @example(
        tag_specs=[(1, 5, 1, True, True)],
        ws_around_eq=True,
        pref_per_tag=4,
        pref_total=10,
        decl_per_tag=4,
        decl_total=10,
    )
    @example(
        tag_specs=[(0, 0, 3, True, False), (0, 0, 3, False, False)],
        ws_around_eq=False,
        pref_per_tag=4,
        pref_total=10,
        decl_per_tag=4,
        decl_total=5,
    )
    def test_prefixed_and_declaration_limits_match_elementtree(
        self,
        tag_specs,
        ws_around_eq,
        pref_per_tag,
        pref_total,
        decl_per_tag,
        decl_total,
    ):
        eq = ' = ' if ws_around_eq else '='
        children = []
        exp_decl_per_tag = [1]  # root xmlns:p
        exp_pref_per_tag = [0]
        exp_plain_per_tag = [0]
        for idx, (n_plain, n_pref, n_decl, has_default, long_prefix) in enumerate(tag_specs):
            parts = []
            if has_default:
                parts.append(f'xmlns{eq}"urn:d{idx}"')
            parts.extend(f'xmlns:q{j}{eq}"urn:q{j}"' for j in range(n_decl))
            parts.extend(
                f'{"xmlns_extra" if j == 0 else f"a{j}"}{eq}"{j}"' for j in range(n_plain)
            )
            prefix = 'longprefix' if long_prefix else 'p'
            if long_prefix and n_pref:
                parts.append(f'xmlns:{prefix}{eq}"urn:long"')
            parts.extend(f'{prefix}:k{j}{eq}"{j}"' for j in range(n_pref))
            children.append(f'<e{idx}' + ('' if not parts else ' ' + ' '.join(parts)) + '/>')
            exp_decl_per_tag.append(n_decl + int(has_default) + int(long_prefix and n_pref > 0))
            exp_pref_per_tag.append(n_pref)
            exp_plain_per_tag.append(n_plain)
        raw = ('<feed xmlns:p="urn:p">' + ''.join(children) + '</feed>').encode('utf-8')
        tree = ET.fromstring(raw)
        actual_pref_total = sum(
            1 for node in tree.iter() for key in node.attrib if key.startswith('{')
        )
        actual_plain_total = sum(
            1 for node in tree.iter() for key in node.attrib if not key.startswith('{')
        )
        self.assertEqual(sum(exp_pref_per_tag), actual_pref_total)
        self.assertEqual(sum(exp_plain_per_tag), actual_plain_total)
        should_reject = (
            max(exp_decl_per_tag) > decl_per_tag
            or sum(exp_decl_per_tag) > decl_total
            or max(exp_pref_per_tag) > pref_per_tag
            or actual_pref_total > pref_total
        )
        if should_reject:
            with patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')):
                with self.assertRaisesRegex(ValueError, 'namespace'):
                    limits.check_xml_names(
                        raw,
                        max_prefixed_attrs_per_tag=pref_per_tag,
                        max_prefixed_attrs=pref_total,
                        max_declarations_per_tag=decl_per_tag,
                        max_declarations=decl_total,
                    )
        else:
            usage = limits.check_xml_names(
                raw,
                max_prefixed_attrs_per_tag=pref_per_tag,
                max_prefixed_attrs=pref_total,
                max_declarations_per_tag=decl_per_tag,
                max_declarations=decl_total,
            )
            self.assertEqual(sum(exp_decl_per_tag), usage.declarations)
            self.assertEqual(actual_pref_total, usage.prefixed_attrs)
            self.assertEqual(actual_plain_total, usage.plain_attrs)

    def test_property_uses_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS] * 3, list(configured.values()))
