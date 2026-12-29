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

    def test_property_uses_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS] * 2, list(configured.values()))
