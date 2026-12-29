"""Namespace limits for the DOCX and OPDS parsers (#4443)."""
import sys
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import calibre_opds as opds
import docx_preview as docx
from tests import hypothesis_profile
from tests.test_docx_preview import archive


URL = 'https://example.org/catalog'


class XmlNamespaceTests(unittest.TestCase):
    def assert_refused_before_tree(self, raw):
        with patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
            with self.assertRaisesRegex(ValueError, 'namespace'):
                docx.parse_xml(raw)
            with self.assertRaisesRegex(opds.OpdsError, 'namespace'):
                opds.parse_feed(raw, URL)

    @given(length=st.sampled_from([1, 999, 1000, 1001, 2000]),
           count=st.integers(0, 20), prefixed=st.booleans())
    @example(length=262144, count=400, prefixed=False)
    @example(length=1000, count=2, prefixed=True)
    @example(length=1001, count=1, prefixed=True)
    def test_namespace_uri_boundary(self, length, count, prefixed):
        uri = 'u' * length
        prefix = 'p:' if prefixed else ''
        declaration = 'xmlns:p' if prefixed else 'xmlns'
        tags = ''.join(f'<{prefix}e{i}/>' for i in range(count))
        raw = f'<feed {declaration}="{uri}">{tags}</feed>'.encode()
        if length > 1000:
            self.assert_refused_before_tree(raw)
        else:
            self.assertEqual([f'{{{uri}}}e{i}' for i in range(count)],
                             [child.tag for child in docx.parse_xml(raw)])
            self.assertEqual(URL, opds.parse_feed(raw, URL).feed_url)

    def test_prefix_and_decoded_uri_even_on_unused_or_repeated_declarations(self):
        prefix = 'p' * 1000
        raw = f'<feed xmlns:{prefix}="u" {prefix}:id="1"/>'.encode()
        self.assertEqual({'{u}id': '1'}, docx.parse_xml(raw).attrib)
        self.assertEqual(URL, opds.parse_feed(raw, URL).feed_url)
        self.assert_refused_before_tree(f'<feed xmlns:{prefix}p="u"/>'.encode())
        self.assert_refused_before_tree(f'<feed {prefix}p:id="1"/>'.encode())
        self.assert_refused_before_tree(
            b'<feed xmlns:p="u"><a xmlns:p="u"/><b xmlns:p="' + b'&#117;' * 1001 + b'"/></feed>')

    def test_distinct_names_across_children_or_on_one_start_tag(self):
        uri = 'u' * 1000
        tags = ''.join(f'<e{i}/>' for i in range(4200))
        attrs = ''.join(f' p:a{i}=""' for i in range(4200))
        self.assert_refused_before_tree(f'<feed xmlns="{uri}">{tags}</feed>'.encode())
        self.assert_refused_before_tree(f'<feed{attrs} xmlns:p="{uri}"/>'.encode())

    def test_repeated_names_also_cost_characters(self):
        raw = b'<feed xmlns:p="' + b'u' * 1000 + b'">' + b'<p:x p:y=""/>' * 34000 + b'</feed>'
        self.assert_refused_before_tree(raw)

    def test_scope_and_exact_cost_match_elementtree(self):
        import xml_namespace_limits as limits

        raw = ('<feed xmlns="urn:a" xmlns:p="urn:a" xml:lang="en">'
               '<p:b p:id="1" plain="2" xmlns:p="urn:b&amp;c"><b xmlns=""/></p:b>'
               '<b p:id="3"/><b p:id="4"/><title>Café</title></feed>').encode()
        expected = ET.fromstring(raw)
        names = [name for node in expected.iter() for name in (node.tag, *node.keys())]
        for limit, chars in (
            ('MAX_DECLARATIONS', 4),
            ('MAX_NAME_CHARS', sum(map(len, names))),
            ('MAX_DISTINCT_EXPANDED_CHARS', sum(len(n) for n in set(names) if n.startswith('{'))),
        ):
            with self.subTest(limit=limit), patch.object(limits, limit, chars):
                self.assertEqual(ET.tostring(expected), ET.tostring(docx.parse_xml(raw)))
                self.assertEqual('Café', opds.parse_feed(raw, URL).title)
            with patch.object(limits, limit, chars - 1):
                self.assert_refused_before_tree(raw)

    def test_docx_package_checks_each_member_before_extraction(self):
        uri = 'u' * 1001
        xml = f'<w:document xmlns:w="{docx.W}" xmlns:p="{uri}"><w:body/></w:document>'
        with self.assertRaisesRegex(ValueError, 'namespace'):
            docx.extract_docx_preview(archive(document=xml))

    def test_docx_preflight_obeys_existing_tree_limits(self):
        for limit in ('MAX_DEPTH', 'MAX_NODES'):
            with self.subTest(limit=limit), patch.object(docx, limit, 1), \
                    patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
                with self.assertRaisesRegex(ValueError, 'depth or node limit'):
                    docx.parse_xml(b'<root><child/></root>')

    def test_encoding_and_doctype_policy(self):
        for codec in ('utf-16-le', 'utf-16-be'):
            raw = '<feed/>'.encode(codec)
            with self.assertRaisesRegex(ValueError, 'UTF-8'):
                docx.parse_xml(raw)
            self.assertEqual(URL, opds.parse_feed(raw, URL).feed_url)
        for codec, declaration in [('utf-16', 'UTF-16'), ('utf-16-le', 'UTF-16'),
                                   ('utf-16-be', 'UTF-16'), ('latin-1', 'ISO-8859-1')]:
            header = f'<?xml version="1.0" encoding="{declaration}"?>'
            text = header + '<feed xmlns="urn:feed"><title>Café</title></feed>'
            with self.subTest(codec=codec):
                self.assertEqual('Café', opds.parse_feed(bytearray(text, codec), URL).title)
                with self.assertRaises(ValueError):
                    docx.parse_xml(text.encode(codec))
                large = header + '<feed xmlns="' + 'é' * 1001 + '"/>'
                with self.assertRaisesRegex(opds.OpdsError, 'namespace'):
                    opds.parse_feed(large.encode(codec), URL)
                dtd = header + '<!DOCTYPE feed [<!ENTITY x "a">]><feed>&x;</feed>'
                with self.assertRaisesRegex(opds.OpdsError, 'DOCTYPE'):
                    opds.parse_feed(dtd.encode(codec), URL)

    def test_invalid_xml_cannot_fall_through_to_tree_construction(self):
        with patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
            for raw in (b'<feed>', b'<feed>\xff</feed>', b'<?xml version="1.0" encoding="no-such-codec"?><feed/>',
                        b'<!DOCTYPE feed [<!ENTITY x "a">]><feed>&x;</feed>'):
                with self.subTest(raw=raw):
                    with self.assertRaises((ValueError, ET.ParseError)):
                        docx.parse_xml(raw)
                    with self.assertRaises(opds.OpdsError):
                        opds.parse_feed(raw, URL)

    def test_property_uses_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS], list(configured.values()))
