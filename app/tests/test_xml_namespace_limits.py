"""Namespace limits for the DOCX and OPDS parsers (#4443)."""
import sys
import unittest
import xml.etree.ElementTree as ET
from io import BytesIO
from unittest.mock import patch
from zipfile import ZipFile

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

            # Each use of {uri}x has the width of the widest character,
            # even when that character occurs only at the end of the URI.
            for last, width in (('\xff', 1), ('\u0100', 2), ('\U0001f600', 4)):
                repeated = (f'<feed xmlns:p="{uri[:-1]}{last}" α="">' +
                            '<p:x/>' * count + '</feed>').encode()
                cost = 4 + 2 + count * (length + 3) * width  # feed, α, then {uri}x
                with patch('xml_namespace_limits.MAX_NAME_CHARS', cost):
                    self.assertEqual(count, len(docx.parse_xml(repeated)))
                    self.assertEqual(URL, opds.parse_feed(repeated, URL).feed_url)
                with patch('xml_namespace_limits.MAX_NAME_CHARS', cost - 1):
                    self.assert_refused_before_tree(repeated)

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

    def test_non_bmp_and_bmp_names_charge_pep393_storage_bytes(self):
        import xml_namespace_limits as limits

        for uri in ('\U0001f600' + 'u' * 999, '\U0001f600' * 1000):
            attrs = ''.join(f' p:a{i}=""' for i in range(1050))
            with self.subTest(first=ord(uri[0]), last=ord(uri[-1])):
                self.assert_refused_before_tree(f'<feed xmlns:p="{uri}"{attrs}/>'.encode('utf-8'))

        for label, raw, width in (
            ('latin1_uri', '<feed xmlns="\xe9uuuuuuuuu"/>'.encode('utf-8'), 1),
            ('bmp_uri', '<feed xmlns="\u0100uuuuuuuuu"/>'.encode('utf-8'), 2),
            ('astral_uri', '<feed xmlns="\U0001f600uuuuuuuuu"/>'.encode('utf-8'), 4),
            ('bmp_local_under_ascii_uri', '<feed xmlns="urn:ascii"><\u03b1/></feed>'.encode('utf-8'), 2),
        ):
            expected = ET.fromstring(raw)
            distinct_bytes = sum(
                len(name) * (1 if name.isascii() or max(name) <= '\xff' else 2 if max(name) <= '\uffff' else 4)
                for name in {node.tag for node in expected.iter()}
                if name.startswith('{')
            )
            with self.subTest(label=label, width=width):
                with patch.object(limits, 'MAX_DISTINCT_EXPANDED_CHARS', distinct_bytes):
                    self.assertEqual(ET.tostring(expected), ET.tostring(docx.parse_xml(raw)))
                    self.assertEqual(URL, opds.parse_feed(raw, URL).feed_url)
                with patch.object(limits, 'MAX_DISTINCT_EXPANDED_CHARS', distinct_bytes - 1):
                    self.assert_refused_before_tree(raw)

    def test_docx_package_enforces_cumulative_namespace_budget_across_parts(self):
        import xml_namespace_limits as limits

        uri = 'u' * 1000
        attrs = ''.join(f' p:a{i}=""' for i in range(2500))
        extra = {
            'word/styles.xml': f'<w:styles xmlns:w="{docx.W}" xmlns:p="{uri}"{attrs}/>',
        }
        doc_xml = (f'<w:document xmlns:w="{docx.W}" xmlns:p="{uri}"{attrs}>'
                   '<w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>')
        # Each single XML part stays under the 4 MiB distinct cap, but the package exceeds it.
        docx.parse_xml(doc_xml.encode('utf-8'))
        docx.parse_xml(extra['word/styles.xml'].encode('utf-8'))
        with self.assertRaisesRegex(ValueError, 'namespace'):
            docx.extract_docx_preview(archive(document=doc_xml, extra=extra))

        # Cumulative declaration and total-name caps also span members of one package.
        small_pkg = archive()
        with patch.object(limits, 'MAX_DECLARATIONS', 2):
            with self.assertRaisesRegex(ValueError, 'declarations'):
                docx.extract_docx_preview(small_pkg)
        with patch.object(limits, 'MAX_NAME_CHARS', 300):
            with self.assertRaisesRegex(ValueError, 'document limit'):
                docx.extract_docx_preview(small_pkg)

        # All names in this three-part package are ASCII. Compute the
        # boundary independently from each member's actual ElementTree.
        distinct = total = 0
        with ZipFile(BytesIO(small_pkg)) as parts:
            for member in parts.namelist():
                root = ET.fromstring(parts.read(member))
                names = [name for node in root.iter() for name in (node.tag, *node.keys())]
                distinct += sum(len(name) for name in set(names) if name.startswith('{'))
                total += sum(map(len, names))
        for limit, cost in (('MAX_DECLARATIONS', 3), ('MAX_DISTINCT_EXPANDED_CHARS', distinct),
                            ('MAX_NAME_CHARS', total)):
            with self.subTest(limit=limit):
                with patch.object(limits, limit, cost):
                    self.assertTrue(docx.extract_docx_preview(small_pkg)['text'])
                with patch.object(limits, limit, cost - 1), self.assertRaisesRegex(ValueError, 'namespace'):
                    docx.extract_docx_preview(small_pkg)

    def test_parse_error_preserves_expat_code_and_position(self):
        for raw in (b'<feed>', b'<feed>\n<title></feed>'):
            with self.assertRaises(ET.ParseError) as expected_ctx:
                ET.fromstring(raw)
            with self.assertRaises(ET.ParseError) as actual_ctx:
                docx.parse_xml(raw)
            self.assertTrue(str(actual_ctx.exception))
            self.assertEqual(str(expected_ctx.exception), str(actual_ctx.exception))
            self.assertEqual(expected_ctx.exception.code, actual_ctx.exception.code)
            self.assertEqual(expected_ctx.exception.position, actual_ctx.exception.position)
        with self.assertRaisesRegex(opds.OpdsError, 'Unsupported XML encoding') as error:
            opds.parse_feed(b'<?xml version="1.0" encoding="no-such-codec"?><feed/>', URL)
        self.assertEqual('invalid OPDS XML: Unsupported XML encoding', str(error.exception))

    def test_exact_tree_limits_plain_attributes_and_deep_scope_restore(self):
        import xml_namespace_limits as limits

        self.assertEqual(1_000, limits.MAX_NAMESPACE_CHARS)
        self.assertEqual(200_000, limits.MAX_DECLARATIONS)
        self.assertEqual(4 * 1024**2, limits.MAX_DISTINCT_EXPANDED_CHARS)
        self.assertEqual(64 * 1024**2, limits.MAX_NAME_CHARS)

        with patch.object(docx, 'MAX_DEPTH', 2), patch.object(docx, 'MAX_NODES', 2):
            self.assertEqual('root', docx.parse_xml(b'<root><child/></root>').tag)
        with patch.object(docx, 'MAX_NODES', 3):
            self.assertEqual(2, len(docx.parse_xml(b'<root><a/><b/></root>')))
        with patch.object(docx, 'MAX_NODES', 2), \
                patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
            with self.assertRaisesRegex(ValueError, 'depth or node limit'):
                docx.parse_xml(b'<root><a/><b/></root>')

        # Attributes sorting after 'xmlns' must remain plain attributes, not declarations.
        plain_raw = b'<feed xmlns="urn:a" xmlns_extra="1" z="2"/>'
        expected = ET.fromstring(plain_raw)
        plain_names = [expected.tag, *expected.keys()]
        with patch.object(limits, 'MAX_DECLARATIONS', 1), \
                patch.object(limits, 'MAX_NAME_CHARS', sum(map(len, plain_names))):
            self.assertEqual({'xmlns_extra': '1', 'z': '2'}, docx.parse_xml(plain_raw).attrib)
            self.assertEqual(URL, opds.parse_feed(plain_raw, URL).feed_url)

        # Descend once more so the closing depth is recomputed outside
        # the small integer cache. A self-closing tag reuses the same int.
        depth = 265
        deep_raw = (
            '<feed xmlns:p="urn:outer">'
            + '<a>' * depth
            + '<b xmlns:p="urn:inner" p:k="1"><child/></b>'
            + '</a>' * depth
            + '<c p:k="2"/></feed>'
        ).encode('utf-8')
        deep_tree = ET.fromstring(deep_raw)
        deep_distinct = sum(
            len(n) for n in {x for el in deep_tree.iter() for x in (el.tag, *el.keys())}
            if n.startswith('{')
        )
        with patch.object(limits, 'MAX_DISTINCT_EXPANDED_CHARS', deep_distinct):
            self.assertEqual(URL, opds.parse_feed(deep_raw, URL).feed_url)
        with patch.object(limits, 'MAX_DISTINCT_EXPANDED_CHARS', deep_distinct - 1):
            with self.assertRaisesRegex(opds.OpdsError, 'namespace'):
                opds.parse_feed(deep_raw, URL)

        # Repeated names above 128 KiB still stay well within the 64 MiB document budget.
        repeated_ok = b'<feed xmlns="urn:repeat">' + b'<x/>' * 15000 + b'</feed>'
        self.assertEqual(15000, len(docx.parse_xml(repeated_ok)))

    def test_property_uses_shared_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS], list(configured.values()))
