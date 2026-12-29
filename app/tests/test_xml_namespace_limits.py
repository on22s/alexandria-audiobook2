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


class OpdsPlainAttributeLimitTests(unittest.TestCase):
    def test_opds_per_tag_plain_attribute_limit_refuses_before_expat_and_tree(self):
        import xml_namespace_limits as limits
        from xml.parsers import expat

        per_tag = opds.MAX_FEED_PLAIN_ATTRS_PER_TAG
        self.assertEqual(64, per_tag)
        self.assertEqual(40_000, opds.MAX_FEED_PLAIN_ATTRS)

        # Exact per-tag boundary with declarations and prefixed attributes still parses.
        exact_attrs = ''.join(f' a{i}="{i}"' for i in range(per_tag - 1))
        exact_raw = (
            f'<feed xmlns="http://www.w3.org/2005/Atom" xmlns:p="urn:p" '
            f'xml:lang="en" p:tag="1" xmlns_extra="1"{exact_attrs}>'
            '<title>Boundary</title></feed>'
        ).encode('utf-8')
        self.assertEqual('Boundary', opds.parse_feed(exact_raw, URL).title)
        usage = limits.check_xml_names(
            exact_raw,
            max_plain_attrs_per_tag=per_tag,
            max_plain_attrs=opds.MAX_FEED_PLAIN_ATTRS,
        )
        expected_plain = sum(
            1 for node in ET.fromstring(exact_raw).iter()
            for key in node.attrib if not key.startswith('{')
        )
        self.assertEqual(per_tag, expected_plain)
        self.assertEqual(expected_plain, usage.plain_attrs)

        # One plain attribute over the per-tag limit fails before Expat and ElementTree.
        over_root = (
            f'<feed xmlns="http://www.w3.org/2005/Atom" xmlns_extra="1"{exact_attrs} extra="1"/>'
        ).encode('utf-8')
        over_child = (
            f'<feed xmlns="http://www.w3.org/2005/Atom">'
            f'<entry><link href="a.epub"{exact_attrs} extra="1"/></entry></feed>'
        ).encode('utf-8')
        for label, raw in (('root', over_root), ('child', over_child)):
            with self.subTest(label=label), \
                    patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')), \
                    patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
                with self.assertRaisesRegex(opds.OpdsError, 'plain attribute'):
                    opds.parse_feed(raw, URL)

        # Wide-attribute feeds inside 2 MB and direct 10 MB single-tag calls fail before Expat.
        two_mb = b'<feed' + b''.join(f' a{i}=""'.encode() for i in range(190_000)) + b'/>'
        self.assertLessEqual(len(two_mb), opds.Limits().max_feed_bytes)
        ten_mb = b'<feed' + b''.join(f' a{i:07d}=""'.encode() for i in range(850_000)) + b'/>'
        self.assertGreaterEqual(len(ten_mb), 10_000_000)
        for label, raw in (('2mb_wide_tag', two_mb), ('10mb_wide_tag', ten_mb)):
            with self.subTest(label=label), \
                    patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')), \
                    patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
                with self.assertRaisesRegex(opds.OpdsError, 'plain attribute'):
                    opds.parse_feed(raw, URL)

    def test_opds_cumulative_plain_attribute_limit_across_elements(self):
        import xml_namespace_limits as limits

        # Small patched cap verifies exact cumulative boundary (cost vs cost - 1).
        raw = (
            '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:p="urn:p" p:keep="1">'
            '<entry a="1" b="2"/><entry c="3" d="4"/><entry e="5"/></feed>'
        ).encode('utf-8')
        with patch.object(opds, 'MAX_FEED_PLAIN_ATTRS', 5):
            self.assertEqual(URL, opds.parse_feed(raw, URL).feed_url)
        with patch.object(opds, 'MAX_FEED_PLAIN_ATTRS', 4), \
                patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
            with self.assertRaisesRegex(opds.OpdsError, 'plain attribute'):
                opds.parse_feed(raw, URL)

        # Default cumulative cap rejects multi-element plain-attribute packing within 2 MB.
        per_tag = opds.MAX_FEED_PLAIN_ATTRS_PER_TAG
        total_cap = opds.MAX_FEED_PLAIN_ATTRS
        full_tags, rem = divmod(total_cap, per_tag)
        tag_attrs = ''.join(f' a{i}=""' for i in range(per_tag))
        rem_attrs = ''.join(f' a{i}=""' for i in range(rem + 1))
        over_cumulative = (
            '<feed>' + f'<e{tag_attrs}/>' * full_tags + f'<e{rem_attrs}/></feed>'
        ).encode('ascii')
        self.assertLessEqual(len(over_cumulative), opds.Limits().max_feed_bytes)
        with patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
            with self.assertRaisesRegex(opds.OpdsError, 'plain attribute'):
                opds.parse_feed(over_cumulative, URL)

        # Zero limits fail closed on any plain attribute while allowing zero plain attributes.
        self.assertEqual(0, limits.check_xml_names(
            b'<feed xmlns="urn:a" xml:lang="en"/>',
            max_plain_attrs_per_tag=0,
            max_plain_attrs=0,
        ).plain_attrs)
        with self.assertRaisesRegex(ValueError, 'plain attribute'):
            limits.check_xml_names(b'<feed a="1"/>', max_plain_attrs_per_tag=0)
        with self.assertRaisesRegex(ValueError, 'plain attribute'):
            limits.check_xml_names(b'<feed a="1"/>', max_plain_attrs=0)

    def test_opds_plain_attribute_prescan_handles_comments_cdata_quotes_encodings_and_malformed(self):
        import xml_namespace_limits as limits
        from xml.parsers import expat

        fake_attrs = ''.join(f' a{i}="1"' for i in range(opds.MAX_FEED_PLAIN_ATTRS_PER_TAG + 50))
        pad = 'x' * 70_000  # Crosses 64 KiB pre-scan chunk boundaries.
        benign = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<?pi {pad}{fake_attrs}?>'
            f'<!-- {pad}<fake{fake_attrs}/> -->'
            '<feed xmlns="http://www.w3.org/2005/Atom">'
            f'<title>Catalog</title>'
            f'<summary type="text"><![CDATA[{pad}<fake{fake_attrs}/>]]></summary>'
            f'<link href="https://example.org/next" rel="next" title="{pad} > {fake_attrs.replace(chr(34), chr(39))}"/>'
            f"<link href='https://example.org/start' rel='start' title='{pad} > {fake_attrs}'/>"
            '</feed>'
        ).encode('utf-8')
        parsed = opds.parse_feed(benign, URL)
        self.assertEqual('Catalog', parsed.title)
        self.assertIsNotNone(parsed.next_link)
        self.assertIsNotNone(parsed.start_link)

        # Wide plain attributes in UTF-8 BOM, UTF-16 variants, and ISO-8859-1 are rejected before Expat.
        over_attrs = ''.join(f' a{i}=""' for i in range(opds.MAX_FEED_PLAIN_ATTRS_PER_TAG + 1))
        for label, raw in (
            ('utf-8-bom', f'<feed{over_attrs}/>'.encode('utf-8-sig')),
            ('utf-16', f'<?xml version="1.0" encoding="UTF-16"?><feed{over_attrs}/>'.encode('utf-16')),
            ('utf-16-le', f'<?xml version="1.0" encoding="UTF-16"?><feed{over_attrs}/>'.encode('utf-16-le')),
            ('utf-16-be', f'<?xml version="1.0" encoding="UTF-16"?><feed{over_attrs}/>'.encode('utf-16-be')),
            ('latin-1', (
                '<?xml version="1.0" encoding="ISO-8859-1"?>'
                '<feed' + ''.join(f' \xe9{i}=""' for i in range(opds.MAX_FEED_PLAIN_ATTRS_PER_TAG + 1)) + '/>'
            ).encode('latin-1')),
            ('utf-8-non-ascii', (
                '<feed' + ''.join(f' \u03b1{i}=""' for i in range(opds.MAX_FEED_PLAIN_ATTRS_PER_TAG + 1)) + '/>'
            ).encode('utf-8')),
            ('unclosed-wide-tag', f'<feed{over_attrs}'.encode('utf-8')),
        ):
            with self.subTest(label=label), \
                    patch.object(expat, 'ParserCreate', side_effect=AssertionError('ran expat')), \
                    patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
                with self.assertRaisesRegex(opds.OpdsError, 'plain attribute'):
                    opds.parse_feed(raw, URL)

        # Malformed XML and DOCTYPE still preserve exact Expat ParseError / DOCTYPE errors.
        with self.assertRaises(ET.ParseError) as expected_ctx:
            ET.fromstring(b'<feed a="1">\n<title></feed>')
        with self.assertRaises(ET.ParseError) as actual_ctx:
            limits.check_xml_names(b'<feed a="1">\n<title></feed>', max_plain_attrs_per_tag=64, max_plain_attrs=40_000)
        self.assertEqual(expected_ctx.exception.code, actual_ctx.exception.code)
        self.assertEqual(expected_ctx.exception.position, actual_ctx.exception.position)

        # Defense in depth: Expat-side accounting still enforces limits if pre-scan is bypassed.
        with patch.object(limits, '_check_plain_attrs_before_expat', lambda *_args: None):
            with self.assertRaisesRegex(opds.OpdsError, 'plain attribute'):
                opds.parse_feed(f'<feed{over_attrs}/>'.encode('utf-8'), URL)
            with patch.object(opds, 'MAX_FEED_PLAIN_ATTRS', 2):
                with self.assertRaisesRegex(opds.OpdsError, 'plain attribute'):
                    opds.parse_feed(b'<feed><a x="1" y="2"/><b z="3"/></feed>', URL)

    def test_opds_large_legitimate_catalogs_succeed_within_plain_attribute_limits(self):
        import xml_namespace_limits as limits

        def build_catalog(count):
            entries = [
                f'<entry xml:lang="en">'
                f'<id>urn:synthetic:book:{i}</id>'
                f'<title>Synthetic Book {i}</title>'
                f'<author><name>Author {i % 25}</name></author>'
                f'<updated>2026-01-01T00:00:00Z</updated>'
                f'<summary type="text">Synthetic catalog entry {i}.</summary>'
                f'<category scheme="http://opds-spec.org/2010/categories/series" term="series-{i % 10}" label="Series {i % 10} - {i + 1}"/>'
                f'<category scheme="http://example.org/tags" term="fiction" label="Fiction"/>'
                f'<category scheme="http://example.org/tags" term="adventure" label="Adventure"/>'
                f'<link href="covers/{i}.jpg" rel="http://opds-spec.org/image" type="image/jpeg" title="Cover"/>'
                f'<link href="thumbs/{i}.jpg" rel="http://opds-spec.org/image/thumbnail" type="image/jpeg"/>'
                f'<link href="books/{i}.epub" rel="http://opds-spec.org/acquisition" type="application/epub+zip" title="EPUB" length="512000"/>'
                f'<link href="books/{i}.pdf" rel="http://opds-spec.org/acquisition" type="application/pdf" title="PDF"/>'
                f'</entry>'
                for i in range(count)
            ]
            return (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<feed xmlns="http://www.w3.org/2005/Atom" '
                'xmlns:opds="http://opds-spec.org/2010/catalog" '
                'xmlns:dc="http://purl.org/dc/terms/">'
                '<title>Large Synthetic Catalog</title>'
                '<link href="/opds" rel="start" type="application/atom+xml;profile=opds-catalog"/>'
                '<link href="/opds?page=2" rel="next" type="application/atom+xml;profile=opds-catalog"/>'
                '<link href="/opds/search" rel="search" type="application/opensearchdescription+xml" title="Search"/>'
                + ''.join(entries)
                + '</feed>'
            ).encode('utf-8')

        # 200-entry full page (Limits.max_entries_per_page) and 1,000-entry rich catalog (~1.1 MB, ~26k plain attrs).
        for entry_count in (200, 1_000):
            with self.subTest(entry_count=entry_count):
                raw = build_catalog(entry_count)
                self.assertLessEqual(len(raw), opds.Limits().max_feed_bytes)
                feed = opds.parse_feed(raw, URL)
                self.assertEqual('Large Synthetic Catalog', feed.title)
                self.assertEqual(entry_count, len(feed.entries))
                self.assertEqual(f'https://example.org/books/{entry_count - 1}.epub',
                                 feed.entries[-1].acquisition.href)
                # Each entry has: summary(1) + 3*category(3) + links(4+3+5+4) = 26 plain attrs;
                # feed-level links have 3 + 3 + 4 = 10 plain attrs.
                usage = limits.check_xml_names(
                    raw,
                    max_plain_attrs_per_tag=opds.MAX_FEED_PLAIN_ATTRS_PER_TAG,
                    max_plain_attrs=opds.MAX_FEED_PLAIN_ATTRS,
                )
                expected_plain = sum(
                    1 for node in ET.fromstring(raw).iter()
                    for key in node.attrib if not key.startswith('{')
                )
                self.assertEqual(10 + 26 * entry_count, expected_plain)
                self.assertEqual(expected_plain, usage.plain_attrs)
