"""Package and feed resource limits at the two XML entry points."""
from io import BytesIO
import sys
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from hypothesis import example, given, strategies as st

import calibre_opds as opds
import docx_preview as docx
from tests import hypothesis_profile
from tests.test_docx_preview import archive


class DocxBudgetTests(unittest.TestCase):
    @given(counts=st.lists(st.integers(0, 6), min_size=1, max_size=8))
    @example(counts=[3] * 8)
    @example(counts=[1, 0, 0, 0, 0, 0, 0, 1])
    def test_all_parts_share_node_and_attribute_limits(self, counts):
        extra = {'word/_rels/document.xml.rels': f'<Relationships xmlns="{docx.R}"/>'}
        for (name, (ns, tag, _, _)), count in zip(docx.METADATA.items(), counts, strict=False):
            # Both repeated plain attributes and qualified ones occupy the tree.
            children = '<x id="" xml:lang="en" xmlns_extra="a=b"/>' * count
            extra[name] = f'<{tag} xmlns="{ns}">{children}</{tag}>'
        raw = archive('<w:p><w:r><w:t xml:space="preserve">a=b</w:t></w:r></w:p>', extra=extra)
        with ZipFile(BytesIO(raw)) as package:
            part_nodes = [list(ET.fromstring(package.read(name)).iter()) for name in package.namelist()]
        nodes = [node for items in part_nodes for node in items]
        part_attrs = [sum(len(node.attrib) for node in items) for items in part_nodes]
        attributes = sum(part_attrs)
        last_attr_part = max(index for index, total in enumerate(part_attrs) if total)
        with patch.object(docx, 'MAX_NODES', len(nodes)), patch.object(docx, 'MAX_ATTRIBUTES', attributes):
            self.assertEqual('a=b', docx.extract_docx_preview(raw)['text'])
        with patch.object(docx, 'MAX_ATTRIBUTES', attributes - 1), \
                patch.object(ET, 'fromstring', wraps=ET.fromstring) as build:
            with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds attribute limit$'):
                docx.extract_docx_preview(raw)
            self.assertEqual(last_attr_part, build.call_count)
        # Every member also has exactly one namespace declaration.
        with patch('xml_namespace_limits.MAX_DECLARATIONS', len(extra) + 2):
            with self.assertRaisesRegex(ValueError, 'Too many XML namespace declarations'):
                docx.extract_docx_preview(raw)
        with patch.object(docx, 'MAX_NODES', len(nodes) - 1), patch.object(ET, 'fromstring', wraps=ET.fromstring) as build:
            with self.assertRaisesRegex(ValueError, '^XML exceeds depth or node limit$'):
                docx.extract_docx_preview(raw)
            self.assertEqual(len(extra) + 2, build.call_count)

    def test_nodes_include_each_root_before_building_the_next_tree(self):
        # The first two members have two elements each. The document needs five.
        raw = archive()
        with patch.object(docx, 'MAX_NODES', 9):
            self.assertTrue(docx.extract_docx_preview(raw)['text'])
        for limit, built in ((4, 2), (8, 2), (3, 1)):
            with self.subTest(limit=limit), patch.object(docx, 'MAX_NODES', limit), \
                    patch.object(ET, 'fromstring', wraps=ET.fromstring) as build:
                with self.assertRaisesRegex(ValueError, '^XML exceeds depth or node limit$'):
                    docx.extract_docx_preview(raw)
                self.assertEqual(built, build.call_count)

    def test_standalone_tree_starts_with_a_full_budget(self):
        # The builder enforces its own bounds even without the preflight.
        def build(raw):
            return ET.fromstring(raw, parser=ET.XMLParser(target=docx.BoundedTree()))

        for parse in (build, docx.parse_xml):
            with self.subTest(parse=parse.__name__), patch.object(docx, 'MAX_DEPTH', 2), \
                    patch.object(docx, 'MAX_NODES', 3), patch.object(docx, 'MAX_ATTRIBUTES', 2):
                self.assertEqual(2, len(parse(b'<r a=""><x b=""/><y/></r>')))
                for raw in (b'<r><x><y/></x></r>', b'<r><x/><y/><z/></r>'):
                    with self.assertRaisesRegex(ValueError, 'depth or node limit'):
                        parse(raw)
                with self.assertRaisesRegex(ValueError, 'attribute limit'):
                    parse(b'<r a=""><x a=""/><y a=""/></r>')

    def test_standalone_attributes_ignore_declarations_and_literal_text(self):
        raw = b'<x xmlns="u" xmlns:q="v" a=">==" q:a=""><x a="1"/><![CDATA[ a="2" ]]></x>'
        with patch.object(docx, 'MAX_ATTRIBUTES', 3):
            self.assertEqual(ET.tostring(ET.fromstring(raw)), ET.tostring(docx.parse_xml(raw)))
        with patch.object(docx, 'MAX_ATTRIBUTES', 2), \
                patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
            with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds attribute limit$'):
                docx.parse_xml(raw)
        with patch.object(docx, 'MAX_ATTRIBUTES', 0), patch.object(ET, 'fromstring', wraps=ET.fromstring) as build:
            self.assertEqual('x', docx.parse_xml(b'<x/>').tag)
            with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds attribute limit$'):
                docx.parse_xml(b'<x a=""/>')
            self.assertEqual(1, build.call_count)

    def test_wide_tag_stops_before_expat_allocates_its_attribute_map(self):
        attrs = ''.join(f' a{i}=""' for i in range(16_383))
        tag = f"""<x title='> " =' {attrs}/>"""
        text = ' a="b" ' * 16_385
        raw = f'<r>{tag}{text}<![CDATA[\n<x{text}/>]]>{tag}</r>'.encode()
        root = docx.parse_xml(raw)
        self.assertEqual([16_384, 16_384], [len(node.attrib) for node in root])
        self.assertEqual(f'{text}\n<x{text}/>', root[0].tail)
        with patch.object(docx, 'check_xml_names', side_effect=AssertionError('called Expat')):
            for prefix in ('', '<?xml version="1.0"?>', '<!--ignore-->', '<?test a="b"?>'):
                with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, '^Too many attributes on one DOCX XML tag$'):
                    docx.parse_xml((prefix + tag.replace('<x ', '<x xmlns="u" ')).encode())

    def test_tag_width_skips_long_element_text(self):
        # Count the tokens handed to Python, independent of machine speed.
        with patch.object(docx, 're', wraps=docx.re) as regex:
            regex.finditer.side_effect = AssertionError('tokenized element text')
            docx._check_tag_width('<r>' + '>' * 80_000 + '</r>')
            docx._check_tag_width('<r>' + '=' * 32_768 + '</r>')
            regex.compile.assert_not_called()
        text = '>' * 80_000 + '""=' * 80_000
        eq_and_short_tags = f'<r>{"<a/>" * 5_000}{">" * 80_000}<x>{text}</x></r>'
        yielded = []
        orig_compile = docx.re.compile

        class CountingPattern:
            def __init__(self, pattern):
                self._pattern = pattern

            def search(self, *args, **kwargs):
                return self._pattern.search(*args, **kwargs)

            def finditer(self, *args, **kwargs):
                for item in self._pattern.finditer(*args, **kwargs):
                    yielded.append(item.group(0))
                    yield item

        with patch.object(docx, 're', wraps=docx.re) as regex:
            regex.compile.side_effect = lambda *a, **kw: CountingPattern(orig_compile(*a, **kw))
            self.assertEqual(text, docx.parse_xml(eq_and_short_tags.encode())[-1].text)
        self.assertEqual(['>'], yielded)
        # One attribute containing many '=' signs stays within the per-tag attribute cap.
        one_wide_attr = f'<r a="{"=" * 80_000}"/>'.encode()
        self.assertEqual(80_000, len(docx.parse_xml(one_wide_attr).get('a')))

    def test_default_budgets_and_shared_profile(self):
        self.assertEqual(200_000, docx.MAX_NODES)
        self.assertEqual(400_000, docx.MAX_ATTRIBUTES)
        self.assertEqual(16_384, docx.MAX_TAG_ATTRIBUTES)
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS], list(configured.values()))


class OpdsBudgetTests(unittest.TestCase):
    def test_feed_limits_apply_before_tree_construction(self):
        url = 'https://example.org/catalog'
        for codec in ('utf-8', 'utf-16'):
            for limit, inside, outside in (
                ('MAX_FEED_DEPTH', '<a><b/></a>', '<a><b><c/></b></a>'),
                ('MAX_FEED_NODES', '<a/><b/>', '<a/><b/><c/>'),
            ):
                with self.subTest(codec=codec, limit=limit), patch.object(opds, limit, 3):
                    raw = f'<feed>{inside}</feed>'.encode(codec)
                    self.assertEqual(url, opds.parse_feed(raw, url).feed_url)
                    raw = f'<feed>{outside}</feed>'.encode(codec)
                    with patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
                        with self.assertRaisesRegex(opds.OpdsError, '^invalid OPDS XML: XML exceeds depth or node limit$'):
                            opds.parse_feed(raw, url)

    def test_default_feed_limits(self):
        self.assertEqual(512, opds.MAX_FEED_DEPTH)
        self.assertEqual(100_000, opds.MAX_FEED_NODES)
