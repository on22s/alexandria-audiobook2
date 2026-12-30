"""Package and feed resource limits at the two XML entry points."""
from io import BytesIO
import sys
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET
from xml.parsers import expat
from zipfile import ZipFile

from hypothesis import example, given, strategies as st

import calibre_opds as opds
import docx_preview as docx
from tests import hypothesis_profile
from tests.test_docx_preview import archive


WIDE_TAG = '<x a="" b="" c="" d=""/>'
TEXTS = ('', 'word\n', "'", '=' * 14, '>=' * 14, '""=' * 6)
LITERALS = (*TEXTS, WIDE_TAG, '<', ']', ']>', '->', '>', ']]>', '-->', '?>', '<![CDATA[', '<!--', '<?')


def build_section(opening, closing, forbidden):
    literals = st.sampled_from([text for text in LITERALS if forbidden not in text])
    return st.lists(literals, max_size=3).map(lambda items: opening + ' '.join(items) + closing)


def build_tag(values, text):
    attributes = ''.join(map(' {}={}'.format, ('xmlns', 'a', 'b', 'c', 'd', 'e'), values))
    return f'<x{attributes}>{text}</x>'


VALUES = st.sampled_from(('""', "''", '"="', "'>'", '"]]>"', "'-->'", '"?>"', "' a=\"\"'", '" \' \'>"'))
XML_PIECES = st.lists(st.one_of(
    st.builds(build_tag, st.lists(VALUES, max_size=6), st.sampled_from(TEXTS)),
    st.sampled_from(TEXTS),
    build_section('<![CDATA[', ']]>', ']]>'),
    build_section('<!--', '-->', '--'),
    build_section('<?p ', '?>', '?>'),
), max_size=6)


def get_widest_tag(value):
    """Return the most attributes and declarations Expat delivers for one tag."""
    widths = []
    parser = expat.ParserCreate()
    parser.StartElementHandler = lambda _name, attrs: widths.append(len(attrs))
    parser.Parse(value, True)
    return max(widths)


def pep393_bytes(text):
    if not text:
        return 0
    if text.isascii() or max(text) <= '\xff':
        return len(text)
    return len(text) * (2 if max(text) <= '\uffff' else 4)


def get_attribute_bytes(package):
    with ZipFile(BytesIO(package)) as parts:
        return sum(pep393_bytes(value) for name in parts.namelist()
                   for node in ET.fromstring(parts.read(name)).iter() for value in node.attrib.values())


class DocxTagWidthTests(unittest.TestCase):
    def test_document_declarations_and_settings_attributes_use_docx_tag_limit(self):
        declarations = ''.join(f' xmlns:p{i}="urn:{i}"' for i in range(65))
        attributes = ''.join(f' w:a{i}="{i}"' for i in range(65))
        document = (f'<w:document xmlns:w="{docx.W}"{declarations}><w:body>'
                    '<w:p><w:r><w:t>Wide</w:t></w:r></w:p></w:body></w:document>')
        settings = f'<w:settings xmlns:w="{docx.W}"{attributes}/>'
        package = archive(document=document, extra={'word/settings.xml': settings})
        self.assertEqual('Wide', docx.extract_docx_preview(package)['text'])

    @given(pieces=XML_PIECES)
    @example(pieces=['<y>' + '=' * 14 + '</y>', WIDE_TAG])
    @example(pieces=['<![CDATA[]]>', WIDE_TAG])
    @example(pieces=[f'<![CDATA[{WIDE_TAG}]]>', WIDE_TAG])
    @example(pieces=[f'<![CDATA[]\n{WIDE_TAG}{WIDE_TAG}]]>'])
    @example(pieces=[f'<!--{WIDE_TAG}-->'])
    @example(pieces=[f'<?p {WIDE_TAG}?>'])
    @example(pieces=[f'<!--<![CDATA[-->{WIDE_TAG}<![CDATA[]]>'])
    @example(pieces=['<x a=""/><?p?>'])
    @example(pieces=[f'<![CDATA[]>{WIDE_TAG}]]>'])
    @example(pieces=[f'<!--->{WIDE_TAG}-->'])
    @example(pieces=[f'<?p ? >{WIDE_TAG}?>'])
    @example(pieces=[f'<!---x{WIDE_TAG}-->'])
    @example(pieces=['<?p?>', '<x a="?>" b="" c="" d=""/>'])
    def test_refuses_exactly_the_tags_that_expat_delivers_too_wide(self, pieces):
        value = f'<r>{"".join(pieces)}</r>'
        widest = get_widest_tag(value)
        for limit in range(8):
            with patch.object(docx, 'MAX_TAG_ATTRIBUTES', limit):
                if widest <= limit:
                    try:
                        docx._check_tag_width(value)
                    except ValueError as error:
                        self.fail(f'limit={limit}: {error}')
                    continue
                with self.assertRaisesRegex(ValueError, '^Too many attributes on one DOCX XML tag$', msg=f'limit={limit}'):
                    docx._check_tag_width(value)

    def test_shortest_attributes_reach_the_exact_limit(self):
        # One-character names make the narrowest tag that can hold this many.
        attributes = [f' {chr(0x4E00 + index)}=""' for index in range(docx.MAX_TAG_ATTRIBUTES + 1)]
        widest_allowed = f'<x{"".join(attributes[:-1])}/>'
        too_wide = f'<x{"".join(attributes)}/>'
        self.assertEqual([16_384, 16_385], [get_widest_tag(widest_allowed), get_widest_tag(too_wide)])
        docx._check_tag_width(widest_allowed)
        with self.assertRaisesRegex(ValueError, '^Too many attributes on one DOCX XML tag$'):
            docx._check_tag_width(too_wide)

    def test_unclosed_section_ends_the_scan(self):
        for opening in ('<![CDATA[', '<!--', '<?p '):
            value = f'<r>{opening}{WIDE_TAG}'
            with self.subTest(opening=opening), patch.object(docx, 'MAX_TAG_ATTRIBUTES', 3):
                docx._check_tag_width(value)
                with self.assertRaises(ET.ParseError):
                    docx.parse_xml(value.encode())

    def test_section_count_does_not_add_python_steps(self):
        # Count calls, not time, so a slow machine cannot change the result.
        def count_calls(value):
            calls = []

            def record(frame, event, _arg):
                if event == 'c_call' and frame.f_code is docx._check_tag_width.__code__:
                    calls.append(event)

            previous = sys.getprofile()
            sys.setprofile(record)
            try:
                docx._check_tag_width(value)
            finally:
                sys.setprofile(previous)
            return len(calls)

        for section in ('<![CDATA[]]>', '<![CDATA[<?]]>', '<!---->', '<?p?>'):
            for tail in ('<x>' + '=' * 14 + '</x>', f'<![CDATA[{WIDE_TAG}]]>'):
                with self.subTest(section=section, tail=tail), patch.object(docx, 'MAX_TAG_ATTRIBUTES', 3):
                    few, many = (count_calls(f'<r>{section * count}{tail}</r>') for count in (2, 500))
                    self.assertGreater(few, 0)
                    self.assertEqual(few, many)

    def test_later_candidates_do_not_read_earlier_sections_again(self):
        matched = []
        compile_pattern = docx.re.compile

        def compile_recorded(pattern):
            compiled = compile_pattern(pattern)

            def finditer(*args):
                for match in compiled.finditer(*args):
                    matched.append(match.group())
                    yield match

            return Mock(wraps=compiled, finditer=finditer)

        section, tag = '<![CDATA[]]>', '<x a="">======</x>'
        value = f'<r>{section * 5}{tag * 4}</r>'
        with patch.object(docx, 'MAX_TAG_ATTRIBUTES', 3), patch.object(docx, 're', wraps=docx.re) as regex:
            regex.compile.side_effect = compile_recorded
            docx._check_tag_width(value)
        self.assertEqual(5, matched.count(section))
        self.assertEqual(['""', '>'] * 4, [item for item in matched if item != section])

    def test_each_candidate_reads_its_sections_once(self):
        calls, matched = [], []
        compile_pattern = docx.re.compile

        def compile_recorded(pattern):
            compiled = compile_pattern(pattern)

            def finditer(*args):
                calls.append(pattern)
                for match in compiled.finditer(*args):
                    matched.append(match.group())
                    yield match

            return Mock(wraps=compiled, finditer=finditer)

        section, fake = '<![CDATA[]]>', f'<![CDATA[{WIDE_TAG}]]>'
        value = f'<r>{section * 5}{fake * 3}<x a="" b="" c="" d="" e=""/></r>'
        with patch.object(docx, 'MAX_TAG_ATTRIBUTES', 3), patch.object(docx, 're', wraps=docx.re) as regex:
            regex.compile.side_effect = compile_recorded
            with self.assertRaisesRegex(ValueError, '^Too many attributes on one DOCX XML tag$'):
                docx._check_tag_width(value)
        self.assertEqual(4, sum('CDATA' in pattern for pattern in calls))
        self.assertEqual([5, 3], [matched.count(section), matched.count(fake)])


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

    @given(values=st.lists(st.text(alphabet='abé文🌙', max_size=16), min_size=2, max_size=6))
    @example(values=['a' * 100 + '🌙', 'b' * 100, 'é', '文'])
    def test_attribute_values_share_text_bytes_across_package_parts(self, values):
        attrs = ''.join(f' w:a{i}="{value}"' for i, value in enumerate(values))
        extra = {
            'word/settings.xml': f'<w:settings xmlns:w="{docx.W}"{attrs}/>',
            'word/webSettings.xml': f'<w:webSettings xmlns:w="{docx.W}" plain="abc&#x1f600;"/>',
        }
        package = archive('<w:p><w:r><w:t>Hello</w:t></w:r></w:p>', extra=extra)
        total = get_attribute_bytes(package) + len('Hello')
        with patch.object(docx, 'MAX_TEXT_BYTES', total):
            self.assertEqual('Hello', docx.extract_docx_preview(package)['text'])
        with patch.object(docx, 'MAX_TEXT_BYTES', total - 1):
            with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds text buffer limit$'):
                docx.extract_docx_preview(package)

    def test_long_numeric_reference_text_keeps_its_content(self):
        raw = b'<r>' + b'&#25991;' * 400_005 + b'</r>'
        self.assertEqual('文' * 400_005, docx.parse_xml(raw).text)

    def test_text_chunk_and_buffer_limits_refuse_charrefs_cdata_brackets_and_widening(self):
        self.assertEqual(2_000_000, docx.MAX_TEXT_CHUNKS)
        self.assertEqual(16 * 1024**2, docx.MAX_TEXT_BYTES)
        self.assertEqual(1_024, docx._TEXT_FLUSH_CHUNKS)

        # Standalone BoundedTree preserves empty data('') vs absent text (None).
        tb_empty = docx.BoundedTree()
        tb_empty.start('a', {})
        tb_empty.data('')
        tb_empty.end('a')
        self.assertEqual('', tb_empty.close().text)
        tb_none = docx.BoundedTree()
        tb_none.start('a', {})
        tb_none.end('a')
        self.assertIsNone(tb_none.close().text)

        # Coalescing flushes in batches of _TEXT_FLUSH_CHUNKS instead of retaining every tiny chunk.
        raw_flush = ('<r><![CDATA[' + '] ' * 25 + ']]></r>').encode()
        seen_flushes = []

        class RecordingBase(ET.TreeBuilder):
            def data(self, text):
                seen_flushes.append(text)
                return super().data(text)

        class SpyTree(docx.BoundedTree, RecordingBase):
            pass

        with patch.object(docx, '_TEXT_FLUSH_CHUNKS', 10):
            root = ET.fromstring(raw_flush, parser=ET.XMLParser(target=SpyTree()))
        self.assertEqual('] ' * 25, root.text)
        self.assertEqual(3, len(seen_flushes))
        self.assertEqual([20, 20, 10], [len(item) for item in seen_flushes])

        # Exact chunk-count boundary for numeric charrefs, CDATA '] ', CDATA ']', and newlines.
        for label, inner, expected_chunks, expected_text in (
            ('charrefs', '&#x1f300;' * 12, 12, '\U0001f300' * 12),
            ('cdata_bracket_space', '<![CDATA[' + '] ' * 12 + ']]>', 12, '] ' * 12),
            ('cdata_brackets', '<![CDATA[' + ']' * 12 + ']]>', 12, ']' * 12),
            ('newlines', '\n' * 12, 12, '\n' * 12),
        ):
            raw_part = f'<r>{inner}</r>'.encode()
            with self.subTest(vector=label):
                with patch.object(docx, 'MAX_TEXT_CHUNKS', expected_chunks):
                    self.assertEqual(expected_text, docx.parse_xml(raw_part).text)
                with patch.object(docx, 'MAX_TEXT_CHUNKS', expected_chunks - 1):
                    with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds text chunk limit$'):
                        docx.parse_xml(raw_part)

        # Cumulative chunk budget spans all DOCX package parts (metadata + document).
        meta_payload = {
            'word/settings.xml': f'<w:settings xmlns:w="{docx.W}"><w:f>{"&#x1f300;" * 10}</w:f></w:settings>',
            'word/webSettings.xml': f'<w:webSettings xmlns:w="{docx.W}"><w:f><![CDATA[{"] " * 10}]]></w:f></w:webSettings>',
        }
        pkg = archive('<w:p><w:r><w:t>Hello</w:t></w:r></w:p>', extra=meta_payload)
        # 10 + 10 + 1 ('Hello') = 21 total text chunks across all parts.
        with patch.object(docx, 'MAX_TEXT_CHUNKS', 21):
            self.assertEqual('Hello', docx.extract_docx_preview(pkg)['text'])
        with patch.object(docx, 'MAX_TEXT_CHUNKS', 20):
            with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds text chunk limit$'):
                docx.extract_docx_preview(pkg)

        # Exact PEP 393 text-buffer boundary, including ASCII + trailing astral widening.
        for label, inner, expected_bytes in (
            ('ascii', 'a' * 50, 50),
            ('latin1', '\xe9' * 50, 50),
            ('bmp', '\u201c' * 50, 100),
            ('astral', '&#x1f600;' * 25, 100),
            ('ascii_then_astral', 'a' * 100 + '&#x1f600;', 101 * 4),
            ('astral_then_ascii', '&#x1f600;' + 'a' * 100, 101 * 4),
        ):
            raw_part = f'<r>{inner}</r>'.encode('utf-8')
            with self.subTest(width_case=label):
                with patch.object(docx, 'MAX_TEXT_BYTES', expected_bytes):
                    self.assertEqual(ET.fromstring(raw_part).text, docx.parse_xml(raw_part).text)
                with patch.object(docx, 'MAX_TEXT_BYTES', expected_bytes - 1):
                    with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds text buffer limit$'):
                        docx.parse_xml(raw_part)

        # Cumulative PEP 393 text-buffer budget spans all DOCX package parts.
        wide_meta = {
            'word/settings.xml': f'<w:settings xmlns:w="{docx.W}"><w:f>{"a" * 100}&#x1f600;</w:f></w:settings>',
            'word/webSettings.xml': f'<w:webSettings xmlns:w="{docx.W}"><w:f>{"b" * 100}</w:f></w:webSettings>',
        }
        pkg_bytes = archive('<w:p><w:r><w:t>Hello</w:t></w:r></w:p>', extra=wide_meta)
        total_bytes = 101 * 4 + 100 + 5 + get_attribute_bytes(pkg_bytes)
        with patch.object(docx, 'MAX_TEXT_BYTES', total_bytes):
            self.assertEqual('Hello', docx.extract_docx_preview(pkg_bytes)['text'])
        with patch.object(docx, 'MAX_TEXT_BYTES', total_bytes - 1):
            with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds text buffer limit$'):
                docx.extract_docx_preview(pkg_bytes)

        # Default caps refuse dense numeric charrefs and CDATA '] ' without blowing up memory.
        # The shortest references fit the new callback boundary in an 8 MiB part.
        over_charrefs = f'<w:settings xmlns:w="{docx.W}"><w:f>{"&#9;" * 2_000_001}</w:f></w:settings>'.encode()
        with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds text chunk limit$'):
            docx.parse_xml(over_charrefs)
        over_cdata = f'<w:settings xmlns:w="{docx.W}"><w:f><![CDATA[{"] " * 2_000_001}]]></w:f></w:settings>'.encode()
        with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds text chunk limit$'):
            docx.parse_xml(over_cdata)

        # Large legitimate pretty-printed manuscript with curly-quote charrefs parses cleanly.
        body = ''.join(
            f'\n  <w:p><w:r><w:t xml:space="preserve">&#8220;Paragraph {i} &amp; text &#8212; ok.&#8221;</w:t></w:r></w:p>'
            for i in range(1_000)
        )
        manuscript = archive(body)
        preview = docx.extract_docx_preview(manuscript)
        self.assertTrue(preview['text'].startswith('\u201cParagraph 0 & text \u2014 ok.\u201d'))
        self.assertTrue(preview['text'].endswith('\u201cParagraph 999 & text \u2014 ok.\u201d'))

    @given(
        segments=st.lists(
            st.sampled_from((
                'abc',
                '\xe9',
                '\u201c',
                '&#x1f300;',
                '&amp;',
                '\n',
                '<![CDATA[] ]]>',
                '<![CDATA[]]]]>',
                '<c>in</c>',
                '<c>&#x1f600;</c>',
            )),
            min_size=1,
            max_size=14,
        ),
        flush_size=st.integers(1, 4),
    )
    @example(segments=['abc', '<![CDATA[] ]]>', '&#x1f300;', '<c>in</c>', 'abc', '&#x1f300;'], flush_size=2)
    @example(segments=['<![CDATA[] ]]>' * 3, '<c>&#x1f600;</c>', '\n'], flush_size=1)
    def test_bounded_tree_matches_elementtree_across_chunks_tails_and_widths(self, segments, flush_size):
        raw = f'<r>{"".join(segments)}</r>'.encode('utf-8')
        expected = ET.fromstring(raw)
        # Count raw Expat character-data chunks and exact PEP 393 text/tail bytes.
        raw_chunks = 0

        class CountingTree(ET.TreeBuilder):
            def data(self, text):
                nonlocal raw_chunks
                raw_chunks += 1
                return super().data(text)

        ET.fromstring(raw, parser=ET.XMLParser(target=CountingTree()))

        expected_bytes = sum(
            pep393_bytes(node.text) + pep393_bytes(node.tail)
            for node in expected.iter()
        )
        feed = f'<feed><title>{"".join(segments)}</title></feed>'.encode()
        url = 'https://example.org/catalog'
        with patch.object(opds, 'MAX_FEED_TEXT_CHUNKS', raw_chunks), \
                patch.object(opds, 'MAX_FEED_TEXT_BYTES', expected_bytes):
            self.assertEqual((expected.text or '').strip(), opds.parse_feed(feed, url).title)
        for limit, cost in (('MAX_FEED_TEXT_CHUNKS', raw_chunks), ('MAX_FEED_TEXT_BYTES', expected_bytes)):
            if cost:
                with patch.object(opds, limit, cost - 1), self.assertRaisesRegex(opds.OpdsError, 'exceeds text'):
                    opds.parse_feed(feed, url)

        with patch.object(docx, '_TEXT_FLUSH_CHUNKS', flush_size):
            tree = docx.BoundedTree()
            actual = ET.fromstring(raw, parser=ET.XMLParser(target=tree))
            self.assertEqual(ET.tostring(expected), ET.tostring(actual))
            self.assertEqual(raw_chunks, tree.text_chunks)
            self.assertEqual(expected_bytes, tree.text_bytes)
            if raw_chunks:
                with patch.object(docx, 'MAX_TEXT_CHUNKS', raw_chunks):
                    self.assertEqual(ET.tostring(expected), ET.tostring(docx.parse_xml(raw)))
                with patch.object(docx, 'MAX_TEXT_CHUNKS', raw_chunks - 1):
                    with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds text chunk limit$'):
                        docx.parse_xml(raw)
            if expected_bytes:
                with patch.object(docx, 'MAX_TEXT_BYTES', expected_bytes):
                    self.assertEqual(ET.tostring(expected), ET.tostring(docx.parse_xml(raw)))
                with patch.object(docx, 'MAX_TEXT_BYTES', expected_bytes - 1):
                    with self.assertRaisesRegex(ValueError, '^DOCX XML exceeds text buffer limit$'):
                        docx.parse_xml(raw)

    def test_default_budgets_and_shared_profile(self):
        self.assertEqual(200_000, docx.MAX_NODES)
        self.assertEqual(400_000, docx.MAX_ATTRIBUTES)
        self.assertEqual(16_384, docx.MAX_TAG_ATTRIBUTES)
        self.assertEqual(2_000_000, docx.MAX_TEXT_CHUNKS)
        self.assertEqual(16 * 1024**2, docx.MAX_TEXT_BYTES)
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual([hypothesis_profile.ACTIVE_SETTINGS] * 4, list(configured.values()))


class OpdsBudgetTests(unittest.TestCase):
    url = 'https://example.org/catalog'

    def test_feed_joins_chunks_without_crossing_element_or_tail_boundaries(self):
        seen = []

        class RecordingTree(ET.TreeBuilder):
            def data(self, text):
                seen.append(text)
                return super().data(text)

        class FeedTree(opds._FeedTreeBuilder, RecordingTree):
            pass

        raw = b'<feed><title>' + b'&#65;' * 1_025 + b'<b>B</b><![CDATA[] ]]>&amp;</title></feed>'
        with patch.object(opds, '_FeedTreeBuilder', FeedTree):
            self.assertEqual('A' * 1_025, opds.parse_feed(raw, self.url).title)
        self.assertEqual(['A' * 1_024, 'A', 'B', '] &'], seen)

    def test_feed_counts_raw_callbacks_across_elements(self):
        # One title callback, then a reference, then one callback per CDATA pair.
        prefix = b'<feed><title>Catalog</title><entry>&#65;<![CDATA[' + b'] ' * 399_998
        suffix = b']]></entry></feed>'
        self.assertEqual('Catalog', opds.parse_feed(prefix + suffix, self.url).title)
        with self.assertRaisesRegex(opds.OpdsError, 'text chunk limit'):
            opds.parse_feed(prefix + b'] ' + suffix, self.url)

    def test_feed_counts_decoded_storage_including_late_widening_and_tails(self):
        # Four title bytes, a widened run, one Latin-1 character and a three-byte tail.
        wide_length = (4 * 1024**2 - 8) // 4
        prefix = b'<feed><title>News</title><entry>' + b'a' * (wide_length - 1_025)
        suffix = b'&#65;' * 1_024 + b'&#x1f600;<b>&#233;</b>end</entry></feed>'
        self.assertEqual('News', opds.parse_feed(prefix + suffix, self.url).title)
        with self.assertRaisesRegex(opds.OpdsError, 'text buffer limit'):
            opds.parse_feed(prefix + suffix.replace(b'end', b'ends'), self.url)

    def test_feed_declarations_are_cumulative_and_stop_before_tree_construction(self):
        declarations = ''.join(f' xmlns:p{i}="u"' for i in range(40))
        prefix = b'<feed>' + f'<item{declarations}/>'.encode() * 1_000
        self.assertEqual(self.url, opds.parse_feed(prefix + b'</feed>', self.url).feed_url)
        over = prefix + b'<item xmlns="u"/></feed>'
        self.assertEqual(1_001, len(docx.parse_xml(over)))
        with patch.object(ET, 'fromstring', side_effect=AssertionError('built a tree')):
            with self.assertRaisesRegex(opds.OpdsError, 'Too many XML namespace declarations'):
                opds.parse_feed(over, self.url)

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
