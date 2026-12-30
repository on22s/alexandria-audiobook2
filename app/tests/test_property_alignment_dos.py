"""Property tests for issue #4162 alignment DoS fixes.

All inputs are synthetic. Runs under ``tests.hypothesis_profile``.
"""
import html
import io
import re
import sys
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

from hypothesis import example, given, strategies as st

import alexandria_alignment as alignment
import nanahoshi_epub_html_flow
import nanahoshi_epub_markup_cleanup
import nanahoshi_epub_navigation_text
import nanahoshi_epub_text_decode
import norn_epub_xml_safety
from tests import hypothesis_profile

_REF_UNSPOKEN_RE = re.compile(
    r'<!\[CDATA\[.*?\]\]>|<!--.*?-->|<\?.*?\?>', re.DOTALL)


def _ref_strip_entity_unspoken(value):
    return _REF_UNSPOKEN_RE.sub(
        lambda match: match[0] if match[0].startswith('<![') else '', value)


def _ref_iter_visible_nav(node):
    if nanahoshi_epub_navigation_text._is_navigation_display_none(node):
        return
    yield node
    for child in node:
        yield from _ref_iter_visible_nav(child)


def _ref_visible_nav_text(node):
    if nanahoshi_epub_navigation_text._is_navigation_display_none(node):
        return ''
    parts = [node.text or '']
    for child in node:
        parts.append(_ref_visible_nav_text(child))
        if child.tail:
            parts.append(child.tail)
    return ''.join(parts)


_UNSPOKEN_TOKENS = st.sampled_from([
    '<![CDATA[', ']]>', '<!--', '-->', '<?', '?>', '<', '!', '-', '?',
    'x', ' ', '\n', nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK,
])
_UNSPOKEN_STRINGS = st.lists(_UNSPOKEN_TOKENS, max_size=24).map(''.join)

_TEXT_ATOMS = st.text(alphabet='abc \n', max_size=4)
_STYLES = st.sampled_from(['', 'color: red', 'display: none', 'display: block; display: none !important'])
_TAGS = st.sampled_from(['div', 'span', 'em', 'h1', 'p'])

_NAV_TREES = st.recursive(
    st.tuples(_TAGS, _STYLES, _TEXT_ATOMS, _TEXT_ATOMS, st.just([])),
    lambda children: st.tuples(
        _TAGS, _STYLES, _TEXT_ATOMS, _TEXT_ATOMS,
        st.lists(children, max_size=3),
    ),
    max_leaves=10,
)


def _build_et(spec):
    tag, style, text, tail, kids = spec
    elem = ET.Element(tag, {'style': style} if style else {})
    elem.text = text or None
    elem.tail = tail or None
    for kid in kids:
        elem.append(_build_et(kid))
    return elem


_NS_VALUES = st.sampled_from(['', 'http://www.w3.org/1999/xhtml', 'urn:a', 'urn:b'])
_NS_ATTR_SPECS = st.dictionaries(
    st.sampled_from(['xmlns', 'xmlns:p', 'xmlns:q']),
    _NS_VALUES,
    max_size=3,
)
_XML_NODES = st.recursive(
    st.tuples(
        st.sampled_from(['div', 'p:div', 'q:div']),
        _NS_ATTR_SPECS,
        st.booleans(),
        st.text(alphabet='abc', min_size=1, max_size=3),
        st.just([]),
    ),
    lambda children: st.tuples(
        st.sampled_from(['div', 'p:div', 'q:div']),
        _NS_ATTR_SPECS,
        st.booleans(),
        st.text(alphabet='abc', min_size=1, max_size=3),
        st.lists(children, max_size=3),
    ),
    max_leaves=8,
)


def _render_xml_and_expected(spec, parent_ns, in_hidden=False):
    tag, ns_attrs, has_hidden, text, kids = spec
    cur_ns = dict(parent_ns)
    attr_parts = []
    for key, val in sorted(ns_attrs.items()):
        attr_parts.append(f'{key}="{val}"')
        if key == 'xmlns':
            cur_ns[''] = val
        elif key.startswith('xmlns:'):
            cur_ns[key[6:]] = val
    if has_hidden:
        attr_parts.append('hidden=""')
    attrs = (' ' + ' '.join(attr_parts)) if attr_parts else ''
    prefix = tag.partition(':')[0] if ':' in tag else ''
    ns = cur_ns.get(prefix, '')
    node_hidden = in_hidden or (has_hidden and ns == 'http://www.w3.org/1999/xhtml')
    inner_raw = [text]
    inner_vis = [] if node_hidden else [text]
    for kid in kids:
        k_raw, k_vis = _render_xml_and_expected(kid, cur_ns, node_hidden)
        inner_raw.append(k_raw)
        if not node_hidden:
            inner_vis.append(k_vis)
    raw = f'<{tag}{attrs}>{"".join(inner_raw)}</{tag}>'
    vis = '' if node_hidden else f'<{tag}{attrs}>{"".join(inner_vis)}</{tag}>'
    return raw, vis


def _ref_count_damage(entities, key, seen=()):
    value = entities.get(key)
    if value is None or key in seen:
        return 0
    value = _ref_strip_entity_unspoken(value)
    return nanahoshi_epub_html_flow._count_decode_marks(value) + sum(
        _ref_count_damage(entities, '&' + name, (*seen, key))
        for name in re.findall(r'&([^\s&#;]+);', value))


@st.composite
def _entity_graph(draw):
    names = ['e0', 'e1', 'e2', 'e3']
    entities = {}
    mark = nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK
    inv = nanahoshi_epub_html_flow._INVALID_UTF8_BYTE_MARK
    atoms = ['x', mark, inv]
    for name in names:
        refs = [f'&{other};' for other in names if draw(st.booleans())]
        body_parts = draw(st.lists(st.sampled_from(atoms), max_size=3))
        entities['&' + name] = ''.join(body_parts + refs)
    root = draw(st.sampled_from(names))
    at_least = draw(st.integers(min_value=1, max_value=5))
    return entities, root, at_least


@st.composite
def namespaced_xml(draw, depth=3):
    """Return one element whose tags and attributes use declared, undeclared and changed namespaces."""
    uri = st.sampled_from(['u', 'vv', 'urn:w?a&amp;b', nanahoshi_epub_text_decode.EPUB_MAX_NAMESPACE_URI_CHARS * 'x'])
    text = st.sampled_from(['', ' ', 'a', 'é &lt;&amp;&gt; "\n'])
    declared = draw(st.dictionaries(st.sampled_from(['p', 'q']), uri, max_size=2))
    if depth == 3:
        declared = {'p': 'u', 'q': 'vv', **declared}
    names = {f'xmlns:{prefix}': value for prefix, value in declared.items()}
    if draw(st.booleans()):
        names['xmlns'] = draw(st.one_of(st.just(''), uri))
    # Each local name occurs once, so no two attributes can become the same one.
    for local in draw(st.lists(st.sampled_from(['a', 'b', 'lang']), unique=True, max_size=3)):
        names[draw(st.sampled_from(['', 'p:', 'q:', 'xml:'])) + local] = draw(st.sampled_from(['', '&quot;&#10;&#9;1']))
    tag = draw(st.sampled_from(['', 'p:', 'q:'])) + draw(st.sampled_from(['a', 'b', 'cc']))
    attributes = ''.join(f' {name}="{value}"' for name, value in names.items())
    children = draw(st.lists(namespaced_xml(depth - 1), max_size=3)) if depth else []
    return f'<{tag}{attributes}>{draw(text)}{"".join(children)}</{tag}>{draw(text) if depth < 3 else ""}'


# Expat stops at each of these, and lxml reads on.
_EXPAT_STOPS = ['<dc:rights>&nope;</dc:rights>', '<dc:rights id="r" id="r"/>', '<dc:rights><\U00010000/></dc:rights>']


@st.composite
def package_metadata(draw):
    """Return ``(package attributes, metadata children)`` with short and long prefixes and URIs."""
    size = st.sampled_from([1, 40, 400, 1000, 1001, 5000])
    declared = f' xmlns:p="{"u" * draw(size)}"'
    if draw(st.booleans()):
        declared += f' xmlns:{"r" * draw(size)}="w"'
    children = []
    for _ in range(draw(st.integers(0, 4))):
        prefix, own = 'p', ''
        if draw(st.booleans()):
            prefix, own = 'q', f' xmlns:q="{"v" * draw(size)}"'
        names = ''.join(f' {prefix}:a{index}=""' for index in range(draw(st.integers(0, 4))))
        child = f'<{draw(st.sampled_from(["dc:creator", "meta", prefix + ":x"]))}{own} plain=""{names}/>'
        children.append(child * draw(st.sampled_from([1, 3, 20])))
    if draw(st.booleans()):
        children.insert(draw(st.integers(0, len(children))), draw(st.sampled_from(_EXPAT_STOPS)))
    return declared, ''.join(children)


def _make_package_epub(attributes, metadata):
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w') as archive:
        archive.writestr(
            'META-INF/container.xml',
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile '
            'full-path="a.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr(
            'a.opf',
            f'<package xmlns="http://www.idpf.org/2007/opf" version="3.0"{attributes}>'
            f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">{metadata}</metadata><manifest>'
            '<item id="c" href="c.xhtml" media-type="application/xhtml+xml"/></manifest>'
            '<spine><itemref idref="c"/></spine></package>')
        archive.writestr('c.xhtml', '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>Prose.</p></body></html>')
    return output.getvalue()


_DTD_VALUES = st.one_of(
    st.builds('v'.__mul__, st.sampled_from((0, 1, 5, 40, 900, 2100))),
    st.sampled_from(('&#160;', '&#38;amp;', 'S &amp; S', '<b/>', "<b t='1'>x</b>", '&e0;', '&#38;e1;')))


@st.composite
def dtd_pages(draw):
    """An ASCII page with entities and attribute defaults on both sides of the limits."""
    names = draw(st.lists(st.sampled_from(('e0', 'e1', 'lt')), max_size=3))
    declarations = [f'<!ENTITY {name} "{draw(_DTD_VALUES)}">' for name in names]
    for name in draw(st.lists(st.sampled_from(('t', 'u', 'n' * 40)), max_size=3)):
        default = draw(st.sampled_from(('#IMPLIED', '""', '"&lt;"', '"&e0;"', f'"{"d" * 300}"')))
        declarations.append(f'<!ATTLIST p {name} CDATA {default}>')
    uses = [f'&{name};' for name in names] or ['x']
    body = ''.join(
        draw(st.sampled_from(('{}', '<p/>', '<p>{}</p>', '<q t="{}"/>'))).format(draw(st.sampled_from(uses)) * count)
        * draw(st.sampled_from((1, 90)))
        for count in draw(st.lists(st.sampled_from((0, 1, 12)), max_size=3)))
    return f'<!DOCTYPE r [{"".join(declarations)}]><r>{body}{"x" * draw(st.sampled_from((0, 30000)))}</r>'


# Visible text, each piece followed by the silent characters that a book may hold there.
_SILENTLY_MARKED_TEXT = st.lists(st.tuples(
    st.sampled_from(['', 'a', 'a*', '*b', '*', '&', "'", '\u2019', '.', '-', ' ']),
    st.sampled_from(['', '\u00ad', '\u2060', '\u00ad\u2060'])), max_size=12)

# The last three also hide the tags that follow from the scan before the parse.
_RECOVERY_PREFIXES = st.sampled_from(['', _EXPAT_STOPS[0], '<!x [', "<=='", '<?>'])


class AlignmentDosPropertyTests(unittest.TestCase):
    @given(page=dtd_pages())
    @example(page='<!DOCTYPE r [<!ENTITY e0 "' + 'v' * 1000 + '">]><r>' + '&e0;' * 99 + '</r>')
    @example(page='<!DOCTYPE r [<!ENTITY e0 "v"><!ATTLIST p t CDATA "&e0;">]><r><p/></r>')
    @example(page='<!DOCTYPE r [<!ENTITY e0 "' + 'v' * 1003 + '">]><r>' + '&e0;' * 65 + 'x' * 30000 + '</r>')
    def test_dtd_growth_is_bounded_and_matches_read_aloud(self, page):
        raw = page.encode()
        try:
            # Newer Expat builds add a check of their own to read-aloud. Compare the shared limits.
            with patch.object(norn_epub_xml_safety, '_tighten_expat_amplification'):
                norn_epub_xml_safety._validate_raw_xml_entities(raw)
        except norn_epub_xml_safety.UnsafeXmlEntityError:
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
                alignment.parse_epub_tree(raw)
            return
        try:
            root = alignment.parse_epub_tree(raw)
        except ET.ParseError:
            return  # An undefined or misplaced reference is malformed XML.
        self.assertEqual(ET.tostring(ET.fromstring(page)), ET.tostring(root))
        size = sum(len(text) for node in root.iter()
                   for text in (node.tag, node.text or '', node.tail or '', *node.attrib.values()))
        self.assertLessEqual(size, 3 * len(raw) + 64 * 1024)

    @given(codec=st.sampled_from(('utf-16-le', 'utf-16-be')), lead=st.sampled_from(('', ' ', '\r\n\t', '\ufeff')),
           tail=st.binary(max_size=12))
    @example(codec='utf-16-le', lead=' ', tail=b'\x0b\0')
    @example(codec='utf-16-be', lead=' ', tail=b'\xd8\0\0')
    def test_no_tail_hides_a_utf16_dtd(self, codec, lead, tail):
        page = '<!DOCTYPE r [<!ENTITY a "A"><!ENTITY b "&a;&a;">]><r>&b;</r>'
        raw = (lead + page).encode(codec) + tail
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
            alignment.parse_epub_tree(raw)
        self.assertEqual((None, []), alignment.get_epub_navigation_import_bytes(raw, 'nav.xhtml'))
        for retained_only in (False, True):
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
                alignment.get_epub_navigation_export_bytes(raw, 'nav.xhtml', retained_only=retained_only)

    @given(codepoint=st.integers(1, 0x110000), pad=st.integers(0, 128), hex_ref=st.booleans())
    @example(codepoint=65, pad=4500, hex_ref=False)
    @example(codepoint=0x110000, pad=4500, hex_ref=True)
    def test_navigation_numeric_padding_preserves_value_and_source(self, codepoint, pad, hex_ref):
        prefix, digits = ('x', format(codepoint, 'x')) if hex_ref else ('', str(codepoint))
        ref = f'&#{prefix}{"0" * pad}{digits};'
        valid = codepoint <= 0x10FFFF and not 0xD800 <= codepoint <= 0xDFFF
        visible, spans = nanahoshi_epub_text_decode._decode_xml_visible_chars(ref, {})
        self.assertEqual(chr(codepoint) if valid else ref, visible)
        self.assertEqual(ref, ''.join(ref[left:right] for left, right in spans))
        page = (b'<?xml version="1.0" encoding="windows-1251"?><html><p><![CDATA['
                + f'А {ref}'.encode() + b']]></p><p>\xcf\xf0</p></html>')
        self.assertEqual((page, []), alignment.get_epub_navigation_import_bytes(page, 'nav.xhtml'))
        self.assertEqual(page, alignment.get_epub_navigation_export_bytes(page, 'nav.xhtml'))

    def test_uses_the_shared_profile(self):
        for item in hypothesis_profile.given_test_settings(sys.modules[__name__]).values():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item)

    @given(value=_UNSPOKEN_STRINGS)
    @example(value='<!-- ' * 50)
    @example(value='<!-- open <?pi ' + nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK + '?>')
    @example(value='<![CDATA[<!-- ' + nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK + ' -->]]>')
    @example(value='<!----> <!---> <??> <?> <![CDATA[]]>')
    def test_linear_unspoken_scanner_matches_reference_regex(self, value):
        self.assertEqual(
            _ref_strip_entity_unspoken(value),
            nanahoshi_epub_html_flow._strip_entity_unspoken(value))

    @given(tree=_NAV_TREES)
    @example(tree=('h1', '', 'A', 'OUT', [
        ('span', 'display: none', 'X', 'B', [('em', '', 'Y', 'Z', [])]),
        ('em', '', 'C', 'D', []),
    ]))
    @example(tree=('div', 'display: none', 'H', 'TAIL', []))
    def test_iterative_navigation_helpers_match_recursive_reference(self, tree):
        root = _build_et(tree)
        self.assertEqual(
            list(_ref_iter_visible_nav(root)),
            list(nanahoshi_epub_navigation_text._iter_visible_navigation_elements(root)))
        self.assertEqual(
            _ref_visible_nav_text(root),
            nanahoshi_epub_navigation_text._get_visible_navigation_text(root))

    @given(tags=st.lists(st.sampled_from(['div', 'span', 'h1', 'h6', 'a']), max_size=24))
    @example(tags=['h1'] * 9)
    @example(tags=['a', 'div', 'h6'] * 4)
    @example(tags=['span', 'a', 'h1'] * 4 + ['a'])
    def test_navigation_limits_labels_per_branch(self, tags):
        inner = 'chapter'
        for tag in tags:
            attr = ' href="one.xhtml"' if tag == 'a' else ''
            inner = f'<{tag}{attr}>{inner}</{tag}>'
        nav = f'<nav xmlns:epub="http://www.idpf.org/2007/ops" epub:type="toc">{inner}{inner}</nav>'
        if sum(tag in ('a', 'h1', 'h6') for tag in tags) > 8:
            with self.assertRaisesRegex(ValueError, 'too deeply'):
                nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav)
        else:
            headings, labels = nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav)
            self.assertEqual(['chapter'] * (2 * (tags.count('h1') + tags.count('h6'))), headings)
            self.assertEqual([('chapter', 'one.xhtml', True)] * (2 * tags.count('a')), labels)

    @given(spec=_XML_NODES)
    @example(spec=(
        'div', {'xmlns': 'http://www.w3.org/1999/xhtml', 'xmlns:p': 'urn:a'}, False, 'a',
        [('p:div', {'xmlns': 'urn:b'}, True, 'b',
          [('div', {'xmlns': 'http://www.w3.org/1999/xhtml'}, True, 'c', [])])],
    ))
    def test_undo_delta_namespaces_match_reference_hidden_cut(self, spec):
        raw, expected_vis = _render_xml_and_expected(spec, {'': 'urn:root'})
        # Wrap in an unhidden root so cut_xml_subtrees always has one root element.
        doc = f'<root xmlns="urn:root">{raw}</root>'
        expected = f'<root xmlns="urn:root">{expected_vis}</root>'
        self.assertEqual(expected, alignment.cut_xml_subtrees(doc).visible)

    @given(graph=_entity_graph())
    @example(graph=({'&e0': nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK, '&e1': '&e0;&e0;', '&e2': '&e1;&e1;', '&e3': '&e2;&e2;'}, 'e3', 8))
    @example(graph=({'&e0': nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK + '&e1;', '&e1': '&e0;'}, 'e0', 1))
    def test_bounded_entity_damage_matches_recursive_reference(self, graph):
        entities, root, at_least = graph
        decls = ''.join(f'<!ENTITY {k[1:]} "{v}">' for k, v in sorted(entities.items()))
        # Use a non-HTML root so only the Expat entity walk decides narrated damage
        # (HTML tokenizers do not expand custom DTD entities).
        doc = f'<!DOCTYPE root [{decls}]><root>&{root};</root>'
        expected = _ref_count_damage(entities, '&' + root) >= at_least
        self.assertEqual(
            expected,
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc, at_least=at_least))


    @given(markup=namespaced_xml())
    @example(markup='<p:a xmlns:p="u" p:a=""><p:a xmlns:p="vv" p:a=""/><p:b/><a a="" xmlns="u"/></p:a>')
    def test_namespace_limit_counts_the_names_that_elementtree_builds(self, markup):
        expected = ET.fromstring(markup)
        names = {name for node in expected.iter() for name in (node.tag, *node.keys()) if name[0] == '{'}
        # ``{uri}name`` has two characters that the limit does not count.
        total = sum(len(name) - 2 for name in names)
        limit = 'EPUB_MAX_EXPANDED_NAME_CHARS'
        with patch.object(nanahoshi_epub_text_decode, limit, total):
            self.assertEqual(ET.tostring(expected), ET.tostring(alignment.parse_epub_tree(markup)))
        if total:
            with patch.object(nanahoshi_epub_text_decode, limit, total - 1), \
                    self.assertRaises(alignment.EpubMarkupRefusal):
                alignment.parse_epub_tree(markup)

    @given(count=st.integers(2040, 2056), prefix=st.sampled_from(['', *_EXPAT_STOPS]))
    @example(count=5000, prefix='')
    @example(count=2049, prefix=_EXPAT_STOPS[0])
    @example(count=2048, prefix=_EXPAT_STOPS[1])
    def test_plain_attribute_limit_survives_package_recovery(self, count, prefix):
        attrs = ''.join(f' a{i}="v"' for i in range(count))
        raw = _make_package_epub('', f'{prefix}<meta{attrs}/>')
        if count > 2048:
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
                alignment.load_epub(io.BytesIO(raw))
        else:
            self.assertEqual('Prose.', alignment.load_epub(io.BytesIO(raw)).strip())

    @given(tags=st.lists(st.tuples(st.integers(0, 4), st.integers(0, 4)), min_size=1, max_size=5),
           prefix=_RECOVERY_PREFIXES)
    @example(tags=[(6, 0)], prefix='<!x [')
    @example(tags=[(7, 0)], prefix='<!x [')
    @example(tags=[(4, 2), (4, 2)], prefix="<=='")
    @example(tags=[(4, 2), (4, 2), (1, 0)], prefix="<=='")
    def test_recovered_names_are_refused_only_past_a_limit(self, tags, prefix):
        metadata = prefix + ''.join(
            '<meta' + ''.join(f' xmlns:p{i}="u"' for i in range(declared))
            + ''.join(f' a{i}=""' for i in range(plain)) + '/>' for declared, plain in tags)
        counts = [sum(tag) for tag in tags]
        # The other tags of this package hold seven names.
        with patch.object(alignment, '_MAX_OPF_ATTRIBUTES_PER_ELEMENT', 6), \
                patch.object(alignment, '_MAX_OPF_ATTRIBUTES', 7 + 12):
            raw = io.BytesIO(_make_package_epub('', metadata))
            if max(counts) > 6 or sum(counts) > 12:
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
                    alignment.load_epub(raw)
            else:
                self.assertEqual('Prose.', alignment.load_epub(raw).strip())

    @given(parts=_SILENTLY_MARKED_TEXT)
    @example(parts=[('a*', '\u00ad'), ('*b', '')])
    def test_silent_characters_never_change_the_source_words(self, parts):
        plain, marked = ''.join(text for text, _ in parts), ''.join(map(''.join, parts))
        display, words = alignment.get_source_word_lists(plain)
        marked_display, marked_words = alignment.get_source_word_lists(marked)
        self.assertEqual(words, marked_words)
        self.assertEqual(display, [re.sub('[\u00ad\u2060]', '', piece) for piece in marked_display])
        # The display text keeps every character of each token that holds a word.
        self.assertEqual(''.join(token for token in re.split('[- ]', marked) if re.search("[ab&'\u2019]", token)),
                         ''.join(marked_display))

    @given(parts=st.lists(st.sampled_from([
        'Mr.', 'dr.', 'Jr', 'then', '\u0130', '*', '...', '\u2026', '/', '&', "'", '\u2018', '\u2019', '-', ' ']),
        min_size=1, max_size=9))
    @example(parts=['\u2018', 'Mr.', '\u2019', '\u2026', 'then'])
    @example(parts=['\u2018', 'dr.', '\u2019', '/', '\u2018', 'Mr.', '\u2019'])
    def test_every_normalized_word_keeps_its_exact_source_span(self, parts):
        tokens = alignment.split_compounds(''.join(parts))
        display, words = alignment.get_source_word_lists(''.join(parts))
        self.assertEqual([word for token in tokens for word in alignment.to_words(token)], words)
        self.assertEqual(''.join(token for token in tokens if alignment.to_words(token)), ''.join(display))
        self.assertTrue(all(display))

    @given(values=st.lists(st.text(alphabet='a=<> ', max_size=40), min_size=1, max_size=12),
           quote=st.sampled_from(['"', "'"]))
    @example(values=['<=', '><', '==='], quote="'")
    def test_opf_recovery_counts_assignments_independently_of_quoted_values(self, values, quote):
        attrs = ''.join(f' a{i} = \t{quote}{value}{quote}' for i, value in enumerate(values))
        raw = f'<package>&unknown;<meta{attrs}/></package>'.encode()
        with patch.object(alignment, '_MAX_OPF_ATTRIBUTES_PER_ELEMENT', len(values)):
            alignment._check_opf_names(raw, 'a.opf')
        with patch.object(alignment, '_MAX_OPF_ATTRIBUTES_PER_ELEMENT', len(values) - 1), \
                self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'too many attributes'):
            alignment._check_opf_names(raw, 'a.opf')

    @given(package=package_metadata())
    @example(package=(f' xmlns:p="{"u" * 5000}"', '<dc:creator p:a=""/>' * 20))
    @example(package=(f' xmlns:p="{"u" * 5000}"', _EXPAT_STOPS[0] + '<dc:creator p:a=""/>' * 20))
    @example(package=(f' xmlns:p="{"u" * 1000}"', '<dc:creator p:a="" p:b="" p:c=""/>' * 20))
    @example(package=(f' xmlns:p="{"u" * 400}"', _EXPAT_STOPS[2] + '<dc:creator p:a=""/>' * 20))
    @example(package=(f' xmlns:p="{"u" * 1000}"', _EXPAT_STOPS[1] + '<dc:creator p:a=""/>' * 14))
    @example(package=(f' xmlns:p="u" xmlns:{"r" * 5000}="w"', ''))
    @example(package=(f' xmlns:p="{"u" * 5000}"', _EXPAT_STOPS[0]))
    @example(package=(f' xmlns:p="u" xmlns:{"r" * 1000}="w"', _EXPAT_STOPS[1] + '<meta plain=""/>' * 30))
    def test_package_metadata_is_read_like_ebooklib_or_refused(self, package):
        limit = 30_000
        raw = _make_package_epub(*package)
        expected = alignment.epub.read_epub(io.BytesIO(raw)).metadata
        # EbookLib keeps these strings, one for each attribute of each child.
        kept = [name for tags in expected.values() for rows in tags.values() for _, others in rows for name in others]
        longest = max(map(len, re.findall('"([uv]+)"', ''.join(package))), default=0)
        extra_prefix = max(map(len, re.findall('xmlns:(r+)=', package[0])), default=0)
        max_length = nanahoshi_epub_text_decode.EPUB_MAX_NAMESPACE_URI_CHARS
        with patch.object(nanahoshi_epub_text_decode, 'EPUB_MAX_EXPANDED_NAME_CHARS', limit):
            try:
                book = alignment.read_epub_book(io.BytesIO(raw))
                text = alignment.load_epub(io.BytesIO(raw))
            except alignment.EpubMarkupRefusal:
                # Every child counts the namespaces in scope: opf 29, dc 35, p, q and the extra
                # prefix. It also counts the longest URI once more than its attributes. lxml
                # keeps both copies of a repeated attribute, so count them in the markup.
                children = sum(len(rows) for tags in expected.values() for rows in tags.values())
                attributes = package[1].count('="') - package[1].count(' xmlns:')
                in_scope = 29 + 35 + 2 * (longest + 2) + extra_prefix + 2
                bound = children * in_scope + max(longest, 32) * (children + attributes)
                self.assertTrue(max(longest, extra_prefix) > max_length or bound > limit)
            else:
                self.assertLessEqual(max(longest, extra_prefix), max_length)
                self.assertEqual(expected, book.metadata)
                self.assertEqual('Prose.', text.strip())
                self.assertLessEqual(sum(map(len, kept)), limit + 10 * len(kept))


class ChapterAttributeProperties(unittest.TestCase):
    @given(name=st.sampled_from(('x', 'é', '章')), count=st.integers(1, 12),
           quote=st.sampled_from(('"', "'")))
    @example(name='x', count=9, quote='"')
    def test_chapter_attribute_growth_matches_the_shared_limit(self, name, count, quote):
        ref = f'&{name};'
        value = 'a' * (512 + len(ref.encode()))
        doc = (f'<!DOCTYPE p [<!ENTITY {name} "{value}">]>'
               f'<p title={quote}{ref * count}{quote}>Visible</p>')
        if count <= 8:
            self.assertEqual(doc, alignment.cut_xml_subtrees(doc).visible)
        else:
            with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'DTD'):
                alignment.cut_xml_subtrees(doc)

    @given(zeros=st.integers(0, 5000), code=st.sampled_from(('65', 'x41', 'X41')), end=st.sampled_from((';', '')))
    @example(zeros=4500, code='65', end=';')
    @example(zeros=637, code='65', end='')
    @example(zeros=638, code='65', end='')
    def test_both_html_readers_keep_the_same_references_literal(self, zeros, code, end):
        prefix, digits = code[:-2], '0' * zeros + code[-2:]
        ref = f'&#{prefix}{digits}{end}'
        text = 'A' if len(digits) < 640 else ref
        doc = f'<p title="{ref}">- {ref} -</p>'
        soup = nanahoshi_epub_html_flow._parse_html_soup(doc)
        self.assertEqual((text, f'- {text} -'), (soup.p['title'], soup.p.get_text()))
        flow = alignment.HtmlFlowParser.read_chapter(doc, omit_hidden=True)
        self.assertEqual(f'<p title="{text}">- {text} -</p>', html.unescape(''.join(flow.parts)))


if __name__ == '__main__':
    unittest.main()
