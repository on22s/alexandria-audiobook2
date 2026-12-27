"""Property tests for issue #4162 alignment DoS fixes.

All inputs are synthetic. Runs under ``tests.hypothesis_profile``.
"""
import re
import sys
import unittest
import xml.etree.ElementTree as ET

from hypothesis import example, given, strategies as st

import alexandria_alignment as alignment
import nanahoshi_epub_html_flow
import nanahoshi_epub_markup_cleanup
import nanahoshi_epub_navigation_text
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


class AlignmentDosPropertyTests(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
