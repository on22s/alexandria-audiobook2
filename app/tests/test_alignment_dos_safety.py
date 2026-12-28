"""Regression and DoS safety tests for alexandria_alignment.py (#4162).

All fixtures are synthetic. This module intentionally does not import Hypothesis
so bare Python CI runs it without optional property-testing dependencies.
"""
import io
import sys
import time
import tracemalloc
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import alexandria_alignment as alignment
import nanahoshi_epub_html_flow
import nanahoshi_epub_markup_cleanup
import nanahoshi_epub_navigation_text
import nanahoshi_epub_text_decode


def _make_exponential_entity_doc(depth, leaf_value='x', fanout=2):
    """Build a small XML document with ``fanout ** depth`` logical expansions."""
    decls = [f'<!ENTITY e0 "{leaf_value}">']
    for level in range(1, depth + 1):
        refs = f'&e{level - 1};' * fanout
        decls.append(f'<!ENTITY e{level} "{refs}">')
    return f'<!DOCTYPE html [{"".join(decls)}]><p>&e{depth};</p>'


def _make_chain_entity_doc(steps, leaf_value='x'):
    """Build a linear entity reference chain of ``steps`` indirections."""
    decls = [f'<!ENTITY c0 "{leaf_value}">']
    for level in range(1, steps + 1):
        decls.append(f'<!ENTITY c{level} "&c{level - 1};">')
    return f'<!DOCTYPE html [{"".join(decls)}]><p>&c{steps};</p>'


def _make_deep_nav_xhtml(depth, *, inner_text='Café', heading_style='',
                         inner_span_style='', encoding='windows-1251'):
    """Build a deeply nested EPUB navigation XHTML document."""
    h1_attr = f' style="{heading_style}"' if heading_style else ''
    span_attr = f' style="{inner_span_style}"' if inner_span_style else ''
    return (
        f'<?xml version="1.0" encoding="{encoding}"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">'
        '<body>'
        f'<nav epub:type="toc"><ol><li><a href="c1.xhtml">{inner_text}</a></li></ol></nav>'
        + '<div>' * depth
        + f'<h1{h1_attr}>'
        + f'<span{span_attr}>' * depth
        + inner_text
        + '</span>' * depth
        + '</h1>'
        + '</div>' * depth
        + '</body></html>'
    )


class EntityExpansionDosTests(unittest.TestCase):
    """Issue #4162 defect 1: count_damage exponential blowup, recursion, ReDoS."""

    def _count_python_calls(self, fn):
        calls = 0
        previous = sys.getprofile()

        def profiler(_frame, event, _arg):
            nonlocal calls
            if event == 'call':
                calls += 1

        sys.setprofile(profiler)
        try:
            result = fn()
        finally:
            sys.setprofile(previous)
        return result, calls

    def test_exponential_entity_chain_is_memoized_and_linear(self):
        doc_clean = _make_exponential_entity_doc(16, leaf_value='x', fanout=2)
        res_clean, calls_clean = self._count_python_calls(
            lambda: nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc_clean))
        self.assertFalse(res_clean)
        self.assertLess(calls_clean, 5000,
                        f'expected memoized entity scan, got {calls_clean} calls')

        doc_damaged = _make_exponential_entity_doc(
            16, leaf_value=nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK, fanout=2)
        res_damaged, calls_damaged = self._count_python_calls(
            lambda: nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc_damaged))
        self.assertTrue(res_damaged)
        self.assertLess(calls_damaged, 5000,
                        f'expected memoized entity scan, got {calls_damaged} calls')

    def test_deep_exponential_dag_within_depth_cap_resolves_fast(self):
        doc_clean = _make_exponential_entity_doc(40, leaf_value='ok', fanout=10)
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc_clean))
        doc_damaged = _make_exponential_entity_doc(
            40, leaf_value=nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK, fanout=10)
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc_damaged))

    def test_entity_chain_1200_does_not_raise_recursion_error(self):
        doc = _make_chain_entity_doc(1200, leaf_value='x')
        # Fail-closed when unresolved_is_narrated=True (default).
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc))
        # The limit applies even when malformed XML can fall back to HTML.
        self.assertTrue(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
                doc, unresolved_is_narrated=False))

    def test_cyclic_entity_graph_bounded_and_small_cycles_exact(self):
        # Small direct and 2-node cycles preserve exact semantics.
        self_cycle_clean = '<!DOCTYPE html [<!ENTITY a "ok &a;">]><p>&a;</p>'
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(self_cycle_clean))
        mark = nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK
        two_cycle_damaged = (
            f'<!DOCTYPE html [<!ENTITY a "{mark}&b;"><!ENTITY b "&a;">]><p>&a;</p>'
        )
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(two_cycle_damaged))
        two_cycle_at_least_2 = (
            f'<!DOCTYPE html [<!ENTITY a "{mark}&b;"><!ENTITY b "{mark}&a;">]><p>&a;</p>'
        )
        self.assertTrue(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(two_cycle_at_least_2, at_least=2))
        self.assertFalse(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(two_cycle_at_least_2, at_least=3))

        # Adversarial branching cycle with distinct children must trip the work
        # budget instead of exploring 2**16 paths or recursing forever.
        decls = []
        for i in range(15):
            decls.append(f'<!ENTITY a{i} "&a{i + 1};&b{i + 1};">')
            decls.append(f'<!ENTITY b{i} "&a{i + 1};&b{i + 1};">')
        decls.append('<!ENTITY a15 "&a0;">')
        decls.append('<!ENTITY b15 "&a0;">')
        cyclic_bomb = f'<!DOCTYPE html [{"".join(decls)}]><p>&a0;</p>'
        t0 = time.perf_counter()
        res_closed = nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(cyclic_bomb)
        dt = time.perf_counter() - t0
        self.assertTrue(res_closed)
        self.assertLess(dt, 1.0)
        self.assertTrue(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
                cyclic_bomb, unresolved_is_narrated=False))

    def test_entity_depth_boundary_at_limit(self):
        limit = nanahoshi_epub_html_flow._MAX_ENTITY_DEPTH
        mark = nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK
        # Chain of length ``limit`` (depth == limit): resolves cleanly.
        at_limit_clean = _make_chain_entity_doc(limit - 1, leaf_value='x')
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(at_limit_clean))
        at_limit_damaged = _make_chain_entity_doc(limit - 1, leaf_value=mark)
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(at_limit_damaged))
        # One deeper (depth == limit + 1): hits depth cap -> unresolved.
        over_limit_clean = _make_chain_entity_doc(limit, leaf_value='x')
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(over_limit_clean))
        self.assertTrue(
            nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
                over_limit_clean, unresolved_is_narrated=False))

    def test_wrong_declaration_is_refused_past_the_depth_limit(self):
        # The XML reader can expand references that the HTML readers ignore.
        for steps in (10, 63, 64, 70, 1200):
            with self.subTest(steps=steps):
                raw = ('<?xml version="1.0" encoding="windows-1251"?>'
                       + _make_chain_entity_doc(steps, leaf_value='café crème')).encode()
                with self.assertRaisesRegex(alignment.EpubMarkupRefusal, 'declares windows-1251'):
                    alignment.decode_epub_markup(raw, errors='strict')
                self.assertIsNone(alignment.get_epub_markup_refusal(
                    raw.replace(b'windows-1251', b'utf-8')))

    def test_two_child_entity_graph_resolves_exactly(self):
        # Each level names two different entities, so only the memo keeps it linear.
        for leaf, expected in (('x', False), (nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK, True)):
            decls = [f'<!ENTITY a0 "{leaf}"><!ENTITY b0 "{leaf}">']
            for i in range(1, 31):
                decls.append(f'<!ENTITY a{i} "&a{i - 1};&b{i - 1};"><!ENTITY b{i} "&b{i - 1};&a{i - 1};">')
            doc = f'<!DOCTYPE p [{"".join(decls)}]><p>&a30;</p>'
            self.assertIs(expected, nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc, at_least=2**30))
            self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc, at_least=2**30 + 1))

    def test_entity_declared_after_a_parameter_reference_is_counted(self):
        mark = nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            '<?xml version="1.0" standalone="yes"?><!DOCTYPE p [<!ENTITY a "&b;">'
            f'<!ENTITY % p "&a;"> %p; <!ENTITY b "{mark}">]><p>&a;</p>'))

    def test_repeated_unclosed_comment_and_pi_in_entity_are_linear(self):
        class SearchText(str):
            searches = 0

            def find(self, sub, *args):
                if sub in ('-->', '?>', ']]>'):
                    self.searches += 1
                return super().find(sub, *args)

        for prefix in ('<!-- ', '<? ', '<![CDATA[ '):
            with self.subTest(prefix=prefix):
                # Once the end is missing, no later opener can find it either.
                payload = SearchText(prefix * 40000)
                self.assertEqual(payload, nanahoshi_epub_html_flow._strip_entity_unspoken(payload))
                self.assertEqual(1, payload.searches)
                doc = f'<!DOCTYPE html [<!ENTITY r "{payload}">]><p>&r;</p>'
                self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(doc))

    def test_entity_unspoken_preserves_cdata_and_strips_comments_and_pis(self):
        mark = nanahoshi_epub_html_flow._DECODE_DAMAGE_MARK
        inv = nanahoshi_epub_html_flow._INVALID_UTF8_BYTE_MARK
        # Comment and PI hide marks; CDATA keeps comment-like text narrated.
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY e "<!-- {mark} --><?pi {mark}?>">]><p>&e;</p>'))
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY e "<![CDATA[<!-- {mark} -->]]>">]><p>&e;</p>'))
        # Empty CDATA ends immediately at pos + 9 so a following comment is
        # stripped even when a later literal "]]>" appears.
        self.assertEqual(
            '<![CDATA[]]>  ]]>',
            nanahoshi_epub_html_flow._strip_entity_unspoken('<![CDATA[]]> <!-- drop --> ]]>'))
        # Negative marks cancel positive marks across nested entities.
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}{inv}"><!ENTITY b "&a;&a;">]><p>&b;</p>'))
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}{mark}{inv}"><!ENTITY b "&a;&a;">]><p>&b;</p>',
            at_least=2))
        # Multiplicity is preserved both on cached leaf hits and non-leaf pops.
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}"><!ENTITY b "&a;&a;&a;">]>'
            '<p>&a;&b;</p>',
            at_least=4))
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}"><!ENTITY b "&a;&a;&a;">]>'
            '<p>&a;&b;</p>',
            at_least=5))
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}"><!ENTITY b "&a;">'
            '<!ENTITY c "&b;&b;&b;">]><p>&c;</p>',
            at_least=3))
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY a "{mark}"><!ENTITY b "&a;">'
            '<!ENTITY c "&b;&b;&b;">]><p>&c;</p>',
            at_least=4))
        # Unclosed comment before closed PI still strips the PI.
        self.assertFalse(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY e "<!-- open <?pi {mark}?>">]><p>&e;</p>'))
        # Parameter entity referencing a damaged general entity counts as narrated.
        self.assertTrue(nanahoshi_epub_markup_cleanup._is_marked_damage_narrated(
            f'<!DOCTYPE html [<!ENTITY b "{mark}"><!ENTITY % p "&b;"> %p;]><p>ok</p>'))


class NamespaceStackDosTests(unittest.TestCase):
    """Issue #4162 defect 2: quadratic memory and CPU growth in cut_xml_subtrees."""

    def test_4000_nested_xmlns_uses_linear_memory(self):
        depth = 4000
        opens = ''.join(f'<d xmlns:p{i}="urn:p{i}">' for i in range(depth))
        xml = opens + 'hello' + '</d>' * depth
        tracemalloc.start()
        try:
            t0 = time.perf_counter()
            cut = alignment.cut_xml_subtrees(xml)
            dt = time.perf_counter() - t0
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(xml, cut.visible)
        self.assertTrue(cut.visible_text_remains)
        self.assertLess(
            peak, 25 * 1024 * 1024,
            f'expected linear memory (<25 MB), peaked at {peak / (1024 * 1024):.1f} MB')
        self.assertLess(dt, 2.0)

    def test_namespace_shadowing_rebinding_and_unbinding_parity(self):
        xhtml = 'http://www.w3.org/1999/xhtml'
        xml = (
            f'<root xmlns="{xhtml}" xmlns:a="urn:outer">'
            '<div hidden="">gone-xhtml</div>'
            '<foreign xmlns="urn:foreign" xmlns:a="urn:inner">'
            '<item hidden="">kept-foreign</item>'
            '<a:node hidden="">kept-inner-prefix</a:node>'
            f'<x:box xmlns:x="{xhtml}" hidden="">gone-prefixed-xhtml</x:box>'
            '<unbound xmlns=""><span hidden="">kept-unbound</span></unbound>'
            '</foreign>'
            '<div hidden="">gone-restored-xhtml</div>'
            '<p>kept-visible</p>'
            '</root>'
        )
        cut = alignment.cut_xml_subtrees(xml)
        self.assertNotIn('gone-xhtml', cut.visible)
        self.assertNotIn('gone-prefixed-xhtml', cut.visible)
        self.assertNotIn('gone-restored-xhtml', cut.visible)
        self.assertIn('kept-foreign', cut.visible)
        self.assertIn('kept-inner-prefix', cut.visible)
        self.assertIn('kept-unbound', cut.visible)
        self.assertIn('kept-visible', cut.visible)
        self.assertTrue(cut.saw_hidden)
        self.assertTrue(cut.hidden_text_removed)
        self.assertTrue(cut.visible_text_remains)

        # Popping a newly introduced prefix binding must restore absence (""),
        # not leave a non-string sentinel that breaks null-namespace skipping.
        xhtml_ns_doc = (
            f'<html xmlns="{xhtml}"><body>'
            '<span xmlns:p="urn:tmp"/>'
            '<p:script>drop-me</p:script><p>ok</p></body></html>'
        )
        cut_no_ns = alignment.cut_xml_subtrees(xhtml_ns_doc, skip_tags=('script',))
        self.assertNotIn('drop-me', cut_no_ns.visible)
        self.assertIn('<p>ok</p>', cut_no_ns.visible)


class NamespaceExpansionDosTests(unittest.TestCase):
    """Issue #4192: a long namespace URI multiplied by many short names."""

    LONG = 'u' * 1001

    def assert_refused(self, markup, **options):
        with self.assertRaisesRegex(alignment.EpubMarkupRefusal, "namespace names.*'a.opf'"):
            alignment.parse_epub_tree(markup, 'a.opf', **options)

    def test_every_way_to_declare_a_long_uri_is_refused(self):
        half = 'u' * 501
        cases = {
            'default': f'<r xmlns="{self.LONG}"/>',
            'prefix': f'<p:r xmlns:p="{self.LONG}"/>',
            'attribute': f'<r p:a="" xmlns:p="{self.LONG}"/>',
            'nested': f'<r xmlns="u"><b/><c><d xmlns="{self.LONG}"/></c></r>',
            'entity': f'<!DOCTYPE r [<!ENTITY u "{half}">]><r xmlns="&u;&u;"/>',
            'dtd_default': f'<!DOCTYPE r [<!ATTLIST r xmlns CDATA "{self.LONG}">]><r/>',
            'inside_entity': f"<!DOCTYPE r [<!ENTITY e '<b xmlns=\"{self.LONG}\"/>'>]><r>&e;</r>",
        }
        for label, markup in cases.items():
            for encoding in ('utf-8', 'utf-8-sig', 'utf-16'):
                with self.subTest(case=label, encoding=encoding):
                    self.assert_refused(markup.encode(encoding))
            with self.subTest(case=label, encoding='text'):
                self.assert_refused(markup)
        with self.subTest(case='explicit encoding'):
            self.assert_refused(f'<r a="\xe9" xmlns="{self.LONG}"/>'.encode('iso-8859-1'), encoding='iso-8859-1')

    def test_a_uri_at_the_limit_is_read(self):
        uri = self.LONG[1:]
        root = alignment.parse_epub_tree(f'<r xmlns="{uri}"/>')
        self.assertEqual(f'{{{uri}}}r', root.tag)
        # This attribute only looks like a declaration.
        self.assertEqual(['xmlnsa'], list(alignment.parse_epub_tree(f'<r xmlnsa="{self.LONG}"/>').attrib))
        # The caller's encoding reaches both parsers.
        root = alignment.parse_epub_tree('<r a="\xe9"/>'.encode('iso-8859-1'), encoding='iso-8859-1')
        self.assertEqual('\xe9', root.get('a'))

    def test_different_expanded_names_share_one_limit(self):
        # {u}r, {u}b, {u}ccc and {vv}x take 2 + 2 + 4 + 3 characters. The
        # repeated b, the plain attribute and the unbound d add nothing.
        markup = ('<r xmlns="u"><b/><b plain=""/><ccc xmlns:p="vv" p:x=""><p:x p:x=""/></ccc>'
                  '<d xmlns=""/><b/></r>')
        with patch.object(nanahoshi_epub_text_decode, 'EPUB_MAX_EXPANDED_NAME_CHARS', 11):
            self.assertEqual(7, len(list(alignment.parse_epub_tree(markup).iter())))
        with patch.object(nanahoshi_epub_text_decode, 'EPUB_MAX_EXPANDED_NAME_CHARS', 10):
            self.assert_refused(markup)
        # xml:lang always has a namespace, also without a declaration.
        with patch.object(nanahoshi_epub_text_decode, 'EPUB_MAX_EXPANDED_NAME_CHARS', 39):
            self.assert_refused('<r xml:lang="en"/>')
            self.assertEqual('r', alignment.parse_epub_tree('<r lang="en"/>').tag)

    def test_short_uris_cannot_add_up_without_a_limit(self):
        uri = 'u' * 1000
        tags = ''.join(f'<n{i}/>' for i in range(4200))
        attributes = ' '.join(f'p:n{i}=""' for i in range(4200))
        self.assert_refused(f'<r xmlns="{uri}">{tags}</r>')
        self.assert_refused(f'<r xmlns:p="{uri}" {attributes}/>')
        # The names alone never count: this page has no namespace.
        self.assertEqual(4200, len(alignment.parse_epub_tree(f'<r>{tags}</r>')))

    def test_standard_namespaces_build_the_same_tree_as_elementtree(self):
        page = (
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en">'
            '<head><title>T</title></head><body epub:type="bodymatter"><p class="x">One &amp; two</p>'
            '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
            '<image xlink:href="a.png"/></svg>'
            '<m:math xmlns:m="http://www.w3.org/1998/Math/MathML"><m:mi>x</m:mi></m:math><p/></body></html>')
        package = (
            '<package xmlns="http://www.idpf.org/2007/opf"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:opf="http://www.idpf.org/2007/opf"><dc:creator opf:role="aut">A</dc:creator></metadata></package>')
        ncx = '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap><navPoint id="a"/></navMap></ncx>'
        for markup in (page, package, ncx, page.encode('utf-16'), b'<?xml version="1.0" encoding="iso-8859-1"?>'
                       + page.replace('two', 'caf\xe9').encode('iso-8859-1')):
            with self.subTest(markup=markup[:40]):
                self.assertEqual(ET.tostring(ET.fromstring(markup)),
                                 ET.tostring(alignment.parse_epub_tree(markup)))

    def test_parse_errors_stay_the_same(self):
        for markup in ('', '<r>', '<r><p:a/></r>', '<r a="" a=""/>', '<a:b:c xmlns:a="u"/>', '<r>\ud800</r>',
                       b'<?xml version="1.0" encoding="x-unknown"?><r/>',
                       b'<?xml version="1.0" encoding="shift_jis"?><r/>',
                       b'<?xml version="1.0" encoding="ascii"?><r>\xe9</r>'):
            with self.subTest(markup=markup):
                with self.assertRaises(Exception) as expected:
                    ET.fromstring(markup)
                with self.assertRaises(type(expected.exception)) as actual:
                    alignment.parse_epub_tree(markup)
                self.assertEqual(str(expected.exception), str(actual.exception))

    def test_finished_guard_is_freed_without_the_cycle_collector(self):
        # A book has hundreds of members, and each parser keeps its last buffer.
        import gc
        import weakref
        import norn_readaloud_markup
        made = []

        class RecordedGuard(alignment.EpubNamespaceGuard):
            def __init__(self, *args):
                super().__init__(*args)
                made.append(weakref.ref(self))

        gc.disable()
        self.addCleanup(gc.enable)
        with patch.object(nanahoshi_epub_text_decode, 'EpubNamespaceGuard', RecordedGuard), \
                patch.object(norn_readaloud_markup, 'EpubNamespaceGuard', RecordedGuard):
            alignment.parse_epub_tree('<r/>')
            norn_readaloud_markup._svg_has_text(io.BytesIO(b'<svg/>'))
        self.assertEqual([None, None], [guard() for guard in made])

    def test_stopped_guard_is_freed_without_the_cycle_collector(self):
        # The SVG reader feeds the guard in parts, so an error can come before its last part.
        import gc
        import weakref
        import norn_readaloud_markup
        made = []

        class RecordedGuard(alignment.EpubNamespaceGuard):
            def __init__(self, *args):
                super().__init__(*args)
                made.append(weakref.ref(self))

        filler = b'<svg><!--' + b' ' * 200_000 + b'-->'
        cancelled = iter((False, True))
        cases = {
            'cancelled': (filler, {'cancel_check': lambda: next(cancelled)}),
            'byte limit': (filler, {'max_bytes': 100_000}),
            'malformed': (b'<svg><a></svg>', {}),
            'cut off': (b'<svg>', {}),
            'undefined entity': (b'<!DOCTYPE svg SYSTEM "x"><svg>&nbsp;</svg>', {}),
            'unreadable codec': (b'<?xml version="1.0" encoding="shift_jis"?><svg/>', {}),
            'namespace names': (f'<svg xmlns="{self.LONG}"/>'.encode(), {}),
        }
        gc.disable()
        self.addCleanup(gc.enable)
        with patch.object(norn_readaloud_markup, 'EpubNamespaceGuard', RecordedGuard):
            for case, (markup, options) in cases.items():
                made.clear()
                refused = False
                # assertRaises clears the frames of the error, so it would hide a leak.
                try:
                    norn_readaloud_markup._svg_has_text(io.BytesIO(markup), **options)
                except (ValueError, ET.ParseError):
                    refused = True
                with self.subTest(case=case):
                    self.assertTrue(refused)
                    self.assertEqual([None], [guard() for guard in made])
        guard = alignment.EpubNamespaceGuard()
        handlers = ('StartElementHandler', 'EndElementHandler', 'EntityDeclHandler', 'AttlistDeclHandler')
        for name in handlers:
            setattr(guard.parser, name, print)
        guard.close()
        self.assertEqual([None] * 4, [getattr(guard.parser, name) for name in handlers])

    def test_every_epub_tree_reader_applies_the_limit(self):
        import epub_package
        page = f'<html xmlns="{self.LONG}"><body><nav/></body></html>'
        navigation = nanahoshi_epub_navigation_text
        gbk = b'<?xml version="1.0" encoding="gbk"?>' + page.encode()
        readers = {
            'package': lambda: epub_package.parse_epub_xml(page.encode(), 'a.opf', package=True),
            'utf-8 mark': lambda: epub_package.parse_epub_xml(page.encode('utf-8-sig'), 'a.opf', package=True),
            'utf-16 mark': lambda: epub_package.parse_epub_xml(page.encode('utf-16'), 'a.opf', package=True),
            'chapter': lambda: epub_package.parse_epub_xhtml_chapter(page.encode(), 'a.opf'),
            'multibyte chapter': lambda: epub_package.parse_epub_xhtml_chapter(gbk, 'a.opf'),
            'legacy navigation': lambda: navigation._is_legacy_navigation_structure_readable(gbk),
            'visible navigation': lambda: navigation._get_visible_navigation_root(page),
        }
        for label, read in readers.items():
            with self.subTest(reader=label), self.assertRaisesRegex(
                    alignment.EpubMarkupRefusal, 'namespace names'):
                read()
        # A decoded retry keeps its first parse error, and never builds the tree.
        retried = (b'<?xml version="1.0" encoding="iso-2022-jp"?><!-- '
                   + '\u5c3e'.encode('iso-2022-jp') + b' -->' + page.encode())
        with patch.object(ET, 'fromstring', wraps=ET.fromstring) as build, self.assertRaises(ET.ParseError):
            epub_package.parse_epub_xhtml_chapter(retried, 'a.opf')
        self.assertEqual(1, build.call_count)


class NavigationRecursionDosTests(unittest.TestCase):
    """Issue #4162 defect 3: uncaught RecursionError on deeply nested nav XML."""

    def test_deep_windows_1251_navigation_xml_does_not_raise_recursion_error(self):
        nav = _make_deep_nav_xhtml(1500, inner_text='Café', encoding='windows-1251')
        raw = nav.encode('utf-8')
        result, warnings = nanahoshi_epub_navigation_text._get_navigation_reading(
            raw, 'nav.xhtml', (), exporting=False)
        self.assertIsInstance(result, bytes)
        self.assertIsInstance(warnings, list)

        headings, labels = nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav)
        self.assertEqual(['Café'], headings)
        self.assertEqual([('Café', 'c1.xhtml', True)], labels)

    def test_nested_labels_are_refused_before_they_are_read_again(self):
        def nav(tag, depth):
            opens = f'<{tag} href="c1.xhtml">a' * depth
            return _make_deep_nav_xhtml(1).replace(
                '<ol>', f'<ol><li>{opens}{f"</{tag}>" * depth}</li>')

        limit = nanahoshi_epub_markup_cleanup._MAX_NAVIGATION_LABEL_NESTING
        for tag in ('h1', 'a'):
            with self.subTest(tag=tag):
                headings, labels = nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav(tag, limit))
                self.assertIn('a' * limit, headings if tag == 'h1' else [row[0] for row in labels])
                with self.assertRaisesRegex(ValueError, 'too deeply'):
                    nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav(tag, limit + 1))
                raw = nav(tag, 5000).encode()
                self.assertEqual((raw, []), alignment.get_epub_navigation_import_bytes(
                    raw, 'nav.xhtml'))
        ncx = '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">{}a{}</ncx>'
        for opening, closing in (('<docTitle>', '</docTitle>'), ('<docAuthor>', '</docAuthor>'),
                                 ('<navPoint><navLabel><text>', '</text></navLabel></navPoint>')):
            with self.subTest(opening=opening):
                nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(
                    ncx.format(opening * limit, closing * limit))
                with self.assertRaisesRegex(ValueError, 'too deeply'):
                    nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(
                        ncx.format(opening * (limit + 1), closing * (limit + 1)))
        # The limit is for navigation. A chapter may nest its links deeper.
        chapter = nav('a', limit + 1)
        self.assertEqual(chapter, alignment.cut_xml_subtrees(chapter).visible)

    def test_label_limit_stops_both_readings_before_building_a_tree(self):
        nav = _make_deep_nav_xhtml(1, inner_text='été noël')
        nested = '<h2>' * 9 + 'Title' + '</h2>' * 9
        deep = nav.replace('<ol>', nested + '<ol>')
        with patch.object(ET, 'fromstring', side_effect=AssertionError('built an oversized tree')):
            with self.assertRaisesRegex(ValueError, 'too deeply'):
                nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(deep)
            self.assertFalse(nanahoshi_epub_navigation_text._is_short_cp1251_cyrillic_tie(
                deep, deep.encode().decode('cp1251')))
        hidden = nav.replace('<ol>', f'<div hidden="">{nested}</div><ol>')
        self.assertEqual(nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(nav),
                         nanahoshi_epub_navigation_text._get_navigation_headings_and_labels(hidden))

    def test_iterative_navigation_helpers_match_visibility_and_tail_rules(self):
        xml = (
            '<div>'
            '<h1>A'
            '<span style="display: none">HIDDEN<b>DEEP</b></span>tail1'
            '<em>B<i style="display:none">NO</i>tail2</em>'
            'tail3</h1>'
            '<div style="display: none"><h2>SKIP</h2></div>'
            '<h2>Keep</h2>'
            '</div>'
        )
        root = ET.fromstring(xml)
        visible_tags = [
            el.tag for el in nanahoshi_epub_navigation_text._iter_visible_navigation_elements(root)
        ]
        self.assertEqual(['div', 'h1', 'em', 'h2'], visible_tags)

        h1 = root.find('h1')
        h1.tail = 'OUTSIDE_H1'
        self.assertEqual('Atail1Btail2tail3',
                         nanahoshi_epub_navigation_text._get_visible_navigation_text(h1))
        hidden_div = root.find('div')
        hidden_div.tail = 'OUTSIDE_HIDDEN'
        self.assertEqual('', nanahoshi_epub_navigation_text._get_visible_navigation_text(hidden_div))


if __name__ == '__main__':
    unittest.main()
