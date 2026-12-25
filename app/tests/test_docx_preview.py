import hashlib
import io
import stat
import struct
import sys
import unittest
import zipfile
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile
import docx_preview as docx


STYLES_META = docx.METADATA['word/styles.xml']


def styled_archive(styles_xml, body='<w:p><w:pPr><w:pStyle w:val="s0"/></w:pPr><w:r><w:t>Hello</w:t></w:r></w:p>'):
    extra = {
        '[Content_Types].xml': (
            f'<Types xmlns="{docx.CT}">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            f'<Override PartName="/word/document.xml" ContentType="{docx.MAIN_TYPE}"/>'
            f'<Override PartName="/word/styles.xml" ContentType="{STYLES_META[3]}"/>'
            '</Types>'
        ),
        'word/_rels/document.xml.rels': (
            f'<Relationships xmlns="{docx.R}">'
            f'<Relationship Id="r1" Type="{STYLES_META[2]}" Target="styles.xml"/>'
            '</Relationships>'
        ),
        'word/styles.xml': styles_xml,
    }
    return archive(body, extra=extra)


def diamond_styles_xml(depth, mode='pStyle'):
    parts = [f'<w:styles xmlns:w="{docx.W}">']
    for index in range(depth):
        nxt = f's{index + 1}'
        if mode == 'pStyle':
            inner = f'<w:pPr><w:pStyle w:val="{nxt}"/><w:pStyle w:val="{nxt}"/></w:pPr>'
        elif mode == 'basedOn':
            inner = f'<w:basedOn w:val="{nxt}"/><w:basedOn w:val="{nxt}"/>'
        elif mode == 'mixed':
            inner = f'<w:basedOn w:val="{nxt}"/><w:pPr><w:pStyle w:val="{nxt}"/></w:pPr>'
        elif mode == 'cross_kind':
            kind = 'paragraph' if index % 2 == 0 else 'character'
            next_kind = 'paragraph' if (index + 1) % 2 == 0 else 'character'
            if next_kind == 'paragraph':
                inner = f'<w:pPr><w:pStyle w:val="{nxt}"/><w:pStyle w:val="{nxt}"/></w:pPr>'
            else:
                inner = f'<w:rPr><w:rStyle w:val="{nxt}"/><w:rStyle w:val="{nxt}"/></w:rPr>'
            parts.append(f'<w:style w:type="{kind}" w:styleId="s{index}">{inner}</w:style>')
            continue
        else:
            raise ValueError(f'Unknown mode: {mode}')
        parts.append(f'<w:style w:type="paragraph" w:styleId="s{index}">{inner}</w:style>')
    leaf_kind = 'paragraph' if (mode != 'cross_kind' or depth % 2 == 0) else 'character'
    parts.append(f'<w:style w:type="{leaf_kind}" w:styleId="s{depth}"/>')
    parts.append('</w:styles>')
    return ''.join(parts)


def run_with_docx_call_budget(raw, budget):
    calls = 0

    def profile(frame, event, _arg):
        nonlocal calls
        if event == 'call' and frame.f_code.co_filename == docx.__file__:
            calls += 1
            if calls > budget:
                raise AssertionError(f'docx_preview exceeded linear call budget ({calls} > {budget})')

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        result = docx.extract_docx_preview(raw)
    finally:
        sys.setprofile(previous)
    return result, calls


def reference_check_styles(styles_spec, default_index, body_refs, max_depth):
    """Unmemoized reference oracle matching base docx_preview style semantics."""
    # styles_spec: list of (kind, edges, bad_prop, bad_tag)
    # edges: list of ('basedOn' | 'pStyle' | 'rStyle', target_id)
    by_id = {f's{i}': spec for i, spec in enumerate(styles_spec)}
    defaults = {}
    if default_index is not None and 0 <= default_index < len(styles_spec):
        defaults[styles_spec[default_index][0]] = f's{default_index}'

    def check(identity, kind, chain=()):
        if identity in chain or len(chain) >= max_depth:
            raise ValueError('DOCX style inheritance cycle or depth limit')
        if identity not in by_id:
            raise ValueError('Unresolved DOCX style: ' + str(identity))
        style_kind, edges, bad_prop, bad_tag = by_id[identity]
        if style_kind != kind:
            raise ValueError('DOCX style type mismatch')
        for edge_kind, target in edges:
            if edge_kind == 'basedOn':
                check(target, kind, chain + (identity,))
            elif edge_kind == 'pStyle':
                check(target, 'paragraph', chain + (identity,))
            else:
                check(target, 'character', chain + (identity,))
        if bad_prop:
            raise ValueError('Unsupported DOCX property: ' + docx.Q + 'vanish')
        if bad_tag:
            raise ValueError('Unsupported DOCX used style: ' + docx.Q + 'tblPr')

    for kind, identity in defaults.items():
        if kind in ('paragraph', 'character'):
            check(identity, kind)
    for ref_kind, target in body_refs:
        check(target, ref_kind)


def build_styles_and_body_from_spec(styles_spec, default_index, body_refs):
    parts = [f'<w:styles xmlns:w="{docx.W}">']
    for idx, (kind, edges, bad_prop, bad_tag) in enumerate(styles_spec):
        default_attr = ' w:default="1"' if idx == default_index else ''
        children = []
        for edge_kind, target in edges:
            if edge_kind == 'basedOn':
                children.append(f'<w:basedOn w:val="{target}"/>')
            elif edge_kind == 'pStyle':
                children.append(f'<w:pPr><w:pStyle w:val="{target}"/></w:pPr>')
            else:
                children.append(f'<w:rPr><w:rStyle w:val="{target}"/></w:rPr>')
        if bad_prop:
            children.append('<w:rPr><w:vanish/></w:rPr>')
        if bad_tag:
            children.append('<w:tblPr/>')
        parts.append(f'<w:style w:type="{kind}"{default_attr} w:styleId="s{idx}">{"".join(children)}</w:style>')
    parts.append('</w:styles>')
    paragraphs = []
    for ref_kind, target in body_refs:
        if ref_kind == 'paragraph':
            paragraphs.append(f'<w:p><w:pPr><w:pStyle w:val="{target}"/></w:pPr><w:r><w:t>x</w:t></w:r></w:p>')
        else:
            paragraphs.append(f'<w:p><w:r><w:rPr><w:rStyle w:val="{target}"/></w:rPr><w:t>x</w:t></w:r></w:p>')
    if not paragraphs:
        paragraphs.append('<w:p><w:r><w:t>x</w:t></w:r></w:p>')
    return ''.join(parts), ''.join(paragraphs)


def _style_graph_strategy():
    @st.composite
    def _gen(draw):
        n = draw(st.integers(min_value=1, max_value=6))
        targets = [f's{i}' for i in range(n)] + ['missing']
        edge_st = st.tuples(
            st.sampled_from(('basedOn', 'pStyle', 'rStyle')),
            st.sampled_from(targets),
        )
        styles_spec = []
        for _ in range(n):
            kind = draw(st.sampled_from(('paragraph', 'character')))
            edges = draw(st.lists(edge_st, min_size=0, max_size=3))
            bad_prop = draw(st.booleans())
            bad_tag = draw(st.booleans())
            styles_spec.append((kind, edges, bad_prop, bad_tag))
        default_index = draw(st.one_of(st.none(), st.integers(min_value=0, max_value=n - 1)))
        body_refs = draw(st.lists(
            st.tuples(st.sampled_from(('paragraph', 'character')), st.sampled_from(targets)),
            min_size=1,
            max_size=3,
        ))
        max_depth = draw(st.integers(min_value=2, max_value=5))
        return styles_spec, default_index, body_refs, max_depth

    return _gen()


def _dag_strategy():
    @st.composite
    def _gen(draw):
        depth = draw(st.integers(min_value=2, max_value=10))
        edges_by_node = []
        for idx in range(depth):
            edge_count = draw(st.integers(min_value=1, max_value=3))
            edges = []
            for _ in range(edge_count):
                edge_kind = draw(st.sampled_from(('basedOn', 'pStyle')))
                target = draw(st.integers(min_value=idx + 1, max_value=depth))
                edges.append((edge_kind, f's{target}'))
            edges_by_node.append(edges)
        return depth, edges_by_node

    return _gen()


def archive(body='<w:p><w:r><w:t>Synthetic “book” 123 café é.</w:t></w:r></w:p>', *, extra=None, document=None, comment=b''):
    parts = {
        '[Content_Types].xml': f'<Types xmlns="{docx.CT}"><Override PartName="/word/document.xml" ContentType="{docx.MAIN_TYPE}"/></Types>',
        '_rels/.rels': f'<Relationships xmlns="{docx.R}"><Relationship Id="r1" Type="{docx.OFFICE}officeDocument" Target="word/document.xml"/></Relationships>',
        'word/document.xml': document or f'<w:document xmlns:w="{docx.W}"><w:body>{body}</w:body></w:document>',
    }
    parts.update(extra or {})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as output:
        output.comment = comment
        for name, value in parts.items():
            output.writestr(name, value)
    return buffer.getvalue()


class DocxPreviewTests(unittest.TestCase):
    def test_synthetic_producer_shaped_package(self):
        # Synthetic shape only: not output qualified against Word/LibreOffice.
        extra = {}
        overrides = f'<Override PartName="/word/document.xml" ContentType="{docx.MAIN_TYPE}"/>'
        package = f'<Relationship Id="main" Type="{docx.OFFICE}officeDocument" Target="word/document.xml"/>'
        relationships = ''
        for index, (name, (ns, root, relation, content_type)) in enumerate(docx.METADATA.items()):
            extra[name] = f'<{root} xmlns="{ns}"/>'
            overrides += f'<Override PartName="/{name}" ContentType="{content_type}"/>'
            target = name if name.startswith('docProps/') else name.removeprefix('word/')
            entry = f'<Relationship Id="meta{index}" Type="{relation}" Target="{target}"/>'
            if name.startswith('docProps/'):
                package += entry
            else:
                relationships += entry
        extra['word/styles.xml'] = f'''<w:styles xmlns:w="{docx.W}">
          <w:docDefaults><w:rPrDefault><w:rPr><w:sz w:val="22"/></w:rPr></w:rPrDefault></w:docDefaults>
          <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
          <w:style w:type="paragraph" w:styleId="Heading1"><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/></w:pPr></w:style>
          <w:style w:type="paragraph" w:styleId="UnusedList"><w:pPr><w:numPr><w:numId w:val="1"/></w:numPr></w:pPr></w:style>
        </w:styles>'''
        extra['word/settings.xml'] = f'<w:settings xmlns:w="{docx.W}"><w:zoom w:percent="100"/><w:compat/></w:settings>'
        extra['word/fontTable.xml'] = f'<w:fonts xmlns:w="{docx.W}"><w:font w:name="Calibri"><w:family w:val="swiss"/></w:font></w:fonts>'
        extra['word/numbering.xml'] = f'<w:numbering xmlns:w="{docx.W}"><w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:numFmt w:val="decimal"/></w:lvl></w:abstractNum></w:numbering>'
        extra['docProps/core.xml'] = '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Synthetic</dc:title></cp:coreProperties>'
        extra['docProps/app.xml'] = '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Synthetic fixture</Application></Properties>'
        extra['word/theme/theme1.xml'] = '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Synthetic"><a:themeElements><a:clrScheme name="Synthetic"/></a:themeElements></a:theme>'
        extra['[Content_Types].xml'] = f'<Types xmlns="{docx.CT}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>{overrides}</Types>'
        extra['_rels/.rels'] = f'<Relationships xmlns="{docx.R}">{package}</Relationships>'
        extra['word/_rels/document.xml.rels'] = f'<Relationships xmlns="{docx.R}">{relationships}</Relationships>'
        body = '<w:p w:rsidR="12345678"><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:bookmarkStart w:id="0" w:name="title"/><w:r><w:rPr><w:b/><w:color w:val="123456"/></w:rPr><w:t>Chapter 42</w:t></w:r><w:bookmarkEnd w:id="0"/></w:p><w:p><w:proofErr w:type="spellStart"/><w:r><w:t>“Hello,” café é 001 — 世界.</w:t><w:br w:type="textWrapping"/><w:lastRenderedPageBreak/><w:t>Next.</w:t></w:r></w:p><w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:bottom="1440"/></w:sectPr>'
        self.assertEqual(docx.extract_docx_preview(archive(body, extra=extra))['text'], 'Chapter 42\n\n“Hello,” café é 001 — 世界.\nNext.')
        for dangerous in ('<w:vanish/>', '<w:webHidden/>', '<w:specVanish/>', '<w:numPr/>', '<w:rPrChange/>'):
            bad = dict(extra)
            bad['word/styles.xml'] = extra['word/styles.xml'].replace('<w:keepNext/>', dangerous)
            with self.subTest(dangerous=dangerous), self.assertRaises(ValueError):
                docx.extract_docx_preview(archive(body, extra=bad))
            # Inheritance into the used heading must also refuse.
            bad['word/styles.xml'] = extra['word/styles.xml'].replace('<w:name w:val="Normal"/>', '<w:rPr>' + dangerous + '</w:rPr>')
            with self.assertRaises(ValueError):
                docx.extract_docx_preview(archive(body, extra=bad))
        bad = dict(extra)
        bad['word/styles.xml'] = extra['word/styles.xml'].replace('<w:name w:val="Normal"/>', '<w:basedOn w:val="Heading1"/>')
        with self.assertRaisesRegex(ValueError, 'cycle'):
            docx.extract_docx_preview(archive(body, extra=bad))
        bad = dict(extra)
        bad['word/settings.xml'] = extra['word/settings.xml'].replace('<w:compat/>', '<w:trackRevisions/>')
        with self.assertRaisesRegex(ValueError, 'trackRevisions'):
            docx.extract_docx_preview(archive(body, extra=bad))

    def test_known_metadata_requires_correct_root_and_safe_xml(self):
        for name in docx.METADATA:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'metadata root'):
                docx.extract_docx_preview(archive(extra={name: '<x/>'}))

    def test_truncated_member_error_is_a_malformed_input_refusal(self):
        raw = archive()
        with patch.object(docx.zipfile.ZipFile, 'open', side_effect=EOFError('truncated member')):
            with self.assertRaisesRegex(ValueError, 'Malformed DOCX ZIP/XML'):
                docx.extract_docx_preview(raw)

    def test_zip_directory_bounds_precede_library_index_allocation(self):
        raw = bytearray(archive())
        end = raw.rfind(b'PK\x05\x06')
        struct.pack_into('<HH', raw, end + 8, 257, 257)
        with patch.object(docx.zipfile, 'ZipFile', side_effect=AssertionError('unbounded index')):
            with self.assertRaisesRegex(ValueError, 'ZIP directory'):
                docx.extract_docx_preview(bytes(raw))

    def test_duplicate_encrypted_symlink_and_unsupported_compression(self):
        for kind in ('duplicate', 'encrypted', 'symlink', 'compression', 'count'):
            raw = bytearray(archive())
            central = raw.index(b'PK\x01\x02')
            if kind == 'encrypted':
                struct.pack_into('<H', raw, central + 8, 1)
            elif kind == 'symlink':
                struct.pack_into('<I', raw, central + 38, (stat.S_IFLNK | 0o777) << 16)
            elif kind == 'compression':
                struct.pack_into('<H', raw, central + 10, 99)
            elif kind == 'count':
                end = raw.rfind(b'PK\x05\x06')
                struct.pack_into('<HH', raw, end + 8, 1, 1)
            else:
                buffer = io.BytesIO(raw)
                with zipfile.ZipFile(buffer, 'a') as output:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        output.writestr('word/document.xml', '<x/>')
                raw = buffer.getvalue()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                docx.extract_docx_preview(bytes(raw))

    def test_exact_text_and_source_binding(self):
        raw = archive('<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Chapter 42</w:t></w:r></w:p>'
                      '<w:p/><w:p><w:r><w:t xml:space="preserve"> “Hello,” café é 001 </w:t><w:tab/><w:t>&lt;tag&gt;</w:t><w:br/><w:t>Next.</w:t></w:r></w:p>')
        result = docx.extract_docx_preview(raw)
        expected = 'Chapter 42\n\n\n\n “Hello,” café é 001 \t<tag>\nNext.'
        self.assertEqual(expected, result['text'])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), result['original_sha256'])
        self.assertEqual(hashlib.sha256(expected.encode()).hexdigest(), result['text_sha256'])
        self.assertEqual(result, docx.extract_docx_preview(raw))
        self.assertTrue(result['warnings'])

    def test_ambiguous_body_structures_are_specific_refusals(self):
        for name in ('tbl', 'footnoteReference', 'endnoteReference', 'ins', 'del', 'moveFrom', 'moveTo',
                     'commentRangeStart', 'headerReference', 'footerReference', 'fldSimple', 'fldChar',
                     'instrText', 'txbxContent', 'drawing', 'pict', 'hyperlink', 'unknown'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                docx.extract_docx_preview(archive(f'<w:p><w:r><w:t>Safe</w:t><w:{name}/></w:r></w:p>'))

    def test_unsupported_package_parts_are_never_silently_omitted(self):
        for name in ('word/footnotes.xml', 'word/endnotes.xml', 'word/comments.xml', 'word/header1.xml',
                     'word/footer1.xml', 'word/vbaProject.bin',
                     'word/media/image.png', 'unknown.xml'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Unsupported DOCX package part'):
                docx.extract_docx_preview(archive(extra={name: '<x/>'}))

    def test_unsafe_paths(self):
        for name in ('../evil.xml', '/evil.xml', 'C:/evil.xml', 'word\\evil.xml', 'word/./evil.xml',
                     'word//evil.xml', 'WORD/DOCUMENT.XML'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Unsafe or duplicate'):
                raw = archive(extra={name.replace('\\', '/'): '<x/>'})
                if '\\' in name:
                    raw = raw.replace(name.replace('\\', '/').encode(), name.encode())
                docx.extract_docx_preview(raw)

    def test_entities_encoding_and_malformed_xml(self):
        for document in ('<!DOCTYPE x [<!ENTITY x "boom">]><x>&x;</x>',
                         '<!DOCTYPE x SYSTEM "file:///private"><x/>',
                         '<?xml version="1.0" encoding="UTF-16"?><x/>',
                         '<x>', '<!--ignored--><x/>', '<?instruction unsafe?><x/>'):
            with self.subTest(document=document), self.assertRaises(ValueError):
                docx.extract_docx_preview(archive(document=document))
        with self.assertRaisesRegex(ValueError, 'UTF-8'):
            docx.extract_docx_preview(archive(document='<x/>'.encode('utf-16')))

    def test_relationships_do_not_fetch_or_traverse(self):
        for target in ('https://example.invalid/source', '../document.xml', '/word/document.xml'):
            xml = f'<Relationships xmlns="{docx.R}"><Relationship Id="r1" Type="{docx.OFFICE}officeDocument" Target="{target}"/></Relationships>'
            with self.subTest(target=target), self.assertRaises(ValueError):
                docx.extract_docx_preview(archive(extra={'_rels/.rels': xml}))
        xml = f'<Relationships xmlns="{docx.R}"><Relationship Id="r2" Type="external" Target="https://example.invalid" TargetMode="External"/></Relationships>'
        with self.assertRaises(ValueError):
            docx.extract_docx_preview(archive(extra={'word/_rels/document.xml.rels': xml}))

    def test_bounds_and_malformed_zip(self):
        raw = archive()
        for setting in ('MAX_ARCHIVE', 'MAX_ENTRIES', 'MAX_EXPANDED', 'MAX_XML', 'MAX_TEXT', 'MAX_DEPTH', 'MAX_NODES', 'MAX_RATIO'):
            with self.subTest(setting=setting), patch.object(docx, setting, 1), self.assertRaises(ValueError):
                docx.extract_docx_preview(raw)
        with self.assertRaises(ValueError):
            docx.extract_docx_preview(b'not a zip')

    def test_hidden_numbering_unknown_attributes_and_empty_text_refuse(self):
        for body in ('<w:p/>', '<w:p w:unknown="1"><w:r><w:t>x</w:t></w:r></w:p>',
                     '<w:p><w:pPr><w:numPr/></w:pPr><w:r><w:t>x</w:t></w:r></w:p>',
                     '<w:p><w:r><w:rPr><w:vanish/></w:rPr><w:t>x</w:t></w:r></w:p>',
                     '<w:p>outside<w:r><w:t>x</w:t></w:r></w:p>'):
            with self.subTest(body=body), self.assertRaises(ValueError):
                docx.extract_docx_preview(archive(body))

    def test_diamond_style_dag_is_linear_and_fast(self):
        for mode in ('pStyle', 'basedOn', 'mixed', 'cross_kind'):
            for depth in (16, 20, 24, 50, 63):
                raw = styled_archive(diamond_styles_xml(depth, mode=mode))
                budget = 40 * depth + 400
                with self.subTest(mode=mode, depth=depth):
                    bounded_result, _calls = run_with_docx_call_budget(raw, budget)
                    result = docx.extract_docx_preview(raw)
                    self.assertEqual(bounded_result, result)
                    self.assertEqual('Hello', result['text'])
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), result['original_sha256'])
                    self.assertEqual(hashlib.sha256(b'Hello').hexdigest(), result['text_sha256'])
                    self.assertEqual(result, docx.extract_docx_preview(raw))
            over_raw = styled_archive(diamond_styles_xml(64, mode=mode))
            with self.subTest(mode=mode, depth=64), self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
                run_with_docx_call_budget(over_raw, 40 * 64 + 400)

    def test_memoized_style_depth_limit_and_override_precedence(self):
        def chain_styles(depth, *, default_at=None):
            parts = [f'<w:styles xmlns:w="{docx.W}">']
            for idx in range(depth):
                default_attr = ' w:default="1"' if idx == default_at else ''
                parts.append(
                    f'<w:style w:type="paragraph"{default_attr} w:styleId="s{idx}">'
                    f'<w:basedOn w:val="s{idx + 1}"/></w:style>'
                )
            parts.append(f'<w:style w:type="paragraph" w:styleId="s{depth}"/>')
            parts.append('</w:styles>')
            return ''.join(parts)

        # Exact MAX_DEPTH boundary: 63 hops succeed, 64 hops refuse.
        self.assertEqual('Hello', docx.extract_docx_preview(styled_archive(chain_styles(63)))['text'])
        with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
            docx.extract_docx_preview(styled_archive(chain_styles(64)))

        # Shallow default style memoized first must not hide a later depth overflow.
        styles_with_default = chain_styles(64, default_at=30)
        body_ok = '<w:p><w:pPr><w:pStyle w:val="s1"/></w:pPr><w:r><w:t>Hello</w:t></w:r></w:p>'
        self.assertEqual('Hello', docx.extract_docx_preview(styled_archive(styles_with_default, body_ok))['text'])
        with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
            docx.extract_docx_preview(styled_archive(styles_with_default))

        # Shallow first paragraph memoizing s30 must not hide depth overflow in a later paragraph.
        two_para_body = (
            '<w:p><w:pPr><w:pStyle w:val="s30"/></w:pPr><w:r><w:t>First</w:t></w:r></w:p>'
            '<w:p><w:pPr><w:pStyle w:val="s0"/></w:pPr><w:r><w:t>Second</w:t></w:r></w:p>'
        )
        with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
            docx.extract_docx_preview(styled_archive(chain_styles(64), two_para_body))

        # Asymmetric diamond: short branch s0->s2 memoizes s2 before longer branch s0->s1->s2 overflows.
        def asymmetric_diamond(tail_edges):
            parts = [
                f'<w:styles xmlns:w="{docx.W}">',
                '<w:style w:type="paragraph" w:styleId="s0">'
                '<w:basedOn w:val="s2"/><w:pPr><w:pStyle w:val="s1"/></w:pPr></w:style>',
                '<w:style w:type="paragraph" w:styleId="s1"><w:basedOn w:val="s2"/></w:style>',
            ]
            for idx in range(tail_edges):
                parts.append(
                    f'<w:style w:type="paragraph" w:styleId="s{idx + 2}">'
                    f'<w:basedOn w:val="s{idx + 3}"/></w:style>'
                )
            parts.append(f'<w:style w:type="paragraph" w:styleId="s{tail_edges + 2}"/>')
            parts.append('</w:styles>')
            return ''.join(parts)

        self.assertEqual('Hello', docx.extract_docx_preview(styled_archive(asymmetric_diamond(61)))['text'])
        with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
            docx.extract_docx_preview(styled_archive(asymmetric_diamond(62)))

        # Tall child before short leaf: cached height must keep the max child height, not the last child height.
        tall_then_short_parts = [
            f'<w:styles xmlns:w="{docx.W}">',
            '<w:style w:type="paragraph" w:styleId="top"><w:basedOn w:val="top2"/></w:style>',
            '<w:style w:type="paragraph" w:styleId="top2"><w:basedOn w:val="mid"/></w:style>',
            '<w:style w:type="paragraph" w:styleId="mid">'
            '<w:basedOn w:val="t0"/><w:pPr><w:pStyle w:val="leaf"/></w:pPr></w:style>',
            '<w:style w:type="paragraph" w:styleId="leaf"/>',
        ]
        for idx in range(61):
            tall_then_short_parts.append(
                f'<w:style w:type="paragraph" w:styleId="t{idx}"><w:basedOn w:val="t{idx + 1}"/></w:style>'
            )
        tall_then_short_parts.append('<w:style w:type="paragraph" w:styleId="t61"/></w:styles>')
        tall_then_short_body = (
            '<w:p><w:pPr><w:pStyle w:val="mid"/></w:pPr><w:r><w:t>First</w:t></w:r></w:p>'
            '<w:p><w:pPr><w:pStyle w:val="top"/></w:pPr><w:r><w:t>Second</w:t></w:r></w:p>'
        )
        with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
            docx.extract_docx_preview(styled_archive(''.join(tall_then_short_parts), tall_then_short_body))

        # Iterative property validation preserves document-order error precedence, including nested containers.
        order_body = '<w:p><w:pPr><w:pStyle w:val="missing"/><w:vanish/></w:pPr><w:r><w:t>Hello</w:t></w:r></w:p>'
        with self.assertRaisesRegex(ValueError, 'Unresolved DOCX style: missing'):
            docx.extract_docx_preview(styled_archive(f'<w:styles xmlns:w="{docx.W}"/>', order_body))
        nested_order_body = (
            '<w:p><w:pPr><w:pPr><w:pStyle w:val="missing"/><w:vanish/></w:pPr></w:pPr>'
            '<w:r><w:t>Hello</w:t></w:r></w:p>'
        )
        with self.assertRaisesRegex(ValueError, 'Unresolved DOCX style: missing'):
            docx.extract_docx_preview(styled_archive(f'<w:styles xmlns:w="{docx.W}"/>', nested_order_body))

        # Iterative property validation refuses stray text on both root and nested property elements.
        with self.assertRaisesRegex(ValueError, 'text outside a text run'):
            docx.validate_properties(
                docx.parse_xml(f'<w:pPr xmlns:w="{docx.W}">stray</w:pPr>'.encode('utf-8')),
                lambda _value, _kind: None,
            )
        nested_text_body = '<w:p><w:pPr><w:b>stray</w:b></w:pPr><w:r><w:t>Hello</w:t></w:r></w:p>'
        with self.assertRaisesRegex(ValueError, 'text outside a text run'):
            docx.extract_docx_preview(styled_archive(f'<w:styles xmlns:w="{docx.W}"/>', nested_text_body))

        # Cache hit must return stored height (not 0), and pStyle edges must propagate height.
        for edge_mode in ('basedOn', 'pStyle'):
            def edge(target, mode=edge_mode):
                if mode == 'basedOn':
                    return f'<w:basedOn w:val="{target}"/>'
                return f'<w:pPr><w:pStyle w:val="{target}"/></w:pPr>'

            height_parts = [
                f'<w:styles xmlns:w="{docx.W}">',
                f'<w:style w:type="paragraph" w:styleId="gp">{edge("p")}</w:style>',
                f'<w:style w:type="paragraph" w:styleId="p">{edge("mid")}</w:style>',
            ]
            for idx in range(62):
                sid = 'mid' if idx == 0 else f't{idx}'
                height_parts.append(f'<w:style w:type="paragraph" w:styleId="{sid}">{edge(f"t{idx + 1}")}</w:style>')
            height_parts.append('<w:style w:type="paragraph" w:styleId="t62"/></w:styles>')
            height_body = (
                '<w:p><w:pPr><w:pStyle w:val="mid"/></w:pPr><w:r><w:t>1</w:t></w:r></w:p>'
                '<w:p><w:pPr><w:pStyle w:val="p"/></w:pPr><w:r><w:t>2</w:t></w:r></w:p>'
                '<w:p><w:pPr><w:pStyle w:val="gp"/></w:pPr><w:r><w:t>3</w:t></w:r></w:p>'
            )
            with self.subTest(height_prop_mode=edge_mode), self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
                docx.extract_docx_preview(styled_archive(''.join(height_parts), height_body))

        # Memoization must persist across body paragraphs and for height-0 leaf styles.
        repeated_body = ''.join(
            '<w:p><w:pPr><w:pStyle w:val="s0"/></w:pPr><w:r><w:t>a</w:t></w:r></w:p>'
            for _ in range(50)
        )
        repeated_raw = styled_archive(diamond_styles_xml(63, mode='pStyle'), repeated_body)
        run_with_docx_call_budget(repeated_raw, 40 * 63 + 50 * 20 + 400)
        leaf_styles = (
            f'<w:styles xmlns:w="{docx.W}">'
            '<w:style w:type="paragraph" w:styleId="leaf"><w:rPr><w:b/></w:rPr></w:style>'
            '</w:styles>'
        )
        leaf_body = ''.join(
            '<w:p><w:pPr><w:pStyle w:val="leaf"/></w:pPr><w:r><w:t>a</w:t></w:r></w:p>'
            for _ in range(60)
        )
        leaf_raw = styled_archive(leaf_styles, leaf_body)
        leaf_calls_seen = 0
        orig_validate = docx.validate_properties

        def counting_validate(node, check_style):
            nonlocal leaf_calls_seen
            leaf_calls_seen += 1
            return orig_validate(node, check_style)

        with patch.object(docx, 'validate_properties', side_effect=counting_validate):
            docx.extract_docx_preview(leaf_raw)
        # 60 body <w:pPr> calls + 1 validated leaf <w:rPr> call (not 60).
        self.assertEqual(61, leaf_calls_seen)

        # Unsupported style child tag (outside STYLE_METADATA_TAGS) must be refused on used styles.
        bad_tag_styles = (
            f'<w:styles xmlns:w="{docx.W}">'
            '<w:style w:type="paragraph" w:styleId="s0"><w:tblPr/></w:style>'
            '</w:styles>'
        )
        with self.assertRaisesRegex(ValueError, 'Unsupported DOCX used style: .*tblPr'):
            docx.extract_docx_preview(styled_archive(bad_tag_styles))

        # Type mismatch on an already-memoized style still raises type mismatch, even when depth would overflow.
        mismatch_styles = (
            f'<w:styles xmlns:w="{docx.W}">'
            '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="s1"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="s1"><w:basedOn w:val="s2"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="s2"><w:basedOn w:val="s3"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="s3"><w:basedOn w:val="s4"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="s4"><w:basedOn w:val="s5"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="s5"/>'
            '<w:style w:type="paragraph" w:styleId="r0"><w:basedOn w:val="r1"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="r1"><w:rPr><w:rStyle w:val="s0"/></w:rPr></w:style>'
            '</w:styles>'
        )
        mismatch_body = (
            '<w:p><w:pPr><w:pStyle w:val="s0"/></w:pPr><w:r><w:t>First</w:t></w:r></w:p>'
            '<w:p><w:pPr><w:pStyle w:val="r0"/></w:pPr><w:r><w:t>Second</w:t></w:r></w:p>'
        )
        with patch.object(docx, 'MAX_DEPTH', 6), self.assertRaisesRegex(ValueError, 'type mismatch'):
            docx.extract_docx_preview(styled_archive(mismatch_styles, mismatch_body))

        # Invalid properties on a shared diamond leaf, parent, or second branch cannot be hidden by a valid child/sibling.
        for bad_styles in (
            # Valid child overrides with <w:b/> while shared leaf carries <w:vanish/>.
            f'<w:styles xmlns:w="{docx.W}">'
            '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="a"/><w:pPr><w:pStyle w:val="b"/></w:pPr><w:rPr><w:b/></w:rPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="a"><w:basedOn w:val="leaf"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="b"><w:basedOn w:val="leaf"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="leaf"><w:rPr><w:vanish/></w:rPr></w:style>'
            '</w:styles>',
            # Valid parent, invalid child.
            f'<w:styles xmlns:w="{docx.W}">'
            '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="leaf"/><w:pPr><w:numPr/></w:pPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="leaf"><w:rPr><w:b/></w:rPr></w:style>'
            '</w:styles>',
            # Branch a memoizes leaf first, branch b carries invalid property.
            f'<w:styles xmlns:w="{docx.W}">'
            '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="a"/><w:pPr><w:pStyle w:val="b"/></w:pPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="a"><w:basedOn w:val="leaf"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="b"><w:basedOn w:val="leaf"/><w:rPr><w:vanish/></w:rPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="leaf"/>'
            '</w:styles>',
        ):
            with self.subTest(bad_styles=bad_styles), self.assertRaisesRegex(ValueError, 'Unsupported DOCX property'):
                docx.extract_docx_preview(styled_archive(bad_styles))

        # Unused style with a cycle and unsupported property remains ignored.
        unused_bad = (
            f'<w:styles xmlns:w="{docx.W}">'
            '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="s1"/><w:pPr><w:pStyle w:val="s1"/></w:pPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="s1"/>'
            '<w:style w:type="paragraph" w:styleId="UnusedBad"><w:basedOn w:val="UnusedBad"/><w:rPr><w:vanish/></w:rPr></w:style>'
            '</w:styles>'
        )
        self.assertEqual('Hello', docx.extract_docx_preview(styled_archive(unused_bad))['text'])

    def test_style_cycles_and_direct_checker_reuse(self):
        cycle_cases = {
            'self_cycle': (
                f'<w:styles xmlns:w="{docx.W}">'
                '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="s0"/></w:style>'
                '</w:styles>'
            ),
            'two_cycle': (
                f'<w:styles xmlns:w="{docx.W}">'
                '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="s1"/></w:style>'
                '<w:style w:type="paragraph" w:styleId="s1"><w:basedOn w:val="s0"/></w:style>'
                '</w:styles>'
            ),
            'cross_kind_cycle': (
                f'<w:styles xmlns:w="{docx.W}">'
                '<w:style w:type="paragraph" w:styleId="s0"><w:rPr><w:rStyle w:val="c0"/></w:rPr></w:style>'
                '<w:style w:type="character" w:styleId="c0"><w:pPr><w:pStyle w:val="s0"/></w:pPr></w:style>'
                '</w:styles>'
            ),
            'diamond_into_cycle': (
                f'<w:styles xmlns:w="{docx.W}">'
                '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="a"/><w:pPr><w:pStyle w:val="b"/></w:pPr></w:style>'
                '<w:style w:type="paragraph" w:styleId="a"><w:basedOn w:val="c"/></w:style>'
                '<w:style w:type="paragraph" w:styleId="b"><w:basedOn w:val="c"/></w:style>'
                '<w:style w:type="paragraph" w:styleId="c"><w:basedOn w:val="d"/></w:style>'
                '<w:style w:type="paragraph" w:styleId="d"><w:basedOn w:val="c"/></w:style>'
                '</w:styles>'
            ),
            'second_branch_cycle_after_memoized_leaf': (
                f'<w:styles xmlns:w="{docx.W}">'
                '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="a"/><w:pPr><w:pStyle w:val="b"/></w:pPr></w:style>'
                '<w:style w:type="paragraph" w:styleId="a"><w:basedOn w:val="leaf"/></w:style>'
                '<w:style w:type="paragraph" w:styleId="b"><w:basedOn w:val="leaf"/><w:pPr><w:pStyle w:val="c"/></w:pPr></w:style>'
                '<w:style w:type="paragraph" w:styleId="c"><w:basedOn w:val="b"/></w:style>'
                '<w:style w:type="paragraph" w:styleId="leaf"/>'
                '</w:styles>'
            ),
        }
        for name, styles_xml in cycle_cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'cycle'):
                docx.extract_docx_preview(styled_archive(styles_xml))

        # Direct get_style_checker reuse across caught errors and synthetic chains.
        styles_root = docx.parse_xml((
            f'<w:styles xmlns:w="{docx.W}">'
            '<w:style w:type="paragraph" w:styleId="s0"><w:basedOn w:val="s1"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="s1"><w:basedOn w:val="s2"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="s2"><w:basedOn w:val="s3"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="s3"/>'
            '<w:style w:type="paragraph" w:styleId="bad"><w:basedOn w:val="bad"/></w:style>'
            '<w:style w:type="paragraph" w:styleId="partial_bad">'
            '<w:basedOn w:val="s3"/><w:rPr><w:vanish/></w:rPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="cyc_after_leaf">'
            '<w:basedOn w:val="s3"/><w:pPr><w:pStyle w:val="cyc_back"/></w:pPr></w:style>'
            '<w:style w:type="paragraph" w:styleId="cyc_back"><w:basedOn w:val="cyc_after_leaf"/></w:style>'
            '</w:styles>'
        ).encode('utf-8'))
        with patch.object(docx, 'MAX_DEPTH', 3):
            checker = docx.get_style_checker({'word/styles.xml': styles_root})
            with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
                checker('s0', 'paragraph')
            self.assertIsNone(checker('s1', 'paragraph'))
            with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
                checker('s0', 'paragraph')
            with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
                checker('bad', 'paragraph')
            self.assertIsNone(checker('s1', 'paragraph'))
            with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
                checker('s2', 'paragraph', chain=('s3',))
            # Synthetic chain length counts toward MAX_DEPTH.
            with self.assertRaisesRegex(ValueError, 'cycle or depth limit'):
                checker('s2', 'paragraph', chain=('u', 'v'))
            # Partial child validation before an error must never poison the memo.
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, 'Unsupported DOCX property'):
                    checker('partial_bad', 'paragraph')

        # Active set must remove only the finished node, not ancestors, so cycles stop immediately.
        full_checker = docx.get_style_checker({'word/styles.xml': styles_root})
        cyc_calls = 0

        def cyc_profile(frame, event, _arg):
            nonlocal cyc_calls
            if event == 'call' and frame.f_code.co_filename == docx.__file__:
                cyc_calls += 1

        previous = sys.getprofile()
        sys.setprofile(cyc_profile)
        try:
            with self.assertRaisesRegex(ValueError, 'cycle'):
                full_checker('cyc_after_leaf', 'paragraph')
        finally:
            sys.setprofile(previous)
        self.assertLessEqual(cyc_calls, 16)

    def test_nested_property_containers_in_deep_style_chain_do_not_recurse_overflow(self):
        nest = 25
        depth = 45
        parts = [f'<w:styles xmlns:w="{docx.W}">']
        for idx in range(depth):
            inner = '<w:pPr>' * nest + f'<w:pStyle w:val="s{idx + 1}"/>' + '</w:pPr>' * nest
            parts.append(f'<w:style w:type="paragraph" w:styleId="s{idx}">{inner}</w:style>')
        parts.append(f'<w:style w:type="paragraph" w:styleId="s{depth}"/>')
        parts.append('</w:styles>')
        result = docx.extract_docx_preview(styled_archive(''.join(parts)))
        self.assertEqual('Hello', result['text'])


class DocxStylePropertyTests(unittest.TestCase):
    @example(graph=(
        # Asymmetric diamond: short s0->s2 memoizes s2 (height 1) before s0->s1->s2 overflows max_depth=3.
        [
            ('paragraph', [('basedOn', 's2'), ('pStyle', 's1')], False, False),
            ('paragraph', [('basedOn', 's2')], False, False),
            ('paragraph', [('basedOn', 's3')], False, False),
            ('paragraph', [], False, False),
        ],
        None,
        [('paragraph', 's0')],
        3,
    ))
    @example(graph=(
        # Default style memoizes s1 at depth 0 before body references s0->s1->s2 at max_depth=2.
        [
            ('paragraph', [('basedOn', 's1')], False, False),
            ('paragraph', [('basedOn', 's2')], False, False),
            ('paragraph', [], False, False),
        ],
        1,
        [('paragraph', 's0')],
        2,
    ))
    @example(graph=(
        # Type mismatch beats memoized depth overflow on an already-cached paragraph style.
        [
            ('paragraph', [('basedOn', 's1')], False, False),
            ('paragraph', [('basedOn', 's2')], False, False),
            ('paragraph', [], False, False),
            ('paragraph', [('rStyle', 's0')], False, False),
        ],
        None,
        [('paragraph', 's0'), ('paragraph', 's3')],
        3,
    ))
    @example(graph=(
        # Tall child precedes short leaf on s1 (memoized at depth 0), then s0->s1 overflows max_depth=3.
        [
            ('paragraph', [('basedOn', 's1')], False, False),
            ('paragraph', [('basedOn', 's2'), ('pStyle', 's3')], False, False),
            ('paragraph', [('basedOn', 's3')], False, False),
            ('paragraph', [], False, False),
        ],
        None,
        [('paragraph', 's1'), ('paragraph', 's0')],
        3,
    ))
    @example(graph=(
        # Cross-kind cycle between paragraph and character styles.
        [
            ('paragraph', [('rStyle', 's1')], False, False),
            ('character', [('pStyle', 's0')], False, False),
        ],
        None,
        [('paragraph', 's0')],
        4,
    ))
    @given(graph=_style_graph_strategy())
    def test_style_graph_matches_unmemoized_reference(self, graph):
        styles_spec, default_index, body_refs, max_depth = graph
        styles_xml, body_xml = build_styles_and_body_from_spec(styles_spec, default_index, body_refs)
        styles_root = docx.parse_xml(styles_xml.encode('utf-8'))
        expected_error = None
        try:
            reference_check_styles(styles_spec, default_index, body_refs, max_depth)
        except ValueError as error:
            expected_error = str(error)
        with patch.object(docx, 'MAX_DEPTH', max_depth):
            if expected_error is not None:
                with self.assertRaises(ValueError) as caught:
                    checker = docx.get_style_checker({'word/styles.xml': styles_root})
                    for ref_kind, target in body_refs:
                        checker(target, ref_kind)
                self.assertEqual(expected_error, str(caught.exception))
            else:
                checker = docx.get_style_checker({'word/styles.xml': styles_root})
                for ref_kind, target in body_refs:
                    self.assertIsNone(checker(target, ref_kind))
        # Also verify full end-to-end extract_docx_preview against default MAX_DEPTH.
        raw = styled_archive(styles_xml, body_xml)
        full_error = None
        try:
            reference_check_styles(styles_spec, default_index, body_refs, docx.MAX_DEPTH)
        except ValueError as error:
            full_error = str(error)
        if full_error is not None:
            with self.assertRaises(ValueError) as caught:
                docx.extract_docx_preview(raw)
            self.assertEqual(full_error, str(caught.exception))
        else:
            result = docx.extract_docx_preview(raw)
            self.assertEqual('\n\n'.join(['x'] * len(body_refs)), result['text'])

    @example(dag=(10, [[('pStyle', f's{i + 1}'), ('pStyle', f's{i + 1}')] for i in range(10)]))
    @example(dag=(10, [[('basedOn', f's{i + 1}'), ('basedOn', f's{i + 1}')] for i in range(10)]))
    @given(dag=_dag_strategy())
    def test_style_dag_traversal_stays_linear(self, dag):
        depth, edges_by_node = dag
        styles_spec = [('paragraph', edges, False, False) for edges in edges_by_node]
        styles_spec.append(('paragraph', [], False, False))
        styles_xml, body_xml = build_styles_and_body_from_spec(styles_spec, None, [('paragraph', 's0')])
        raw = styled_archive(styles_xml, body_xml)
        budget = 60 * depth + 400
        result, _calls = run_with_docx_call_budget(raw, budget)
        self.assertEqual('x', result['text'])

    def test_this_modules_property_tests_use_the_bounded_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(2, len(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)
