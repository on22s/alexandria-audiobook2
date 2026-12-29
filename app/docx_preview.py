"""Bounded paragraph/run DOCX extraction with checked styles and inert metadata."""
import hashlib
import io
import json
import re
import stat
import struct
import zipfile
import zlib
from collections import deque
import xml.etree.ElementTree as ET

import xml_namespace_limits
from xml_namespace_limits import check_xml_names

POLICY = 'aa2-docx-body-v2'
POLICY_TEXT = ('Paragraphs and headings remain in body order, separated by two LF characters. '
               'Headings have no added markers. Literal Unicode, punctuation, numbers and spaces '
               'are preserved; tabs become TAB and line breaks become LF. Formatting is not '
               'reproduced. Ambiguous or unsupported structures are refused. This is not full '
               'Word layout fidelity. Consecutive intra-paragraph LF breaks can be interpreted '
               'as paragraph boundaries downstream. Batch DOCX, legacy DOC and PDF are unsupported.')
MAX_ARCHIVE = 16 * 1024**2
MAX_ENTRIES = 256
MAX_EXPANDED = 32 * 1024**2
MAX_XML = 8 * 1024**2
MAX_TEXT = 4 * 1024**2
MAX_DEPTH = 64
MAX_NODES = 200000
# Allow two attributes per node on average for run and paragraph formatting.
MAX_ATTRIBUTES = 400_000
MAX_TAG_ATTRIBUTES = 16_384
# Bound Expat character-data callbacks (e.g. dense numeric charrefs or CDATA
# ']' splits) and cumulative PEP 393 text storage across all DOCX XML parts.
MAX_TEXT_CHUNKS = 400_000
MAX_TEXT_BYTES = 16 * 1024**2
_TEXT_FLUSH_CHUNKS = 1_024
MAX_RATIO = 100
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
R = 'http://schemas.openxmlformats.org/package/2006/relationships'
CT = 'http://schemas.openxmlformats.org/package/2006/content-types'
OFFICE = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
MAIN_TYPE = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'
XML_SPACE = '{http://www.w3.org/XML/1998/namespace}space'
PARTS = {'[Content_Types].xml', '_rels/.rels', 'word/document.xml',
         'word/_rels/document.xml.rels'}
METADATA = {
    'word/' + name + '.xml': (W, name, OFFICE + name,
        'application/vnd.openxmlformats-officedocument.wordprocessingml.' + name + '+xml')
    for name in ('styles', 'settings', 'fontTable', 'webSettings', 'numbering')
}
METADATA['word/fontTable.xml'] = (W, 'fonts', OFFICE + 'fontTable', METADATA['word/fontTable.xml'][3])
METADATA.update({
    'word/theme/theme1.xml': ('http://schemas.openxmlformats.org/drawingml/2006/main', 'theme',
                            OFFICE + 'theme', 'application/vnd.openxmlformats-officedocument.theme+xml'),
    'docProps/core.xml': ('http://schemas.openxmlformats.org/package/2006/metadata/core-properties',
                         'coreProperties', 'http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties',
                         'application/vnd.openxmlformats-package.core-properties+xml'),
    'docProps/app.xml': ('http://schemas.openxmlformats.org/officeDocument/2006/extended-properties',
                        'Properties', OFFICE + 'extended-properties',
                        'application/vnd.openxmlformats-officedocument.extended-properties+xml'),
})
PARTS.update(METADATA)
Q = '{' + W + '}'
HARMLESS_ATTRS = {Q + x for x in ('rsidR', 'rsidRPr', 'rsidRDefault', 'rsidP', 'rsidSect', 'rsidDel')}
HARMLESS_ATTRS.update({
    '{http://schemas.openxmlformats.org/markup-compatibility/2006}Ignorable',
    '{http://schemas.microsoft.com/office/word/2010/wordml}paraId',
    '{http://schemas.microsoft.com/office/word/2010/wordml}textId',
})
PROPERTIES = set(('b bCs i iCs caps smallCaps strike dstrike outline shadow emboss imprint '
    'color spacing w kern position sz szCs highlight u effect bdr shd fitText vertAlign '
    'rtl cs em lang eastAsianLayout snapToGrid rFonts noProof '
    'keepNext keepLines pageBreakBefore widowControl suppressLineNumbers pBdr tabs tab '
    'suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN '
    'bidi adjustRightInd ind contextualSpacing mirrorIndents suppressOverlap jc textDirection '
    'textAlignment textboxTightWrap outlineLvl divId cnfStyle '
    'sectPr type pgSz pgMar paperSrc pgBorders top left bottom right '
    'lnNumType pgNumType cols col formProt vAlign noEndnote titlePg '
    'docGrid printerSettings').split()) - {'printerSettings'}
STYLE_METADATA_TAGS = frozenset(Q + x for x in (
    'name', 'aliases', 'next', 'link', 'autoRedefine',
    'hidden', 'uiPriority', 'semiHidden', 'unhideWhenUsed', 'qFormat', 'locked',
    'personal', 'personalCompose', 'personalReply', 'rsid',
))


def validate_properties(node, check_style):
    require_container(node)
    stack = list(node)[::-1]
    while stack:
        item = stack.pop()
        local = item.tag.removeprefix(Q)
        if local in ('pStyle', 'rStyle'):
            require_structure(item, item.tag, (Q + 'val',))
            check_style(item.get(Q + 'val'), 'paragraph' if local == 'pStyle' else 'character')
        elif local in ('rPr', 'pPr') or local in PROPERTIES:
            if any(not key.startswith(Q) for key in item.attrib):
                raise ValueError('Unsupported DOCX property attributes: ' + item.tag)
        else:
            raise ValueError('Unsupported DOCX property: ' + item.tag)
        require_container(item)
        if len(item):
            stack.extend(list(item)[::-1])


def get_style_checker(parts):
    root = parts.get('word/styles.xml')
    styles, defaults = {}, {}
    if root is not None:
        for style in root.findall(Q + 'style'):
            identity = style.get(Q + 'styleId')
            if not identity or identity in styles:
                raise ValueError('Missing or duplicate DOCX style identity')
            styles[identity] = style
            if style.get(Q + 'default') in ('1', 'true', 'on'):
                kind = style.get(Q + 'type')
                if kind in defaults:
                    raise ValueError('Duplicate DOCX default style')
                defaults[kind] = identity

    heights: dict[str, int] = {}

    def check(identity, kind, chain=()):
        memo = heights if not chain else {}
        active = set(chain)

        def resolve(current, expected_kind, depth):
            if current in active or depth >= MAX_DEPTH:
                raise ValueError('DOCX style inheritance cycle or depth limit')
            if current not in styles:
                # Legacy minimal fixtures have only literal heading labels.
                if root is None and re.fullmatch(r'Heading[1-9]', current or ''):
                    return 0
                raise ValueError('Unresolved DOCX style: ' + str(current))
            style = styles[current]
            if style.get(Q + 'type') != expected_kind:
                raise ValueError('DOCX style type mismatch')
            cached = memo.get(current)
            if cached is not None:
                if depth + cached >= MAX_DEPTH:
                    raise ValueError('DOCX style inheritance cycle or depth limit')
                return cached
            max_child_height = -1

            def check_ref(value, mode):
                nonlocal max_child_height
                child_height = resolve(value, mode, depth + 1)
                if child_height > max_child_height:
                    max_child_height = child_height

            active.add(current)
            for child in style:
                if child.tag == Q + 'basedOn':
                    check_ref(child.get(Q + 'val'), expected_kind)
                elif child.tag in (Q + 'pPr', Q + 'rPr'):
                    validate_properties(child, check_ref)
                elif child.tag not in STYLE_METADATA_TAGS:
                    raise ValueError('Unsupported DOCX used style: ' + child.tag)
            active.remove(current)
            height = max_child_height + 1
            memo[current] = height
            return height

        resolve(identity, kind, len(chain))
    if root is not None:
        for default in root.findall(Q + 'docDefaults'):
            for wrapper in default:
                if wrapper.tag not in (Q + 'rPrDefault', Q + 'pPrDefault'):
                    raise ValueError('Unsupported DOCX style defaults')
                validate_properties(wrapper, check)
    for kind, identity in defaults.items():
        if kind in ('paragraph', 'character'):
            check(identity, kind)
    return check


class BoundedTree(ET.TreeBuilder):
    def __init__(self, *, nodes=0, attributes=0, text_chunks=0, text_bytes=0):
        super().__init__()
        self.depth = 0
        self.nodes = nodes
        self.attributes = attributes
        self.text_chunks = text_chunks
        self.text_bytes = text_bytes
        self._text_buf: list[str] = []
        self._run_chars = 0
        self._run_width = 1

    def start(self, tag, attrs):
        buf = self._text_buf
        if buf:
            super().data(buf[0] if len(buf) == 1 else ''.join(buf))
            buf.clear()
        self._run_chars = 0
        self._run_width = 1
        self.depth += 1
        self.nodes += 1
        if self.depth > MAX_DEPTH or self.nodes > MAX_NODES:
            raise ValueError('DOCX XML exceeds depth or node limit')
        # ElementTree omits namespace declarations. Count every attribute
        # it retains, even if the same name appeared in another part.
        self.attributes += len(attrs)
        if self.attributes > MAX_ATTRIBUTES:
            raise ValueError('DOCX XML exceeds attribute limit')
        return super().start(tag, attrs)

    def data(self, text):
        self.text_chunks += 1
        if self.text_chunks > MAX_TEXT_CHUNKS:
            raise ValueError('DOCX XML exceeds text chunk limit')
        if text:
            width = 1 if text.isascii() else xml_namespace_limits._str_width(text)
            prev_bytes = self._run_chars * self._run_width
            if width > self._run_width:
                self._run_width = width
            self._run_chars += len(text)
            self.text_bytes += self._run_chars * self._run_width - prev_bytes
            if self.text_bytes > MAX_TEXT_BYTES:
                raise ValueError('DOCX XML exceeds text buffer limit')
        buf = self._text_buf
        buf.append(text)
        if len(buf) >= _TEXT_FLUSH_CHUNKS:
            super().data(''.join(buf))
            buf.clear()

    def end(self, tag):
        buf = self._text_buf
        if buf:
            super().data(buf[0] if len(buf) == 1 else ''.join(buf))
            buf.clear()
        self._run_chars = 0
        self._run_width = 1
        self.depth -= 1
        return super().end(tag)

    def close(self):
        buf = self._text_buf
        if buf:
            super().data(buf[0] if len(buf) == 1 else ''.join(buf))
            buf.clear()
        self._run_chars = 0
        self._run_width = 1
        return super().close()

    def doctype(self, name, pubid, system):
        raise ValueError('DOCX XML DTD/entities are unsupported')

    def pi(self, target, text):
        raise ValueError('DOCX XML processing instructions are unsupported')

    def comment(self, text):
        raise ValueError('DOCX XML comments are unsupported')


def _check_tag_width(value):
    # Expat allocates all attributes, including declarations, before either
    # start callback. Every attribute (including declarations) requires '='
    # and at least 4 characters (a=""), so skip scanning unless the document
    # has enough '=' signs and a markup span wide enough to hold them.
    if value.count('=') <= MAX_TAG_ATTRIBUTES:
        return
    wide_span = r'<[^<]{%d}' % (4 * MAX_TAG_ATTRIBUTES)
    if not re.search(wide_span, value):
        return
    spans = re.compile(wide_span)
    tag_tokens = re.compile(r'''>|'[^'<]*'|"[^"<]*"''')
    # Match a whole section, or the rest of the text when it never closes.
    # The greedy start of each branch only saves time on long sections.
    sections = re.compile(r'(?s)<(?:!\[CDATA\[[^\]]*(?:.*?\]\]>|.*)|'
                          r'!--[^-]*(?:.*?-->|.*)|\?[^?]*(?:.*?\?>|.*))')
    # A span with this many values may be literal text inside a section. Check
    # that only then, because millions of sections can come before the span.
    suspicious = 1 + MAX_TAG_ATTRIBUTES // 64
    pos = outside = 0
    while match := spans.search(value, pos):
        # A start tag cannot contain a literal '<'. Search disjoint spans
        # in place and stop at the first unquoted '>', before element text.
        start = match.start()
        pos = value.find('<', match.end())
        if pos == -1:
            pos = len(value)
        if value.count('=', start, pos) <= MAX_TAG_ATTRIBUTES:
            continue
        for count, token in enumerate(tag_tokens.finditer(value, start, pos), 1):
            if value[token.start()] == '>':
                break
            if count == suspicious:
                # deque keeps the last section without a Python step for each.
                last = deque(sections.finditer(value, outside, pos), maxlen=1)
                if last and last[0].end() > start:
                    pos = outside = sections.match(value, last[0].start()).end()
                    break
                outside = start
            if count > MAX_TAG_ATTRIBUTES:
                raise ValueError('Too many attributes on one DOCX XML tag')


def _parse_xml_part(raw, *, nodes=0, attributes=0, text_chunks=0, text_bytes=0,
                    max_declarations=None, max_distinct_expanded_chars=None,
                    max_name_chars=None):
    if len(raw) > MAX_XML:
        raise ValueError('DOCX XML exceeds member limit')
    try:
        value = raw.decode('utf-8-sig')
    except UnicodeError as error:
        raise ValueError('DOCX XML requires UTF-8 encoding') from error
    # BOM-less UTF-16 can decode as UTF-8 with NULs and trigger Expat's
    # encoding detection again. XML never permits a literal NUL.
    if '\x00' in value:
        raise ValueError('DOCX XML requires UTF-8 encoding')
    declaration = re.match(r'<\?xml\s+[^?]*\?>', value)
    if declaration:
        encoding = re.search(r'encoding\s*=\s*[\'"]([^\'"]+)', declaration.group())
        if encoding and encoding[1].lower() not in ('utf-8', 'utf8'):
            raise ValueError('DOCX XML requires UTF-8 encoding')
    _check_tag_width(value)
    try:
        usage = check_xml_names(
            value,
            max_depth=MAX_DEPTH,
            max_nodes=MAX_NODES - nodes,
            max_attributes=MAX_ATTRIBUTES - attributes,
            max_declarations=max_declarations,
            max_declarations_per_tag=MAX_TAG_ATTRIBUTES,
            max_distinct_expanded_chars=max_distinct_expanded_chars,
            max_name_chars=max_name_chars,
            max_prefixed_attrs_per_tag=MAX_TAG_ATTRIBUTES,
        )
    except xml_namespace_limits.XmlAttributeLimitError as error:
        raise ValueError('DOCX XML exceeds attribute limit') from error
    tree = BoundedTree(
        nodes=nodes,
        attributes=attributes,
        text_chunks=text_chunks,
        text_bytes=text_bytes,
    )
    # MAX_XML and both passes bound the tree and reject DTDs.
    root = ET.fromstring(value, parser=ET.XMLParser(target=tree))  # nosec B314
    return root, usage, tree.nodes, tree.attributes, tree.text_chunks, tree.text_bytes


def parse_xml(raw):
    return _parse_xml_part(raw)[0]


def require_structure(node, tag, attributes=()):
    if node.tag != tag or set(node.attrib) - set(attributes) - (HARMLESS_ATTRS if tag.startswith(Q) else set()):
        raise ValueError('Unsupported DOCX structure or attributes: ' + node.tag)


def require_container(node):
    if (node.text or '').strip() or any((child.tail or '').strip() for child in node):
        raise ValueError('Unsupported DOCX text outside a text run')


def validate_zip_directory(raw):
    """Bound central-directory allocation before ZipFile constructs its index."""
    end = raw.rfind(b'PK\x05\x06', max(0, len(raw) - 65557))
    if end < 0 or end + 22 > len(raw):
        raise ValueError('Malformed DOCX ZIP directory')
    disk, start_disk, disk_count, count, size, offset, comment = struct.unpack_from('<4H2IH', raw, end + 4)
    if (disk or start_disk or disk_count != count or count > MAX_ENTRIES
            or comment > 1024 or end + 22 + comment != len(raw)
            or offset + size != end or not raw.startswith(b'PK\x03\x04')):
        raise ValueError('DOCX ZIP directory exceeds limits or uses unsupported layout')
    position = offset
    for _ in range(count):
        if position + 46 > end or raw[position:position + 4] != b'PK\x01\x02':
            raise ValueError('Malformed DOCX ZIP directory member')
        name, extra, note = struct.unpack_from('<3H', raw, position + 28)
        if name > 256 or extra > 1024 or note > 1024:
            raise ValueError('DOCX ZIP directory member exceeds metadata limits')
        position += 46 + name + extra + note
    if position != end:
        raise ValueError('DOCX ZIP directory entry count mismatch')


def extract_docx_preview(raw):
    """Return exact derived text and its deterministic, original-bound receipt."""
    if not isinstance(raw, bytes) or len(raw) > MAX_ARCHIVE:
        raise ValueError('DOCX exceeds archive limit')
    validate_zip_directory(raw)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_ENTRIES:
                raise ValueError('DOCX has too many entries')
            seen, parts, total = set(), {}, 0
            nodes = attributes = text_chunks = text_bytes = 0
            remaining_declarations = xml_namespace_limits.MAX_DECLARATIONS
            remaining_distinct = xml_namespace_limits.MAX_DISTINCT_EXPANDED_CHARS
            remaining_name_chars = xml_namespace_limits.MAX_NAME_CHARS
            for entry in entries:
                name = entry.filename
                mode = entry.external_attr >> 16
                if (name != entry.orig_filename or name.casefold() in seen
                        or name.startswith('/') or '\\' in name or ':' in name
                        or any(piece in ('', '.', '..') for piece in name.split('/'))
                        or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
                        or entry.flag_bits & 1
                        or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError('Unsafe or duplicate DOCX ZIP member: ' + name)
                seen.add(name.casefold())
                if name not in PARTS:
                    raise ValueError('Unsupported DOCX package part: ' + name)
                if (entry.file_size > MAX_XML
                        or entry.file_size > MAX_RATIO * max(1, entry.compress_size)):
                    raise ValueError('DOCX member exceeds size or compression ratio limit')
                total += entry.file_size
                if total > MAX_EXPANDED:
                    raise ValueError('DOCX exceeds expanded size limit')
                with archive.open(entry) as source:
                    content = source.read(min(MAX_XML, MAX_EXPANDED) + 1)
                if len(content) != entry.file_size or len(content) > MAX_XML:
                    raise ValueError('DOCX member exceeds actual size limit')
                parts[name], usage, nodes, attributes, text_chunks, text_bytes = _parse_xml_part(
                    content,
                    nodes=nodes,
                    attributes=attributes,
                    text_chunks=text_chunks,
                    text_bytes=text_bytes,
                    max_declarations=remaining_declarations,
                    max_distinct_expanded_chars=remaining_distinct,
                    max_name_chars=remaining_name_chars,
                )
                remaining_declarations -= usage.declarations
                remaining_distinct -= usage.distinct_chars
                remaining_name_chars -= usage.total_chars
    except (zipfile.BadZipFile, ET.ParseError, UnicodeError, RuntimeError, zlib.error, EOFError) as error:
        raise ValueError('Malformed DOCX ZIP/XML: ' + str(error)) from error
    if not {'[Content_Types].xml', '_rels/.rels', 'word/document.xml'} <= parts.keys():
        raise ValueError('DOCX is missing required package parts')
    types = parts['[Content_Types].xml']
    require_structure(types, '{' + CT + '}Types')
    require_container(types)
    declarations = set()
    main = False
    for item in types:
        if item.tag == '{' + CT + '}Default':
            require_structure(item, item.tag, ('Extension', 'ContentType'))
            key = ('default', item.get('Extension'))
            if (item.get('Extension'), item.get('ContentType')) not in (
                    ('rels', 'application/vnd.openxmlformats-package.relationships+xml'),
                    ('xml', 'application/xml')):
                raise ValueError('Unsupported DOCX default content type')
        else:
            require_structure(item, '{' + CT + '}Override', ('PartName', 'ContentType'))
            key = ('override', item.get('PartName'))
            part = item.get('PartName', '').removeprefix('/')
            expected = MAIN_TYPE if part == 'word/document.xml' else METADATA.get(part, (None,) * 4)[3]
            if part not in parts or not item.get('PartName', '').startswith('/') or item.get('ContentType') != expected:
                raise ValueError('Unsupported DOCX content type')
            main = main or part == 'word/document.xml'
        if key in declarations or len(item) or (item.text or '').strip():
            raise ValueError('Duplicate or malformed DOCX content type')
        declarations.add(key)
    if not main:
        raise ValueError('DOCX document content type is missing')
    for name in ('_rels/.rels', 'word/_rels/document.xml.rels'):
        if name not in parts:
            continue
        root = parts[name]
        require_structure(root, '{' + R + '}Relationships')
        require_container(root)
        ids, main_count = set(), 0
        for item in root:
            require_structure(item, '{' + R + '}Relationship', ('Id', 'Type', 'Target'))
            target = item.get('Target', '')
            part = target if name == '_rels/.rels' else 'word/' + target
            expected = OFFICE + 'officeDocument' if name == '_rels/.rels' and part == 'word/document.xml' else METADATA.get(part, (None,) * 4)[2]
            if (not item.get('Id') or item.get('Id') in ids or part not in parts
                    or expected is None or item.get('Type') != expected or len(item)
                    or (item.text or '').strip()):
                raise ValueError('Unsafe or unsupported DOCX package relationship')
            ids.add(item.get('Id'))
            main_count += part == 'word/document.xml'
        if name == '_rels/.rels' and main_count != 1:
            raise ValueError('DOCX requires one main document relationship')
    for name, (namespace, tag, _, _) in METADATA.items():
        if name in parts:
            if parts[name].tag != '{' + namespace + '}' + tag:
                raise ValueError('Invalid DOCX metadata root: ' + name)
            if name == 'word/settings.xml' and parts[name].find(Q + 'trackRevisions') is not None:
                raise ValueError('Unsupported DOCX trackRevisions setting')
    check_style = get_style_checker(parts)
    document = parts['word/document.xml']
    require_structure(document, '{' + W + '}document')
    require_container(document)
    if len(document) != 1:
        raise ValueError('DOCX requires one body')
    body = document[0]
    require_structure(body, '{' + W + '}body')
    require_container(body)
    paragraphs = []
    for paragraph in body:
        if paragraph.tag == Q + 'sectPr':
            validate_properties(paragraph, check_style)
            continue
        require_structure(paragraph, '{' + W + '}p')
        require_container(paragraph)
        fragments = []
        for index, run in enumerate(paragraph):
            if run.tag in (Q + 'bookmarkStart', Q + 'bookmarkEnd', Q + 'proofErr'):
                require_structure(run, run.tag, tuple(Q + x for x in ('id', 'name', 'type', 'colFirst', 'colLast')))
                if len(run) or (run.text or '').strip():
                    raise ValueError('Unsupported DOCX marker content')
                continue
            if run.tag == '{' + W + '}pPr' and index == 0:
                require_structure(run, run.tag)
                require_container(run)
                validate_properties(run, check_style)
                continue
            require_structure(run, '{' + W + '}r')
            require_container(run)
            for item in run:
                if item.tag == Q + 'rPr':
                    validate_properties(item, check_style)
                    continue
                if item.tag == Q + 'lastRenderedPageBreak':
                    require_structure(item, item.tag)
                    if len(item) or item.text:
                        raise ValueError('Unsupported DOCX rendered break content')
                    continue
                if item.tag == '{' + W + '}t':
                    require_structure(item, item.tag, (XML_SPACE,))
                    if item.get(XML_SPACE) not in (None, 'preserve', 'default'):
                        raise ValueError('Unsupported DOCX space policy')
                    fragments.append(item.text or '')
                elif item.tag in ('{' + W + '}tab', '{' + W + '}br', '{' + W + '}cr'):
                    require_structure(item, item.tag, (Q + 'type', Q + 'clear') if item.tag == Q + 'br' else ())
                    if item.get(Q + 'type') not in (None, 'textWrapping') or item.get(Q + 'clear') not in (None, 'none', 'left', 'right', 'all'):
                        raise ValueError('Unsupported DOCX break type')
                    if item.text:
                        raise ValueError('Unsupported DOCX break content')
                    fragments.append('\t' if item.tag.endswith('}tab') else '\n')
                else:
                    raise ValueError('Unsupported DOCX run content: ' + item.tag)
                if len(item):
                    raise ValueError('Unsupported nested DOCX run content')
        paragraphs.append(''.join(fragments))
    text = '\n\n'.join(paragraphs)
    encoded = text.encode('utf-8')
    if not text.strip() or len(encoded) > MAX_TEXT:
        raise ValueError('DOCX text is empty or exceeds extracted text limit')
    receipt = {'policy': POLICY, 'policy_text': POLICY_TEXT,
               'original_sha256': hashlib.sha256(raw).hexdigest(),
               'text_sha256': hashlib.sha256(encoded).hexdigest(),
               'warnings': ['Formatting and page layout are not reproduced; only the supported body profile is accepted.',
                            'Known package metadata is XML-validated then ignored; used styles and defaults are checked for unsupported properties.',
                            'Consecutive intra-paragraph LF breaks can become paragraph boundaries downstream.']}
    digest = hashlib.sha256(json.dumps(receipt, sort_keys=True, ensure_ascii=False,
                                      separators=(',', ':')).encode('utf-8')).hexdigest()
    return {**receipt, 'preview_digest': digest, 'text': text}
