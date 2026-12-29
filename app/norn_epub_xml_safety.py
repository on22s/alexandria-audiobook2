"""Bounded archive, XML entity, and charset validation for EPUB read-aloud.

Lowest layer of the EPUB read-aloud package split (#4261); imports no sibling
read-aloud modules.
"""
import codecs
import io
import math
import os
import re
import stat
import zipfile
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat
from functools import partial
from html import unescape

import utils  # inserts the repo root on sys.path for alexandria_alignment users
from alexandria_alignment import (
    EPUB_MAX_EXPANDED_BYTES,
    EPUB_MAX_EXPANSION_RATIO,
    EPUB_MAX_MEMBERS,
    EPUB_XML_DECL_MAX_BYTES,
    _decode_epub_markup_text,
    EpubCorruptStreamError,
    EpubMarkupRefusal,
    decode_epub_markup,
    encode_epub_markup_as_utf8,
    get_epub_declared_encoding,
    get_epub_xml_parser_encoding,
    is_safe_epub_member_name,
    is_unusable_epub_codec,
    read_epub_member_chunk,
    repair_sigil_opf_identifier,
)
from epub_package import (
    UnsafeEpubMember,
    _copy_element_shallow,
    get_epub_manifest,
    get_epub_navigation_omissions,
    get_package_without_nav,
    preflight_retained_members as _preflight_retained_members,
    EpubResourceResolver,
    EpubXmlEncodingError,
    get_declared_manifest_paths,
    get_epub_package,
    parse_epub_xhtml_chapter,
    parse_epub_xml,
)

MAX_PUBLICATION_XML_BYTES = 2 * 1024**2

MAX_EPUB_READALOUD_XML_BYTES = 8 * 1024 * 1024
MAX_EPUB_READALOUD_CSS_BYTES = 2 * 1024 * 1024
MAX_EPUB_READALOUD_SVG_BYTES = 16 * 1024 * 1024
# HTML 4 names 252 entities, and a chapter may list them all in its DOCTYPE.
_MAX_XML_ENTITY_DECLARATIONS = 256
_MAX_XML_ATTRIBUTE_DECLARATIONS = 4096
_MAX_XML_ENTITY_TOTAL_VALUE_BYTES = 4096
_MAX_XML_ENTITY_EXPANSION_BYTES = 64 * 1024
_MAX_XML_ENTITY_AMPLIFICATION_FACTOR = 4
_XML_GROWTH_PER_BYTE = 2
_PREDEFINED_XML_ENTITIES = frozenset({'amp', 'lt', 'gt', 'quot', 'apos'})
_ASCII_PRESERVING_CODECS = frozenset({'utf-8', 'utf-8-sig', 'ascii', 'iso8859-1', 'cp1252'})
_UTF16_32_CODECS = frozenset({
    'utf-16', 'utf-16-le', 'utf-16-be',
    'utf-32', 'utf-32-le', 'utf-32-be',
})
_EXPAT_AMPLIFICATION_ERROR = getattr(expat.errors, 'codes', {}).get(
    'limit on input amplification factor (from DTD and entities) breached', 43)
_XML_ATTLIST_FREE_NAME_BYTES = 16
# One name letter for each byte above 7F: Cyrillic, then phonetic letters.
_XML_BYTE_VIEW = ''.join(map(chr, (*range(0x80), *range(0x410, 0x450), *range(0x250, 0x290))))
_XML_BYTE_VIEW_HIGH = frozenset(_XML_BYTE_VIEW[0x80:])
_XML_GENERAL_ENTITY_REF_RE = re.compile(r'&([^#\s&;<>][^\s&;<>]*);')
_XML_GENERAL_ENTITY_REF_BYTES_RE = re.compile(rb'&([^#\s&;<>][^\s&;<>]*);')
_XML_DTD_TOKEN_RE = re.compile(r'<!--|<\?|<!ATTLIST\b|["\'>\]]')
_XML_DTD_STR_CLOSERS = {'<!--': '-->', '<?': '?>', '"': '"', "'": "'"}
_XML_DTD_PREFIX_TAIL = 9  # len('<!ATTLIST')
_zstd_error = getattr(getattr(zipfile, 'zstd', None), 'ZstdError', None)
_EXTRA_CORRUPT_ZIP_ERRORS = (
    (_zstd_error,)
    if isinstance(_zstd_error, type) and issubclass(_zstd_error, BaseException)
    else ()
)
XHTML_NS = "http://www.w3.org/1999/xhtml"
CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"


def _get_retained_package(archive):
    """Check all limits and types, then account for every unsafe name."""
    infos = archive.infolist()
    unsafe = _preflight_retained_members(infos, defer_unsafe_names=True)
    _preflight_readaloud_archive(infos)
    member_index = _get_archive_member_index(infos)
    _validate_archive_package_entities(archive, member_index)
    opf_path, package = get_epub_package(
        archive, max_xml_bytes=MAX_PUBLICATION_XML_BYTES, require_unique=True)
    if not unsafe:
        return opf_path, package, frozenset()
    namespace = package.tag.split('}')[0] + '}' if '}' in package.tag else ''
    items = package.findall(namespace + 'manifest/' + namespace + 'item')
    manifest, ids = get_epub_manifest(opf_path, items)
    if len(ids) != len(items):
        raise UnsafeEpubMember(unsafe[0])
    resolver = EpubResourceResolver(
        archive.namelist(), get_declared_manifest_paths(manifest), package_path=opf_path)
    omitted = get_epub_navigation_omissions(
        archive, package, namespace, manifest, resolver,
        read_member=partial(_read_archive_xml_bounded, archive,
                            max_bytes=_get_retained_xml_limit(), member_index=member_index))
    omitted_names = frozenset(omitted.values())
    for name in unsafe:
        if name not in omitted_names:
            raise UnsafeEpubMember(name)
    return opf_path, get_package_without_nav(package, namespace, omitted), omitted_names


class UnsafeXmlEntityError(ValueError):
    """An XML DTD or entity declaration that risks amplification or external access."""


class _DoctypeChecked(Exception):
    """Sentinel raised to stop the entity scan of a document that declares nothing."""


def _has_non_ascii_preserving_declaration(raw):
    """Return True when ``raw`` declares a usable codec that may shift or remap ASCII."""
    if get_epub_xml_parser_encoding(raw):
        return False
    declared, present, unterminated = get_epub_declared_encoding(raw)
    if unterminated or not present or declared is None:
        return False
    if is_unusable_epub_codec(declared):
        return False
    return codecs.lookup(declared).name not in _ASCII_PRESERVING_CODECS


def _check_xml_entity_decl(entities, state, name, is_parameter_entity, value,
                           system_id, public_id, notation_name, resource):
    """Enforce one DTD entity-declaration policy across XML and streaming SVG parsers."""
    label = f": {resource}" if resource else ""
    if system_id is not None or public_id is not None or notation_name is not None or value is None:
        raise UnsafeXmlEntityError(
            f"External or unparsed XML entity declarations are disallowed{label}.")
    state["decls"] += 1
    if state["decls"] > _MAX_XML_ENTITY_DECLARATIONS:
        raise UnsafeXmlEntityError(f"XML document declares too many entities{label}.")
    val_bytes = value.encode("utf-8")
    state["value_bytes"] += len(val_bytes)
    if state["value_bytes"] > _MAX_XML_ENTITY_TOTAL_VALUE_BYTES:
        raise UnsafeXmlEntityError(f"XML entity declarations exceed the size limit{label}.")
    if is_parameter_entity:
        # XHTML with MathML declares them (MathML 2.0, appendix A). Expat never expands
        # one, because no parser here changes SetParamEntityParsing from NEVER.
        return
    for match in _XML_GENERAL_ENTITY_REF_RE.finditer(value):
        if match.group(1) not in _PREDEFINED_XML_ENTITIES:
            raise UnsafeXmlEntityError(f"Nested XML entity references are disallowed{label}.")
    name_bytes = name.encode("utf-8")
    net_growth = max(0, len(val_bytes) - (len(name_bytes) + 2))
    entities.setdefault(name_bytes, net_growth)
    state["str_entities"].setdefault(name, net_growth)


def _tighten_expat_amplification(parser):
    """Apply tighter native Expat amplification caps when available (Python 3.14+)."""
    if hasattr(parser, "SetBillionLaughsAttackProtectionActivationThreshold"):
        parser.SetBillionLaughsAttackProtectionActivationThreshold(
            _MAX_XML_ENTITY_EXPANSION_BYTES)
    if hasattr(parser, "SetBillionLaughsAttackProtectionMaximumAmplification"):
        parser.SetBillionLaughsAttackProtectionMaximumAmplification(
            float(_MAX_XML_ENTITY_AMPLIFICATION_FACTOR))


class _DtdAttlistRefScanner:
    """Streaming linear-time scanner for general entity refs inside DTD ATTLIST values."""

    __slots__ = ('refs', 'done', '_in_attlist', '_closer', '_tail')

    def __init__(self):
        self.refs = set()
        self.done = False
        self._in_attlist = False
        self._closer = None
        self._tail = ''

    def feed(self, chunk):
        if self.done or not chunk:
            return
        text = self._tail + chunk
        self._tail = ''
        pos = 0
        while True:
            if self._closer is not None:
                closer = self._closer
                end = text.find(closer, pos)
                if end < 0:
                    if self._in_attlist and len(closer) == 1:
                        self._collect_refs(text, pos, len(text))
                        window_start = max(pos, len(text) - _MAX_XML_ENTITY_TOTAL_VALUE_BYTES)
                        amp = text.rfind('&', window_start)
                        if amp >= pos and ';' not in text[amp:]:
                            self._tail = text[amp:]
                    elif len(closer) > 1:
                        keep = len(closer) - 1
                        self._tail = text[max(pos, len(text) - keep):]
                    return
                if self._in_attlist and len(closer) == 1:
                    self._collect_refs(text, pos, end)
                pos = end + len(closer)
                self._closer = None
                continue
            token = _XML_DTD_TOKEN_RE.search(text, pos)
            if token is None:
                window_start = max(pos, len(text) - (_XML_DTD_PREFIX_TAIL - 1))
                lt = text.rfind('<', window_start)
                if lt >= pos:
                    self._tail = text[lt:]
                return
            kind, pos = token.group(), token.end()
            closer = _XML_DTD_STR_CLOSERS.get(kind)
            if closer is not None:
                self._closer = closer
            elif kind == ']':
                self.done = True
                return
            else:
                self._in_attlist = kind != '>'

    def _collect_refs(self, text, start, end):
        for ref in _XML_GENERAL_ENTITY_REF_RE.finditer(text, start, end):
            name = ref.group(1)
            if name not in _PREDEFINED_XML_ENTITIES:
                self.refs.add(name)


def _get_attlist_entity_refs(data, pos):
    """Return the entities that the internal subset's ATTLIST declarations reference.

    Expat expands them before it reports the default. Every step moves forward
    and an unclosed token ends the scan, so the time stays linear.
    """
    scanner = _DtdAttlistRefScanner()
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    # Decode only the DTD: one wide character would quadruple a whole chapter.
    while pos < len(data) and not scanner.done:
        scanner.feed(decoder.decode(data[pos:pos + EPUB_XML_DECL_MAX_BYTES]))
        pos += EPUB_XML_DECL_MAX_BYTES
    return {name.encode('utf-8') for name in scanner.refs}


def _get_attribute_limit(source_bytes):
    """Return how many attributes a parser may emit for ``source_bytes`` of XML.

    A written attribute takes at least five bytes (` a=""`), so only defaults can pass this.
    """
    return max(16 * 1024, source_bytes // 5)


def _get_xml_growth_limit(source_bytes):
    """Allow twice the source size, with the existing allowance for small documents."""
    return max(_XML_GROWTH_PER_BYTE * source_bytes, min(
        _MAX_XML_ENTITY_EXPANSION_BYTES, max(4096, source_bytes * _MAX_XML_ENTITY_AMPLIFICATION_FACTOR)))


def _validate_xml_entities(markup, resource=None, *, _byte_view=False, partial=False):
    """Reject unsafe expansion. Return False if malformed syntax stopped the scan."""
    if '<!ENTITY' not in markup and '<!ATTLIST' not in markup:
        return True
    data = encode_epub_markup_as_utf8(markup.lstrip('\ufeff'), preserve_declaration_limit=True)
    label = f": {resource}" if resource else ""
    attlist_entity_refs = set()
    parser = expat.ParserCreate(encoding='utf-8')
    _tighten_expat_amplification(parser)
    entities = {}
    state = {"decls": 0, "value_bytes": 0, "str_entities": {}}
    attlist_defaults, seen_defaults = {}, set()
    attlist_decls = emitted = attributes = 0
    limit = len(data) + _get_xml_growth_limit(len(data))

    def start_doctype(_name, _system_id, _public_id, has_internal_subset):
        if has_internal_subset:
            attlist_entity_refs.update(_get_attlist_entity_refs(data, parser.CurrentByteIndex + 1))

    def entity_decl(name, is_parameter_entity, value, _base, system_id, public_id, notation_name):
        if _byte_view and value:
            # Byte-view letters take two UTF-8 bytes here for one source byte;
            # numeric character references (&#...;) keep their real UTF-8 byte count.
            quote_at = parser.CurrentByteIndex
            quote = data[quote_at:quote_at + 1]
            close_at = data.find(quote, quote_at + 1) if quote in (b'"', b"'") else -1
            if close_at > quote_at:
                raw_literal = data[quote_at + 1:close_at]
                state["value_bytes"] -= len(raw_literal) - len(raw_literal.decode("utf-8"))
            else:
                state["value_bytes"] -= sum(1 for ch in value if ch in _XML_BYTE_VIEW_HIGH)
        _check_xml_entity_decl(
            entities, state, name, is_parameter_entity, value,
            system_id, public_id, notation_name, resource)
        if is_parameter_entity:
            return
        name_bytes = name.encode("utf-8")
        if name_bytes in attlist_entity_refs and entities.get(name_bytes, 0) > 0:
            raise UnsafeXmlEntityError(
                f"XML ATTLIST default entity expansion is disallowed{label}.")

    def attlist_decl(elname, attname, _typ, default, _required):
        nonlocal attlist_decls
        # Expat visits every declared attribute again at each start tag.
        attlist_decls += 1
        if attlist_decls > _MAX_XML_ATTRIBUTE_DECLARATIONS:
            raise UnsafeXmlEntityError(f"XML document declares too many attributes{label}.")
        if default is None:
            return
        if (elname, attname) not in seen_defaults:
            seen_defaults.add((elname, attname))
            att_cost = len(default.encode('utf-8')) + max(
                0, len(attname.encode('utf-8')) - _XML_ATTLIST_FREE_NAME_BYTES)
            attlist_defaults[elname] = attlist_defaults.get(elname, 0) + att_cost
            if attlist_defaults[elname] > _MAX_XML_ENTITY_EXPANSION_BYTES:
                raise UnsafeXmlEntityError(
                    f"XML ATTLIST default expansion exceeds the safety limit{label}.")

    def end_doctype():
        # Pre-check raw body references before Expat materializes a huge single attribute.
        if not any(entities.values()):
            return
        body_bytes = data[parser.CurrentByteIndex:]
        growth = 0
        for match in _XML_GENERAL_ENTITY_REF_BYTES_RE.finditer(body_bytes):
            add = entities.get(match.group(1), 0)
            if add:
                growth += add
                if len(data) + growth > limit:
                    raise UnsafeXmlEntityError(
                        f"XML entity expansion exceeds the safety limit{label}.")

    # Count what the parser really emits. That covers an entity in text or in an
    # attribute, a default on any element, long attribute names, and elements inside entities.
    def count_output(size):
        nonlocal emitted
        emitted += size
        if emitted > limit:
            raise UnsafeXmlEntityError(f"XML entity expansion exceeds the safety limit{label}.")

    def start_element(name, attrs):
        if not entities and not attlist_defaults:
            # XML 1.0 forbids DOCTYPE after the root start tag; stop scanning here.
            raise _DoctypeChecked
        nonlocal attributes
        attributes += len(attrs)
        if attributes > _get_attribute_limit(len(data)):
            raise UnsafeXmlEntityError(
                f"XML ATTLIST default expansion exceeds the safety limit{label}.")
        count_output(
            len(name.encode('utf-8')) + 3 + sum(
                max(0, len(k.encode('utf-8')) - _XML_ATTLIST_FREE_NAME_BYTES)
                + len(v.encode('utf-8'))
                for k, v in attrs.items()
            )
        )

    parser.StartDoctypeDeclHandler = start_doctype
    parser.EntityDeclHandler = entity_decl
    parser.AttlistDeclHandler = attlist_decl
    parser.EndDoctypeDeclHandler = end_doctype
    parser.StartElementHandler = start_element
    parser.CharacterDataHandler = lambda text: count_output(len(text.encode('utf-8')))
    try:
        parser.Parse(data, not partial)
    except _DoctypeChecked:
        return True
    except expat.ExpatError as error:
        if error.code == _EXPAT_AMPLIFICATION_ERROR or 'amplification' in str(error).lower():
            raise UnsafeXmlEntityError(
                f"XML entity expansion exceeds the safety limit{label}.") from error
        # Malformed XML syntax keeps the caller's normal ParseError path.
        return False
    return True


def _validate_raw_xml_entities(raw, resource=None, *, partial=False):
    """Reject unsafe entity DTDs in every text that a reader can take from ``raw``.

    The shared readers follow the declared codec, UTF-8 or Latin-1, and Expat has
    name letters for Latin-1 and UTF-16 that its UTF-8 tables refuse. A name that
    is malformed only for this check would hide the whole DTD from it. So check a
    view in which each non-ASCII byte is a different name letter: of the source,
    and of the decoded text for UTF-16 and codecs that shift ASCII. A name that
    any of those readers accepts is well formed in a view. Use the name
    letters only when the original UTF-8 scan cannot finish.
    """
    if not raw:
        return
    if (b'\0' not in raw and not _has_non_ascii_preserving_declaration(raw)
            and b'<!ENTITY' not in raw and b'<!ATTLIST' not in raw):
        return
    # Check a member that the parser would refuse as well: navigation repair can
    # rewrite its declaration and parse it. Take the plain decode: the checked
    # one parses a member with a damaged byte, before any limit here applies.
    try:
        markup = _decode_epub_markup_text(raw, resource=resource)[0]
    except ValueError:
        if raw.startswith(codecs.BOM_UTF16_LE):
            codec = 'utf-16-le'
        elif raw.startswith(codecs.BOM_UTF16_BE):
            codec = 'utf-16-be'
        elif b'\x00' in raw[:64] and len(raw) >= 2:
            codec = 'utf-16-le' if raw[1] == 0 else 'utf-16-be'
        else:
            declared, present, _unterminated = get_epub_declared_encoding(raw)
            codec = (declared if present and declared is not None
                     and not is_unusable_epub_codec(declared)
                     and codecs.lookup(declared).name not in _UTF16_32_CODECS
                     else 'utf-8')
        try:
            markup = raw.decode(codec, errors='replace')
        except (LookupError, UnicodeError, ValueError):
            markup = raw.decode('utf-8', errors='replace')
    if partial:
        # The read can end inside a character. Its replacement is not a name
        # letter, so a cut inside a tag would look like malformed markup.
        markup = markup.rstrip('\ufffd')
    # Strip all leading BOMs in linear time: multi-pass chapter recovery
    # (utf-8-sig, declaration normalizer, Expat) can strip up to three leading BOMs.
    decoded = markup.lstrip('\ufeff').encode('utf-8', 'surrogatepass')
    bom_end = 0
    while raw.startswith(codecs.BOM_UTF8, bom_end):
        bom_end += len(codecs.BOM_UTF8)
    raw_view = raw[bom_end:] if bom_end else raw
    for data in dict.fromkeys((decoded, raw_view)):
        # The byte view turns each high byte into a two-byte letter. Keep the
        # actual byte widths for the reference scan, callbacks and Expat's own
        # amplification check whenever it can read the document as UTF-8.
        if not data.isascii():
            try:
                text = codecs.utf_8_decode(data, 'strict', not partial)[0]
            except UnicodeDecodeError:
                pass
            else:
                if _validate_xml_entities(text, resource, partial=partial):
                    continue
        _validate_xml_entities(
            codecs.charmap_decode(data, 'strict', _XML_BYTE_VIEW)[0],
            resource,
            _byte_view=True,
        )


def _parse_safe_epub_xml(raw, resource=None, *, package=False):
    """Validate XML entities before delegating to :func:`parse_epub_xml`."""
    _validate_raw_xml_entities(raw, resource)
    return parse_epub_xml(raw, resource, package=package)


def _parse_safe_epub_xhtml_chapter(raw, resource=None, *, errors='replace', package=False):
    """Validate XML entities before delegating to :func:`parse_epub_xhtml_chapter`."""
    _validate_raw_xml_entities(raw, resource)
    return parse_epub_xhtml_chapter(raw, resource, errors=errors, package=package)


def _validate_archive_package_entities(archive, member_index):
    """Validate container.xml and its rootfile OPF for unsafe XML entities."""
    container_info = member_index.get('META-INF/container.xml')
    if container_info is None:
        return
    container_raw = _read_archive_member_bounded(
        archive, 'META-INF/container.xml', MAX_PUBLICATION_XML_BYTES,
        member_index=member_index)
    _validate_raw_xml_entities(container_raw, 'META-INF/container.xml')
    try:
        container = parse_epub_xml(container_raw, 'META-INF/container.xml', package=True)
    except (ET.ParseError, EpubXmlEncodingError, EpubMarkupRefusal):
        return
    # Select it exactly as get_epub_package does, or the check reads another file.
    for rootfile in container.findall('.//{%s}rootfile' % CONTAINER_NS)[:1]:
        full_path = rootfile.get('full-path')
        if not full_path or not is_safe_epub_member_name(full_path):
            continue
        if member_index.get(full_path) is None:
            continue
        opf_raw = _read_archive_member_bounded(
            archive, full_path, MAX_PUBLICATION_XML_BYTES, member_index=member_index)
        _validate_raw_xml_entities(opf_raw, full_path)
        repaired_opf = repair_sigil_opf_identifier(opf_raw)
        if repaired_opf != opf_raw:
            _validate_raw_xml_entities(repaired_opf, full_path)


# Comments, CDATA sections and processing instructions are matched whole so
# only real XHTML ``<meta>`` start tags are rewritten. An unterminated one runs
# to the end of the text, which keeps the scan linear on malformed input. Start
# and end tags track ``xmlns`` and ``xmlns:prefix`` scope so a declaration
# inside a comment or a closed sibling cannot bind a prefix and an unprefixed
# ``<meta>`` under a non-XHTML default namespace (such as ``<svg>``) stays put.
# XML 1.0 NameStartChar and NameChar, without the QName separator.
_XML_NAME_START = (r'A-Z_a-z\xc0-\xd6\xd8-\xf6\xf8-\u02ff\u0370-\u037d\u037f-\u1fff'
                   r'\u200c-\u200d\u2070-\u218f\u2c00-\u2fef\u3001-\ud7ff'
                   r'\uf900-\ufdcf\ufdf0-\ufffd\U00010000-\U000effff')
_XML_NAME = rf'[{_XML_NAME_START}][{_XML_NAME_START}0-9.\-\xb7\u0300-\u036f\u203f-\u2040]*'
_XML_QNAME = _XML_NAME + r'(?::' + _XML_NAME + r')?'
_META_OR_SKIPPED_RE = re.compile(
    r'<!--.*?(?:-->|\Z)|<!\[CDATA\[.*?(?:\]\]>|\Z)|<\?.*?(?:\?>|\Z)'
    r'|</(' + _XML_QNAME + r')\s*>'
    r'|<(' + _XML_QNAME + r')'
    r'((?:\s+[^\s=/>]+\s*=\s*(?:"[^"]*"|\'[^\']*\'))*)\s*(/?)>', re.DOTALL)
_META_ATTR_RE = re.compile(r'([^\s=/>]+)\s*=\s*(["\'])(.*?)\2', re.DOTALL)
# One character of an attribute value as written: a reference or a character.
_MARKUP_CHAR_RE = re.compile(r'&#?\w+;|.', re.DOTALL)
_CHARSET_PARAMETER_RE = re.compile(r'charset[\t\n\f\r ]*=[\t\n\f\r ]*',
                                   re.IGNORECASE | re.ASCII)
_ASCII_WHITESPACE = '\t\n\f\r '
# WHATWG Encoding Standard labels for UTF-8; already-UTF-8 labels stay put.
_UTF8_LABELS = frozenset({
    'unicode-1-1-utf-8',
    'unicode11utf8',
    'unicode20utf8',
    'utf-8',
    'utf8',
    'x-unicode20utf8',
})


def _is_utf8_label(label):
    return label.strip(_ASCII_WHITESPACE).lower() in _UTF8_LABELS


def _get_markup_char(written):
    """Return the one character a written character or reference stands for."""
    if len(written) == 1:
        return written
    char = unescape(written)
    return char if len(char) == 1 else '\ufffd'


def _decode_markup_text(written):
    """Decode XML/HTML character references one-for-one (Rule 15)."""
    if '&' not in written:
        return written
    return ''.join(_get_markup_char(char.group())
                   for char in _MARKUP_CHAR_RE.finditer(written))


def _get_stale_content_charset_spans(written):
    """Return the spans of each non-UTF-8 charset value in a meta ``content``.

    ``written`` is the attribute value as it appears in the markup, so a quote
    may be a reference: ET writes ``"`` inside an attribute as ``&quot;``.
    Each reference is read as the character it stands for. A value is found
    as HTML's "extract a character encoding from a meta element" finds it:
    ``charset`` anywhere, optional whitespace, ``=``, optional whitespace,
    then either a value between matching quotes or one running to whitespace
    or ``;``. An unmatched quote or an empty unquoted value is no value.
    Every parameter is checked, not only the first one HTML reads, so no
    stale label is left. A span covers the whole value; its quotes stay.
    """
    text, starts = written, range(len(written))
    if '&' in written:
        chars = [(char.start(), _get_markup_char(char.group()))
                 for char in _MARKUP_CHAR_RE.finditer(written)]
        text = ''.join(char for _start, char in chars)
        starts = [start for start, _char in chars]
    spans = []
    position = 0
    while True:
        parameter = _CHARSET_PARAMETER_RE.search(text, position)
        if parameter is None:
            return spans
        start = parameter.end()
        if start < len(text) and text[start] in '"\'':
            end = text.find(text[start], start + 1)
            if end < 0:
                return spans
            start += 1
            position = end + 1
        else:
            end = start
            while end < len(text) and text[end] not in _ASCII_WHITESPACE + ';':
                end += 1
            position = end
            if end == start:
                continue
        if not _is_utf8_label(text[start:end]):
            spans.append(tuple(starts[index] if index < len(starts) else len(written)
                               for index in (start, end)))


def _normalize_meta_charset_to_utf8(text):
    """Point every XHTML ``<meta>`` encoding declaration at UTF-8 (#2651).

    Read-aloud writes every XHTML document as UTF-8. The XML declaration is
    rewritten by :func:`encode_epub_markup_as_utf8` or written fresh, but a
    ``<meta charset>`` or ``http-equiv="Content-Type"`` ``content`` charset
    still named the source codec. A meta carrying both has both rewritten.
    Attribute values are reference-decoded through one rule
    (:func:`_decode_markup_text`), and only labels outside WHATWG's UTF-8 set
    are replaced, whole and in place, so every other byte of the markup stays.
    """
    # ``default_ns`` starts as None so a bare ``<meta/>`` snippet without an
    # enclosing ``<html>`` still counts as XHTML, while an explicit
    # ``xmlns="..."`` (including ``""``) scopes its subtree. Parallel flat
    # stacks keep nested declarations strictly linear with no per-tag dict copy.
    default_ns = None
    prefixes = {}
    tag_stack = []
    ns_depths = []
    ns_prev_defaults = []
    ns_undo_counts = []
    undo_prefixes = []
    undo_prevs = []
    edits = []

    def pop_ns():
        nonlocal default_ns
        ns_depths.pop()
        default_ns = ns_prev_defaults.pop()
        for _ in range(ns_undo_counts.pop()):
            prefix_name = undo_prefixes.pop()
            previous = undo_prevs.pop()
            if previous is None:
                prefixes.pop(prefix_name, None)
            else:
                prefixes[prefix_name] = previous

    for match in _META_OR_SKIPPED_RE.finditer(text):
        end_tag, start_tag, attributes, self_closing = match.group(1, 2, 3, 4)
        if end_tag is not None:
            if tag_stack and tag_stack[-1] == end_tag:
                depth = len(tag_stack)
                tag_stack.pop()
                if ns_depths and ns_depths[-1] == depth:
                    pop_ns()
            continue
        if start_tag is None:
            continue
        depth = len(tag_stack) + 1
        has_ns = False
        found = None
        if 'xmlns' in attributes:
            found = list(_META_ATTR_RE.finditer(attributes))
            prev_default_ns = default_ns
            undo_count = 0
            for attr in found:
                name = attr.group(1)
                if name == 'xmlns':
                    default_ns = _decode_markup_text(attr.group(3))
                    has_ns = True
                elif name.startswith('xmlns:'):
                    prefix_name = name[6:]
                    undo_prefixes.append(prefix_name)
                    undo_prevs.append(prefixes.get(prefix_name))
                    prefixes[prefix_name] = _decode_markup_text(attr.group(3))
                    undo_count += 1
                    has_ns = True
            if has_ns:
                ns_depths.append(depth)
                ns_prev_defaults.append(prev_default_ns)
                ns_undo_counts.append(undo_count)
        if not self_closing:
            tag_stack.append(start_tag)
        if ':' in start_tag:
            prefix, local = start_tag.split(':', 1)
            is_xhtml_meta = local == 'meta' and prefixes.get(prefix) == XHTML_NS
        else:
            is_xhtml_meta = start_tag == 'meta' and default_ns in (None, XHTML_NS)
        if is_xhtml_meta:
            if found is None:
                found = list(_META_ATTR_RE.finditer(attributes))
            attrs = {m.group(1).lower(): m for m in found}
            attr_offset = match.start(3)
            if 'charset' in attrs and not _is_utf8_label(
                    _decode_markup_text(attrs['charset'].group(3))):
                start, end = attrs['charset'].span(3)
                edits.append((attr_offset + start, attr_offset + end))
            http_equiv = attrs.get('http-equiv')
            if http_equiv and _decode_markup_text(http_equiv.group(3)).strip(
                    _ASCII_WHITESPACE).lower() == 'content-type' and 'content' in attrs:
                content = attrs['content']
                content_offset = attr_offset + content.start(3)
                for start, end in _get_stale_content_charset_spans(content.group(3)):
                    edits.append((content_offset + start, content_offset + end))
        if self_closing and has_ns:
            pop_ns()
    if not edits:
        return text
    pieces, kept = [], 0
    for start, end in sorted(edits):
        pieces += [text[kept:start], 'utf-8']
        kept = end
    return ''.join(pieces) + text[kept:]


def _normalize_retained_xhtml(raw, path):
    """Return retained XHTML bytes as UTF-8 with a matching declaration.

    The builder preserves auxiliary XHTML (an image-only cover page, a
    non-spine document, the navigation document) instead of rewriting it like
    a narrated chapter. A retained resource whose declaration names a codec
    Expat cannot stream (``shift_jis``, ``euc-jp``, ``gb18030``, ``big5``,
    ``utf-7`` or UTF-16 spelled ``utf_16``) is tolerated by extraction,
    but the built EPUB's XHTML validation re-parses
    every manifest XHTML item with Expat and refused it (#2503). The shared
    chapter decoder reads the same codecs as extraction and
    :func:`encode_epub_markup_as_utf8` rewrites only the declaration (and
    :func:`_normalize_meta_charset_to_utf8` a ``<meta>`` charset, #2651), so
    references, ids, namespaces, hidden attributes and markup are preserved.
    Decode strictly so invalid bytes do not become replacement characters.
    A member the decoder cannot read keeps its original bytes; the output
    validator then reports its existing malformed-XHTML refusal instead of
    this copy changing the verification contract. A member the shared
    decision refuses by name (UTF-32, U+0000, malformed UTF-16) fails here
    with that name: the raw copy would gain a UTF-8 declaration from
    :func:`_ensure_html5_doctype` and be named for that copy instead (#2471).
    """
    try:
        return encode_epub_markup_as_utf8(
            _normalize_meta_charset_to_utf8(
                decode_epub_markup(raw, resource=path, errors='strict',
                                   package=True)),
            preserve_declaration_limit=True)
    except EpubMarkupRefusal:
        raise
    except ValueError:
        return raw


def _get_retained_xml_limit():
    """Tight per-member XML cap for auxiliary XHTML, navigation, and NCX reads."""
    from archive_utils import MAX_ARCHIVE_BYTES
    return min(MAX_EPUB_READALOUD_XML_BYTES, MAX_ARCHIVE_BYTES)


def _get_retained_css_limit():
    """Tight per-member stylesheet cap for retained CSS reads."""
    from archive_utils import MAX_ARCHIVE_BYTES
    return min(MAX_EPUB_READALOUD_CSS_BYTES, MAX_ARCHIVE_BYTES)


def _get_retained_svg_limit():
    """Tight per-member cap for streaming SVG spine probes."""
    from archive_utils import MAX_ARCHIVE_BYTES
    return min(MAX_EPUB_READALOUD_SVG_BYTES, MAX_ARCHIVE_BYTES)


def _get_retained_archive_limit():
    """Tight cumulative expanded-byte cap for retained EPUB archives."""
    from archive_utils import MAX_ARCHIVE_BYTES
    return min(EPUB_MAX_EXPANDED_BYTES, MAX_ARCHIVE_BYTES)


def _get_retained_member_limit():
    """Tight member-count cap for retained EPUB archives."""
    from archive_utils import MAX_ARCHIVE_MEMBERS
    return min(EPUB_MAX_MEMBERS, MAX_ARCHIVE_MEMBERS)


def _read_member_chunk(source, member, size):
    """Wrap read_epub_member_chunk and translate Python 3.14+ ZstdError."""
    try:
        return read_epub_member_chunk(source, member, size)
    except _EXTRA_CORRUPT_ZIP_ERRORS as error:
        raise EpubCorruptStreamError('Corrupt EPUB ZSTANDARD stream') from error


def _validate_max_ratio(max_ratio):
    """Require a finite positive int or float expansion-ratio limit."""
    if (isinstance(max_ratio, bool) or not isinstance(max_ratio, (int, float))
            or not math.isfinite(max_ratio) or max_ratio <= 0):
        raise ValueError("Retained EPUB expansion ratio limit must be finite and positive.")


def _exceeds_expansion_ratio(expanded_bytes, compress_size, max_ratio):
    """Compare expanded_bytes / max(1, compress_size) > max_ratio using exact arithmetic."""
    denom_size = max(1, compress_size)
    if isinstance(max_ratio, int):
        return expanded_bytes > max_ratio * denom_size
    num, den = max_ratio.as_integer_ratio()
    return expanded_bytes * den > num * denom_size


def _validate_zip_member_entry(info, *, allow_directory=False,
                               max_ratio=EPUB_MAX_EXPANSION_RATIO):
    """Validate one ZipInfo for mode, encryption, sizes, and declared ratio."""
    _validate_max_ratio(max_ratio)
    name = getattr(info, 'filename', None)
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid EPUB archive member.")
    file_size = info.file_size
    compress_size = info.compress_size
    if (isinstance(file_size, bool) or not isinstance(file_size, int) or file_size < 0
            or isinstance(compress_size, bool) or not isinstance(compress_size, int)
            or compress_size < 0):
        raise ValueError("EPUB archive member has invalid size metadata: %s" % name)
    if info.flag_bits & 0x1:
        raise ValueError("EPUB archive member is unsafe or encrypted: %s" % name)
    unix_mode = (info.external_attr >> 16) & 0o170000
    is_dir = info.is_dir()
    if is_dir and not allow_directory:
        raise ValueError("EPUB archive member is a directory: %s" % name)
    if is_dir and file_size != 0:
        raise ValueError("Retained EPUB directory member must not carry payload bytes: %s" % name)
    if unix_mode == stat.S_IFLNK:
        raise ValueError("Retained EPUB member is a symlink: %s" % name)
    if unix_mode == stat.S_IFIFO:
        raise ValueError("Retained EPUB member is a FIFO: %s" % name)
    allowed_modes = (0, stat.S_IFREG, stat.S_IFDIR) if allow_directory else (0, stat.S_IFREG)
    if unix_mode not in allowed_modes or (not is_dir and unix_mode == stat.S_IFDIR):
        raise ValueError("Retained EPUB member is not a regular file or directory: %s" % name)
    if not is_dir and _exceeds_expansion_ratio(file_size, compress_size, max_ratio):
        raise ValueError("Retained EPUB member has an excessive expansion ratio: %s" % name)


def _preflight_readaloud_archive(infos, *, allow_large_audio=False):
    """Enforce tight EPUB member count, expanded byte budget, and expansion ratios."""
    from archive_utils import MAX_ARCHIVE_BYTES
    if len(infos) > _get_retained_member_limit():
        raise ValueError("Retained EPUB has too many members.")
    total_expanded = 0
    non_audio_expanded = 0
    for info in infos:
        _validate_zip_member_entry(info, allow_directory=True)
        total_expanded += info.file_size
        if not allow_large_audio or not info.filename.lower().endswith(('.mp3', '.m4a', '.mp4', '.ogg', '.opus')):
            non_audio_expanded += info.file_size
    archive_limit = _get_retained_archive_limit()
    if allow_large_audio:
        if total_expanded > MAX_ARCHIVE_BYTES or non_audio_expanded > archive_limit:
            raise ValueError("Retained EPUB expands beyond the archive limit.")
    elif total_expanded > archive_limit:
        raise ValueError("Retained EPUB expands beyond the archive limit.")


def _get_archive_member_index(infos):
    """Index one immutable directory, preserving duplicate refusal."""
    members = {}
    for info in infos:
        members[info.filename] = info if info.filename not in members else None
    return members


def _read_archive_member_bounded(archive, name, max_bytes, *, member_index=None):
    """Read one archive member bounded BEFORE materialization.

    Strict EPUB name, uniqueness, mode, encryption, byte-limit, and
    expansion-ratio checks guard a chunked read through
    :func:`alexandria_alignment.read_epub_member_chunk` so oversize members,
    symlinks/FIFOs, high-ratio bombs, and corrupt BZIP2 streams fail closed
    without holding more than ``max_bytes + 1`` decompressed bytes.
    """
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError("EPUB archive member byte limit must be a nonnegative integer.")
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid EPUB archive member.")
    members = member_index if member_index is not None else _get_archive_member_index(archive.infolist())
    if name not in members:
        raise ValueError("EPUB archive member is missing: %s" % name)
    info = members[name]
    if info is None:
        raise ValueError("EPUB archive member is ambiguous: %s" % name)
    if not is_safe_epub_member_name(name):
        raise ValueError("Unsafe EPUB archive member: %s" % name)
    _validate_zip_member_entry(info, allow_directory=False)
    if info.file_size > max_bytes:
        raise ValueError(f"archive member {name!r} exceeds {max_bytes}-byte limit")
    read_cap = min(max_bytes, info.file_size)
    chunks = bytearray()
    with archive.open(info) as source:
        while True:
            step = min(64 * 1024, read_cap - len(chunks) + 1)
            block = _read_member_chunk(source, info, step)
            if not block:
                break
            chunks.extend(block)
            if len(chunks) > max_bytes:
                raise ValueError(f"archive member {name!r} exceeds {max_bytes}-byte limit")
            if len(chunks) > info.file_size:
                raise ValueError("EPUB archive member disagrees with its declared size: %s" % name)
            if _exceeds_expansion_ratio(len(chunks), info.compress_size, EPUB_MAX_EXPANSION_RATIO):
                raise ValueError("Retained EPUB member has an excessive expansion ratio: %s" % name)
    raw = bytes(chunks)
    if len(raw) != info.file_size:
        raise ValueError("EPUB archive member disagrees with its declared size: %s" % name)
    return raw


def _read_archive_xml_bounded(archive, name, max_bytes, *, member_index=None):
    """Read one bounded XML archive member and reject unsafe entity declarations."""
    raw = _read_archive_member_bounded(archive, name, max_bytes, member_index=member_index)
    _validate_raw_xml_entities(raw, name)
    return raw


def _get_validated_epub_language(metadata):
    if metadata is None:
        return None
    languages = metadata.findall('{http://purl.org/dc/elements/1.1/}language')
    language = "".join(languages[0].itertext()).strip() if languages else None
    if language is not None and not re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]+)*", language):
        raise ValueError("Retained EPUB language tag is invalid.")
    return language


def _validate_open_epub_stream(stream):
    """Reject non-regular file descriptors (FIFOs/devices) and oversized streams."""
    # Lazy import, as for a path below. Both reads use this one limit (#4365).
    from talhand_bounded_io import MAX_RETAINED_EPUB_BYTES as max_retained_bytes
    fileno = getattr(stream, "fileno", None)
    if callable(fileno):
        try:
            fd = fileno()
        except (OSError, ValueError, io.UnsupportedOperation):
            fd = None
        if fd is not None:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("Retained EPUB stream is not a regular file.")
            if st.st_size > max_retained_bytes:
                raise ValueError("Retained EPUB exceeds the regular-file size bound.")
            return
    seekable = getattr(stream, "seekable", None)
    if callable(seekable) and not seekable():
        raise ValueError("Retained EPUB stream is not seekable.")
    seek = getattr(stream, "seek", None)
    tell = getattr(stream, "tell", None)
    if callable(seek) and callable(tell):
        pos = tell()
        try:
            size = seek(0, os.SEEK_END)
        finally:
            seek(pos)
        if size > max_retained_bytes:
            raise ValueError("Retained EPUB exceeds the size bound.")


def copy_element_tree(element):
    """Deep-copy an ElementTree element iteratively without C-stack recursion (#4238).

    ``copy.deepcopy(element)`` calls itself in C for each level, which overflows
    the C stack on deep markup in Python 3.10 and raises ``RecursionError`` in
    Python 3.14. ``copy.copy(element)`` shares ``element.attrib``, so detach
    each element's attribute dict too.
    """
    clone = _copy_element_shallow(element)
    pending = [clone]
    while pending:
        parent = pending.pop()
        for index, child in enumerate(parent):
            parent[index] = _copy_element_shallow(child)
        pending.extend(parent)
    return clone


def get_serialized_xml(root):
    """Return exactly ``ET.tostring(root, encoding="unicode")`` at any depth (#4238).

    ElementTree calls itself for each level, so a page with 1,000 nested
    elements raised ``RecursionError``.
    """
    qnames, namespaces = ET._namespaces(root)
    declarations = ''.join(
        f' xmlns{":" + prefix if prefix else ""}="{ET._escape_attrib(uri)}"'
        for uri, prefix in sorted(namespaces.items(), key=lambda item: item[1]))
    parts = []
    pending = [root]
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            parts.append(node)
            continue
        tail = ET._escape_cdata(node.tail) if node.tail else ''
        raw_tag = node.tag
        if raw_tag is ET.Comment:
            parts.append(f'<!--{node.text}-->{tail}')
            continue
        if raw_tag is ET.ProcessingInstruction:
            parts.append(f'<?{node.text}?>{tail}')
            continue
        tag = qnames[raw_tag.text if isinstance(raw_tag, ET.QName) else raw_tag]
        if tag is None:
            if node.text:
                parts.append(ET._escape_cdata(node.text))
            if tail:
                pending.append(tail)
            pending.extend(reversed(node))
            continue
        parts.append(f'<{tag}{declarations if node is root else ""}')
        for key, value in node.items():
            if isinstance(key, ET.QName):
                key = key.text
            escaped = qnames[value.text] if isinstance(value, ET.QName) else ET._escape_attrib(value)
            parts.append(f' {qnames[key]}="{escaped}"')
        if node.text or len(node):
            parts.append('>' + ET._escape_cdata(node.text or ''))
            pending.append(f'</{tag}>{tail}')
            pending.extend(reversed(node))
        else:
            parts.append(' />' + tail)
    return ''.join(parts)


def get_epub_language_from_path(retained_path):
    """Read dc:language from a retained EPUB path, bounded.

    Streams container.xml and the OPF through the same bounded
    member reader used for spine documents; the whole archive is
    never materialized. Returns the language tag or ''.
    """
    import zipfile as _zf
    import zlib as _zlib
    from contextlib import nullcontext
    try:
        import lzma as _lzma
        _malformed = (_zf.BadZipFile, ET.ParseError, RecursionError, KeyError,
                      _zlib.error, _lzma.LZMAError, *_EXTRA_CORRUPT_ZIP_ERRORS)
    except ImportError:
        # An absent stdlib codec is an unsupported-read error, not corruption.
        _malformed = (_zf.BadZipFile, ET.ParseError, RecursionError, KeyError,
                      _zlib.error, *_EXTRA_CORRUPT_ZIP_ERRORS)
    if isinstance(retained_path, (str, bytes, os.PathLike)):
        # Lazy import keeps the in-memory builder API free of an import cycle.
        from talhand_bounded_io import _open_retained_epub
        path_str = os.fsdecode(retained_path)
        source_context = _open_retained_epub(path_str)
    else:
        _validate_open_epub_stream(retained_path)
        source_context = nullcontext(retained_path)
    try:
        with source_context as source, _zf.ZipFile(source) as archive:
            opf_path, package, _ = _get_retained_package(archive)
        namespace = package.tag.split('}')[0] + '}' if '}' in package.tag else ''
        metadata = package.find(namespace + 'metadata')
        return _get_validated_epub_language(metadata) or ""
    except _malformed as error:
        raise ValueError("Retained EPUB archive or publication metadata is malformed.") from error
    except RuntimeError as error:  # Includes NotImplementedError from ZIP codecs/features.
        raise ValueError("Retained EPUB ZIP reading is unsupported or unavailable: %s"
                         % str(error)[:256]) from error
