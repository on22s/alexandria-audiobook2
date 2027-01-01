import re
import codecs
import functools
import unicodedata
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat

from nanahoshi_alignment_text_match import (
    CData,
    NavigableString,
    RubyParenthesisString,
    RubyTextString,
    epub,
)
from nanahoshi_epub_html_flow import (
    HTML_BLOCKS,
    HTML_CONTAINERS,
    HTML_SKIPPED_TAGS,
    _DECODE_DAMAGE_MARK,
    _HTML5_SHORT_COMMENT_RE,
    _RUBY_TAG,
    _get_ruby_collector,
    _has_visible_after_body,
    _parse_html_soup,
    get_epub_word_text,
)


# Python codecs that transform text or bytes instead of naming a character set.
# An XML declaration can never legitimately select one (#2368): ``unicode_escape``
# and ``raw_unicode_escape`` decode 8-bit document bytes to plausible mojibake
# without raising, and ``idna``/``punycode`` are text transforms, not charsets.
_PYTHON_ONLY_CODECS = frozenset({
    'unicode-escape', 'raw-unicode-escape', 'idna', 'punycode', 'undefined',
})
_UTF16_32_CODECS = frozenset({
    'utf-16', 'utf-16-le', 'utf-16-be',
    'utf-32', 'utf-32-le', 'utf-32-be',
})

# WHATWG Encoding labels for the Japanese codecs that Python does not know.
# Browsers and libxml2 read them, so a chapter declaring one was refused or
# narrated as U+FFFD mojibake (#2707 review 1). ``windows-31j`` is the IANA
# name of cp932. The Shift_JIS labels resolve to ``shift_jis``, which
# :func:`_decode_head_encoding` reads as cp932 when the bytes need it.
_WHATWG_JAPANESE_CODEC_LABELS = {
    'windows_31j': 'cp932',
    'x_sjis': 'shift_jis',
    'x_euc_jp': 'euc_jp',
    'cseucpkdfmtjapanese': 'euc_jp',
}

# What every cp932 read of EPUB markup decodes with, whatever the label
# (``cp932``, ``MS932``, ``windows-31j``, or a Shift_JIS label promoted by
# :func:`_is_cp932_only`). Python's cp932 maps the user-defined pairs 0xF040 to
# 0xF9FC to private-use U+E000 to U+E757, and the single bytes 0xA0 and 0xFD to
# 0xFF to private-use U+F8F0 to U+F8F3. A private-use character is unspeakable
# (``speech_policy`` drops category ``Co``), so a gaiji in a name would vanish
# from the audio without a word (#2707 review 2 M1). This codec reads those
# bytes as decode damage instead, which every reader refuses when it reaches
# narrated text, as main refused them under ``shift_jis``. Byte 0x80, which
# cp932 reads as the C1 control U+0080, is damage too. No other Japanese codec
# Python ships yields any of these characters.
_CP932_TEXT_CODEC = 'alexandria_cp932_text'
_CP932_DAMAGE_RE = re.compile('[\x80\ue000-\uf8ff\U000f0000-\U0010ffff]')


def _decode_cp932_text(data, errors='strict', final=True):
    """Decode ``data`` as cp932, with :data:`_CP932_DAMAGE_RE` output as errors.

    Return ``(text, consumed)``. ``errors`` handles both cp932's own decode
    errors and every byte sequence that would decode to a refused character,
    so the tolerant reader replaces it and the damage scan marks it like any
    other undecodable byte. Bytes left at the end of a non-final call are
    not consumed.
    """
    data = bytes(data)
    decoder = codecs.getincrementaldecoder('cp932')(errors)
    text = decoder.decode(data, final)
    if _CP932_DAMAGE_RE.search(text) is None:
        return text, len(data) - len(decoder.getstate()[0])
    # Walk cp932's own units: a single byte at or below 0x80, 0xA0-0xDF and
    # 0xFD-0xFF; otherwise a lead byte with its trail when the pair maps, or
    # a one-byte error when it does not, as CPython's decoder steps.
    handler = codecs.lookup_error(errors)
    parts, start, pos, size = [], 0, 0, len(data)
    while pos < size:
        byte = data[pos]
        if byte <= 0x80 or 0xA0 <= byte <= 0xDF or byte >= 0xFD:
            width = 1
        elif pos + 1 >= size:
            break  # an incomplete trailing pair: the tail decode below decides
        else:
            try:
                data[pos:pos + 2].decode('cp932')
            except UnicodeDecodeError:
                pos += 1  # cp932's own error: the segment decode reports it
                continue
            width = 2
        unit = data[pos:pos + width]
        if _CP932_DAMAGE_RE.search(unit.decode('cp932')) is None:
            pos += width
            continue
        parts.append(data[start:pos].decode('cp932', errors))
        replacement, pos = handler(UnicodeDecodeError(
            'cp932', data, pos, pos + width, 'private-use or C1 character'))
        if pos < 0:
            pos += size
        parts.append(replacement)
        start = pos
    decoder = codecs.getincrementaldecoder('cp932')(errors)
    parts.append(decoder.decode(data[start:], final))
    return ''.join(parts), size - len(decoder.getstate()[0])


class _Cp932TextIncrementalDecoder(codecs.BufferedIncrementalDecoder):
    @staticmethod
    def _buffer_decode(data, errors, final):
        return _decode_cp932_text(data, errors, final)


def _get_cp932_text_codec():
    cp932 = codecs.lookup('cp932')
    return codecs.CodecInfo(
        name='cp932', encode=cp932.encode,
        decode=lambda data, errors='strict': _decode_cp932_text(data, errors),
        incrementalencoder=cp932.incrementalencoder,
        incrementaldecoder=_Cp932TextIncrementalDecoder,
        streamwriter=cp932.streamwriter)


def _find_alexandria_codec(name):
    """Return the codec for a WHATWG Japanese label Python lacks, or None.

    Registered as a codec search function, so ``codecs.lookup`` and every
    declaration check here share one answer (Rule 15). Expat never decodes
    with these codecs: it refuses every multi-byte codec, and
    ``parse_epub_xhtml_chapter`` retries that refusal through the shared
    decode. It also answers :data:`_CP932_TEXT_CODEC`.
    """
    if name == _CP932_TEXT_CODEC:
        return _get_cp932_text_codec()
    target = _WHATWG_JAPANESE_CODEC_LABELS.get(name.replace('-', '_'))
    return codecs.lookup(target) if target else None


def _ensure_codec_search_registered():
    """Register :func:`_find_alexandria_codec` unless a load already did.

    The search functions live for the process, so a second load of this
    module (under another name) must not add a second one.
    """
    try:
        codecs.lookup(_CP932_TEXT_CODEC)
    except LookupError:
        codecs.register(_find_alexandria_codec)


_ensure_codec_search_registered()

# XML allows any amount of whitespace (or any other character) inside the
# declaration, and Expat reads the whole declaration before it acts on
# ``encoding=``. Reading only the first 256/512 bytes made the shared codec
# decision disagree with Expat: ``encoding="idna"`` after ~230 bytes of padding
# was invisible here and Expat handed it to Python, which raised a raw
# ``UnicodeError`` (#2368/#2370/#2375). The declaration is therefore read up to
# its closing ``?>``, with a generous byte cap so a hostile member cannot make
# the classifier scan the whole file. A declaration still unterminated at the
# cap is malformed; both consumers treat that as the documented refusal.
EPUB_XML_DECL_MAX_BYTES = 64 * 1024


def is_unusable_epub_codec(name):
    """Return whether ``name`` is a declaration this pipeline cannot use.

    One decision for markup decoding and for Expat (Rule 15):
    :func:`_decode_head_encoding` asks it about a chapter's declaration and
    ``epub_package.parse_epub_xml`` asks it about the same declaration before
    parsing a nav, NCX, OPF or container document. True for a name that is not
    a codec, for the binary transforms (``base64``, ``uu``, ``zlib``, ...), and
    for the Python-only text transforms (``unicode_escape``,
    ``raw_unicode_escape``, ``idna``, ``punycode``, ``undefined``): the last
    three are the declarations Expat hands to Python and that then raise a raw
    ``UnicodeError`` instead of an Expat refusal (#2368, #2370, #2375).
    """
    try:
        codec = codecs.lookup(name)
    except (LookupError, ValueError, TypeError):
        return True
    # ``_is_text_encoding`` is the flag CPython's own TextIOWrapper consults;
    # the binary transforms (uu, base64, hex, zlib, ...) are not charsets.
    return (not getattr(codec, '_is_text_encoding', True)
            or codec.name in _PYTHON_ONLY_CODECS)


def _find_epub_xml_declaration_span(prolog):
    """Return ``(end, unterminated)`` for a leading XML declaration.

    ``end`` is the index just past the declaration's closing ``?>`` in
    ``prolog``, or None when the document does not start with one.
    ``unterminated`` is True when a declaration starts but its ``?>`` is not
    inside ``prolog``; callers pass a prolog already bounded by
    :data:`EPUB_XML_DECL_MAX_BYTES`.

    Only ``<?xml`` followed by whitespace is the declaration: a processing
    instruction whose target merely begins with the same letters
    (``<?xml-stylesheet ...?>``) is not one, even when it carries an
    ``encoding`` pseudo-attribute (review 3 N3). One extent serves both
    consumers (Rule 15) - the codec decision and the strict fallback's
    declaration strip must agree on where the declaration ends.
    """
    start = re.match(r'\s*<\?xml(?=\s)', prolog)
    if start is None:
        return None, False
    end = prolog.find('?>', start.end())
    if end < 0:
        return None, True
    return end + 2, False


def _read_epub_xml_declaration(raw):
    """Read the bounded declaration and the encoding signaled by its bytes."""
    transport = None
    if raw.startswith(codecs.BOM_UTF8):
        transport = 'utf-8'
        head = raw[3:3 + EPUB_XML_DECL_MAX_BYTES].decode('latin-1')
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        transport = 'utf-16-le' if raw.startswith(codecs.BOM_UTF16_LE) else 'utf-16-be'
        head = raw[:EPUB_XML_DECL_MAX_BYTES].decode('utf-16', errors='replace')
    elif raw.startswith(b'<\x00'):
        transport = 'utf-16-le'
        head = raw[:EPUB_XML_DECL_MAX_BYTES].decode(transport, errors='replace')
    elif raw.startswith(b'\x00<'):
        transport = 'utf-16-be'
        head = raw[:EPUB_XML_DECL_MAX_BYTES].decode(transport, errors='replace')
    else:
        head = raw[:EPUB_XML_DECL_MAX_BYTES].decode('latin-1')
    end, unterminated = _find_epub_xml_declaration_span(head)
    return (head[:end] if end is not None else None), unterminated, transport


def get_epub_declared_encoding(raw):
    """Return ``(name, present, unterminated)`` for an XML declaration's encoding.

    ``present`` is True when the document carries an encoding declaration.
    ``name`` is then the declared encoding, or None for a non-ASCII name.
    ``unterminated`` means the closing ``?>`` was not found within
    :data:`EPUB_XML_DECL_MAX_BYTES`. The bounded reader honours a BOM or
    UTF-16 byte signature and includes padding before the encoding attribute.
    """
    if not isinstance(raw, (bytes, bytearray)):
        return None, False, False
    declaration, unterminated, _transport = _read_epub_xml_declaration(bytes(raw))
    if unterminated:
        # A declaration that needs more than the cap is malformed. Do not fall
        # through to Expat: it would read the unbounded declaration and hand an
        # unclassifiable codec to Python.
        return None, True, True
    if declaration is None:
        return None, False, False
    match = re.search(r'\bencoding\s*=\s*[\'"]([^\'"]+)[\'"]', declaration)
    if match is None:
        return None, False, False
    name = match.group(1)
    if not name.isascii():
        # A non-ASCII name is not a valid EncName; Expat reports it as malformed
        # XML, which every reader already handles. It is still a declaration.
        return None, True, False
    return name, True, False


def _check_retained_epub_xml_declaration(raw):
    """Check the original declaration before normalizing its encoding."""
    # Decoding consumes the first BOM. Refuse a second one before the
    # normalizer can remove it and expose an unchecked declaration.
    if raw.startswith((codecs.BOM_UTF8 * 2, codecs.BOM_UTF16_LE * 2,
                       codecs.BOM_UTF16_BE * 2)):
        raise ValueError('Duplicate XML byte order mark')
    declaration, unterminated, transport = _read_epub_xml_declaration(raw)
    if unterminated:
        raise ValueError('XML declaration does not end within the read limit')
    if declaration is None:
        return
    # A forced parser encoding checks the grammar even for legacy codecs
    # Expat cannot stream. Independently check the parsed name against the
    # original bytes, since the forced encoding suppresses that check.
    names = []
    parser = expat.ParserCreate('utf-8')
    parser.XmlDeclHandler = lambda _version, name, _standalone: names.append(name)
    try:
        parser.Parse(declaration + '<root/>', True)
    except expat.ExpatError as error:
        raise ValueError('Malformed XML declaration') from error
    name, = names
    if name is None or is_unusable_epub_codec(name):
        return
    codec = codecs.lookup(name).name
    if transport is None:
        compatible = codec not in _UTF16_32_CODECS
    elif transport == 'utf-8':
        # A UTF-8 BOM wins even over a conflicting declaration. Its
        # grammar and the actual UTF-8 bytes still have to be valid.
        return
    else:
        compatible = codec in ('utf-16', transport)
    if not compatible:
        raise ValueError('XML declaration conflicts with the original byte encoding')


def _declared_multibyte_encoding_fits(raw: bytes, encoding: str) -> bool:
    """Return whether a declared UTF-16/UTF-32 codec legitimately reads ``raw``.

    A BOM or a real UTF-16 byte signature is detected before the declaration is
    read, so the declaration only decides for a document *without* its matching
    BOM. A valid BOM-less UTF-16 document still begins with markup; a wrong
    declaration over 8-bit bytes decodes to CJK mojibake (``utf-16``) or
    replacement characters (``utf-32``). Treating that as unusable sends the
    bytes to the strict UTF-8 fallback instead of narrating the wrong text
    (Rule 21).
    """
    try:
        decoded = raw.decode(encoding, errors='replace')
    except (LookupError, ValueError, UnicodeError):
        return False
    return '\ufffd' not in decoded and decoded.lstrip().startswith('<')


def get_epub_xml_parser_encoding(raw):
    """Override Expat's declaration only for a UTF-8 byte order mark."""
    return 'utf-8' if raw.startswith(codecs.BOM_UTF8) else None


def _decode_head_encoding(raw: bytes) -> tuple[str, bool]:
    """Return ``(codec, declared_usable)`` for an EPUB markup item.

    ``declared_usable`` is False when the XML declaration names something that
    is not an ASCII codec name this build can look up: a non-ASCII name, a name
    containing NUL, or no such codec. It is also False for a Python-only
    transform codec, and for a UTF-16/UTF-32 declaration that does not fit the
    bytes (see :func:`_declared_multibyte_encoding_fits`). The returned
    codec is then the fallback, UTF-8 with BOM handling. A codec that passes this
    classification can still refuse the document's bytes; that is decided on
    the real bytes in :func:`_read_epub_markup`.
    """
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return 'utf-16', True
    if raw.startswith(b'<\0'):
        return 'utf-16-le', True
    if raw.startswith(b'\0<'):
        return 'utf-16-be', True
    if get_epub_xml_parser_encoding(raw):
        return 'utf-8-sig', True
    encoding, declared, unterminated = get_epub_declared_encoding(raw)
    if not declared:
        return 'utf-8-sig', True
    # A NUL name, an unknown or binary-transform name (base64, hex), a
    # Python-only transform, and a declaration too long to read to its closing
    # ``?>`` are all the same unusable declaration
    # (:func:`is_unusable_epub_codec`, shared with ``parse_epub_xml``).
    if unterminated or encoding is None or is_unusable_epub_codec(encoding):
        return 'utf-8-sig', False
    codec = codecs.lookup(encoding)
    if (codec.name in _UTF16_32_CODECS
            and not _declared_multibyte_encoding_fits(raw, encoding)):
        return 'utf-8-sig', False
    if codec.name == 'cp932' or (codec.name == 'shift_jis' and _is_cp932_only(raw)):
        return _CP932_TEXT_CODEC, True
    return encoding, True


def is_epub_declaration_usable(raw):
    """Return whether the shared decode honours a member's declaration.

    False means the declaration names something this pipeline cannot use, so
    the decode reads the member as strict UTF-8 instead (#2368). A member
    without a declaration is read by its BOM or as UTF-8, which is usable.
    """
    return _decode_head_encoding(bytes(raw))[1]


def _is_cp932_only(raw):
    """Return whether ``raw`` is cp932 that Python's ``shift_jis`` refuses.

    Browsers and libxml2 read every Shift_JIS label as Windows-31J (cp932),
    whose NEC and IBM extensions (``①``, ``髙``) are common in Japanese
    EPUBs. Python's ``shift_jis`` refuses them, so such a chapter was refused
    as damage (#2707 review 1). Bytes that ``shift_jis`` reads keep it, so its
    mappings (``\x81\x60`` is U+301C) do not change. A bounded slice may
    end inside a character, so neither decode is final.

    The cp932 read is :data:`_CP932_TEXT_CODEC`, so bytes that only decode to
    a private-use or C1 character keep ``shift_jis``, and its refusal, as on
    main.
    """
    for codec in ('shift_jis', _CP932_TEXT_CODEC):
        try:
            codecs.getincrementaldecoder(codec)().decode(raw, final=False)
        except UnicodeDecodeError:
            continue
        return codec == _CP932_TEXT_CODEC
    return False


class EpubMarkupRefusal(ValueError):
    """Markup this pipeline refuses to read or narrate.

    Shared by every EPUB reader (Rule 15) so a UTF-32 member is named the same
    way by extraction, ``load_epub`` and the Expat readers (#2448), and so a
    document that starts with U+0000, or a BOM-first UTF-16 document that
    contains one, is named for what it is rather than for UTF-32.
    """


# The JDK's XML parser has the same default limit for a name or namespace URI.
EPUB_MAX_NAMESPACE_URI_CHARS = 1_000
# All different ``{uri}name`` strings of one document together.
EPUB_MAX_EXPANDED_NAME_CHARS = 4 * 1024**2


class EpubNamespaceGuard:
    """Refuse markup whose names grow far beyond the source (#4192).

    A namespace-aware Expat parser writes the whole namespace URI into every
    element name and prefixed attribute name. A long URI is declared once, so a
    small file without a DTD could fill gigabytes. Expat expands all attributes
    of a tag before it calls a handler, so that parser cannot stop itself.

    This parser has namespaces off and never expands a name. Feed it all data
    before the namespace-aware parser gets it. ``check_element`` receives each
    raw start tag as ``(name, [attribute, value, ...])``.
    """

    def __init__(self, resource=None, encoding=None, check_element=None):
        self._resource = resource
        self._check_element = check_element
        self._bindings = {'xml': 'http://www.w3.org/XML/1998/namespace'}
        self._undo = []
        self._names = set()
        self._name_chars = 0
        self.parser = expat.ParserCreate(encoding)
        self.parser.ordered_attributes = True
        self.parser.StartElementHandler = self._start_element
        self.parser.EndElementHandler = self._end_element

    def feed(self, data, final=False):
        try:
            self.parser.Parse(data, final)
        except expat.ExpatError:
            # The namespace-aware parser stops at the same place and reports it.
            pass
        finally:
            if final:
                self.close()

    def close(self):
        """Break the parser-handler cycle so the parser's buffers are freed now."""
        self.parser.StartElementHandler = self.parser.EndElementHandler = None
        self.parser.StartDoctypeDeclHandler = None
        self.parser.EntityDeclHandler = self.parser.AttlistDeclHandler = None

    def _start_element(self, name, attributes):
        if self._check_element is not None:
            self._check_element(name, attributes)
        undo = None
        prefixed = ()
        if attributes:
            keys = attributes[::2]
            for index, key in enumerate(keys):
                if key == 'xmlns' or key.startswith('xmlns:'):
                    uri = attributes[2 * index + 1]
                    if len(uri) > EPUB_MAX_NAMESPACE_URI_CHARS:
                        self._refuse()
                    if undo is None:
                        undo = []
                    prefix = key[6:]
                    undo.append((prefix, self._bindings.get(prefix)))
                    self._bindings[prefix] = uri
            # A declaration counts nothing here: the prefix ``xmlns`` has no URI.
            prefixed = [key for key in keys if ':' in key]
        self._undo.append(undo)
        # An attribute without a prefix has no namespace. An element has the default one.
        for qualified in (name, *prefixed):
            prefix, _, local = qualified.rpartition(':')
            uri = self._bindings.get(prefix)
            if uri and (uri, local) not in self._names:
                self._names.add((uri, local))
                self._name_chars += len(uri) + len(local)
                if self._name_chars > EPUB_MAX_EXPANDED_NAME_CHARS:
                    self._refuse()

    def _end_element(self, _name):
        for prefix, previous in self._undo.pop() or ():
            self._bindings[prefix] = previous

    def _refuse(self):
        raise _get_namespace_refusal(self._resource)


def _get_namespace_refusal(resource):
    where = f': {resource!r}' if resource else '.'
    return EpubMarkupRefusal(f'EPUB resource has XML namespace names beyond the safe size{where}')


def _skip_internal_subset(_name, _system_id, _public_id, has_internal_subset):
    if has_internal_subset:
        raise ValueError('The package has its own DTD declarations')


def check_epub_package_namespaces(raw, resource=None):
    """Refuse a container or package document with huge names before lxml reads it (#4430).

    EbookLib reads both with lxml, which repairs markup and reads encodings that
    stop Expat. So this check can end early, and :func:`check_epub_element_namespaces`
    and :func:`check_epub_metadata_names` check what lxml built. A DTD of the
    document itself also ends it: Expat would expand entities and attribute
    defaults here, and libxml2 limits them itself.
    """
    guard = EpubNamespaceGuard(resource, get_epub_xml_parser_encoding(raw))
    guard.parser.StartDoctypeDeclHandler = _skip_internal_subset
    try:
        guard.feed(raw, final=True)
    except EpubMarkupRefusal:
        raise
    except (LookupError, ValueError):
        # Expat cannot read the encoding, or _skip_internal_subset stopped it.
        return


def check_epub_element_namespaces(element, resource=None):
    """Refuse an lxml element in the scope of a very long prefix or namespace URI (#4430).

    lxml stores each one once, but writes the URI again into every name, and copies
    every prefix and URI in scope each time that a reader asks for ``nsmap``. Return
    the number of characters in one such copy, and the length of the longest URI.
    """
    copied = longest = 0
    for prefix, uri in element.nsmap.items():
        prefix_size, uri_size = len(prefix or ''), len(uri)
        if max(prefix_size, uri_size) > EPUB_MAX_NAMESPACE_URI_CHARS:
            raise _get_namespace_refusal(resource)
        longest = max(longest, uri_size)
        copied += prefix_size + uri_size + 1
    return copied, longest


def check_epub_metadata_names(metadata, resource=None):
    """Refuse the lxml ``metadata`` element before EbookLib expands its names (#4430).

    For every child, EbookLib copies the map of all namespaces in scope and keeps
    one ``{uri}name`` string for each attribute, also when the names repeat. Count
    that copy, and the longest URI for each name, so that nothing is expanded here.
    """
    total = 0
    for child in metadata:
        copied, longest = check_epub_element_namespaces(child, resource)
        total += copied + longest * (1 + len(child.attrib))
        if total > EPUB_MAX_EXPANDED_NAME_CHARS:
            raise _get_namespace_refusal(resource)


def has_long_epub_element_name(tree):
    """Whether the name of an element in an lxml tree has a very long namespace URI (#4430)."""
    # The URI is between the braces of ``{uri}name``.
    return any(element.tag.rfind('}') - 1 > EPUB_MAX_NAMESPACE_URI_CHARS for element in tree.iter('*'))


# Shared by chapter import, navigation, read-aloud and its streaming SVG reader.
# HTML 4 names 252 entities, and a chapter may list them all in its DOCTYPE.
_MAX_DTD_ENTITY_DECLARATIONS = 256
_MAX_DTD_ATTRIBUTE_DECLARATIONS = 4096
# Expat revisits even attributes without defaults at every matching start tag.
_MAX_REPEATED_DTD_ATTRIBUTES = 128
_MAX_DTD_ATTRIBUTE_VISITS = 1024**2
_MAX_DTD_ENTITY_VALUE_BYTES = 4096
_MAX_DTD_EXPANSION_BYTES = 64 * 1024
_MAX_DTD_AMPLIFICATION_FACTOR = 4
_DTD_FREE_ATTRIBUTE_NAME_BYTES = 16
_DTD_GROWTH_PER_BYTE = 2
_EXPAT_AMPLIFICATION_ERROR = expat.errors.codes.get(
    'limit on input amplification factor (from DTD and entities) breached', 43)
_ASCII_MARKUP_CODECS = frozenset({'utf-8', 'utf-8-sig', 'ascii', 'iso8859-1', 'cp1252'})
_DTD_PREDEFINED_ENTITIES = frozenset({b'amp', b'lt', b'gt', b'quot', b'apos'})
_DTD_ENTITY_REFERENCE_RE = re.compile(rb'&([^#\s&;<>][^\s&;<>]*);')
_DTD_TOKEN_RE = re.compile(rb'<!--|<\?|<!ATTLIST\b|["\'>\]]')
_DTD_TOKEN_ENDS = {b'<!--': b'-->', b'<?': b'?>', b'"': b'"', b"'": b"'"}
# One name letter for each byte above 7F: Cyrillic, then phonetic letters.
_DTD_BYTE_VIEW = ''.join(map(chr, (*range(0x80), *range(0x410, 0x450), *range(0x250, 0x290))))


# In a literal chapter Expat expands references only in attribute values.
# XML forbids a literal "<" there, but ">" and the other quote are legal.
_ATTRIBUTE_REFERENCE_RE = re.compile(rb"""=\s*(?:"[^"<]*&|'[^'<]*&)""")


def get_dtd_growth_limit(size):
    return max(_DTD_GROWTH_PER_BYTE * size, min(
        _MAX_DTD_EXPANSION_BYTES, max(4096, size * _MAX_DTD_AMPLIFICATION_FACTOR)))


def get_dtd_attribute_limit(size):
    # A written attribute takes at least five bytes, so only defaults can pass this.
    return max(16 * 1024, size // 5)


class EpubDtdRefusal(EpubMarkupRefusal):
    """Distinguish unsafe declarations from a namespace or encoding refusal."""


class EpubNestedEntityRefusal(EpubDtdRefusal):
    """Read-aloud gives a specific diagnostic for nested references."""


class EpubDtdDeclarations:
    """Apply the same declaration and repeated-work limits to XML and streaming SVG."""

    def __init__(self, resource):
        self.where = f': {resource!r}' if resource else '.'
        self.entity_count = self.value_bytes = self.attribute_count = 0
        self.implied = {}
        self.seen = set()
        self.visits = 0

    def check_entity(self, name, is_parameter, value, *, byte_view=False, extra_bytes=0):
        """Return the growth per reference. Expat reports only the first definition."""
        if value is None:
            raise EpubDtdRefusal(f'EPUB external DTD entity is not supported{self.where}')
        self.entity_count += 1
        if self.entity_count > _MAX_DTD_ENTITY_DECLARATIONS:
            raise EpubDtdRefusal(f'EPUB DTD declares too many entities{self.where}')
        encoded = value.encode('utf-8')
        size = len(encoded) - extra_bytes
        self.value_bytes += size
        if self.value_bytes > _MAX_DTD_ENTITY_VALUE_BYTES:
            raise EpubDtdRefusal(f'EPUB DTD entity values exceed the safe size{self.where}')
        if is_parameter:
            # XHTML with MathML declares them. Expat never substitutes one, but
            # refuse a value that declares more entities for another reader.
            if '<!ENTITY' in value:
                raise EpubDtdRefusal(f'EPUB parameter DTD entity is not supported{self.where}')
            return 0
        if not _DTD_PREDEFINED_ENTITIES.issuperset(_DTD_ENTITY_REFERENCE_RE.findall(encoded)):
            raise EpubNestedEntityRefusal(f'EPUB nested DTD entity is not supported{self.where}')
        name_size = len(name) if byte_view else len(name.encode('utf-8'))
        return max(0, size - name_size - 2)

    def check_attribute(self, element, default):
        self.attribute_count += 1
        if self.attribute_count > _MAX_DTD_ATTRIBUTE_DECLARATIONS:
            raise EpubDtdRefusal(f'EPUB DTD declares too many attributes{self.where}')
        if default is None:  # Both #IMPLIED and #REQUIRED cost work but emit no bytes.
            self.implied[element] = self.implied.get(element, 0) + 1

    def check_element(self, name):
        count = self.implied.get(name, 0)
        if not count:
            return
        self.visits += count
        if self.visits > _MAX_DTD_ATTRIBUTE_VISITS or (
                count > _MAX_REPEATED_DTD_ATTRIBUTES and name in self.seen):
            raise EpubDtdRefusal(f'EPUB DTD revisits too many attributes{self.where}')
        self.seen.add(name)


class _NoAttributeDefaults(Exception):
    """Stop at the root when the DTD needs no more checks."""


def _get_attribute_default_entities(data, position):
    """Return the entities that attribute defaults of the internal subset reference.

    Expat expands them before it reports the default. Every step moves forward
    and an unclosed token ends the scan, so the time stays linear.
    """
    names, in_attlist = set(), False
    while (token := _DTD_TOKEN_RE.search(data, position)) is not None:
        kind, position = token.group(), token.end()
        closer = _DTD_TOKEN_ENDS.get(kind)
        if closer is not None:
            end = data.find(closer, position)
            if end < 0:
                break  # Malformed: Expat stops at the same token.
            if in_attlist and len(kind) == 1:
                names.update(_DTD_ENTITY_REFERENCE_RE.findall(data, position, end))
            position = end + len(closer)
        elif kind == b']':
            break
        else:
            in_attlist = kind != b'>'
    return names


def _scan_epub_dtd(data, resource, *, byte_view=False, partial=False):
    """Refuse a DTD that can grow the document. Return False if malformed XML stopped the scan.

    Expat never loads an external DTD, so its identifiers are inert. An entity
    may not name a file or another entity. The document may grow by twice its
    size, or by 4x and at most 64 KiB if it is short. ``byte_view`` reads each
    high byte as a name letter instead of UTF-8.
    """
    where = f': {resource!r}' if resource else '.'
    source_size = len(data)
    if byte_view:
        data = codecs.charmap_decode(data, 'strict', _DTD_BYTE_VIEW)[0].encode('utf-8')
    limit = source_size + get_dtd_growth_limit(source_size)
    attribute_limit = get_dtd_attribute_limit(source_size)
    declarations = EpubDtdDeclarations(resource)
    parser = expat.ParserCreate('utf-8')
    growths, default_references = {}, set()
    default_bytes, defaults = {}, set()
    emitted = attributes = 0
    entity_markup = False

    # Each character of the byte view is one source byte, unless a numeric
    # reference names it. If the page has one, count every UTF-8 byte instead.
    counts_characters = byte_view and b'&#' not in data

    def get_size(text):
        return len(text) if counts_characters else len(text.encode('utf-8'))

    def get_attribute_size(name, value):
        return max(0, get_size(name) - _DTD_FREE_ATTRIBUTE_NAME_BYTES) + get_size(value)

    def start_doctype(_name, _system_id, _public_id, has_internal_subset):
        if has_internal_subset:
            default_references.update(_get_attribute_default_entities(data, parser.CurrentByteIndex + 1))

    def check_entity(name, is_parameter, value, *_):
        nonlocal entity_markup
        extra_bytes = 0
        if byte_view and value:
            # Expat stands at the opening quote. Only letters written there are source bytes.
            begin = parser.CurrentByteIndex + 1
            literal = data[begin:data.index(data[begin - 1:begin], begin)]
            extra_bytes = len(literal) - len(literal.decode('utf-8'))
        growth = declarations.check_entity(name, is_parameter, value, byte_view=byte_view, extra_bytes=extra_bytes)
        if not is_parameter and '<' in value:
            entity_markup = True
        if growth > 0:
            name = name.encode('utf-8')
            if name in default_references:
                raise EpubDtdRefusal(f'EPUB DTD ATTLIST default entity expansion is disallowed{where}')
            growths[name] = growth

    def check_attribute(element, name, _type, default, _required):
        declarations.check_attribute(element, default)
        if default is None or (element, name) in defaults:
            return
        defaults.add((element, name))
        default_bytes[element] = default_bytes.get(element, 0) + get_attribute_size(name, default)
        if default_bytes[element] > _MAX_DTD_EXPANSION_BYTES:
            raise EpubDtdRefusal(f'EPUB DTD ATTLIST defaults exceed the safe size{where}')

    def end_doctype():
        # Expat builds a whole attribute value before it calls a handler, so
        # count the written references before it reads the body.
        total = source_size
        for reference in _DTD_ENTITY_REFERENCE_RE.finditer(data, parser.CurrentByteIndex) if growths else ():
            total += growths.get(reference[1], 0)
            if total > limit:
                raise EpubDtdRefusal(f'EPUB DTD entity expansion exceeds the safe size{where}')

    def count_output(size):
        nonlocal emitted
        emitted += size
        if emitted > limit:
            raise EpubDtdRefusal(f'EPUB DTD ATTLIST defaults exceed the safe size{where}')

    def start_element(name, attrs):
        nonlocal attributes
        if not declarations.attribute_count and not entity_markup:
            raise _NoAttributeDefaults
        declarations.check_element(name)
        if not defaults and not entity_markup:
            return
        attributes += len(attrs)
        if attributes > attribute_limit:
            raise EpubDtdRefusal(f'EPUB DTD ATTLIST defaults exceed the safe count{where}')
        count_output(get_size(name) + 3 + sum(map(get_attribute_size, attrs, attrs.values())))

    parser.StartDoctypeDeclHandler = start_doctype
    parser.EndDoctypeDeclHandler = end_doctype
    parser.EntityDeclHandler = check_entity
    parser.AttlistDeclHandler = check_attribute
    parser.StartElementHandler = start_element
    parser.CharacterDataHandler = lambda text: count_output(get_size(text))
    try:
        parser.Parse(data, not partial)
    except _NoAttributeDefaults:
        return True
    except expat.ExpatError as error:
        if error.code == _EXPAT_AMPLIFICATION_ERROR:
            raise EpubDtdRefusal(f'EPUB DTD entity expansion exceeds the safe size{where}') from error
        return False  # The reader owns malformed XML.
    finally:
        # Break the parser-handler cycle so the parser's buffers are freed now.
        parser.StartDoctypeDeclHandler = parser.EndDoctypeDeclHandler = None
        parser.EntityDeclHandler = parser.AttlistDeclHandler = None
        parser.StartElementHandler = parser.CharacterDataHandler = None
    return True


def check_epub_xml_dtd(raw, resource=None, *, attributes_only=False, partial=False):
    """Refuse an unsafe DTD in every text that a reader can take from ``raw`` (#4477).

    Call this before any parser reads the body. A reader follows the declared
    codec, UTF-8 or Latin-1, and may replace a damaged byte. So scan the source
    bytes, and the decoded text too if the codec can spell markup in another
    way or if its high bytes grow in UTF-8. Expat picks UTF-16 from the first
    two bytes and builds the tree up to
    the first character that it forbids. The shared decode can refuse that page
    or read it as UTF-8, so scan both byte orders of every page with a NUL.
    If Expat cannot finish one as UTF-8, scan it again with each high byte
    as a name letter: a byte that is malformed only for this scan must not hide
    the DTD. Only callers with a non-expanding DefaultHandler may request
    the attribute-only check. They keep literal references in character data.
    """
    if isinstance(raw, str):
        if '<!ENTITY' not in raw and '<!ATTLIST' not in raw:
            return
        views = [raw.encode('utf-8', 'surrogatepass')]
    else:
        views = [raw]
        if b'\0' in raw:
            views += [raw.decode(codec, 'replace').encode('utf-8') for codec in ('utf-16-le', 'utf-16-be')]
        encoding = codecs.lookup(_decode_head_encoding(raw)[0]).name
        # Expat turns a high byte of these two codecs into 2 or 3 bytes of UTF-8.
        if (encoding not in _ASCII_MARKUP_CODECS and not encoding.startswith('utf-16')) or (
                encoding in ('iso8859-1', 'cp1252') and not raw.isascii()
                and (b'<!ENTITY' in raw or b'<!ATTLIST' in raw)):
            views.append(_decode_epub_markup_text(raw, resource=resource, partial=partial)[0].encode('utf-8', 'surrogatepass'))
    for data in views:
        if b'<!ENTITY' in data or b'<!ATTLIST' in data:
            if attributes_only and b'<!ATTLIST' not in data and not _ATTRIBUTE_REFERENCE_RE.search(data):
                continue
            # Readers can remove more than one byte order mark.
            data = data.lstrip(codecs.BOM_UTF8)
            if not _scan_epub_dtd(data, resource, partial=partial) and not data.isascii():
                _scan_epub_dtd(data, resource, byte_view=True, partial=partial)


def parse_epub_tree(markup, resource=None, *, encoding=None):
    """Build the tree of one EPUB member with a bounded DTD (#4477) and names (#4192).

    Every EPUB reader that builds an ElementTree uses this function (Rule 15).
    The caller bounds the member and owns each parse error. A caller that passes
    bytes first refuses an unusable declaration, and passes the encoding that
    :func:`get_epub_xml_parser_encoding` returns.
    """
    check_epub_xml_dtd(markup, resource)
    EpubNamespaceGuard(resource, encoding).feed(markup, final=True)
    # Bounded by the two checks above and caller size checks (#4192, #4477).
    return ET.fromstring(markup, parser=ET.XMLParser(encoding=encoding))  # nosec B314


_UTF32_SIGNATURES = (
    codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE,
    b'\x00\x00\xff\xfe', b'\xfe\xff\x00\x00',
)

# A BOM-less UTF-32 document opens with four-byte code units whose most
# significant byte is zero. Two complete units (8 bytes) are enough and at most
# four are inspected: the zero bytes alone are ambiguous with UTF-16, which puts
# them in the same positions for whitespace-heavy text. The shared UTF-16
# reading removes that ambiguity.
_UTF32_STRIDE_UNITS = 4

# A slice handed to the guard can end in the middle of a UTF-16 code unit or of
# a surrogate pair. Three bytes is the most that can be cut: one byte of a code
# unit, one code unit of a surrogate pair, or both.
_UTF16_PARTIAL_TRAILING_BYTES = 3

# The only C0 controls that can appear in UTF-16 text that is not UTF-32 noise:
# tab, LF, form feed (HTML whitespace) and CR.
_UTF16_TEXT_C0_CHARACTERS = frozenset((0x09, 0x0A, 0x0C, 0x0D))

# "The caller did not pass this reading", distinct from a computed ``None``
# ("the bytes have no UTF-16 reading"). One member read is shared through the
# decision so a large BOM-less UTF-16 member is decoded once (review 7 NIT-E).
_UNSET = object()


def _is_utf16_text_character(character):
    """Return whether ``character`` is compatible with UTF-16 text.

    A ``True`` answer also means the character does not indicate a UTF-32
    reading of the bytes: UTF-32 decoded as UTF-16 yields U+0000 for every BMP
    code point and a U+0001..U+0010 control for every supplementary one, so
    those are the characters that separate UTF-16 text from UTF-32 noise.
    U+0000 is never legal XML. Of the other C0 controls, only tab, LF, form
    feed and CR are tolerated: form feed (U+000C) is HTML whitespace and
    ``text/html`` members with it were narrated by ``origin/main``; the rest,
    including U+000B, keep the refusal that removes the NUL-interleaved
    misreading (#2448). A leading form feed is still refused as UTF-32, because
    the document-opening check strips only XML ``S`` before ``<``; tolerating
    it there would reintroduce NUL narration (review 4 N3). An unpaired
    surrogate, which only a ``surrogatepass`` reading holds, is never text
    (#2654).
    """
    codepoint = ord(character)
    if codepoint == 0x00:
        return False
    if codepoint < 0x20 and codepoint not in _UTF16_TEXT_C0_CHARACTERS:
        return False
    return not 0xD800 <= codepoint <= 0xDFFF


def _get_forbidden_codepoint(text):
    """Return the first character :func:`_is_utf16_text_character` rejects."""
    return next((ord(character) for character in text
                 if not _is_utf16_text_character(character)), None)


def _decode_utf16_text(raw, encoding, errors='strict'):
    """Decode ``raw`` as UTF-16 text, tolerating a partial trailing unit.

    The streaming SVG probe hands the markup decision a fixed-size slice, so
    the slice's last code unit can be cut in half, or a surrogate pair can be
    cut after its first unit. Such a tail is not part of the decision: drop up
    to :data:`_UTF16_PARTIAL_TRAILING_BYTES` trailing bytes and decode again.
    Return ``(text, trimmed_bytes)``, or ``None`` when the bytes are not
    UTF-16 text in ``encoding``. The whole-member caller
    (:func:`_decode_bomless_utf16_markup_text`) refuses a non-zero
    ``trimmed_bytes`` (review 6 NIT-2); only the streaming slice may use it.
    ``errors='surrogatepass'`` keeps a lone surrogate as its code point.
    """
    for trim in range(_UTF16_PARTIAL_TRAILING_BYTES + 1):
        candidate = raw[:len(raw) - trim] if trim else raw
        if len(candidate) % 2:
            continue
        try:
            return candidate.decode(encoding, errors), trim
        except UnicodeDecodeError:
            continue
    return None


def _read_utf16_markup(raw):
    """Return the UTF-16 reading of ``raw`` that opens a document, or ``None``.

    Markup opens with optional XML whitespace (and an optional BOM), then
    ``<``. UTF-16 places one NUL in every pair of ASCII characters, which is
    exactly the zero-byte stride UTF-32 detection looks for, so one reading
    serves both decisions (review 7 NIT-E): the caller decodes the member once
    and reuses the text instead of decoding it again for the evidence check and
    again for the decode.

    The result is ``(encoding, text, trimmed_bytes, forbidden_codepoint)``;
    ``text`` has a leading BOM removed, ``forbidden_codepoint`` is the first
    character :func:`_is_utf16_text_character` rejects (``None`` when the text
    is compatible), and only one byte order can open a document, so the first
    match is the whole answer. A member with a lone surrogate before its end
    is still read, keeping the surrogate, so it is named for that surrogate
    rather than for the U+0000 of a UTF-8 misreading or for UTF-32 (#2654,
    #2655); a strict reading, tail trim included, always wins.
    """
    for encoding in ('utf-16-le', 'utf-16-be'):
        decoded = (_decode_utf16_text(raw, encoding)
                   or _decode_utf16_text(raw, encoding, 'surrogatepass'))
        if decoded is None:
            continue
        text, trimmed = decoded
        if text.startswith('\ufeff'):
            text = text[1:]
        if not text.lstrip(' \t\r\n').startswith('<'):
            continue
        return encoding, text, trimmed, _get_forbidden_codepoint(text)
    return None


def _decode_bomless_utf16_markup_text(raw, *, resource=None, partial=False,
                                      reading=_UNSET):
    """Return the text of a BOM-less, undeclared UTF-16 member, or ``None``.

    One decision for both the shared decode and ``load_epub``'s narration
    (Rule 15): XML 1.0 reads a BOM-less entity as UTF-8, so only bytes that
    :func:`_read_utf16_markup` accepts as UTF-16 markup take this
    branch, and no legal UTF-8 document can (see
    :func:`_decode_epub_markup_text`). A BOM, a ``<\\0``/``\\0<`` signature or
    a declaration Expat can read is handled by :func:`_decode_head_encoding`
    exactly as before, so this helper only serves the shape whose NULs would
    otherwise be refused (review 5 B1).

    ``reading`` is the shared member read
    (:func:`_read_utf16_markup`) when the caller already has it, so the member
    is decoded once for the whole decision (review 7 NIT-E); ``_UNSET`` computes
    it here. ``partial`` is True only for a bounded stream slice, whose final
    code unit may be cut (the streaming SVG probe). A whole member that needed
    the tolerant tail trim (an odd length, or a trailing lone surrogate) is
    malformed UTF-16, so it raises :func:`_get_truncated_utf16_refusal`
    instead of being silently trimmed (review 6 NIT-2).
    """
    data = bytes(raw)
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE,
                        b'\xef\xbb\xbf', b'<\x00', b'\x00<')):
        return None
    if b'\x00' not in data[:4] or get_epub_declared_encoding(data)[1]:
        return None
    if reading is _UNSET:
        reading = _read_utf16_markup(data)
    if reading is None:
        return None
    _encoding, text, trimmed, forbidden = reading
    if forbidden is not None:
        return None
    if trimmed and not partial:
        raise _get_truncated_utf16_refusal(resource)
    return text


def _has_utf32_code_unit_stride(raw):
    """Return whether ``raw`` opens with UTF-32 code units in one byte order."""
    if len(raw) < 2 * 4:
        return False
    units = min(len(raw) // 4, _UTF32_STRIDE_UNITS)
    for little_endian in (True, False):
        for index in range(units):
            unit = raw[index * 4:(index + 1) * 4]
            if little_endian:
                high_byte = unit[3]
                codepoint = unit[0] | unit[1] << 8 | unit[2] << 16
            else:
                high_byte = unit[0]
                codepoint = unit[1] << 16 | unit[2] << 8 | unit[3]
            if high_byte or codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
                break
        else:
            return True
    return False


def _is_utf32_markup(raw, *, reading):
    """Return whether ``raw`` is UTF-32 markup, which EPUB 3.3 does not allow.

    The four signatures are the four byte orders of a UTF-32 BOM (``FF FE 00
    00``, ``00 00 FE FF``, ``00 00 FF FE`` and ``FE FF 00 00``). A BOM-first
    document is then decided by its BOM: ``FF FE`` not followed by ``00 00`` is
    UTF-16LE, and ``FE FF`` is UTF-16BE unless the four bytes are the ``FE FF 00
    00`` UTF-32 BOM refused above. That matters for a sliced buffer (the
    streaming SVG probe), whose odd length would otherwise defeat the UTF-16
    exclusion below.

    A BOM-less UTF-32 document instead opens with consecutive four-byte code
    units whose most significant byte is zero; the first unit may begin with
    any character (``<``, whitespace or a non-ASCII letter), which the older
    three-NUL rule missed (#2448). XML 1.0 appendix F's unusual-octet-order
    detection prefixes are not entries here; a document that opens with one is
    still refused by the leading-U+0000 decision or this code-unit stride. The
    patterns are checked before UTF-16 because UTF-32LE's BOM (``FF FE 00 00``)
    begins with UTF-16LE's, and the caller's shared UTF-16 reading
    (:func:`_read_utf16_markup`) excludes the UTF-16 text whose zero bytes look
    the same.

    ``reading`` is the caller's shared member read
    (:func:`_read_utf16_markup`), so the ambiguity check does not decode the
    member a second time (review 7 NIT-E). ``_UNSET`` means the caller had no
    UTF-16 reading, so there is no UTF-16 evidence and the stride decides.

    A reading with a forbidden character is called UTF-32 only if that
    character lies in the bytes the stride read
    (:func:`_has_utf32_noise_in_stride`). A BOM-less member whose reading is
    text there is UTF-16 with a forbidden character of its own, which the
    caller names (#2655). It is refused either way. A ``<\\0``/``\\0<``
    signature member is decoded by its signature, so for it this answer
    decides whether it is read at all; it keeps the rule that any forbidden
    character means UTF-32, and only the refusal's name follows the stride
    (#2662).
    """
    data = bytes(raw)
    if data[:4] in _UTF32_SIGNATURES:
        return True
    if data[:2] in (b'\xff\xfe', b'\xfe\xff'):
        # A UTF-16 BOM. Both UTF-32 BOM orders with these prefixes were
        # refused above, so no byte-order guess is needed here.
        return False
    if not _has_utf32_code_unit_stride(data):
        return False
    # _UNSET is no UTF-16 evidence, so the stride alone decides (review 9 NIT-4).
    if reading is None or reading is _UNSET:
        return True
    if reading[3] is None or data.startswith((b'<\x00', b'\x00<')):
        return reading[3] is not None
    return _has_utf32_noise_in_stride(reading)


def _has_utf32_noise_in_stride(reading):
    """Return whether a UTF-16 reading's forbidden character lies in the stride.

    Real UTF-32 markup read as UTF-16 shows U+0000 at index 1 (its first
    character is ``<``, whitespace or a BOM), or has no UTF-16 reading at all.
    The name is still decided over the eight characters the stride read: a
    forbidden character at index 2-7 is the UTF-16 page's own, not UTF-32
    evidence, but it keeps the UTF-32 name, which only affects the message
    (#2655 pins that window; #2662). Past the stride the character is named
    for itself.
    """
    return _get_forbidden_codepoint(
        reading[1][:2 * _UTF32_STRIDE_UNITS]) is not None


def _get_utf32_refusal(resource=None):
    """Return the named refusal for a UTF-32 EPUB markup resource."""
    message = 'EPUB resource is UTF-32 encoded, which EPUB 3.3 does not allow'
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_leading_nul_refusal(resource=None):
    """Return the named refusal for markup whose first character is U+0000."""
    message = ('EPUB resource is not well-formed: it starts with U+0000, which '
               'XML 1.0 does not allow')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_embedded_nul_refusal(resource=None):
    """Return the named refusal for markup that contains U+0000.

    U+0000 is never a legal XML (or HTML) character, so a decoded U+0000 is
    refused as malformed instead of being narrated, whatever the encoding path
    that produced it: a UTF-16 BOM, a BOM-less UTF-16 member that does not
    open a UTF-16 document (read as UTF-8), a UTF-8 member or a declared codec
    (#2448, review 3 L1, review 4 L2).
    """
    message = ('EPUB resource is not well-formed: it contains U+0000, which '
               'XML 1.0 does not allow')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_truncated_utf16_refusal(resource=None):
    """Name an odd byte count or an unpaired final UTF-16 surrogate.

    :func:`_decode_utf16_text` tolerates a partial trailing code unit because
    the streaming SVG probe hands the decision a fixed-size slice. A whole
    member that only decodes after that trim (an odd length, or a trailing
    lone surrogate) is genuinely malformed, not sliced, so it is named instead
    of silently losing its last byte (review 6 NIT-2). ``origin/main``
    narrated NULs from such a chapter at extraction and refused the read-along
    as malformed, so no clean reading is lost. The strict retained-export
    decode gives a BOM-first or signature-first member the same name
    (:func:`_get_utf16_decode_refusal`, #2471).
    """
    message = ('EPUB resource is malformed UTF-16 (odd length or unpaired '
               'surrogate at the end)')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_unpaired_surrogate_refusal(resource=None):
    """Return the named refusal for UTF-16 markup with an unpaired surrogate.

    A lone surrogate before the end of a UTF-16 member is not truncation and
    is no character at all, so it is named for itself, not for the U+0000 of
    a UTF-8 misreading or for UTF-32 (#2654, #2655).
    """
    message = ('EPUB resource is not well-formed: it contains an unpaired '
               'UTF-16 surrogate, which XML 1.0 does not allow')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_utf16_decode_refusal(raw, encoding, resource=None):
    """Name why a whole member's strict UTF-16 decode failed, or ``None``.

    The strict retained-export decode of a member read as UTF-16 by its BOM or
    ``<\\0``/``\\0<`` signature fails on an odd final byte or a trailing lone
    surrogate. The BOM-less branch refuses both shapes as malformed
    UTF-16, so this gets the same name instead of being
    copied raw and refused later for the NULs of a UTF-8 reading (#2471). Any
    other strict UTF-16 failure is a lone surrogate before the end, so it is
    the unpaired-surrogate refusal (#2654). ``None`` for a codec that is not
    UTF-16. The tolerant decode used by extraction is unchanged.
    """
    if codecs.lookup(encoding).name not in ('utf-16', 'utf-16-le', 'utf-16-be'):
        return None
    decoded = _decode_utf16_text(raw, encoding)
    if decoded is not None and decoded[1] > 0:
        return _get_truncated_utf16_refusal(resource)
    return _get_unpaired_surrogate_refusal(resource)


def _get_control_character_refusal(codepoint, resource=None):
    """Return the named refusal for markup containing a character XML forbids.

    Serves every decode that names a forbidden code point: a BOM-less UTF-16
    member whose own text holds U+000B (or another C0 control besides U+0000),
    which would otherwise be named for the NULs of its UTF-8 misreading
    (review 7 NIT-D), and every strict decode (UTF-8, UTF-16, Shift_JIS,
    UTF-7, ...), where it also names U+000C, U+FFFE and U+FFFF (#2662).
    U+0000 and an unpaired surrogate keep their own names; callers reach this
    through :func:`_get_forbidden_character_refusal`.
    """
    message = (f'EPUB resource is not well-formed: it contains '
               f'U+{codepoint:04X}, which XML 1.0 does not allow')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_forbidden_character_refusal(codepoint, resource=None):
    """Name one forbidden code point: U+0000, a lone surrogate, or another."""
    if codepoint == 0x00:
        return _get_embedded_nul_refusal(resource)
    if 0xD800 <= codepoint <= 0xDFFF:
        return _get_unpaired_surrogate_refusal(resource)
    return _get_control_character_refusal(codepoint, resource)


# An HTML ``<meta>`` charset in the window the HTML prescan reads.
_META_CHARSET_RE = re.compile(
    rb'<meta\s[^>]*?charset\s*=\s*["\']?\s*([A-Za-z0-9._:-]+)', re.IGNORECASE)


def _get_undecodable_refusal(encoding, resource=None, data=b''):
    """Return the named refusal for bytes the member's codec cannot decode.

    A usable or absent declaration is honoured, so a member whose bytes do
    not decode under it would be read with U+FFFD in place of every bad byte.
    When one reaches narrated text (:func:`_has_narrated_decode_damage`,
    #2449) the member is refused instead, like the strict UTF-8
    fallback for an unusable declaration (#2368). The message names the codec
    and the member, never the text. A member with neither a BOM nor an XML
    declaration is read as UTF-8, because XML ignores an HTML ``<meta>``
    charset; the message names that charset too (#2707).
    """
    name = codecs.lookup(encoding).name
    hint = ''
    if name == 'utf-8-sig':
        name = 'utf-8'
        meta = (None if data.startswith(codecs.BOM_UTF8)
                else _META_CHARSET_RE.search(data[:1024]))
        charset = meta[1].decode('ascii') if meta else None
        try:
            if charset and codecs.lookup(charset).name == 'utf-8':
                charset = None
        except LookupError:
            pass
        if charset:
            hint = (f' (its <meta> charset {charset!r} applies only to HTML:'
                    ' name it in an XML declaration)')
    if name == 'cp932':
        # The cp932 text codec also refuses a unit Python's cp932 reads as a
        # private-use character or U+0080 (#2707 review 3 N3).
        hint = (' or reads as a private-use or control character no reader'
                ' can narrate')
    message = (f'EPUB resource is not valid {name}: it contains bytes {name} '
               f'cannot decode{hint}')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _is_xml_character(character):
    """Return whether ``character`` matches XML 1.0's ``Char`` production."""
    codepoint = ord(character)
    return (codepoint in (0x09, 0x0A, 0x0D) or 0x20 <= codepoint <= 0xD7FF
            or 0xE000 <= codepoint <= 0xFFFD or codepoint >= 0x10000)
_DECODE_DAMAGE_MARK_UTF8 = _DECODE_DAMAGE_MARK.encode('utf-8')
# A character reference to the mark, which every reader turns into the mark.
# Without its ``;`` it is not XML, and the Expat walk refuses the page anyway.
# HTMLParser also converts long references in the damage scan. Mask them
# only in that scan at Python's smallest configurable digit limit (640).
_DECODE_DAMAGE_MARK_REFERENCE_RE = re.compile(
    r'&#(?:(?:x0*fdd[01]|0*6497[67]);|[0-9]{640,};?|x[0-9a-f]{640,};?)', re.IGNORECASE)


_XML_ILLEGAL_C0_RE = re.compile(r'[\x01-\x08\x0b\x0c\x0e-\x1f]')
_XML_ILLEGAL_C0_BYTES_RE = re.compile(rb'[\x01-\x08\x0b\x0c\x0e-\x1f]')
_C0_MARKER_PREFIX = '__AA2C0_'
_C0_MARKER_PREFIX_BYTES = b'__AA2C0_'
_C0_MARKER_ID_BYTES_RE = re.compile(rb'__AA2C0_(\d+)(?=_)')
_C0_MARKER_ID_TEXT_RE = re.compile(r'__AA2C0_(\d+)(?=_)')


def _preserve_c0_controls_for_xml(roots, raw):
    """Mask XML-1.0-illegal C0 controls before lxml XML serialization (#4643).

    lxml's ``etree.tostring`` replaces C0 controls (such as ``&#12`` / U+000C)
    with ``&#xFFFD;`` in XML output, diverging from ``extract_epub_text``.
    Masking them to a fresh marker and restoring numeric HTML references keeps
    ``load_epub`` and import identical without altering real U+FFFD text.
    """
    if b'&#' not in raw and not _XML_ILLEGAL_C0_BYTES_RE.search(raw):
        return None
    has_control = False
    for root in roots:
        for node in root.iter():
            if (isinstance(node.tag, str) and node.text and _XML_ILLEGAL_C0_RE.search(node.text)) or (
                    node.tail and _XML_ILLEGAL_C0_RE.search(node.tail)):
                has_control = True
                break
        if has_control:
            break
    if not has_control:
        return None
    has_base = _C0_MARKER_PREFIX_BYTES in raw
    used = {m.group(1).decode('ascii') for m in _C0_MARKER_ID_BYTES_RE.finditer(raw)} if has_base else set()
    for root in roots:
        for node in root.iter():
            tag = node.tag if isinstance(node.tag, str) else getattr(node, 'target', None)
            if isinstance(tag, str) and _C0_MARKER_PREFIX in tag:
                has_base = True
                used.update(m.group(1) for m in _C0_MARKER_ID_TEXT_RE.finditer(tag))
            if node.text and _C0_MARKER_PREFIX in node.text:
                has_base = True
                used.update(m.group(1) for m in _C0_MARKER_ID_TEXT_RE.finditer(node.text))
            if node.tail and _C0_MARKER_PREFIX in node.tail:
                has_base = True
                used.update(m.group(1) for m in _C0_MARKER_ID_TEXT_RE.finditer(node.tail))
            if node.attrib:
                for key, val in node.attrib.items():
                    if _C0_MARKER_PREFIX in key:
                        has_base = True
                        used.update(m.group(1) for m in _C0_MARKER_ID_TEXT_RE.finditer(key))
                    if _C0_MARKER_PREFIX in val:
                        has_base = True
                        used.update(m.group(1) for m in _C0_MARKER_ID_TEXT_RE.finditer(val))
    if not has_base:
        marker = _C0_MARKER_PREFIX
    else:
        suffix = 0
        while str(suffix) in used:
            suffix += 1
        marker = f'{_C0_MARKER_PREFIX}{suffix}_'
    replace = lambda match: f'{marker}{ord(match.group(0)):02X}__'
    for root in roots:
        for node in root.iter():
            if isinstance(node.tag, str) and node.text and _XML_ILLEGAL_C0_RE.search(node.text):
                node.text = _XML_ILLEGAL_C0_RE.sub(replace, node.text)
            if node.tail and _XML_ILLEGAL_C0_RE.search(node.tail):
                node.tail = _XML_ILLEGAL_C0_RE.sub(replace, node.tail)
    return re.compile(re.escape(marker.encode('ascii')) + rb'([0-9A-F]{2})__')


def _restore_c0_controls_from_xml(serialized, pattern, raw):
    if pattern is None:
        return serialized

    def restore(match):
        code = int(match.group(1), 16)
        if code == 12 or bytes([code]) in raw:
            return f'&#{code};'.encode('ascii')
        return b''

    return pattern.sub(restore, serialized)


def _get_epub_item_content(item):
    """Return what ``load_epub`` hands ``html.parser`` for one spine item.

    An ``EpubHtml`` chapter is re-parsed by lxml first. Its HTML5 tokenizer
    ends a comment that opens ``<!-->`` or ``<!--->``, where Expat and
    ``html.parser`` read on to ``-->``, so ``load_epub`` narrated the rest of
    the comment (#2707). A space after ``<!--`` keeps such a comment whole;
    elsewhere (CDATA, a PI or a DOCTYPE) lxml still ends the construct at
    the same ``>`` and reads the same text after it.
    Serialize ``body`` directly with ``pretty_print=False`` instead of calling
    ``EpubHtml.get_content()``: EbookLib's method drops ``body.text`` (#3704)
    and inserts pretty-print newlines between adjacent inline tags (#3705).
    Keep ``body.tail`` and post-``body`` siblings when they hold visible text
    (#3952), while omitting whitespace-only or non-visible trailers so
    well-formed chapters stay byte-identical.
    """
    if isinstance(item, epub.EpubHtml) and isinstance(item.content, bytes):
        from ebooklib.utils import parse_html_string
        from lxml import etree
        raw = _HTML5_SHORT_COMMENT_RE.sub(rb'<!-- \1>', item.content)
        try:
            html_tree = parse_html_string(raw)
        except (etree.LxmlError, ValueError, TypeError):
            return b''
        body = html_tree.find('body')
        if body is None:
            return b''
        # lxml puts what follows </html> in a second root element.
        siblings = [*body.itersiblings(), *html_tree.itersiblings()]
        if not _has_visible_after_body(body, siblings):
            c0_pattern = _preserve_c0_controls_for_xml((body,), raw)
            return _restore_c0_controls_from_xml(
                etree.tostring(
                    body, pretty_print=False, encoding='utf-8',
                    xml_declaration=True, with_tail=False,
                ),
                c0_pattern,
                raw,
            )
        c0_pattern = _preserve_c0_controls_for_xml((body, *siblings), raw)
        parts = [etree.tostring(
            body, pretty_print=False, encoding='utf-8',
            xml_declaration=True, with_tail=True,
        )]
        parts.extend(
            etree.tostring(
                sibling, pretty_print=False, encoding='utf-8',
                xml_declaration=False, with_tail=True,
            )
            for sibling in siblings
        )
        return _restore_c0_controls_from_xml(b''.join(parts), c0_pattern, raw)
    return item.get_content()


def _get_epub_item_text(item, html5_reader):
    """Return the text ``load_epub`` narrates for one spine item."""
    content = _get_epub_item_content(item)
    if isinstance(item, epub.EpubHtml) and isinstance(item.content, bytes):
        events = html5_reader.get_xhtml_events(content)
        if events is not None:
            return _get_visible_text(events, collapse_spaces=True)
    return _extract_bs4_visible_text(_parse_html_soup(content, bounded=False))


def _get_epub_markup_structure_refusal(raw, resource=None, *, reading):
    """Return the refusal decided from the bytes alone, or ``None``.

    UTF-32 markup is refused by :func:`_is_utf32_markup`; a document that
    starts with U+0000 is refused separately, because a UTF-16 document can
    begin with it while also tripping the old three-NUL byte test. Every
    three-NUL prefix that does not begin with U+0000 is a single valid
    UTF-32LE code unit, so UTF-32 is named only for bytes that fit it.
    ``reading`` is the caller's shared member read (review 7 NIT-E), which the
    one caller always has (review 8 NIT-5).
    """
    data = bytes(raw)
    if _is_utf32_markup(data, reading=reading):
        # A signature member refused only for a forbidden character past the
        # stride is named for that character (#2662).
        if (reading is not None and reading is not _UNSET
                and not _has_utf32_noise_in_stride(reading)):
            return _get_utf16_control_refusal(reading, resource)
        return _get_utf32_refusal(resource)
    prefix = data[:4]
    if prefix.count(0) >= 3:
        if prefix[:1] == b'\x00':
            return _get_leading_nul_refusal(resource)
        return _get_utf32_refusal(resource)
    return None


def _read_utf16_markup_for_decision(data):
    """Return the UTF-16 reading the shared decision may reuse, or ``_UNSET``.

    The reading is only needed for a member whose bytes could be BOM-less
    UTF-16: a NUL in the first four bytes, no BOM, no usable declaration.
    Computing it once here and passing it down keeps a large BOM-less UTF-16
    member to one decode per decision (review 7 NIT-E). Ordinary UTF-8
    members never pay for the UTF-16 attempt.

    The result is ``None`` when the member was eligible but has no UTF-16
    markup reading, so the caller does not decode it again; ``_UNSET`` means
    this member could not take the BOM-less branch at all.
    """
    if b'\x00' not in data[:4]:
        return _UNSET
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE,
                        b'\xef\xbb\xbf')):
        return _UNSET
    if get_epub_declared_encoding(data)[1]:
        return _UNSET
    return _read_utf16_markup(data)


def _get_utf16_control_refusal(reading, resource=None):
    """Name an illegal C0 control found in a BOM-less UTF-16 reading, or None.

    The UTF-8 fallback's U+0000 name describes the misreading, not the
    document: a BOM-less UTF-16 member whose real text contains U+000B has no
    U+000B in the decoded UTF-8 text at all (the NULs of the wrong reading are
    what the caller sees). When the member did decode as UTF-16 markup except
    for a forbidden control, name that control instead (review 7 NIT-D). A
    real U+0000 keeps the embedded-NUL name, a lone surrogate is the
    unpaired-surrogate refusal (#2654), and ``_UNSET``/``None`` mean there is
    no reading to name.
    """
    if reading is _UNSET or reading is None:
        return None
    codepoint = reading[3]
    if codepoint is None:
        return None
    return _get_forbidden_character_refusal(codepoint, resource)


def _decode_epub_markup_text(raw: bytes, *, resource=None, partial=False,
                             reading=_UNSET, errors='replace'):
    """Return ``(text, declared_usable, bomless_utf16)`` for one encoding sniff.

    A BOM-less UTF-16 member that opens a document but has no BOM, no
    ``<\\0``/``\\0<`` signature and no readable declaration is decoded with
    the code unit order :func:`_read_utf16_markup` found, exactly as
    ``origin/main``'s Expat readers read it (review 5 B1). ``bomless_utf16``
    is True only on that branch, so a caller that narrates the text itself
    (``load_epub``) can hand it to its own HTML parser without a second sniff
    (reviews 5 N3 and 6 LOW-1). A whole member that only decodes after the
    slice tolerance trims its tail raises the malformed-UTF-16 refusal;
    ``partial`` marks the streaming probe's bounded slice, the only caller
    allowed to trim (review 6 NIT-2). ``reading`` is the shared member read
    when the caller already has it (review 7 NIT-E). Every other item uses the
    declared codec or the BOM/declaration default. Extraction uses
    ``errors='replace'``, and :func:`_decode_epub_markup_checked` then refuses
    a replacement the decode made in narrated text (#2449). Strict retained export refuses
    undecodable bytes under a usable codec. A codec can pass the name
    lookup and still refuse the bytes (``punycode``); that is the same
    unusable declaration as an unknown name. In both cases the fallback reads
    the document as **strict** UTF-8 and rewrites the declaration to match
    (#2368): a replacement character from the fallback would be narrated, so
    a real non-UTF-8 document with a broken declaration is refused by name
    instead. The tolerant reader can discard invalid declaration bytes before
    the strict body decode. Retained export verifies the original declaration
    and requires the entire UTF-8 fallback to decode.
    """
    encoding, declared_usable = _decode_head_encoding(raw)
    # A BOM-less UTF-16 member that opens with XML whitespace has no BOM, no
    # ``<\0``/``\0<`` byte signature and no declaration this sniffer can see
    # (the NUL between every character hides it), so the draft fell through to
    # UTF-8 and refused the decoded NULs. ``origin/main``'s read-aloud reader
    # (Expat) read those chapters as UTF-16 and exported the book end to end,
    # so the one decode now uses the code unit order
    # :func:`_read_utf16_markup` found instead of losing the read-along
    # path (review 5 B1). No legal UTF-8 document can take this branch: the
    # first code unit of UTF-16 markup is XML whitespace or ``<``, both ASCII,
    # so the second (LE) or first (BE) byte is U+0000, which legal UTF-8 never
    # contains. A declaration that is visible here (any 8-bit or UTF-8
    # document) keeps the existing decision, and any decoded U+0000 is still
    # refused by the callers.
    bomless_utf16 = _decode_bomless_utf16_markup_text(
        raw, resource=resource, partial=partial, reading=reading)
    if bomless_utf16 is not None:
        return bomless_utf16, True, True
    if declared_usable:
        try:
            return raw.decode(encoding, errors=errors), True, False
        except UnicodeDecodeError as error:
            if errors == 'strict':
                # A UTF-16 member is named for its tail or its surrogate. A
                # BOM-less UTF-16 member read here as UTF-8 is named for the
                # character its UTF-16 reading forbids (#2654, #2655).
                refusal = _get_utf16_decode_refusal(raw, encoding, resource)
                if refusal is None:
                    refusal = _get_utf16_control_refusal(reading, resource)
                if refusal is not None:
                    raise refusal from error
                raise
        except (LookupError, ValueError, UnicodeError):
            pass
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError as error:
        if errors == 'strict':
            raise
        # The unusable declaration is metadata, not narration: discard it and
        # decode the document body strictly, so a non-ASCII name byte does not
        # by itself refuse an otherwise valid UTF-8 resource. The strip uses
        # the shared declaration extent (Rule 15), so a padded declaration
        # recovers exactly like the unpadded form and like origin/main.
        prolog = raw[:EPUB_XML_DECL_MAX_BYTES].decode('latin-1')
        end, _unterminated = _find_epub_xml_declaration_span(prolog)
        if end is not None:
            try:
                body = raw[end:].decode('utf-8-sig')
            except UnicodeDecodeError:
                body = None
            if body is not None:
                return ('<?xml version="1.0" encoding="utf-8"?>' + body, False, False)
        label = f' {resource!r}' if resource else ''
        raise ValueError(
            'EPUB resource declares an unreadable encoding and is not valid '
            f'UTF-8:{label}') from error
    return _normalize_xml_declaration_to_utf8(text), False, False


# Codecs whose declaration UTF-8 bytes cannot contradict: the UTF family
# itself, and ASCII, whose non-ASCII bytes are already decode damage.
_UTF8_COMPATIBLE_DECLARATIONS = frozenset({'utf-8', 'utf-8-sig', 'utf-7', 'ascii'})

# The fewest multi-byte UTF-8 sequences in narrated text that outweigh a
# member's legacy declaration (#2707 reviews 3 L2 and 4 H1). Garbled narration
# in a finished audiobook costs more than a refusal the user can fix, so each
# threshold is the smallest one whose chance of refusing real legacy text stays
# small. These are model results, not a corpus: no legacy-codec corpus is on
# this machine, and Rule 27 rules out a copyrighted one.
#
# A single-byte codec (ISO-8859-*, windows-125x, KOI8-*, Mac and DOS code
# pages): 1. Its letters cannot form UTF-8 on their own; a lead byte needs a
# continuation byte (80-BF) right after it, which in real text is rare: with
# published letter frequencies and ebook typography, the chance that a short
# page is strict UTF-8 with one sequence is at most 3.3e-4 (German
# windows-1252, an ``ß`` or capital umlaut directly before a curly quote, dash
# or ellipsis) and 9.6e-7 for English. At 8, every short French or German
# page of a mislabelled UTF-8 book was narrated as mojibake. Russian under
# ISO-8859-5 is the weakest case: with letters drawn independently, a 2 to 4
# character page is refused at up to 1.1e-2 (30 of 66 letters can lead a pair
# before a capital from А to П, as in ``еА``), and a page of 8 or more
# characters at 9.1e-6 at most. Real text seldom puts a capital mid-word, so these
# overstate the rate (review 5 N4).
_UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE = 1
# A multi-byte codec (GBK, GB18030, Big5, Shift_JIS, cp932, EUC-JP, EUC-KR):
# 8. Short CJK text is strict UTF-8 by chance far more often: 8.8% of single
# GBK characters are (``目录`` is C4 BF C2 BC), and so are 7.1% of EUC-JP, 6.6%
# of Big5 and 5.3% of EUC-KR characters. For text of words drawn independently
# with jieba's word frequencies, the chance that GBK text is strict UTF-8 with
# at least 8 sequences is 8.4e-7, and 2.8e-5 at 6; for GB2312 level 1 hanzi
# drawn uniformly it is 1.2e-6 at 8. GB18030 matches GBK, and Big5, EUC-JP,
# Shift_JIS and EUC-KR, with every character drawn uniformly, are lower. Every
# sampled mislabelled CJK page of 32 or more characters reached 8, and a
# shorter one is often refused by the decode-error check instead, because
# UTF-8 bytes are seldom valid GBK, Big5 or EUC.
_UTF8_CONTRADICTION_MIN_SEQUENCES = 8
# One multi-byte UTF-8 sequence: a non-ASCII character of the UTF-8 reading.
_UTF8_SEQUENCE_RE = re.compile(r'[^\x00-\x7f\udc80-\udcff]')
_INVALID_UTF8_BYTE_RE = re.compile(r'[\udc80-\udcff]')
# Match in the declared alphabet so Ё, ё and other Cyrillic letters
# outside the contiguous А-я range count at word boundaries too.
_CP1251_WORD_START = r'(?<![^\s(\[{«„“‘‚"\'—–-])'
_CP1251_PUNCTUATION_COLLISION_RE = re.compile(
    r'(?<=[\u0400-\u04ff])(?:[РС][…”–—›»](?![\u0400-\u04ff])|Р\xa0)'
    rf'|{_CP1251_WORD_START}В\xa0(?=[0-9\u0400-\u04ff№])'
)
_CP1251_NUMERO_COLLISION_RE = re.compile(rf'{_CP1251_WORD_START}В\xa0(?=№)')
# C2 A0 before opening punctuation can be either Windows-1251 В + NBSP
# or a UTF-8 NBSP. Preserve the prose when it explains the pairs, and warn.
_CP1251_AMBIGUOUS_NBSP_RE = re.compile(
    rf'{_CP1251_WORD_START}В\xa0(?=[«‹„“‘(\[{{"])'
)
_CP1251_QUOTED_END_RE = re.compile(r'[\u0400-\u04ff][РС]’')
# UTF-8 В (D0 92) and ђ (D1 92) coincide with Windows-1251 Р’ and С’.
_CP1251_QUOTE_LOOKALIKE_RE = re.compile(r'[\u0412\u0452]')
# Capture only significant digits up to U+10FFFF. The full match still
# covers the padding so that a decoded character keeps its source span.
_XML_CHAR_NUMBER = r'#(?:x0*([0-9A-Fa-f]{1,6})|0*([0-9]{1,7}))'
_XML_TEXT_ENTITY_RE = re.compile(rf'&(?:{_XML_CHAR_NUMBER}|([\w.:-]+));')
_XML_NUMERIC_CHAR_REF_RE = re.compile(rf'&{_XML_CHAR_NUMBER};'.encode('ascii'))
_XML_QUOTED_LITERAL_RE = re.compile(rb'"([^"]*)"|\'([^\']*)\'')
_XML_NAMED_ENTITIES = {'apos': "'", 'quot': '"', 'lt': '<', 'gt': '>', 'amp': '&'}
_XML_INLINE_PHRASING_TAGS = frozenset({
    'a', 'abbr', 'acronym', 'b', 'bdi', 'bdo', 'big', 'cite', 'code', 'data',
    'del', 'dfn', 'em', 'font', 'i', 'ins', 'kbd', 'mark', 'q', 'rb', 'rp',
    'rt', 'rtc', 'ruby', 's', 'samp', 'small', 'span', 'strike', 'strong',
    'sub', 'sup', 'time', 'tt', 'u', 'var', 'wbr',
})
_XML_GAP_COMMENT_OR_PI_RE = re.compile(rb'<!--.*?-->|<\?.*?\?>', re.S)
_XML_GAP_TAG_RE = re.compile(
    rb'</?([A-Za-z_][^\s<>/:!?="\']*:)?([A-Za-z_][^\s<>/]*)(?:"[^"]*"|\'[^\']*\'|[^>"\'])*>',
    re.S,
)


def _is_inline_markup_gap(gap):
    """Return True when markup between two runs adds no visible break or space."""
    cleaned = _XML_GAP_COMMENT_OR_PI_RE.sub(b'', gap)
    pos = 0
    for match in _XML_GAP_TAG_RE.finditer(cleaned):
        if match.start() != pos:
            return False
        if match[2].decode('ascii', 'ignore').lower() not in _XML_INLINE_PHRASING_TAGS:
            return False
        pos = match.end()
    return pos == len(cleaned)


def _decode_xml_visible_chars(legacy, entities):
    """Map decoded XML text characters back to their source spans in ``legacy``."""
    chars = []
    spans = []
    pos = 0
    for match in _XML_TEXT_ENTITY_RE.finditer(legacy):
        start, end = match.span()
        for i in range(pos, start):
            chars.append(legacy[i])
            spans.append((i, i + 1))
        hex_digits, dec_digits, named = match.groups()
        ch = entities.get(named) if named else None
        if ch is None and (hex_digits or dec_digits):
            codepoint = int(hex_digits, 16) if hex_digits else int(dec_digits)
            if 0 <= codepoint <= 0x10FFFF and not (0xD800 <= codepoint <= 0xDFFF):
                ch = chr(codepoint)
        if ch is not None:
            chars.append(ch)
            spans.append((start, end))
        else:
            for i in range(start, end):
                chars.append(legacy[i])
                spans.append((i, i + 1))
        pos = end
    for i in range(pos, len(legacy)):
        chars.append(legacy[i])
        spans.append((i, i + 1))
    return ''.join(chars), spans


def _decode_xml_runs_visible_chars(raw, runs, name, entities):
    """Decode XML runs into visible text with spans into ``b' '.join(...)``."""
    chars = []
    spans = []
    offset = 0
    for index, (left, right) in enumerate(runs):
        if index:
            if not _is_inline_markup_gap(raw[runs[index - 1][1]:left]):
                chars.append(' ')
                spans.append(None)
            offset += 1  # Skip the b' ' separator in body.
        part_legacy = raw[left:right].decode(name, 'surrogateescape')
        part_visible, part_spans = _decode_xml_visible_chars(part_legacy, entities)
        chars.append(part_visible)
        spans.extend((offset + start, offset + end) for start, end in part_spans)
        offset += len(part_legacy)
    return ''.join(chars), spans


def _is_cp1251_midword_apostrophe(visible, index, quote):
    """Return True when an apostrophe sits between two letters."""
    if quote not in "’'" or index == 0 or not visible[index + 1:index + 2].isalpha():
        return False
    prev = index - 1
    while prev > 0 and unicodedata.category(visible[prev]) == 'Mn':
        prev -= 1
    return visible[prev].isalpha()


def _get_cp1251_quoted_ends(visible):
    """Find literal Р’ or С’ candidates inside strictly balanced single quotes."""
    stack = []
    candidates = []
    for match in re.finditer(r"[‘‚’']", visible):
        i = match.start()
        quote = match[0]
        before = visible[i - 1] if i else ''
        after = visible[i + 1:i + 2]
        if _is_cp1251_midword_apostrophe(visible, i, quote):
            continue  # Mid-word apostrophe.
        if quote in '‘‚':
            stack.append('curly')
        elif (quote == "'"
              and (before.isspace() or before in '([{«„“‘‚—–-:')
              and (after.isalnum() or after in '([{«„“‘‚')):
            stack.append('straight')
        elif stack and stack[-1] == ('straight' if quote == "'" else 'curly'):
            stack.pop()
            if _CP1251_QUOTED_END_RE.fullmatch(visible, i - 2, i + 1):
                candidates.append((i - 1, i + 1))
        else:
            # Any unmatched trailing apostrophe or closer makes a competing
            # mixed UTF-8 reading possible, so fail closed.
            return
    if not stack:
        yield from candidates


def _mask_cp1251_visible_spans(legacy, spans, matches):
    """Blank contiguous literal character collisions matched in decoded XML text."""
    chars = list(legacy)
    changed = False
    for start, end in matches:
        if end <= start:
            continue
        group = spans[start:end]
        if any(span is None or span[1] - span[0] != 1 for span in group):
            continue
        if any(group[k][0] != group[k - 1][1] for k in range(1, len(group))):
            continue
        for span in group:
            chars[span[0]] = ' '
        changed = True
    return ''.join(chars) if changed else legacy


@functools.lru_cache(maxsize=None)
def _get_utf8_contradiction_threshold(name):
    """Return how many narrated UTF-8 sequences refuse a ``name`` declaration.

    The one answer for every reader (Rule 15). A codec is single-byte when it
    decodes each of the 256 byte values to one character.
    """
    single_byte = len(bytes(range(256)).decode(name, 'replace')) == 256
    return (_UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE if single_byte
            else _UTF8_CONTRADICTION_MIN_SEQUENCES)


def _get_epub_legacy_encoding(data):
    """Return the usable legacy codec whose bytes may contradict UTF-8."""
    encoding, usable = _decode_head_encoding(data)
    if not usable:
        return None
    name = codecs.lookup(encoding).name
    if name in _UTF8_COMPATIBLE_DECLARATIONS or name in _UTF16_32_CODECS:
        return None
    return name


# Python codec names after alias resolution. The single-byte threshold also
# covers Cyrillic and other scripts whose bytes can form UTF-8 by chance.
_LATIN_EPUB_CODECS = frozenset({
    'iso8859-1', 'iso8859-2', 'iso8859-3', 'iso8859-4', 'iso8859-9',
    'iso8859-10', 'iso8859-13', 'iso8859-14', 'iso8859-15', 'iso8859-16',
    'cp1250', 'cp1252', 'cp1254', 'cp1257', 'cp1258', 'cp850', 'cp852',
    'cp858', 'mac-roman', 'mac-latin2',
})


def _is_epub_utf8_reading_plausible(text, name):
    """Allow the declared Latin alphabet and Unicode General Punctuation.

    A legacy pair such as Windows-1252 ß… can also spell a UTF-8 character
    from an unrelated script. Treat Latin-1 as Windows-1252 for this test.
    """
    try:
        re.sub(r'[\u2000-\u206f]', '', text).encode('cp1252' if name == 'iso8859-1' else name)
    except UnicodeEncodeError:
        return False
    return True


def get_epub_utf8_recovery(raw, *, navigation_refusal=None):
    """Return a complete Latin-declared page as UTF-8, or None to keep its codec.

    A plausible strict UTF-8 reading wins even for one sequence. The
    declaration must still be well formed. Never apply this to a stream
    prefix. Propagate a navigation refusal if the export fallback would
    otherwise read an implausible Latin page as UTF-8.
    """
    if raw.isascii():
        return None
    name = _get_epub_legacy_encoding(raw)
    if name not in _LATIN_EPUB_CODECS:
        return None
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        return None
    try:
        _check_retained_epub_xml_declaration(raw)
    except ValueError:
        return None
    if not _is_epub_utf8_reading_plausible(text, name):
        if navigation_refusal is not None:
            raise navigation_refusal
        return None
    return encode_epub_markup_as_utf8(text, preserve_declaration_limit=True)


def get_epub_mixed_encoding_count(data, visible):
    """Count possible UTF-8 sequences among accepted legacy body text."""
    if visible.isascii():
        return 0
    name = _get_epub_legacy_encoding(data)
    if (not name or _get_utf8_contradiction_threshold(name)
            != _UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE):
        return 0
    # Only the extracted words count. Entities outside the codec break
    # byte runs instead of joining the letters on either side.
    reading = visible.encode(name, 'replace').decode('utf-8', 'surrogateescape')
    if not _INVALID_UTF8_BYTE_RE.search(reading):
        return 0
    return sum(1 for _ in _UTF8_SEQUENCE_RE.finditer(reading))


def _get_encoding_contradiction(label, resource, *, mixed, legacy_run=False):
    if legacy_run:
        message = (f'EPUB resource declares {label} but contains a UTF-8 run. '
                   'Repair the mixed encoding and save as UTF-8')
    elif mixed:
        message = (f'EPUB resource looks mostly UTF-8 but declares {label}. '
                   'Repair the mixed encoding and save as UTF-8')
    else:
        message = (f'EPUB resource declares {label} but its narrated text is valid '
                   f'UTF-8; if the text is UTF-8, declare UTF-8, and if it really '
                   f'is {label}, convert the file to UTF-8')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _has_mixed_navigation_bytes(raw):
    """Return whether a single-byte page also holds UTF-8, so a title may need repair."""
    name = _get_epub_legacy_encoding(raw)
    if (not name or _get_utf8_contradiction_threshold(name)
            != _UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE):
        return False
    reading = raw.decode('utf-8', 'surrogateescape')
    return bool(_INVALID_UTF8_BYTE_RE.search(reading) and _UTF8_SEQUENCE_RE.search(reading))


_XML_DECL_ENCODING_RE = re.compile(
    r'^(\s*<\?xml(?=\s)[^>]*?\bencoding\s*=\s*[\'"])([^\'"]*)([\'"])', re.ASCII)


def _normalize_xml_declaration_to_utf8(text: str) -> str:
    """Point a document's XML declaration at the UTF-8 it was read with.

    Only a real declaration is rewritten: ``<?xml-stylesheet ...?>`` is a
    processing instruction, not the declaration, even when it carries an
    ``encoding`` pseudo-attribute (review 3 N3).
    """
    if text.startswith('\ufeff'):
        text = text[1:]
    return _XML_DECL_ENCODING_RE.sub(r'\1utf-8\3', text, count=1)


def encode_epub_markup_as_utf8(text: str, *, preserve_declaration_limit=False) -> bytes:
    """Encode decoded EPUB markup as UTF-8 with a matching XML declaration.

    ``decode_epub_markup`` returns a chapter's own text and leaves the XML
    declaration naming its source codec. A caller that hands the text to a
    parser reading the declaration (``load_epub``'s hidden-subtree
    substitution and read-aloud's chapter tree reader) must therefore
    re-encode it: otherwise the parser decodes UTF-8 bytes as the old codec.
    One normaliser serves both (Rule 15); this changes only the declaration,
    never document text.

    Retained export validates the original declaration before decoding.
    With ``preserve_declaration_limit``, compact XML declaration whitespace
    if rewriting a short encoding name would push it past the byte limit.
    """
    text = _normalize_xml_declaration_to_utf8(text)
    if preserve_declaration_limit and len(text) > EPUB_XML_DECL_MAX_BYTES:
        # A validated declaration is ASCII and grows by at most the length of
        # the replacement name. The decoded body is outside this window.
        prolog = text[:EPUB_XML_DECL_MAX_BYTES + len('utf-8')]
        end, _unterminated = _find_epub_xml_declaration_span(prolog)
        if end is not None and end > EPUB_XML_DECL_MAX_BYTES:
            text = re.sub(r'[ \t\r\n]+', ' ', prolog[:end]) + text[end:]
    return text.encode('utf-8')


def _extract_bs4_visible_text(soup) -> str:
    """Join inline text literally. Separate blocks and projected graphic labels.

    Skip subtrees without calling decompose() so large chapters stay linear.
    A text/html item can include the whole head. Skip title like the importer
    does (#2369). The projection has already marked visible SVG titles as
    foreign text. XHTML CDATA reaches this walk as escaped text, so ignore
    CDATA nodes left by the HTML tokenizer.
    """
    return _get_visible_text(_get_soup_events(soup))


def _get_soup_events(soup):
    string_types = soup.interesting_string_types or soup.MAIN_CONTENT_STRING_TYPES
    stack = [(node, False) for node in reversed(soup.contents)]
    while stack:
        node, closing = stack.pop()
        if isinstance(node, NavigableString):
            # The collector decides what a ruby speaks. An rt or rp outside
            # one is ordinary text, as the other readers read it (#3298).
            if not (type(node) in string_types and type(node) is not CData
                    or isinstance(node, (RubyTextString, RubyParenthesisString))):
                continue
            yield '', str(node)
        else:
            name = getattr(node, 'name', None)
            if not isinstance(name, str) or name in HTML_SKIPPED_TAGS:
                continue
            if not closing:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(node.contents))
            yield name, None if closing else ()


def _get_visible_text(events, *, collapse_spaces=False):
    """Use the same ruby and word boundaries for both tokenizers."""
    chunks = []
    ruby = None
    boundary = False
    for name, value in events:
        if not name:
            text = value
            # BeautifulSoup collapses an all-ASCII-whitespace text node
            # outside pre and textarea. The helper leaves those tags to it.
            if collapse_spaces and not text.strip(' \t\r\n\f'):
                text = '\n' if '\n' in text else ' '
            if ruby is not None:
                ruby.add(text)
                continue
        elif ruby is not None:
            if value is not None:
                ruby.start_tag(name)
                continue
            if not ruby.end_tag(name):
                continue
            text, ruby = ruby.get_spoken_text(), None
        else:
            if name == _RUBY_TAG and value is not None:
                ruby = _get_ruby_collector()
            if name in HTML_BLOCKS or name in HTML_CONTAINERS or name in ('br', 'hr', 'option', 'body'):
                boundary = True
            continue
        if text:
            if chunks and (boundary or text.isspace() or chunks[-1].isspace()):
                chunks.append(' ')
            chunks.append(text)
            boundary = False
    return get_epub_word_text(''.join(chunks))
