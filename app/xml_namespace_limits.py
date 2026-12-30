"""Bound DOCX and OPDS namespace expansion and retained XML text."""
import codecs
from dataclasses import dataclass
import re
import xml.etree.ElementTree as ET
from xml.parsers import expat


MAX_NAMESPACE_CHARS = 1_000
MAX_DECLARATIONS = 200_000
MAX_DECLARATIONS_PER_TAG = 64
MAX_PREFIXED_ATTRS_PER_TAG = 64
MAX_PREFIXED_ATTRS = 40_000
# ElementTree caches distinct names. Count repeated uses separately so a
# large Word document can reuse its ordinary tags up to the DOCX node limit.
# Budgets count PEP 393 string storage bytes (1, 2, or 4 bytes per char) so a
# non-BMP code point in a URI cannot quadruple memory via Py_UCS4 widening.
MAX_DISTINCT_EXPANDED_CHARS = 4 * 1024**2
MAX_NAME_CHARS = 64 * 1024**2
TEXT_FLUSH_CHUNKS = 1_024

_SCAN_CHUNK_BYTES = 65_536
_XML_WS_RE = re.compile(r'[ \t\r\n]+')
_TAG_NAME_END_RE = re.compile(r'[ \t\r\n/><]')
_ATTR_NAME_END_RE = re.compile(r'[ \t\r\n=/><"\']')
_XML_DECL_RE = re.compile(r'<\?xml[ \t\r\n]')
_XML_DECL_ENCODING_RE = re.compile(
    r'''[ \t\r\n]encoding[ \t\r\n]*=[ \t\r\n]*(?:"([^"]*)"|'([^']*)')''')
_EXPAT_UTF16_NAMES = frozenset({'utf-16', 'utf-16le', 'utf-16be'})


class XmlAttributeLimitError(ValueError):
    """The retained attributes exceed the caller's remaining budget."""


@dataclass(frozen=True, slots=True)
class XmlNameUsage:
    declarations: int
    distinct_chars: int
    total_chars: int
    plain_attrs: int = 0
    prefixed_attrs: int = 0


def _str_width(text: str) -> int:
    if text.isascii():
        return 1
    peak = max(text)
    if peak <= '\xff':
        return 1
    return 2 if peak <= '\uffff' else 4


class BoundedTextTreeBuilder(ET.TreeBuilder):
    """Count raw callbacks but pass batches to ElementTree for each text or tail."""

    def __init__(self, *, label, max_text_chunks, max_text_bytes,
                 text_chunks=0, text_bytes=0, flush_chunks=TEXT_FLUSH_CHUNKS):
        super().__init__()
        self._label = label
        self._max_text_chunks = max_text_chunks
        self._max_text_bytes = max_text_bytes
        self._flush_chunks = flush_chunks
        self.text_chunks = text_chunks
        self.text_bytes = text_bytes
        self._text_buf: list[str] = []
        self._run_chars = 0
        self._run_width = 1

    def _add_text_bytes(self, size):
        self.text_bytes += size
        if self.text_bytes > self._max_text_bytes:
            raise ValueError(f'{self._label} exceeds text buffer limit')

    def _flush_batch(self):
        super().data(''.join(self._text_buf))
        self._text_buf.clear()

    def _finish_run(self):
        if self._text_buf:
            self._flush_batch()
        self._run_chars = 0
        self._run_width = 1

    def data(self, text):
        self.text_chunks += 1
        if self.text_chunks > self._max_text_chunks:
            raise ValueError(f'{self._label} exceeds text chunk limit')
        # A later character can widen the whole run, including flushed batches.
        prev_bytes = self._run_chars * self._run_width
        self._run_width = max(self._run_width, _str_width(text))
        self._run_chars += len(text)
        self._add_text_bytes(self._run_chars * self._run_width - prev_bytes)
        self._text_buf.append(text)
        if len(self._text_buf) >= self._flush_chunks:
            self._flush_batch()

    def start(self, tag, attrs):
        self._finish_run()
        return super().start(tag, attrs)

    def end(self, tag):
        self._finish_run()
        return super().end(tag)

    def close(self):
        self._finish_run()
        return super().close()


def _make_parse_error(exc: expat.ExpatError) -> ET.ParseError:
    error = ET.ParseError(str(exc))
    error.code = exc.code
    error.position = (exc.lineno, exc.offset)
    return error


def _find_single_byte_tail(data: bytes, encoding: str, offset: int) -> int | None:
    """Return where Expat stops reading UTF-16, or None if it reads UTF-16 throughout.

    Expat keeps UTF-16 only for its own UTF-16 names. For any other name in a
    UTF-16 XML declaration it asks pyexpat for a single-byte table and reads
    the bytes after the declaration with that table.
    """
    if not data.startswith('<?xml'.encode(encoding), offset):
        return None
    closer = '?>'.encode(encoding)
    end = data.find(closer, offset)
    while end >= 0 and (end - offset) % 2:
        # These bytes belong to neighbouring characters, not to '?>'.
        end = data.find(closer, end + 1)
    if end < 0:
        return None
    # Expat accepts only ASCII here, so a declaration it accepts decodes exactly.
    declaration = data[offset:end].decode(encoding, 'replace')
    if _XML_DECL_RE.match(declaration) is None:
        return None
    match = _XML_DECL_ENCODING_RE.search(declaration)
    if match is None:
        return None
    name = match.group(1) if match.group(1) is not None else match.group(2)
    if name.lower() in _EXPAT_UTF16_NAMES:
        return None
    return end + len(closer)


def _iter_xml_chunks(data: str | bytes, *, errors: str):
    if isinstance(data, str):
        yield data, True
        return
    if not data:
        return
    encoding = 'latin-1'
    offset = 0
    if data.startswith(b'\x00\x00\xfe\xff'):
        encoding, offset = 'utf-32-be', 4
    elif data.startswith(b'\xff\xfe\x00\x00'):
        encoding, offset = 'utf-32-le', 4
    elif data.startswith(b'\x00\x00\x00<'):
        encoding = 'utf-32-be'
    elif data.startswith(b'<\x00\x00\x00'):
        encoding = 'utf-32-le'
    elif data.startswith(b'\xfe\xff'):
        encoding, offset = 'utf-16-be', 2
    elif data.startswith(b'\xff\xfe'):
        encoding, offset = 'utf-16-le', 2
    elif len(data) >= 2 and data[0] == 0 and data[1] in b'<\t\n\r ':
        encoding = 'utf-16-be'
    elif len(data) >= 2 and data[1] == 0 and data[0] in b'<\t\n\r ':
        encoding = 'utf-16-le'
    elif data.startswith(b'\xef\xbb\xbf'):
        offset = 3

    if encoding.startswith('utf-16'):
        tail = _find_single_byte_tail(data, encoding, offset)
        if tail is not None:
            encoding, offset = 'latin-1', tail

    # Expat takes another declared encoding only if its markup bytes are ASCII,
    # so Latin-1 finds the same tags. Never run a codec that the document names.
    length = len(data)
    if encoding == 'latin-1':
        for pos in range(offset, length, _SCAN_CHUNK_BYTES):
            end = min(pos + _SCAN_CHUNK_BYTES, length)
            yield data[pos:end].decode('latin-1'), end == length
        return

    decoder = codecs.getincrementaldecoder(encoding)(errors=errors)
    for pos in range(offset, length, _SCAN_CHUNK_BYTES):
        end = min(pos + _SCAN_CHUNK_BYTES, length)
        final = end == length
        text = decoder.decode(data[pos:end], final=final)
        if text or final:
            yield text, final


def _check_plain_attrs_before_expat(
    data: str | bytes,
    max_per_tag: int | None,
    max_total: int | None,
    max_prefixed_per_tag: int | None = None,
    max_prefixed_total: int | None = None,
    max_decls_per_tag: int | None = None,
    max_decls_total: int | None = None,
) -> None:
    """Reject oversized attribute or declaration tags before Expat allocates tag tables."""
    # Each attribute or xmlns declaration needs an '=' even in UTF-16 and
    # UTF-32. Other occurrences can only overestimate the count, so skip the
    # scanner when every active cap holds.
    limits = [
        cap
        for cap in (
            max_per_tag,
            max_total,
            max_prefixed_per_tag,
            max_prefixed_total,
            max_decls_per_tag,
            max_decls_total,
        )
        if cap is not None
    ]
    if not limits:
        return
    equals = data.count('=') if isinstance(data, str) else data.count(b'=')
    if equals <= min(limits):
        return

    # When cumulative limits already hold on a decoded string, a tag exceeding
    # a wide per-tag cap must span at least 4 * (cap + 1) non-'<' characters.
    total_limits = [
        cap
        for cap in (max_total, max_prefixed_total, max_decls_total)
        if cap is not None
    ]
    per_tag_limits = [
        cap
        for cap in (max_per_tag, max_prefixed_per_tag, max_decls_per_tag)
        if cap is not None
    ]
    if (
        isinstance(data, str)
        and per_tag_limits
        and (not total_limits or equals <= min(total_limits))
    ):
        min_width = 4 * (min(per_tag_limits) + 1)
        if min_width >= 4096 and re.search(rf'<[^<]{{{min_width}}}', data) is None:
            return

    # Keep scanning after a lone surrogate or a malformed final byte. Older
    # Expat can consume a delimiter after a lone surrogate, so check the
    # original bytes before handing them off. A literal U+FFFD is valid.
    saw_replacement = False

    def iter_pieces():
        nonlocal saw_replacement
        for text, final in _iter_xml_chunks(data, errors='replace'):
            if '\ufffd' in text:
                saw_replacement = True
            yield text, final

    _scan_plain_attrs(
        iter_pieces(),
        max_per_tag,
        max_total,
        max_prefixed_per_tag,
        max_prefixed_total,
        max_decls_per_tag,
        max_decls_total,
    )
    if saw_replacement:
        for _ in _iter_xml_chunks(data, errors='strict'):
            pass


def _scan_plain_attrs(
    chunks,
    max_per_tag: int | None,
    max_total: int | None,
    max_prefixed_per_tag: int | None = None,
    max_prefixed_total: int | None = None,
    max_decls_per_tag: int | None = None,
    max_decls_total: int | None = None,
) -> None:
    # States: 0=TEXT, 1=TAG_START, 2=COMMENT, 3=CDATA, 4=PI, 5=END_TAG,
    # 6=TAG_NAME, 7=SELF_CLOSE, 8=ATTR_WS, 9=ATTR_NAME, 10=BEFORE_EQ,
    # 11=AFTER_EQ, 12=ATTR_VAL, 13=ATTR_AFTER_VAL
    state = 0
    carry = ''
    quote = ''
    attr_prefix = ''
    attr_has_colon = False
    tag_plain = 0
    total_plain = 0
    tag_prefixed = 0
    total_prefixed = 0
    tag_decls = 0
    total_decls = 0

    for piece, final in chunks:
        chunk = carry + piece if carry else piece
        carry = ''
        i = 0
        n = len(chunk)
        while i < n:
            if state == 0:  # TEXT
                pos = chunk.find('<', i)
                if pos < 0:
                    break
                i = pos + 1
                state = 1
            elif state == 1:  # TAG_START (right after '<')
                if n - i < 8 and not final:
                    carry = chunk[i:]
                    break
                if chunk.startswith('!--', i):
                    i += 3
                    state = 2
                elif chunk.startswith('![CDATA[', i):
                    i += 8
                    state = 3
                elif chunk[i] == '!':
                    # DOCTYPE or malformed declaration: defer to Expat.
                    return
                elif chunk[i] == '?':
                    i += 1
                    state = 4
                elif chunk[i] == '/':
                    i += 1
                    state = 5
                elif chunk[i] in ' \t\r\n<>"\'=':
                    return
                else:
                    tag_plain = 0
                    tag_prefixed = 0
                    tag_decls = 0
                    state = 6
            elif state == 2:  # COMMENT
                pos = chunk.find('-->', i)
                if pos < 0:
                    if not final:
                        carry = chunk[max(i, n - 2):]
                    break
                i = pos + 3
                state = 0
            elif state == 3:  # CDATA
                pos = chunk.find(']]>', i)
                if pos < 0:
                    if not final:
                        carry = chunk[max(i, n - 2):]
                    break
                i = pos + 3
                state = 0
            elif state == 4:  # PI
                pos = chunk.find('?>', i)
                if pos < 0:
                    if not final:
                        carry = chunk[max(i, n - 1):]
                    break
                i = pos + 2
                state = 0
            elif state == 5:  # END_TAG
                pos = chunk.find('>', i)
                if pos < 0:
                    break
                i = pos + 1
                state = 0
            elif state == 6:  # TAG_NAME
                match = _TAG_NAME_END_RE.search(chunk, i)
                if match is None:
                    break
                ch = match.group()
                i = match.end()
                if ch == '>':
                    state = 0
                elif ch == '/':
                    state = 7
                elif ch == '<':
                    return
                else:
                    state = 8
            elif state == 7:  # SELF_CLOSE
                if chunk[i] != '>':
                    return
                i += 1
                state = 0
            elif state == 8:  # ATTR_WS
                match = _XML_WS_RE.match(chunk, i)
                if match is not None:
                    i = match.end()
                    if i >= n:
                        break
                ch = chunk[i]
                if ch == '>':
                    i += 1
                    state = 0
                elif ch == '/':
                    i += 1
                    state = 7
                elif ch in '<="\'':
                    return
                else:
                    attr_prefix = ''
                    attr_has_colon = False
                    state = 9
            elif state == 9:  # ATTR_NAME
                match = _ATTR_NAME_END_RE.search(chunk, i)
                end = n if match is None else match.start()
                if end > i:
                    seg = chunk[i:end]
                    if not attr_has_colon and ':' in seg:
                        attr_has_colon = True
                    if len(attr_prefix) < 7:
                        attr_prefix += seg[:7 - len(attr_prefix)]
                if match is None:
                    break
                ch = match.group()
                i = match.end()
                if ch == '=':
                    state = 11
                elif ch in ' \t\r\n':
                    state = 10
                else:
                    return
            elif state == 10:  # BEFORE_EQ
                match = _XML_WS_RE.match(chunk, i)
                if match is not None:
                    i = match.end()
                    if i >= n:
                        break
                if chunk[i] != '=':
                    return
                i += 1
                state = 11
            elif state == 11:  # AFTER_EQ
                match = _XML_WS_RE.match(chunk, i)
                if match is not None:
                    i = match.end()
                    if i >= n:
                        break
                ch = chunk[i]
                if ch not in ('"', "'"):
                    return
                quote = ch
                i += 1
                state = 12
            elif state == 12:  # ATTR_VAL
                pos = chunk.find(quote, i)
                if pos < 0:
                    break
                i = pos + 1
                if attr_prefix == 'xmlns' or attr_prefix.startswith('xmlns:'):
                    tag_decls += 1
                    total_decls += 1
                    if max_decls_per_tag is not None and tag_decls > max_decls_per_tag:
                        raise ValueError('Too many XML namespace declarations on one tag')
                    if max_decls_total is not None and total_decls > max_decls_total:
                        raise ValueError('Too many XML namespace declarations')
                elif attr_has_colon:
                    tag_prefixed += 1
                    total_prefixed += 1
                    if (max_prefixed_per_tag is not None
                            and tag_prefixed > max_prefixed_per_tag):
                        raise ValueError('XML tag exceeds namespace-prefixed attribute limit')
                    if (max_prefixed_total is not None
                            and total_prefixed > max_prefixed_total):
                        raise ValueError('XML exceeds namespace-prefixed attribute limit')
                else:
                    tag_plain += 1
                    total_plain += 1
                    if max_per_tag is not None and tag_plain > max_per_tag:
                        raise ValueError('XML tag exceeds plain attribute limit')
                    if max_total is not None and total_plain > max_total:
                        raise ValueError('XML exceeds plain attribute limit')
                state = 13
            else:  # state == 13: ATTR_AFTER_VAL
                ch = chunk[i]
                if ch in ' \t\r\n':
                    i += 1
                    state = 8
                elif ch == '>':
                    i += 1
                    state = 0
                elif ch == '/':
                    i += 1
                    state = 7
                else:
                    return


def check_xml_names(
    data: str | bytes,
    *,
    max_depth: int | None = None,
    max_nodes: int | None = None,
    max_attributes: int | None = None,
    max_declarations: int | None = None,
    max_declarations_per_tag: int | None = None,
    max_distinct_expanded_chars: int | None = None,
    max_name_chars: int | None = None,
    max_plain_attrs_per_tag: int | None = None,
    max_plain_attrs: int | None = None,
    max_prefixed_attrs_per_tag: int | None = None,
    max_prefixed_attrs: int | None = None,
) -> XmlNameUsage:
    """Run Expat without namespaces. Even a single start tag can exceed
    the budget before a namespace-aware parser delivers its attributes.
    """
    decl_limit = MAX_DECLARATIONS if max_declarations is None else max_declarations
    decl_per_tag_limit = (
        MAX_DECLARATIONS_PER_TAG
        if max_declarations_per_tag is None
        else max_declarations_per_tag
    )
    prefixed_per_tag_limit = (
        MAX_PREFIXED_ATTRS_PER_TAG
        if max_prefixed_attrs_per_tag is None
        else max_prefixed_attrs_per_tag
    )
    if max_prefixed_attrs is not None:
        prefixed_limit: int | None = max_prefixed_attrs
    elif max_attributes is None:
        prefixed_limit = MAX_PREFIXED_ATTRS
    else:
        prefixed_limit = None

    _check_plain_attrs_before_expat(
        data,
        max_plain_attrs_per_tag,
        max_plain_attrs,
        prefixed_per_tag_limit,
        prefixed_limit,
        decl_per_tag_limit,
        decl_limit,
    )

    distinct_limit = (
        MAX_DISTINCT_EXPANDED_CHARS
        if max_distinct_expanded_chars is None
        else max_distinct_expanded_chars
    )
    name_limit = MAX_NAME_CHARS if max_name_chars is None else max_name_chars

    bindings: dict[str, tuple[str, int]] = {
        'xml': ('http://www.w3.org/XML/1998/namespace', 1),
    }
    undo: list[tuple[int, str, tuple[str, int] | None]] = []
    depth = nodes = attributes = declarations = plain_attrs = prefixed_attrs = 0
    distinct: set[tuple[str, str]] = set()
    distinct_chars = total = 0

    def count_name(name: str, *, attribute: bool = False) -> None:
        nonlocal distinct_chars, total
        prefix, colon, local = name.rpartition(':')
        if len(prefix) > MAX_NAMESPACE_CHARS:
            raise ValueError('XML namespace prefix is too long')
        # The default namespace never applies to an unprefixed attribute.
        binding = bindings.get(prefix) if colon or not attribute else None
        local_width = _str_width(local)
        if binding is not None and binding[0]:
            uri, uri_width = binding
            width = uri_width if uri_width >= local_width else local_width
            size = (len(uri) + len(local) + 2) * width  # {uri}local
            if (uri, local) not in distinct:
                distinct_chars += size
                if distinct_chars > distinct_limit:
                    raise ValueError('XML namespace names exceed the distinct name limit')
                distinct.add((uri, local))
        else:
            size = len(local) * local_width
        total += size
        if total > name_limit:
            raise ValueError('XML namespace names exceed the document limit')

    def is_declaration(key: str) -> bool:
        return key == 'xmlns' or key.startswith('xmlns:')

    def start(name: str, attrs: dict[str, str]) -> None:
        nonlocal depth, nodes, attributes, declarations, plain_attrs, prefixed_attrs
        depth += 1
        nodes += 1
        if ((max_depth is not None and depth > max_depth)
                or (max_nodes is not None and nodes > max_nodes)):
            raise ValueError('XML exceeds depth or node limit')
        tag_plain_attrs = 0
        tag_prefixed_attrs = 0
        tag_declarations = 0
        # Declarations apply to the whole tag, even attributes to their left.
        for key, uri in attrs.items():
            if is_declaration(key):
                tag_declarations += 1
                declarations += 1
                if tag_declarations > decl_per_tag_limit:
                    raise ValueError('Too many XML namespace declarations on one tag')
                if declarations > decl_limit:
                    raise ValueError('Too many XML namespace declarations')
                prefix = key[6:]
                if len(prefix) > MAX_NAMESPACE_CHARS or len(uri) > MAX_NAMESPACE_CHARS:
                    raise ValueError('XML namespace prefix or URI is too long')
                undo.append((depth, prefix, bindings.get(prefix)))
                bindings[prefix] = (uri, _str_width(uri))
            elif ':' not in key:
                tag_plain_attrs += 1
                plain_attrs += 1
                if (max_plain_attrs_per_tag is not None
                        and tag_plain_attrs > max_plain_attrs_per_tag):
                    raise ValueError('XML tag exceeds plain attribute limit')
                if max_plain_attrs is not None and plain_attrs > max_plain_attrs:
                    raise ValueError('XML exceeds plain attribute limit')
            else:
                tag_prefixed_attrs += 1
                prefixed_attrs += 1
                if tag_prefixed_attrs > prefixed_per_tag_limit:
                    raise ValueError('XML tag exceeds namespace-prefixed attribute limit')
                if prefixed_limit is not None and prefixed_attrs > prefixed_limit:
                    raise ValueError('XML exceeds namespace-prefixed attribute limit')
        count_name(name)
        for key in attrs:
            if not is_declaration(key):
                attributes += 1
                if max_attributes is not None and attributes > max_attributes:
                    raise XmlAttributeLimitError('XML exceeds attribute limit')
                count_name(key, attribute=True)

    def end(_name: str) -> None:
        nonlocal depth
        while undo and undo[-1][0] == depth:
            _, prefix, previous = undo.pop()
            if previous is None:
                del bindings[prefix]
            else:
                bindings[prefix] = previous
        depth -= 1

    def refuse_doctype(*_args) -> None:
        raise ValueError('XML DOCTYPE and DTD entities are unsupported')

    parser = expat.ParserCreate(intern=None)
    parser.StartDoctypeDeclHandler = refuse_doctype
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    try:
        parser.Parse(data, True)
    except expat.ExpatError as exc:
        raise _make_parse_error(exc) from exc
    except LookupError as exc:
        raise ValueError('Unsupported XML encoding') from exc
    finally:
        parser.StartDoctypeDeclHandler = None
        parser.StartElementHandler = None
        parser.EndElementHandler = None
    return XmlNameUsage(
        declarations=declarations,
        distinct_chars=distinct_chars,
        total_chars=total,
        plain_attrs=plain_attrs,
        prefixed_attrs=prefixed_attrs,
    )
