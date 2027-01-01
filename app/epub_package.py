"""Shared container/OPF/XML parsing for extraction, read-aloud and review."""
import bisect
import codecs
from collections import Counter
import copy
import difflib
from functools import cached_property
import os
import posixpath
import re
import stat
import sys
import unicodedata
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat
import zipfile

# ``alexandria_alignment`` lives at the repository root. Make this module
# importable on its own (app process, isolated test module, publication review)
# without requiring ``utils`` to have run first; this is the root insertion
# utils itself performs.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import alexandria_alignment
from alexandria_alignment import (EPUB_HEADING_TAGS, EpubMarkupRefusal, cut_xml_subtrees, decode_epub_markup,
                                  get_ncx_point_target,
                                  encode_epub_markup_as_utf8,
                                  get_epub_declared_encoding,
                                  get_epub_markup_refusal,
                                  get_epub_navigation_export_bytes, get_epub_navigation_import_bytes,
                                  get_epub_utf8_recovery, get_epub_xml_parser_encoding,
                                  get_toc_navigation, is_aria_hidden, is_epub_navigation_text_bounded,
                                  is_epub_declaration_usable, is_linear_spine_value,
                                  is_safe_epub_member_name, is_unusable_epub_codec, parse_epub_tree,
                                  read_epub_member_chunk,
                                  repair_sigil_opf_identifier, split_xml_tokens)

# ET.fromstring(bytes) refuses an XML encoding declaration it cannot process in
# two ways on CPython 3.10: LookupError for a codec Expat does not know, and
# ValueError('multi-byte encodings are not supported') for one it cannot stream
# (shift_jis, utf-16-le/be, utf-32 declarations; a BOM-carrying utf-16 document
# is fine). A third shape - the declarations Expat hands to Python's codec
# (``punycode``, ``idna``, ``undefined``) - raises UnicodeError instead; it is
# refused before parsing by the one unusable-codec decision
# (:func:`alexandria_alignment.is_unusable_epub_codec`), not caught here. All
# mean the same thing - the declaration cannot be honoured - and every reader
# here except chapter, EPUB 3 navigation and NCX export readers
# treats such a document as malformed. The multi-byte class
# is a valid text codec, so :func:`parse_epub_xhtml_chapter` retries exactly
# that class through the shared chapter decode (#2450). The ValueError is
# matched by its exact message; ValueError is also the channel for unrelated
# failures, and an unfixed declaration class must not be mistaken for one.
_EXPAT_MULTIBYTE_REFUSAL = 'multi-byte encodings are not supported'

# ``xml.parsers.expat`` code 17 is ``XML_ERROR_XML_DECL``: a declaration that is
# not at the start of the document. Expat raises it for a declaration after a
# leading processing instruction, comment or DOCTYPE, all of which make the
# document malformed; it becomes the named refusal rather than a bare
# ParseError (#2452). A syntactically malformed declaration is code 30, not
# this one, so the message below is exact.
_XML_DECL_ERROR = 17

# What code 17 means. The declaration is present and may name a perfectly valid
# codec; the fault is its position, so it must not be reported as an unknown
# encoding (review 3 N5).
_MISPLACED_DECLARATION = 'XML declaration is not at the start of the document'


class EpubXmlEncodingError(ValueError):
    """An XML declaration Expat cannot process for this EPUB resource.

    Covers both an encoding Expat cannot honour and a declaration that is not
    at the start of the document (see :data:`_MISPLACED_DECLARATION`): callers
    catch one class for both, so the same reader-level handler still applies.
    """


def is_epub_encoding_refusal(error):
    """Return whether ``error`` is Expat refusing an XML encoding declaration.

    The declarations Expat hands to Python (``punycode``, ``idna``,
    ``undefined``) are classified before parsing by the one codec decision
    (:func:`alexandria_alignment.is_unusable_epub_codec`), so a raw
    ``UnicodeError`` is not a refusal channel here: it would mean the shared
    decision missed a declaration, which the tests must catch instead.
    """
    return (isinstance(error, LookupError)
            or (isinstance(error, ValueError)
                and str(error) == _EXPAT_MULTIBYTE_REFUSAL))


def get_epub_encoding_refusal(error):
    """Return the :class:`EpubXmlEncodingError` for ``error``, or ``None``.

    One translation shared by the tree parser and the streaming SVG probe
    (Rule 15), so both map an encoding refusal to the same documented outcome.
    """
    if is_epub_encoding_refusal(error):
        return EpubXmlEncodingError(str(error))
    return None


def get_epub_declaration_refusal(raw):
    """Return the :class:`EpubXmlEncodingError` for an unusable declaration.

    One pre-parse classification shared by the tree parser and the streaming
    SVG probe (Rule 15): both ask :func:`alexandria_alignment.is_unusable_epub_codec`
    about the declaration bytes Expat itself reads. The declaration is read to
    its closing ``?>`` (bounded by
    :data:`alexandria_alignment.EPUB_XML_DECL_MAX_BYTES`), so padding before
    ``encoding=`` cannot hide a codec; a declaration still unterminated at the
    cap is refused as malformed. A UTF-8 BOM overrides the codec name
    after the length check. Expat still checks the declaration grammar.
    """
    declared, present, unterminated = get_epub_declared_encoding(raw)
    if unterminated:
        return EpubXmlEncodingError(
            'XML declaration does not end within the read limit')
    if get_epub_xml_parser_encoding(raw):
        return None
    if present and declared is not None and is_unusable_epub_codec(declared):
        return EpubXmlEncodingError(
            f'XML declaration names an unusable encoding: {declared}')
    return None


def parse_epub_xml(raw, resource=None, *, package=False):
    """Parse bounded EPUB XML with the one encoding-refusal decision (Rule 15).

    UTF-32 markup is refused by
    :func:`alexandria_alignment.get_epub_markup_refusal` before Expat sees it,
    so the container, OPF, navigation, NCX and read-aloud spine readers name
    the same UTF-32 refusal as extraction and ``load_epub`` instead of
    reporting "malformed" (#2448). The declaration's codec name is classified
    by :func:`alexandria_alignment.is_unusable_epub_codec` - the same rule
    :func:`alexandria_alignment.decode_epub_markup` applies to a chapter - so a
    declaration Expat would hand to Python (``punycode``, ``idna``,
    ``undefined``) is refused before it can raise raw codec text. The two
    Expat refusal classes that remain become :class:`EpubXmlEncodingError`, so
    every caller maps it to the same documented refusal or fallback per reader
    (#2370, #2375). A declaration that is not at the start of the document -
    after a processing instruction, comment or DOCTYPE - is malformed XML;
    Expat reports that as ``XML_ERROR_XML_DECL`` and it takes the same named
    refusal, whose message names the real fault instead of a codec
    (#2452, review 3 N5). ``raw`` is read by the caller, so the member read
    stays size-bounded; ``resource`` names the member in a refusal.
    ``package`` is True for a member no reader narrates (the container, the
    package document, the NCX at export). The exporter recovers UTF-8
    navigation labels before parsing. Import may narrate labels and checks
    the original declaration.
    """
    # First, because the refusal below can expand entities while it parses.
    from nanahoshi_epub_text_decode import check_epub_xml_dtd
    check_epub_xml_dtd(raw, resource)
    if not package:
        raw = get_epub_utf8_recovery(raw) or raw
    refusal = get_epub_markup_refusal(raw, resource, package=package)
    if refusal is not None:
        raise refusal
    refusal = get_epub_declaration_refusal(raw)
    if refusal is not None:
        raise refusal
    try:
        encoding = get_epub_xml_parser_encoding(raw)
        if encoding:
            # The caller bounds the input. Expat honors the UTF-8 BOM.
            return parse_epub_tree(raw, resource, encoding=encoding)
        # reviewed: callers bound the member read; expat is the only parser
        return parse_epub_tree(raw, resource)
    except ET.ParseError as error:
        if getattr(error, 'code', None) == _XML_DECL_ERROR:
            raise EpubXmlEncodingError(_MISPLACED_DECLARATION) from error
        raise
    except (LookupError, ValueError) as error:
        refusal = get_epub_encoding_refusal(error)
        if refusal is not None:
            raise refusal from error
        raise


def parse_epub_xhtml_chapter(raw, resource=None, *, errors='replace', package=False):
    """Parse bounded XHTML chapter markup under its declared text codec.

    Expat streams only ASCII-compatible encodings, so :func:`parse_epub_xml`
    refuses a valid ``shift_jis``, ``euc-jp``, ``gb18030``, ``big5`` or
    ``utf-7`` chapter with the multi-byte refusal, and with the same refusal a
    BOM-carrying UTF-16 chapter whose declaration spells the codec ``utf_16``.
    Text extraction already decodes every chapter with
    :func:`alexandria_alignment.decode_epub_markup`; this parser (read-aloud
    chapters, EPUB 3 navigation documents and exported NCX files) asks that same
    shared decision and hands Expat UTF-8.

    Every earlier refusal keeps its behavior. The first parse is
    :func:`parse_epub_xml` unchanged, so a malformed document, an unusable or
    misplaced declaration and the shared UTF-32/NUL/malformed-UTF-16 refusals
    all take their existing path. The exact Expat multi-byte refusal is
    retried through the shared decode. An EpubMarkupRefusal from this retry
    propagates. Other decode errors restore the original declaration refusal.
    Resource resolution and size limits stay with the caller.

    A parse error is retried the same way, because Expat and the shared
    decode can read the same bytes differently: Expat reads ``iso-2022-jp``
    as a single-byte codec and stops at its escape byte, and stops at a byte
    its codec cannot decode even inside a comment, which the shared decision
    reads (#2449). The retry only adds documents that parse: if the decode or
    the second parse fails, the original parse error is raised unchanged
    (#2707 review 1). A declaration the shared decode cannot honour is not
    retried, so it keeps its malformed refusal here (#2368).

    ``errors`` is passed to that decode. Narrated chapters keep the default
    replacement behavior. Navigation and NCX readers pass ``'strict'`` so
    an undecodable byte refuses the document instead of becoming a U+FFFD in
    a chapter label (#2451). NCX export passes ``package=True`` to both
    attempts because it cannot change the narration.
    """
    try:
        return parse_epub_xml(raw, resource, package=package)
    except ET.ParseError as error:
        if not is_epub_declaration_usable(raw):
            raise
        try:
            markup = encode_epub_markup_as_utf8(
                decode_epub_markup(raw, resource=resource, errors=errors,
                                   package=package))
            # reviewed: the caller bounds the member read; this is the same
            # XML parser as parse_epub_xml, with only the declaration rewritten.
            return parse_epub_tree(markup, resource)
        except (ET.ParseError, LookupError, UnicodeError, ValueError):
            pass
        raise error
    except EpubXmlEncodingError as error:
        if str(error) != _EXPAT_MULTIBYTE_REFUSAL:
            raise
        try:
            text = decode_epub_markup(raw, resource=resource, errors=errors,
                                      package=package)
            # A decoded lone surrogate is not XML text and cannot be encoded
            # as UTF-8; it is malformed input, not an unhandled UnicodeError.
            markup = encode_epub_markup_as_utf8(text)
        except EpubMarkupRefusal:
            raise
        except (LookupError, UnicodeError, ValueError) as fallback_error:
            raise error from fallback_error
        try:
            # reviewed: the caller bounds the member read; this is the same
            # XML parser as parse_epub_xml, with only the declaration rewritten.
            return parse_epub_tree(markup, resource)
        except ET.ParseError as parse_error:
            if getattr(parse_error, 'code', None) == _XML_DECL_ERROR:
                raise EpubXmlEncodingError(_MISPLACED_DECLARATION) from parse_error
            raise


def split_epub_href(href):
    """Split an EPUB href, or return ``None`` when it cannot name a member.

    ``urlsplit`` raises ``ValueError`` for an unbalanced IPv6 bracket
    (``http://[``). That href cannot identify an archive member, so every EPUB
    reader treats it like any other external reference instead of aborting the
    import (#2377). This is the one place the decision is made (Rule 15): text
    extraction, read-aloud and publication review all call it.
    """
    try:
        return urlsplit(href)
    except (TypeError, ValueError):
        return None


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_RAW_URI_FORBIDDEN = frozenset(' "<>\\^`{|}')


def get_decoded_epub_path(raw, what):
    """Decode a local path once, rejecting controls even when percent-encoded."""
    try:
        decoded = unquote(raw, errors='strict')
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"Invalid URI in {what}: {raw!r}") from error
    if '\\' in decoded or re.search(r'[\x00-\x1f\x7f-\x9f]', decoded):
        raise ValueError(f"Invalid URI in {what}: {raw!r}")
    return decoded


def get_epub_local_uri(raw, what):
    """Escape spaces only in the path of a local manifest or TOC link (#4613, #4651)."""
    # urlsplit accepts brackets in a path. Some converters also leave
    # spaces in that path. Keep the original query and fragment checks.
    path = raw.partition('#')[0].partition('?')[0]
    decoded = get_decoded_epub_path(path, what)
    if not any(char in path for char in ' []'):
        return raw
    # Relative links may climb out of their own directory. The caller
    # resolves them against the document's location and checks confinement.
    candidate = decoded if ' ' in path else posixpath.normpath(decoded)
    name = re.sub(r'^(?:\.{1,2}/)+', '', candidate)
    if (decoded.startswith('/') or not is_safe_epub_member_name(name)
            or ':' in decoded.split('/', 1)[0] or path != path.strip(' ')):
        raise ValueError(f"Invalid URI in {what}: {raw!r}")
    return path.replace(' ', '%20') + raw[len(path):]


def check_epub_raw_uri(raw, what):
    if not isinstance(raw, str):
        raise ValueError(f"Invalid URI in {what}: {raw!r}")
    for ch in raw:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or ch in _RAW_URI_FORBIDDEN:
            raise ValueError(f"Invalid URI in {what}: {raw!r}")
    i = 0
    while i < len(raw):
        if raw[i] == "%":
            if i + 2 >= len(raw) or raw[i + 1] not in _HEX_DIGITS or raw[i + 2] not in _HEX_DIGITS:
                raise ValueError(f"Invalid percent escape in {what}: {raw!r}")
            byte = int(raw[i + 1:i + 3], 16)
            if byte < 0x20 or byte == 0x7F:
                raise ValueError(f"Invalid URI in {what}: {raw!r}")
            i += 3
        else:
            i += 1


def split_epub_navigation_href(href, *, allow_query=False, allow_source_spaces=True,
                               what="nav href"):
    """Split a local TOC link and validate its original spelling.

    Text extraction historically ignores a local link's query when looking up
    its archive member. Retained read-aloud navigation rejects queries.
    """
    parsed = split_epub_href(href)
    if parsed is None or parsed.scheme or parsed.netloc or (parsed.query and not allow_query):
        return None
    # Check the original spelling before using any normalized component.
    uri = get_epub_local_uri(href, what)
    check_epub_raw_uri(uri if allow_source_spaces else href, what)
    return parsed if uri == href else split_epub_href(uri)


def get_decoded_epub_fragment(raw):
    """Decode percent-encoded UTF-8. Empty means chapter start, None is unusable."""
    try:
        return unquote(raw, errors='strict')
    except UnicodeDecodeError:
        return None


class UnsafeEpubMember(ValueError):
    def __init__(self, name):
        super().__init__(f"Unsafe EPUB archive member: {name}")
        self.member = name


def validate_retained_member_name(name):
    """Require a confined, canonical ZIP file or directory name."""
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid EPUB archive member.")
    if not is_safe_epub_member_name(name, allow_directory=True):
        raise UnsafeEpubMember(name)


MAX_PACKAGE_XML_BYTES = 2 * 1024**2
MAX_EPUB_XML_MEMBER_BYTES = 8 * 1024**2

def _check_zip_compression(compress_type):
    """Validate that a ZIP compression method is supported and its codec is available."""
    if compress_type == zipfile.ZIP_STORED:
        return
    for attr, mod_name in (
        ('ZIP_DEFLATED', 'zlib'),
        ('ZIP_BZIP2', 'bz2'),
        ('ZIP_LZMA', 'lzma'),
        ('ZIP_ZSTANDARD', 'zstd'),
    ):
        method = getattr(zipfile, attr, None)
        if method is not None and compress_type == method:
            if getattr(zipfile, mod_name, None) is None:
                raise RuntimeError(
                    f'Compression requires the (missing) {mod_name} module')
            return
    raise NotImplementedError(
        f'compression type {compress_type} is not supported')


def _validate_zip_member_entry(info, *, retained=False,
                               unsafe_prefix='Unsafe EPUB archive member',
                               invalid_prefix='Invalid EPUB package member'):
    """Reject encrypted, unsupported/unavailable compression, symlink or special ZIP entries."""
    if info.flag_bits & 0x41:
        if retained:
            raise ValueError("Retained EPUB member is encrypted.")
        raise ValueError(f'{unsafe_prefix}: encrypted')
    try:
        _check_zip_compression(info.compress_type)
    except RuntimeError as error:  # Includes NotImplementedError.
        if retained:
            raise ValueError(
                "Retained EPUB member uses an unsupported or unavailable compression method."
            ) from error
        raise ValueError(
            f'{invalid_prefix}: unsupported or unavailable compression method'
        ) from error
    unix_mode = stat.S_IFMT(info.external_attr >> 16)
    if unix_mode == stat.S_IFLNK:
        if retained:
            raise ValueError("Retained EPUB member is a symlink.")
        raise ValueError(f'{unsafe_prefix}: symlink')
    if retained:
        if unix_mode not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ValueError("Retained EPUB member is not a regular file or directory.")
        return
    if info.is_dir() or unix_mode == stat.S_IFDIR:
        raise ValueError(f'{unsafe_prefix}: directory')
    if unix_mode not in (0, stat.S_IFREG):
        raise ValueError(f'{unsafe_prefix}: not a regular file')


def _read_bounded_zip_member(archive, name, max_bytes, *, require_unique=False,
                             unsafe_prefix='Unsafe EPUB archive member',
                             invalid_prefix='Invalid EPUB package member',
                             size_error=None, changed_error=None):
    """Read one regular ZIP file member with safety checks and a hard byte cap."""
    if require_unique:
        if sum(info.filename == name for info in archive.infolist()) != 1:
            raise ValueError('EPUB package member is missing or ambiguous')
    info = archive.getinfo(name)
    _validate_zip_member_entry(
        info, unsafe_prefix=unsafe_prefix, invalid_prefix=invalid_prefix)
    if info.file_size < 0 or info.compress_size < 0:
        raise ValueError(f'{invalid_prefix}: invalid size')
    if info.file_size > max_bytes:
        raise ValueError(size_error or f'{invalid_prefix}: exceeds {max_bytes}-byte limit')
    try:
        with archive.open(info) as source:
            raw = read_epub_member_chunk(source, info, info.file_size + 1)
    except RuntimeError as error:  # Includes NotImplementedError.
        raise ValueError(
            f'{invalid_prefix}: unsupported or unavailable compression method'
        ) from error
    if len(raw) > max_bytes or len(raw) != info.file_size:
        raise ValueError(
            changed_error or f'{invalid_prefix}: exceeds {max_bytes}-byte limit or changed')
    return raw


def _get_default_epub_member_reader(archive):
    """Return a bounded, checked reader for callers that omit ``read_member``."""
    def read_member(name):
        return _read_bounded_zip_member(
            archive, name, MAX_EPUB_XML_MEMBER_BYTES,
            unsafe_prefix=f'Unsafe EPUB archive member: {name}',
            invalid_prefix='Invalid EPUB package member')
    return read_member


def preflight_retained_members(infos, *, omitted_nav=(), defer_unsafe_names=False):
    """Validate every retained member before any decompression/copy.

    Archive-wide declared budgets enforce the tighter of ``archive_utils``
    and ``alexandria_alignment`` EPUB limits (member count, cumulative
    decompressed bytes, and per-member expansion ratio) BEFORE processing;
    no new per-asset cap is invented. The bounded package reader defers only
    name refusals and must match every returned name to a navigation file it
    will omit.
    """
    import archive_utils
    max_members = min(archive_utils.MAX_ARCHIVE_MEMBERS,
                      alexandria_alignment.EPUB_MAX_MEMBERS)
    max_bytes = min(archive_utils.MAX_ARCHIVE_BYTES,
                    alexandria_alignment.EPUB_MAX_EXPANDED_BYTES)
    max_ratio = alexandria_alignment.EPUB_MAX_EXPANSION_RATIO
    if len(infos) > max_members:
        raise ValueError("Retained EPUB has too many members.")
    expanded_bytes = 0
    for info in infos:
        if info.file_size < 0 or info.compress_size < 0:
            raise ValueError("Retained EPUB member has an invalid size.")
        expanded_bytes += info.file_size
        if expanded_bytes > max_bytes:
            raise ValueError("Retained EPUB expands beyond the archive limit.")
    unsafe = []
    seen = set()
    for info in infos:
        if not isinstance(info.filename, str) or not info.filename:
            raise ValueError("Invalid EPUB archive member.")
        if info.filename in seen:
            raise ValueError("Retained EPUB has duplicate members.")
        seen.add(info.filename)
        if info.file_size > 0 and info.file_size > max(1, info.compress_size) * max_ratio:
            raise ValueError("Retained EPUB has an excessive expansion ratio.")
        if info.filename not in omitted_nav:
            try:
                validate_retained_member_name(info.filename)
            except UnsafeEpubMember:
                if not defer_unsafe_names:
                    raise
                unsafe.append(info.filename)
        _validate_zip_member_entry(info, retained=True)
    return unsafe


_PACKAGE_TAG = re.compile(rb'<(?:[^\s<>/:]+:)?package(?=\s)')
_TAG_ATTRIBUTE = re.compile(rb'\s+([^\s<>=/"\']+)\s*=\s*(?:"([^"<]*)"|\'([^\'<]*)\')')


def _drop_repeated_root_xmlns(raw, *, error_index):
    tag = _PACKAGE_TAG.match(raw, max(raw.rfind(b'<', 0, error_index + 1), 0))
    values, kept, position = set(), [], 0
    attribute = _TAG_ATTRIBUTE.match(raw, tag.end()) if tag else None
    while attribute:
        if attribute[1] == b'xmlns':
            if values:
                kept.append(raw[position:attribute.start()])
                position = attribute.end()
            values.add(attribute[2] if attribute[2] is not None else attribute[3])
        attribute = _TAG_ATTRIBUTE.match(raw, attribute.end())
    return b''.join([*kept, raw[position:]]) if len(values) == 1 and kept else raw


def get_opf_without_repeated_xmlns(raw):
    """Drop repeats of one default namespace from the root package tag (#4649, #4672).

    If the values differ, nothing changes and the parser still refuses them.
    Supports both ASCII-compatible and UTF-16 OPF package documents.
    """
    sound_tags = []
    parser = expat.ParserCreate(get_epub_xml_parser_encoding(raw))
    parser.StartElementHandler = lambda name, _: sound_tags.append(name)
    try:
        parser.Parse(raw, True)
    except (expat.ExpatError, LookupError, ValueError):
        pass  # The caller got the same error. Only its place counts here.
    if sound_tags:
        return raw  # The root tag has no fault (#4681).
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) or b'\x00' in raw[:4]:
        try:
            decoded = decode_epub_markup(raw, errors='strict', package=True)
            utf8 = encode_epub_markup_as_utf8(decoded)
        except (EpubMarkupRefusal, LookupError, UnicodeError, ValueError):
            return raw
        utf8_tags = []
        utf8_parser = expat.ParserCreate()
        utf8_parser.StartElementHandler = lambda name, _: utf8_tags.append(name)
        try:
            utf8_parser.Parse(utf8, True)
        except (expat.ExpatError, LookupError, ValueError):
            pass
        if utf8_tags:
            return raw
        repaired = _drop_repeated_root_xmlns(utf8, error_index=utf8_parser.ErrorByteIndex)
        return repaired if repaired != utf8 else raw
    return _drop_repeated_root_xmlns(raw, error_index=parser.ErrorByteIndex)


def get_epub_package(archive, *, max_xml_bytes=None, require_unique=False, include_details=False,
                     require_safe_names=False, allow_source_faults=True):
    """Read an EPUB package without extracting archive members.

    Text extraction keeps its existing first-rootfile behavior while bounding
    package XML reads to :data:`MAX_PACKAGE_XML_BYTES` by default and refusing
    encrypted, unsupported-compression, symlink, or non-regular entries.
    Publication review can additionally tighten ``max_xml_bytes`` and require
    an unambiguous, confined package. Neither mode follows external references.

    ``allow_source_faults`` repairs the known faults of source books. It returns
    each plain space in a safe local manifest link as ``%20`` (#4651). A finished
    export must be well-formed and hold the escape itself (#4681).
    """
    if max_xml_bytes is None:
        max_xml_bytes = MAX_PACKAGE_XML_BYTES
    if type(max_xml_bytes) is not int or max_xml_bytes < 1:
        raise ValueError('EPUB XML limit must be a positive integer')

    def read_member(name):
        if not isinstance(name, str) or not name:
            raise ValueError('Invalid EPUB package member')
        if not is_safe_epub_member_name(name, strict=require_unique or require_safe_names):
            raise ValueError('Unsafe EPUB package member')
        return _read_bounded_zip_member(
            archive, name, max_xml_bytes, require_unique=require_unique,
            unsafe_prefix='Unsafe EPUB package member',
            invalid_prefix='Invalid EPUB package member',
            size_error='EPUB package XML exceeds the review limit',
            changed_error='EPUB package XML exceeds the review limit or changed')

    # bounded member read (size-capped, review mode). Read outside the handler:
    # a missing container.xml raises KeyError from getinfo, which is also a
    # LookupError and must not be reported as a broken declaration.
    container_xml = read_member('META-INF/container.xml')
    try:
        container = parse_epub_xml(container_xml, 'META-INF/container.xml', package=True)
    except EpubXmlEncodingError as error:
        if str(error) == _MISPLACED_DECLARATION:
            raise ValueError(
                f'Invalid EPUB: container.xml: {_MISPLACED_DECLARATION}') from error
        # An unprocessable encoding declaration is a malformed package (#2375).
        raise ValueError(
            'Invalid EPUB: container.xml declares an unknown encoding') from error
    ns = {'c': 'urn:oasis:names:tc:opendocument:xmlns:container'}
    rootfiles = container.findall('.//c:rootfile', ns)
    if not rootfiles:
        raise ValueError('Invalid EPUB: no rootfile found in container.xml')
    if require_unique and len(rootfiles) != 1:
        raise ValueError('EPUB has ambiguous publication packages')
    opf_path = rootfiles[0].get('full-path')
    opf_xml = read_member(opf_path)
    repairs = {'narrow_refines_repair_applied': False}
    try:
        try:
            package = parse_epub_xml(opf_xml, opf_path, package=True)
        except ET.ParseError:
            if not allow_source_faults:
                raise
            # Preserve the narrow repair used for two verified Sigil-generated
            # books; unrelated malformed XML must still fail.
            without_sigil = repair_sigil_opf_identifier(opf_xml)
            repaired = get_opf_without_repeated_xmlns(without_sigil)
            if repaired == opf_xml:
                raise
            # bounded member read (size-capped, review mode).
            package = parse_epub_xml(repaired, opf_path, package=True)
            repairs['narrow_refines_repair_applied'] = without_sigil != opf_xml
            if repaired != without_sigil:
                repairs['repeated_xmlns_repair_applied'] = True
    except EpubXmlEncodingError as error:
        if str(error) == _MISPLACED_DECLARATION:
            raise ValueError(
                f'Invalid EPUB: package document: {_MISPLACED_DECLARATION}') from error
        raise ValueError(
            'Invalid EPUB: package document declares an unknown encoding') from error
    if allow_source_faults:
        opf_ns = package.tag.split('}')[0] + '}' if '}' in package.tag else ''
        for item in package.findall(f'{opf_ns}manifest/{opf_ns}item'):
            href = item.get('href') or ''
            # Export has its own check for a link with both brackets (#4613).
            if ' ' in href and not ('[' in href and ']' in href):
                try:
                    item.set('href', get_epub_local_uri(href, 'manifest href'))
                except ValueError:
                    pass  # Import may still read it. Export refuses it.
    if include_details:
        return opf_path, package, {'rootfile_count': len(rootfiles),
                                   'selected_rootfile_index': 0, **repairs}
    return opf_path, package


NCX_MEDIA_TYPE = 'application/x-dtbncx+xml'


def get_normalized_media_type(media_type):
    """Return a manifest media type without parameters, lowercased.

    RFC 6838 section 4.2 makes a media type's type/subtype case-insensitive;
    parameters after ``;`` are not part of it. One normalization for every
    media-type decision here and in read-aloud (Rule 15).
    """
    return (media_type or '').split(';', 1)[0].strip().lower()


def is_ncx_document(media_type):
    """Return whether a manifest ``media-type`` value names the EPUB 2 NCX.

    The type/subtype is compared through :func:`get_normalized_media_type`, so
    case and parameters are ignored. One rule for text extraction and
    read-aloud (Rule 15).
    """
    return get_normalized_media_type(media_type) == NCX_MEDIA_TYPE


def is_navigation_document(properties):
    """Return whether a manifest ``properties`` value names the EPUB nav doc.

    EPUB 3.3 section 5.3.5 describes ``properties`` as a space-separated list.
    This app recognises only the spec's lowercase ``nav`` term, matched as a
    whole token: ``navx`` or ``scripted nav-like`` is not the navigation
    document, and ``NAV`` is not ``nav``. Tokens are split on XML whitespace
    (space, tab, CR, LF). Tolerant readers can also supply form feed from an
    invalid XML character reference. NBSP does not separate tokens.
    One rule for extraction and read-aloud (Rule 15).
    """
    return 'nav' in split_xml_tokens(properties)


def get_spine_itemrefs(package, namespace):
    """Only direct item references in the package spine set reading order."""
    spine = package.find(namespace + 'spine')
    return spine.findall(namespace + 'itemref') if spine is not None else []


def is_linear_spine_item(itemref):
    """Return whether an OPF spine ``itemref`` is in the primary reading order.

    EPUB 3 defines ``linear`` on a spine ``itemref``: it defaults to ``yes``,
    and only the exact value ``no`` takes the document out of the primary
    reading order. A missing attribute, an explicit ``yes`` and any other
    (invalid) value are all read as linear, the interpretation ``load_epub`` and
    read-aloud already used. One rule for text extraction and read-aloud
    (Rule 15), so a non-linear document is never narrated by one path and
    skipped by the other.
    """
    return is_linear_spine_value(itemref.get('linear'))


def is_html_document(media_type):
    """Return whether a manifest ``media-type`` value names an (X)HTML document.

    The one classification text extraction uses to decide whether a spine item
    can carry story text and whether an item can be the EPUB 3 navigation
    document. RFC 6838 section 4.2 makes a media type's type/subtype
    case-insensitive; parameters after ``;`` are not part of it. The value is
    therefore matched after dropping parameters, stripping surrounding
    whitespace and lowercasing, exactly like :func:`is_ncx_document`. Matching
    the ``html`` subtype fragment keeps both ``text/html`` and
    ``application/xhtml+xml`` (Rule 15).
    """
    return 'html' in get_normalized_media_type(media_type)


class EpubResourceError(ValueError):
    """An EPUB archive resource cannot be resolved cleanly."""


class EpubAmbiguousResourceError(EpubResourceError):
    """Two or more archive members match an EPUB resource path."""

    def __init__(self, message, *, href=None, candidates=(), spine_index=None):
        super().__init__(message)
        self.href = href
        self.candidates = tuple(candidates)
        self.spine_index = spine_index


class EpubMissingSpineResourceError(EpubResourceError):
    """A spine entry references a missing manifest item or absent archive file."""

    def __init__(self, message, *, spine_index=None, item_id=None, resource=None):
        super().__init__(message)
        self.spine_index = spine_index
        self.item_id = item_id
        self.resource = resource


def _ambiguous_resource_error(href, candidates, *, spine_index=None, context=None,
                              shared_with=()):
    formatted = ', '.join(repr(candidate) for candidate in candidates)
    if context:
        subject = context
    elif spine_index is not None:
        subject = f'resource at spine index {spine_index}'
    else:
        subject = 'resource'
    if shared_with:
        # Name every declared path that folds onto this member, so the wording
        # reads correctly for two items ("'A' and 'B' both match") and for
        # three or more ("'A', 'B' and 'C' all match").
        names = [repr(href)] + [repr(other) for other in shared_with]
        listed = ', '.join(names[:-1]) + f' and {names[-1]}'
        message = (f'Ambiguous EPUB {subject}: {listed} '
                   f'{"both" if len(names) == 2 else "all"} match [{formatted}]')
    else:
        message = f'Ambiguous EPUB {subject}: {href!r} matches [{formatted}]'
    return EpubAmbiguousResourceError(
        message, href=href, candidates=candidates, spine_index=spine_index)


def get_epub_resource_key(name):
    """Return the shared comparison key for an EPUB archive path.

    User-visible archive names are compared as
    ``unicodedata.normalize("NFC", name).casefold()``, the convention
    ``script_preflight``, ``speaker_identity`` and ``recall_core`` already use.
    NFC first means an NFD member (common in archives made on macOS) matches
    the NFC href the package document usually carries. One shared function
    keeps the spine, navigation and read-aloud maps from drifting (Rule 15).

    ``str.casefold`` is deliberately broader than "lowercase": it also folds
    ``ß`` to ``ss`` and compatibility ligatures such as ``ﬁ`` to ``fi``. Those
    are different names rather than case variants. Two or more candidates still
    refuse, and a candidate that another manifest item declares exactly is
    never used (see :class:`EpubResourceResolver`), so a different item's file
    is never read as a recovery. A single fold-only candidate that no other item
    declares is used and recorded as a recovery. A dotted capital I
    (``'İ'.casefold()`` is ``i`` followed by U+0307) does not match a plain
    ``i``, so such a member stays unresolved and is refused.
    """
    if not isinstance(name, str):
        return name
    return unicodedata.normalize('NFC', name).casefold()


def get_spine_index_by_key(spine_paths):
    """Map each spine resource path to its first spine index, by shared key.

    One helper used by text extraction and read-aloud (Rule 15). ``None``
    entries (a spine idref whose manifest item is unavailable) are skipped;
    the first occurrence wins, matching the diagnostic use of the map.
    """
    index = {}
    for position, path in enumerate(spine_paths):
        if path:
            index.setdefault(get_epub_resource_key(path), position)
    return index


def get_declared_manifest_paths(manifest):
    """Return the archive paths every manifest item declares, in item order.

    The one derivation of ``declared_paths`` for :class:`EpubResourceResolver`
    (Rule 15). Text extraction stores the declared path in ``path``; read-aloud
    stores the resolved member in ``path`` and the declared path in
    ``declared_path``. Both shapes name the same set, so a resolver built by
    any reader bans the same cross-item recoveries.
    """
    return [item.get('declared_path') or item['path']
            for item in manifest.values()]


class EpubResourceResolver:
    """Resolve EPUB archive paths with one shared exact-then-key rule.

    Shared by text extraction (spine, EPUB 3 nav, EPUB 2 NCX) and read-aloud
    (Rule 15). Order:
    1. Exact archive member path.
    2. Name match on the FULL archive path using
       :func:`get_epub_resource_key` (NFC then casefold; never filename-only: a
       file stored in a different folder stays missing).

    ``declared_paths`` are the archive paths named by the package manifest.
    ``package_path`` is the OPF member named by ``META-INF/container.xml``. Both
    bound case recovery so a missing item cannot be read from a file that
    belongs to the container rather than to the spine:

    * A missing manifest item cannot borrow another item's declared path.
      A text spine item refuses (#2324) and a missing navigation document
      follows its advisory rule. Links may point at declared files, but only
      a spine target can receive a recovered spoken title.
    * The OCF's reserved members are never recovery candidates, unconditionally:
      ``mimetype``, every member under ``META-INF/``, and the package document.
      The resolver reserves the package path from META-INF/container.xml.
      Without that path it excludes every .opf member from recovery. An
      exact reference to one of them still resolves as an exact member,
      exactly as before.
    * When two or more distinct declared paths are absent from the archive and
      fold onto the same undeclared member, that member is shared and resolving
      any of those paths refuses as ambiguous.

    Exactly one usable candidate at step 2 selects that member
    (``recovered=True``). Two or more candidates at step 2 refuse with
    :class:`EpubAmbiguousResourceError`. Identical duplicate member names are
    not an ambiguity: the caller keeps zipfile's own choice (the last copy), and
    :attr:`duplicate_members` names them for the extraction report. Zero
    candidates returns ``(None, False)``.
    """

    def __init__(self, archive_names, declared_paths=(), package_path=None):
        self.package_path = package_path
        self._exact_counts = {}
        archive_names = list(archive_names)
        reserved = {get_epub_resource_key('mimetype')}
        for name in archive_names:
            key = get_epub_resource_key(name)
            if (key.startswith(get_epub_resource_key('META-INF/'))
                    or (not package_path and key.endswith('.opf'))):
                reserved.add(key)
        if isinstance(package_path, str) and package_path:
            reserved.add(get_epub_resource_key(package_path))
        self._reserved_keys = frozenset(reserved)
        by_key = {}
        for name in archive_names:
            self._exact_counts[name] = self._exact_counts.get(name, 0) + 1
            key = get_epub_resource_key(name)
            if key not in self._reserved_keys:
                by_key.setdefault(key, set()).add(name)
        self._by_key = {
            key: tuple(sorted(names)) for key, names in by_key.items()
        }
        self._declared_paths = frozenset(
            path for path in declared_paths if isinstance(path, str) and path)
        # Even a third spelling of a missing manifest path must not
        # borrow another item's declared file for a navigation label.
        self._missing_declared_keys = set()
        claims = {}
        for path in self._declared_paths:
            if self._exact_counts.get(path, 0) >= 1:
                continue
            key = get_epub_resource_key(path)
            self._missing_declared_keys.add(key)
            if len(self._by_key.get(key, ())) == 1:
                claims.setdefault(key, set()).add(path)
        self._shared_recovery_paths = {
            key: frozenset(paths) for key, paths in claims.items()
            if len(paths) > 1
        }

    @property
    def duplicate_members(self):
        """Return ``(name, count)`` for archive names stored more than once."""
        return tuple(sorted(
            (name, count) for name, count in self._exact_counts.items()
            if count > 1))

    def has_missing_declaration(self, path):
        return get_epub_resource_key(path) in self._missing_declared_keys

    def resolve_navigation_target(self, path, *, spine_index=None, for_title=False):
        """A link may point at a declared file without claiming it as a manifest item."""
        allow_declared = not self.has_missing_declaration(path) and (not for_title or spine_index is not None)
        return self.resolve(path, spine_index=spine_index, context='navigation target',
                            allow_declared=allow_declared)

    def resolve(self, path, *, spine_index=None, context=None, allow_declared=False):
        """Return ``(member_name, recovered)``, or ``(None, False)`` if absent.

        ``spine_index`` names the real spine context in a refusal. ``context``
        names a non-spine context (for example ``'navigation target'``) and
        takes precedence in the message while the spine index stays on the
        exception for callers; the default message says "resource". Duplicate
        member names resolve to the exact name without refusing.
        """
        if not isinstance(path, str) or not path:
            return None, False
        if self._exact_counts.get(path, 0) >= 1:
            return path, False
        candidates = self._by_key.get(get_epub_resource_key(path), ())
        if len(candidates) == 1:
            candidate = candidates[0]
            if candidate in self._declared_paths and not allow_declared:
                # Another manifest item's exact file: not a case variant of the
                # missing declared path. Treat the declared file as missing.
                return None, False
            shared = self._shared_recovery_paths.get(get_epub_resource_key(path))
            if shared:
                others = tuple(sorted(other for other in shared if other != path))
                raise _ambiguous_resource_error(
                    path, candidates, spine_index=spine_index, context=context,
                    shared_with=others)
            return candidate, True
        if len(candidates) > 1:
            raise _ambiguous_resource_error(
                path, candidates, spine_index=spine_index, context=context)
        return None, False


def _resolve_epub_href(base_path, href, *, epub3_navigation=False):
    """Resolve an internal EPUB href to a ZIP path and optional fragment."""
    if epub3_navigation:
        try:
            parsed = split_epub_navigation_href(href, allow_query=True)
        except ValueError:
            # Navigation is advisory. The caller reports an unsupported target.
            return None, None
    else:
        parsed = split_epub_href(href)
    if parsed is None or parsed.scheme or parsed.netloc or (not parsed.path and not parsed.fragment):
        return None, None
    decoded_path = unquote(parsed.path)
    if not decoded_path:
        path = base_path
    elif decoded_path.startswith('/'):
        path = posixpath.normpath(decoded_path.lstrip('/'))
    else:
        path = posixpath.normpath(posixpath.join(
            posixpath.dirname(base_path), decoded_path))
    if epub3_navigation and (path == '..' or path.startswith('../')):
        return None, None
    fragment = parsed.fragment if epub3_navigation else unquote(parsed.fragment)
    return path, fragment or None


def is_remote_epub_resource(href, media_type):
    """Say whether a manifest item can stay on the web, so that no reader opens it (#4621).

    EPUB 3 lets audio, video, fonts and data for scripts stay there, but not
    the scripts of the book.
    """
    parsed = split_epub_href(href)
    return (parsed is not None and parsed.scheme in ('http', 'https') and bool(parsed.netloc)
            and not get_normalized_media_type(media_type).endswith(('javascript', 'ecmascript')))


def get_epub_manifest(opf_path, items):
    """Index local resources and keep all declared IDs for missing-href diagnostics."""
    manifest = {}
    ids = set()
    for item in items:
        item_id, href = item.get('id'), item.get('href')
        if not item_id:
            continue
        ids.add(item_id)
        if href:
            path, _ = _resolve_epub_href(opf_path, href)
            if path:
                manifest[item_id] = {
                    'path': path, 'media_type': item.get('media-type', ''),
                    'properties': item.get('properties', '')}
                if is_navigation_document(item.get('properties')) or is_ncx_document(item.get('media-type')):
                    # Keep the spelling before normpath for omission only.
                    manifest[item_id]['literal_path'] = posixpath.join(
                        posixpath.dirname(opf_path), unquote(split_epub_href(href).path))
    return manifest, ids


def get_epub_navigation_omissions(archive, package, namespace, manifest, resolver, *,
                                  read_member=None, on_missing=None):
    """Return navigation IDs and member names to exclude from all three readers."""
    omitted = {}
    unsafe_nav = []
    safe_nav = False
    names = set(archive.namelist())
    for key, item in manifest.items():
        ncx = is_ncx_document(item['media_type'])
        if not ncx and not (is_navigation_document(item['properties']) and is_html_document(item['media_type'])):
            continue
        try:
            member, _ = resolver.resolve(item['path'], context='navigation document')
        except EpubAmbiguousResourceError:
            continue
        if member is None:
            member = item['literal_path']
            if member not in names:
                if on_missing is not None:
                    on_missing(key)
                continue
        if is_safe_epub_member_name(member):
            if not ncx:
                safe_nav = True
            continue
        omitted[key] = member
        if not ncx:
            unsafe_nav.append(member)
    if not unsafe_nav or safe_nav:
        return omitted

    remaining = {key: item for key, item in manifest.items() if key not in omitted}
    # An unresolved second declaration cannot supply a safe alternative.
    if any(is_navigation_document(item['properties']) for item in remaining.values()):
        raise UnsafeEpubMember(unsafe_nav[0])
    # An unsafe nav can be replaced only by a TOC that names a chapter.
    if get_ncx_id(remaining) is None:
        return omitted
    entries, _ = _get_epub2_toc_entries(
        archive, package, namespace, remaining, resolver=resolver, read_member=read_member)
    chapters = set()
    for ref in get_spine_itemrefs(package, namespace):
        chapter = manifest.get(ref.get('idref'))
        if (chapter and is_html_document(chapter['media_type'])
                and not is_navigation_document(chapter['properties'])):
            path, _ = resolver.resolve(chapter['path'])
            if path and is_safe_epub_member_name(path):
                chapters.add(path)
    if not any(path in chapters for path, _, _ in entries):
        # Import just the chapters. EbookLib opens even a missing NCX, and
        # removing only the selected one would silently select a different TOC.
        omitted.update((key, item['path']) for key, item in remaining.items()
                       if is_ncx_document(item['media_type']))
    return omitted


def _copy_element_shallow(element):
    copied = copy.copy(element)
    if isinstance(copied.attrib, dict):
        copied.attrib = copied.attrib.copy()
    return copied


def get_package_without_nav(package, namespace, omitted):
    """Drop omitted navigation from both the manifest and reading order.

    ``copy.deepcopy(element)`` calls itself in C for each level, and Python 3.10
    sets no limit: a 2 MiB package of nested elements ended the whole process
    (#4238). Copy only the root and the two lists that lose children.
    """
    root = _copy_element_shallow(package)
    for tag in ('manifest', 'spine'):
        part = root.find(namespace + tag)
        if part is not None:
            root[list(root).index(part)] = _copy_element_shallow(part)
    manifest = root.find(namespace + 'manifest')
    for item in manifest.findall(namespace + 'item'):
        if item.get('id') in omitted:
            manifest.remove(item)
    spine = root.find(namespace + 'spine')
    for ref in get_spine_itemrefs(root, namespace):
        if ref.get('idref') in omitted:
            spine.remove(ref)
    return root


def _resolve_navigation_target_and_record_ambiguity(
        resolver, path, *, spine_index_by_key=None,
        report=None, resource=None, href=None, label=None, strict=False):
    """Resolve a navigation target and record an ambiguity row.

    Navigation is advisory: an ambiguous or absent target must not refuse a
    book whose reading order is intact. Ambiguity is recorded as a
    ``navigation_link`` row with reason ``ambiguous_navigation_target`` and the
    candidates, and the caller keeps main's unresolved entry. Only spine
    resources stop the import. An absent target is not recorded here; the
    caller's navigation-target report row explains it. Returns
    ``(resolved, recovered, ambiguous)``.
    """
    try:
        resolved, recovered = resolver.resolve_navigation_target(
            path, for_title=spine_index_by_key is not None,
            spine_index=(spine_index_by_key or {}).get(get_epub_resource_key(path)))
    except EpubAmbiguousResourceError as error:
        if strict:
            raise
        if report is not None:
            report.apply_row(
                'navigation_link', resource=resource, href=href, label=label,
                reason='ambiguous_navigation_target',
                candidates=list(error.candidates),
                spine_index=(spine_index_by_key or {}).get(get_epub_resource_key(path)))
        return None, False, True
    return resolved, recovered, False


_TOC_QUOTES_RE = re.compile(r"[‘’“”\"'`]")
_TOC_DASHES_RE = re.compile(r"[‐-―−-]")
# Keep the same fuzzy heading threshold for decoding and duplicate suppression.
_TITLE_PRESENT_RATIO = 0.75
# Bound fuzzy heading comparisons on adversarial dual-valid navigation files.
# Short dual-valid TOCs compare a handful of short headings and stay far below
# these limits; pathological inputs fall back to None without a biased score.
_MAX_FUZZY_HEADING_CHECKS = 65_536
_MAX_FUZZY_HEADING_CHECK_WORK = 1_000_000
_MAX_FUZZY_HEADING_COMPARISONS = 256
_MAX_FUZZY_HEADING_WORK = 500_000


def _can_improve_fuzzy_heading(label_entry, target_entry, current_best):
    """Return whether SequenceMatcher can clear the threshold and beat current_best."""
    _, la, label_counts, label_chars = label_entry
    _, lb, target_counts, target_chars = target_entry
    total = la + lb
    len_upper = 2.0 * (la if la < lb else lb) / total
    if len_upper < _TITLE_PRESENT_RATIO or (
            current_best >= _TITLE_PRESENT_RATIO and len_upper <= current_best):
        return False
    if label_chars.isdisjoint(target_chars):
        return False
    if len(label_counts) <= len(target_counts):
        small, large = label_counts, target_counts
    else:
        small, large = target_counts, label_counts
    overlap = 0
    for char, count in small.items():
        other = large.get(char)
        if other:
            overlap += count if count < other else other
    bag_upper = 2.0 * overlap / total
    return not (bag_upper < _TITLE_PRESENT_RATIO or (
        current_best >= _TITLE_PRESENT_RATIO and bag_upper <= current_best))


def _normalize_toc_label(value):
    """Fold quote, dash and spacing differences between the TOC and its target."""
    folded = unicodedata.normalize("NFKC", value)
    folded = _TOC_QUOTES_RE.sub("", folded)
    folded = _TOC_DASHES_RE.sub("-", folded)
    return " ".join(folded.split()).casefold()


class EpubNavigationEvidence:
    """Read only spine evidence, and only for a short dual-valid navigation file."""

    def __init__(self, read_member, resolver, manifest, spine, on_warning=None):
        self.on_warning = on_warning
        self.read_member = read_member
        self.resolver = resolver
        self.manifest = manifest
        self.spine = spine

    @cached_property
    def chapters(self):
        spine = self.spine
        if spine is None and self.resolver.package_path:
            # Standalone get_ncx_points has a manifest but no parsed spine.
            try:
                package = parse_epub_xml(self.read_member(self.resolver.package_path), package=True)
                spine = package.find('{*}spine')
            except (ValueError, KeyError, ET.ParseError):
                return set()
        paths = set()
        if spine is None:
            return paths
        for ref in spine.findall('{*}itemref'):
            item = self.manifest.get(ref.get('idref'))
            if (not item or not is_html_document(item.get('media_type', ''))
                    or is_navigation_document(item.get('properties'))):
                continue
            try:
                path, _ = self.resolver.resolve(item['path'])
            except EpubAmbiguousResourceError:
                continue
            if path and is_safe_epub_member_name(path):
                paths.add(path)
        return paths

    def get_heading_choice(self, resource, pairs):
        targets = {}
        seen_targets = {}
        resolved_cache = {}
        for utf8, declared in pairs:
            for choice, (label, href, nav) in (('utf-8', utf8), ('declared', declared)):
                cache_key = (href or '', bool(nav))
                if cache_key not in resolved_cache:
                    path, fragment = _resolve_epub_href(resource, href or '', epub3_navigation=nav)
                    if not path:
                        resolved_cache[cache_key] = None
                    else:
                        try:
                            path, _ = self.resolver.resolve(path)
                        except EpubAmbiguousResourceError:
                            path = None
                        if not path or path not in self.chapters:
                            resolved_cache[cache_key] = None
                        elif nav and fragment:
                            fragment = get_decoded_epub_fragment(fragment)
                            resolved_cache[cache_key] = None if fragment is None else (path, fragment)
                        else:
                            resolved_cache[cache_key] = (path, fragment)
                resolved = resolved_cache[cache_key]
                if resolved is None:
                    continue
                path, fragment = resolved
                candidate = (choice, _normalize_toc_label(label), fragment)
                path_seen = seen_targets.setdefault(path, set())
                if candidate not in path_seen:
                    path_seen.add(candidate)
                    targets.setdefault(path, []).append(candidate)

        exact = set()
        fuzzy_chapters = []
        for path, candidates in targets.items():
            try:
                text = decode_epub_markup(self.read_member(path), resource=path, errors='strict')
                visible = cut_xml_subtrees(text, skip_tags=('script', 'style')).visible
                # The archive reader bounds this spine member before the XML walk.
                root = parse_epub_tree(visible, path)
            except (KeyError, ValueError, ET.ParseError, expat.ExpatError, RecursionError):
                continue  # The chapter reader owns any refusal.
            headings = set()
            fragments = {fragment for _, _, fragment in candidates if fragment}
            # A link can target the element around a whole chapter, so its
            # layout can be deep. itertext() below reads it without recursion.
            if not is_epub_navigation_text_bounded(
                    root, limit_depth=False, label_scope=lambda node, tag, fragments=fragments: (
                        int(tag in EPUB_HEADING_TAGS)
                        + int(tag != 'title' and node.get('id') in fragments))):
                return None
            anchors = {}
            for node in root.iter():
                tag = node.tag.rpartition('}')[2]
                if tag == 'title':
                    continue  # Chapters often repeat the book title in their metadata.
                if tag in EPUB_HEADING_TAGS:
                    headings.add(_normalize_toc_label(''.join(node.itertext())))
                if node.get('id') in fragments:
                    anchors[node.get('id')] = _normalize_toc_label(''.join(node.itertext()))
            body = root.find('.//{*}body')
            if body is not None:
                # Join inline markup within the first paragraph. Its first
                # text node alone may be just the first character of a title.
                first = body.text or ''
                if not first.strip():
                    for child in body:
                        first = ''.join(child.itertext()) or child.tail or ''
                        if first.strip():
                            break
                if first.strip():
                    headings.add(_normalize_toc_label(first.strip().splitlines()[0]))
            chapter_fuzzy = []
            for choice, label, fragment in candidates:
                # Normalization can leave only the shared chapter number.
                # GBK 聽聽 reads as two nonbreaking spaces in UTF-8.
                if label.isascii():
                    continue
                if label in headings or label == anchors.get(fragment):
                    exact.add(choice)
                    if len(exact) == 2:
                        return None
                elif not exact and len(label) <= 500:
                    chapter_fuzzy.append((choice, label, fragment))
            if exact:
                fuzzy_chapters.clear()
            elif chapter_fuzzy:
                fuzzy_chapters.append((headings, anchors, chapter_fuzzy))
        if exact:
            return next(iter(exact)) if len(exact) == 1 else None
        if not fuzzy_chapters:
            return None

        best = {'utf-8': 0.0, 'declared': 0.0}
        checks = 0
        check_work = 0
        comparisons = 0
        work = 0
        for headings, anchors, chapter_fuzzy in fuzzy_chapters:
            heading_texts = set()
            for heading in headings:
                if len(heading) <= 500:
                    heading_text = ''.join(c for c in heading if not c.isascii())
                    if heading_text:
                        heading_texts.add(heading_text)
            anchor_texts = {}
            for fragment, anchor in anchors.items():
                if len(anchor) <= 500:
                    anchor_text = ''.join(c for c in anchor if not c.isascii())
                    if anchor_text:
                        anchor_texts[fragment] = anchor_text
            if not heading_texts and not anchor_texts:
                continue

            heading_entries = sorted(
                ((h, len(h), Counter(h), frozenset(h)) for h in heading_texts),
                key=lambda item: (item[1], item[0]),
            )
            heading_lengths = [item[1] for item in heading_entries]
            anchor_entry_cache = {}
            label_entry_cache = {}
            seen_heading_labels = set()
            seen_anchor_pairs = set()

            for choice, label, fragment in chapter_fuzzy:
                if best[choice] >= 1.0:
                    continue
                label_entry = label_entry_cache.get(label)
                if label_entry is None:
                    # Counting the shared ASCII favours the shorter decoding.
                    label_text = ''.join(c for c in label if not c.isascii())
                    label_entry = (
                        label_text, len(label_text), Counter(label_text), frozenset(label_text))
                    label_entry_cache[label] = label_entry
                label_text, la, _, _ = label_entry

                heading_key = (choice, label_text)
                if heading_entries and heading_key not in seen_heading_labels:
                    seen_heading_labels.add(heading_key)
                    if label_text in heading_texts:
                        best[choice] = 1.0
                        if best['utf-8'] >= 1.0 and best['declared'] >= 1.0:
                            return None
                        continue
                    threshold = (best[choice] if best[choice] > _TITLE_PRESENT_RATIO
                                 else _TITLE_PRESENT_RATIO)
                    if threshold <= 0.0:
                        start_idx, end_idx = 0, len(heading_entries)
                    elif threshold >= 1.0:
                        start_idx = bisect.bisect_left(heading_lengths, la)
                        end_idx = bisect.bisect_right(heading_lengths, la)
                    else:
                        factor = threshold / (2.0 - threshold)
                        lo_len = max(1, int(la * factor) - 1)
                        hi_len = int(la / factor) + 1
                        start_idx = bisect.bisect_left(heading_lengths, lo_len)
                        end_idx = bisect.bisect_right(heading_lengths, hi_len)
                    for idx in range(start_idx, end_idx):
                        target_entry = heading_entries[idx]
                        checks += 1
                        check_work += min(len(label_entry[2]), len(target_entry[2]))
                        if (checks > _MAX_FUZZY_HEADING_CHECKS
                                or check_work > _MAX_FUZZY_HEADING_CHECK_WORK):
                            return None
                        if not _can_improve_fuzzy_heading(label_entry, target_entry, best[choice]):
                            continue
                        comparisons += 1
                        work += la * target_entry[1]
                        if (comparisons > _MAX_FUZZY_HEADING_COMPARISONS
                                or work > _MAX_FUZZY_HEADING_WORK):
                            return None
                        ratio = difflib.SequenceMatcher(None, label_text, target_entry[0]).ratio()
                        if ratio >= _TITLE_PRESENT_RATIO and ratio > best[choice]:
                            best[choice] = ratio
                            if best[choice] >= 1.0:
                                break
                    if best['utf-8'] >= 1.0 and best['declared'] >= 1.0:
                        return None

                if best[choice] < 1.0 and fragment in anchor_texts:
                    anchor_text = anchor_texts[fragment]
                    if anchor_text not in heading_texts:
                        anchor_key = (choice, label_text, anchor_text)
                        if anchor_key not in seen_anchor_pairs:
                            seen_anchor_pairs.add(anchor_key)
                            if label_text == anchor_text:
                                best[choice] = 1.0
                                if best['utf-8'] >= 1.0 and best['declared'] >= 1.0:
                                    return None
                            else:
                                anchor_entry = anchor_entry_cache.get(anchor_text)
                                if anchor_entry is None:
                                    anchor_entry = (
                                        anchor_text, len(anchor_text),
                                        Counter(anchor_text), frozenset(anchor_text))
                                    anchor_entry_cache[anchor_text] = anchor_entry
                                checks += 1
                                check_work += min(len(label_entry[2]), len(anchor_entry[2]))
                                if (checks > _MAX_FUZZY_HEADING_CHECKS
                                        or check_work > _MAX_FUZZY_HEADING_CHECK_WORK):
                                    return None
                                if _can_improve_fuzzy_heading(
                                        label_entry, anchor_entry, best[choice]):
                                    comparisons += 1
                                    work += la * anchor_entry[1]
                                    if (comparisons > _MAX_FUZZY_HEADING_COMPARISONS
                                            or work > _MAX_FUZZY_HEADING_WORK):
                                        return None
                                    ratio = difflib.SequenceMatcher(
                                        None, label_text, anchor_text).ratio()
                                    if ratio >= _TITLE_PRESENT_RATIO and ratio > best[choice]:
                                        best[choice] = ratio
        if best['utf-8'] > best['declared']:
            return 'utf-8'
        if best['declared'] > best['utf-8']:
            return 'declared'
        return None

    @cached_property
    def package_choice(self):
        """ASCII is neutral. Require positive chapter evidence and agreement."""
        choices = set()
        for path in [*self.chapters, self.resolver.package_path]:
            if path == self.resolver.package_path and (not choices or not path):
                return None
            try:
                raw = self.read_member(path)
                if raw.isascii():
                    continue
                name = get_epub_declared_encoding(raw)[0] or 'utf-8'
                codec = codecs.lookup(get_epub_xml_parser_encoding(raw) or name).name
                if codec in ('utf-8', 'utf-8-sig'):
                    if raw.decode('utf-8-sig').isascii():
                        continue
                    choices.add('utf-8')
                elif codec in ('gbk', 'gb18030'):
                    raw.decode(codec)
                    try:
                        raw.decode('utf-8')
                    except UnicodeDecodeError:
                        choices.add('declared')
                    else:
                        return None
                else:
                    return None
            except (LookupError, ValueError):
                return None
        return next(iter(choices)) if len(choices) == 1 else None


def _prepare_navigation_import(raw, member, report, evidence=None):
    prepared, warnings = get_epub_navigation_import_bytes(raw, member, evidence=evidence)
    if evidence and evidence.on_warning:
        for warning in warnings:
            if warning['reason'] == 'ambiguous_navigation_encoding':
                evidence.on_warning(warning)
    if report is not None:
        if prepared is not None and prepared != raw and not warnings and get_epub_utf8_recovery(raw) is not None:
            report.apply_row('encoding_warning', resource=member, reason='recovered_utf8', count=1)
        for warning in warnings:
            report.apply_row('encoding_warning', count=1, **warning)
    return prepared


def _get_aria_hidden_elements(root):
    """Find inherited ARIA exclusions without changing the retained TOC."""
    hidden = set()
    for node in root.iter():
        # Only aria-hidden applies here. A visually hidden TOC still
        # supplies chapter names, even with the HTML hidden attribute.
        if node in hidden or is_aria_hidden(node.attrib):
            hidden.add(node)
            hidden.update(node)
    return hidden


def _get_spoken_link_label(link, hidden):
    """Preserve text after a hidden child, including inside a nested span."""
    pieces = []
    pending = [link]
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            pieces.append(node)
        elif node not in hidden:
            if node.text:
                pieces.append(node.text)
            for child in reversed(node):
                if child.tail:
                    pending.append(child.tail)
                pending.append(child)
    return ' '.join(''.join(pieces).split())


def _get_epub3_toc_entries(zf, manifest, *, resolver=None, report=None,
                           spine_index_by_key=None, read_member=None, validate_link=None, on_toc=None, on_link=None,
                           evidence=None):
    """Return None for no selected TOC, or its usable title locations (possibly empty)."""
    if resolver is None:
        resolver = EpubResourceResolver(
            zf.namelist(),
            declared_paths=get_declared_manifest_paths(manifest))
    reader = read_member or _get_default_epub_member_reader(zf)
    decisions = []
    nav_items = [item for item in manifest.values()
                 if is_navigation_document(item['properties'])]
    for nav_item in nav_items:
        declared_nav = nav_item['path']
        try:
            nav_member, nav_recovered = resolver.resolve(
                declared_nav, context='navigation document')
        except EpubAmbiguousResourceError:
            # An ambiguous navigation document is advisory: record it and let
            # extraction continue (the NCX or body text may still be usable).
            decisions.append((declared_nav, 'missing_or_malformed_navigation'))
            continue
        if nav_member is None:
            decisions.append((declared_nav, 'missing_or_malformed_navigation'))
            continue
        if nav_recovered and report is not None:
            report.apply_resource_recovery(
                context='navigation_document', href=declared_nav, member=nav_member)
        try:
            # The retained reader supplies a bounded read callback; direct
            # callers fall back to the module's bounded, checked reader.
            validate_retained_member_name(nav_member)
            raw = reader(nav_member)
            raw = _prepare_navigation_import(raw, nav_member, report, evidence)
            if raw is None:
                decisions.append((nav_member, 'missing_or_malformed_navigation'))
                continue
            # The nav is XHTML, so a valid Shift_JIS or other multi-byte
            # declaration takes the chapter parser's shared decode (#2451).
            # Strict: an undecodable byte is malformed navigation, never a
            # replacement character in a chapter label.
            root = parse_epub_xhtml_chapter(raw, nav_member, errors='strict')
        except (EpubMarkupRefusal, KeyError, ET.ParseError,
                EpubXmlEncodingError):
            # Navigation is advisory, in the spine or out of it (#2461's rule;
            # review gate 2 MEDIUM-1). Every narrator skips a navigation
            # document, so a nav member the shared decode refuses (a NUL,
            # truncated BOM-less UTF-16 or UTF-32), or one whose encoding
            # declaration is unprocessable (#2370), loses only the table of
            # contents, exactly as origin/main lost it for the malformed
            # documents it could not parse.
            decisions.append((nav_member, 'missing_or_malformed_navigation'))
            continue
        nav = get_toc_navigation(root)
        if nav is not None:
            # Only the selected contents subtree supplies link labels.
            if not is_epub_navigation_text_bounded(nav):
                decisions.append((nav_member, 'missing_or_malformed_navigation'))
                continue
            if on_toc is not None:
                on_toc(nav)
            entries = []
            selected = False
            hidden = _get_aria_hidden_elements(root)
            for link in nav.iter():
                if link.tag.rsplit('}', 1)[-1] != 'a':
                    continue
                original = ' '.join(''.join(link.itertext()).split())
                label = _get_spoken_link_label(link, hidden) if hidden else original
                href = link.get('href')
                if on_link and href:
                    on_link(nav_member, href)
                if validate_link and original and href:
                    validate_link(nav_member, href)
                path, fragment = _resolve_epub_href(
                    nav_member, href or '', epub3_navigation=True)
                if original and path:
                    # Select the same TOC as before even if every anchor is
                    # undecodable. Switching to NCX here would change the narration.
                    selected = True
                    resolved_target, target_recovered, _ = (
                        _resolve_navigation_target_and_record_ambiguity(
                            resolver, path, spine_index_by_key=spine_index_by_key,
                            report=report, resource=nav_member, href=href,
                            label=label, strict=validate_link is not None))
                    if resolved_target is not None:
                        if target_recovered and report is not None:
                            report.apply_resource_recovery(
                                context='navigation_target', href=path,
                                member=resolved_target)
                        path = resolved_target
                    if fragment is not None:
                        fragment = get_decoded_epub_fragment(fragment)
                        if fragment is None:
                            if report is not None:
                                report.apply_row('navigation_link', resource=nav_member, href=href,
                                                 label=label, reason='unsupported_target')
                            continue
                    if label:
                        entries.append((path, fragment, label))
                elif report is not None:
                    report.apply_row('navigation_link', resource=nav_member, href=href, label=label,
                                     reason='missing_href' if not href else 'empty_label' if not label else 'unsupported_target')
            if selected:
                return entries, decisions + [(nav_member, 'selected_epub3_navigation')]
            return None, decisions + [(nav_member, 'no_usable_toc_entries')]
        reason = 'no_usable_toc_entries'
        if not is_epub_navigation_text_bounded(root):
            try:
                get_epub_navigation_export_bytes(raw, nav_member)
            except EpubMarkupRefusal:
                # Export cannot keep this page. The NCX can then replace it (#4239).
                reason = 'missing_or_malformed_navigation'
        decisions.append((nav_member, reason))
    return None, decisions


def _get_epub2_toc_entries(zf, opf, opf_ns, manifest, *, resolver=None, report=None,
                           spine_index_by_key=None, read_member=None, on_link=None, evidence=None):
    if resolver is None:
        resolver = EpubResourceResolver(
            zf.namelist(),
            declared_paths=get_declared_manifest_paths(manifest))
    spine = opf.find(opf_ns + 'spine')
    ncx_item = manifest.get(get_ncx_id(manifest, spine))
    if ncx_item is None:
        return [], [(None, 'no_epub2_navigation')]
    declared_ncx = ncx_item['path']
    try:
        ncx_member, ncx_recovered = resolver.resolve(
            declared_ncx, context='navigation document')
    except EpubAmbiguousResourceError:
        return [], [(declared_ncx, 'missing_or_malformed_navigation')]
    if ncx_member is None:
        return [], [(declared_ncx, 'missing_or_malformed_navigation')]
    if ncx_recovered and report is not None:
        report.apply_resource_recovery(
            context='ncx', href=declared_ncx, member=ncx_member)
    reader = read_member or _get_default_epub_member_reader(zf)
    try:
        # Archive admitted by validate_epub_archive; direct callers still use
        # the bounded, checked fallback reader.
        validate_retained_member_name(ncx_member)
        raw = reader(ncx_member)
        raw = _prepare_navigation_import(raw, ncx_member, report, evidence)
        if raw is None:
            return [], [(ncx_member, 'missing_or_malformed_navigation')]
        root = parse_epub_xml(raw, ncx_member)
    except (EpubMarkupRefusal, KeyError, ET.ParseError, EpubXmlEncodingError):
        # Advisory navigation, exactly as for the EPUB 3 nav above: an NCX is
        # navigation in the spine or out of it, never a text chapter (review
        # gate 2 MEDIUM-1), and an unprocessable encoding declaration is
        # malformed navigation, not an import failure (#2370).
        return [], [(ncx_member, 'missing_or_malformed_navigation')]
    if not is_epub_navigation_text_bounded(root):
        return [], [(ncx_member, 'missing_or_malformed_navigation')]
    entries = []
    for nav_point in root.iter():
        if nav_point.tag.rsplit('}', 1)[-1] != 'navPoint':
            continue
        label, href = get_ncx_point_target(nav_point)
        if on_link and href and label:
            on_link(ncx_member, href, ncx=True)
        path, fragment = _resolve_epub_href(ncx_member, href or '')
        if label and path:
            resolved_target, target_recovered, ambiguous = (
                _resolve_navigation_target_and_record_ambiguity(
                    resolver, path, spine_index_by_key=spine_index_by_key,
                    report=report, resource=ncx_member, href=href, label=label))
            if ambiguous:
                # Keep main's unresolved table-of-contents entry.
                entries.append((path, fragment, label))
                continue
            if resolved_target is not None:
                if target_recovered and report is not None:
                    report.apply_resource_recovery(
                        context='navigation_target', href=path,
                        member=resolved_target)
                path = resolved_target
            entries.append((path, fragment, label))
        elif report is not None:
            report.apply_row('navigation_link', resource=ncx_member, href=href, label=label,
                             reason='missing_href' if not href else 'empty_label' if not label else 'unsupported_target')
    return entries, [(ncx_member, 'selected_epub2_navigation' if entries else 'no_usable_toc_entries')]


def get_ncx_id(manifest, spine=None):
    """Prefer the spine's NCX, then the first declared NCX."""
    toc_id = spine.get('toc') if spine is not None else None
    if toc_id and toc_id in manifest and is_ncx_document(manifest[toc_id]['media_type']):
        return toc_id
    return next((key for key, item in manifest.items()
                 if is_ncx_document(item['media_type'])), None)


def get_epub_toc_entries(archive, package, namespace, manifest, *, resolver,
                         report=None, spine_index_by_key=None, read_member=None,
                         validate_link=None, on_toc=None, on_link=None, evidence=None):
    """Select one EPUB 3 TOC across documents, then fall back to the spine NCX."""
    # Spoken-title readers supply a spine index. Alignment requests the
    # published href even for targets outside the reading order.
    reader = read_member or _get_default_epub_member_reader(archive)
    if evidence is None:
        evidence = EpubNavigationEvidence(reader, resolver, manifest,
                                          package.find(namespace + 'spine'))
    options = dict(resolver=resolver, report=report, spine_index_by_key=spine_index_by_key, evidence=evidence,
                   read_member=reader, on_link=on_link)
    entries, decisions = _get_epub3_toc_entries(
        archive, manifest, validate_link=validate_link, on_toc=on_toc, **options)
    if entries is None:
        entries, fallback = _get_epub2_toc_entries(archive, package, namespace, manifest, **options)
        decisions += [(None, 'epub3_unavailable_or_empty_try_epub2')] + fallback
    return entries, decisions
