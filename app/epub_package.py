"""Shared container/OPF/XML parsing for extraction, read-aloud and review."""
import os
from pathlib import PurePosixPath, PureWindowsPath
import re
import sys
import unicodedata
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

# ``alexandria_alignment`` lives at the repository root. Make this module
# importable on its own (app process, isolated test module, publication review)
# without requiring ``utils`` to have run first; this is the root insertion
# utils itself performs.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from alexandria_alignment import (EpubMarkupRefusal, decode_epub_markup,
                                  encode_epub_markup_as_utf8,
                                  get_epub_declared_encoding,
                                  get_epub_markup_refusal,
                                  is_epub_declaration_usable,
                                  is_unusable_epub_codec,
                                  read_epub_member_chunk,
                                  repair_sigil_opf_identifier)

# EPUB 3 calls manifest `properties` a space-separated list; XML separates the
# tokens with space, tab, CR or LF. str.split() would also split on NBSP and
# other Unicode spaces, which that grammar does not treat as separators. Form
# feed is kept for tolerance even though XML 1.0 forbids it in attribute values.
_XML_WHITESPACE = re.compile(r'[ \t\n\f\r]+')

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
    cap is refused as malformed. ``None`` means the declaration is usable or
    absent.
    """
    declared, present, unterminated = get_epub_declared_encoding(raw)
    if unterminated:
        return EpubXmlEncodingError(
            'XML declaration does not end within the read limit')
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
    refusal = get_epub_markup_refusal(raw, resource, package=package)
    if refusal is not None:
        raise refusal
    refusal = get_epub_declaration_refusal(raw)
    if refusal is not None:
        raise refusal
    try:
        # reviewed: callers bound the member read; expat is the only parser
        return ET.fromstring(raw)  # nosec B314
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
            return ET.fromstring(markup)  # nosec B314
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
            return ET.fromstring(markup)  # nosec B314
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


def split_epub_navigation_href(href, *, allow_query=False):
    """Split a local EPUB 3 TOC link and validate its original spelling.

    Text extraction historically ignores a local link's query when looking up
    its archive member. Retained read-aloud navigation rejects queries.
    """
    parsed = split_epub_href(href)
    if parsed is None or parsed.scheme or parsed.netloc or (parsed.query and not allow_query):
        return None
    # Check the original spelling before using any normalized component.
    check_epub_raw_uri(href, "nav href")
    return parsed


def get_decoded_epub_fragment(raw):
    """Decode percent-encoded UTF-8. Empty means chapter start, None is unusable."""
    try:
        return unquote(raw, errors='strict')
    except UnicodeDecodeError:
        return None


def get_epub_package(archive, *, max_xml_bytes=None, require_unique=False, include_details=False):
    """Read an EPUB package without extracting archive members.

    Text extraction keeps its existing archive-wide admission and first-rootfile
    behavior. Publication review can additionally require bounded XML and an
    unambiguous, confined package. Neither mode follows external references.
    """
    if max_xml_bytes is not None and (type(max_xml_bytes) is not int or max_xml_bytes < 1):
        raise ValueError('EPUB XML limit must be a positive integer')

    def read_member(name):
        if not isinstance(name, str) or not name:
            raise ValueError('Invalid EPUB package member')
        path = PurePosixPath(name)
        if not path.parts:
            raise ValueError('Unsafe EPUB package member')
        if require_unique:
            if ('\\' in name or '\0' in name or path.is_absolute()
                    or PureWindowsPath(name).drive or '..' in path.parts
                    or name != path.as_posix()):
                raise ValueError('Unsafe EPUB package member')
            if sum(info.filename == name for info in archive.infolist()) != 1:
                raise ValueError('EPUB package member is missing or ambiguous')
        info = archive.getinfo(name)
        if max_xml_bytes is None:
            return archive.read(info)
        if info.is_dir() or info.file_size > max_xml_bytes:
            raise ValueError('EPUB package XML exceeds the review limit')
        with archive.open(info) as source:
            raw = read_epub_member_chunk(source, info, max_xml_bytes + 1)
        if len(raw) > max_xml_bytes or len(raw) != info.file_size:
            raise ValueError('EPUB package XML exceeds the review limit or changed')
        return raw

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
    repaired_metadata = False
    try:
        package = parse_epub_xml(opf_xml, opf_path, package=True)
    except EpubXmlEncodingError as error:
        if str(error) == _MISPLACED_DECLARATION:
            raise ValueError(
                f'Invalid EPUB: package document: {_MISPLACED_DECLARATION}') from error
        raise ValueError(
            'Invalid EPUB: package document declares an unknown encoding') from error
    except ET.ParseError:
        # Preserve the narrow repair used for two verified Sigil-generated
        # books; unrelated malformed XML must still fail.
        repaired = repair_sigil_opf_identifier(opf_xml)
        if repaired == opf_xml:
            raise
        # bounded member read (size-capped, review mode).
        package = parse_epub_xml(repaired, opf_path, package=True)
        repaired_metadata = True
    if include_details:
        return opf_path, package, {'rootfile_count': len(rootfiles),
                                   'selected_rootfile_index': 0,
                                   'narrow_refines_repair_applied': repaired_metadata}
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


def split_xml_tokens(value):
    """Return the tokens of an XML token-list attribute such as ``properties``.

    Tokens are separated by XML whitespace (:data:`_XML_WHITESPACE`), never by
    NBSP or other Unicode spaces. One rule for the manifest ``properties`` and
    the nav ``epub:type`` lists (Rule 15).
    """
    return _XML_WHITESPACE.split(value or '')


def is_navigation_document(properties):
    """Return whether a manifest ``properties`` value names the EPUB nav doc.

    EPUB 3.3 section 5.3.5 describes ``properties`` as a space-separated list.
    This app recognises only the spec's lowercase ``nav`` term, matched as a
    whole token: ``navx`` or ``scripted nav-like`` is not the navigation
    document, and ``NAV`` is not ``nav``. Tokens are split on XML whitespace
    (space, tab, CR, LF); form feed is accepted too but cannot occur in an XML
    1.0 attribute value. Non-XML spaces such as NBSP do not separate tokens.
    One rule for extraction and read-aloud (Rule 15).
    """
    return 'nav' in split_xml_tokens(properties)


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
    return itemref.get('linear') != 'no'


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

    * A single recovery candidate that is itself a declared manifest path is
      never used. The declared file is treated as missing, so a text spine item
      refuses (#2324) and a navigation lookup follows its advisory rule.
    * The OCF's reserved members are never recovery candidates, unconditionally:
      ``mimetype``, every member under ``META-INF/``, and the package document.
      The package document is named by ``META-INF/container.xml``; the resolver
      holds names, not the container bytes, so it reserves every member whose
      name ends ``.opf`` as well as the ``package_path`` a caller supplies. They
      are not manifest items, so the declared-path rule above does not cover
      them; without this exclusion a missing chapter that declared
      ``CONTENT.OPF`` would narrate the OPF metadata as a chapter (#2324). An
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
        self._exact_counts = {}
        archive_names = list(archive_names)
        reserved = {get_epub_resource_key('mimetype')}
        for name in archive_names:
            key = get_epub_resource_key(name)
            if (key.startswith(get_epub_resource_key('META-INF/'))
                    or key.endswith('.opf')):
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
        # A declared path absent from the archive can claim at most one
        # undeclared member. Two such paths with the same key make that member
        # shared, so neither may read it. No declaration filter is needed here:
        # ``resolve`` returns before this check when the single candidate is a
        # declared path (or a reserved OCF member), so such a claim can never be
        # used.
        claims = {}
        for path in self._declared_paths:
            if self._exact_counts.get(path, 0) >= 1:
                continue
            candidates = self._by_key.get(get_epub_resource_key(path), ())
            if len(candidates) == 1:
                claims.setdefault(get_epub_resource_key(path), set()).add(path)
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

    def resolve(self, path, *, spine_index=None, context=None):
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
            if candidate in self._declared_paths:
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
