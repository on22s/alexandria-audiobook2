"""AA2 EPUB 3 read-aloud export (#1779) — source-preserving SMIL overlays.

Retained EPUB bytes (see scripts upload retention) drive spine order,
stable ids, titles and cover. AA2 chunk timelines drive SMIL clip times.
Every step fails closed where synchronization cannot be justified.

Normative basis (W3C EPUB 3.3): package metadata / navigation / Media
Overlays. Manifest XHTML items associate overlays with the
``media-overlay`` *attribute* naming the SMIL manifest id (never a
``properties`` token). ``media:duration`` values are SMIL clock values:
each overlay refines its SMIL id and equals the sum of its active clips
(``clipEnd - clipBegin``); the publication duration is unrefined and
equals the sum of the overlay durations. Exactly one ``dcterms:modified``
UTC timestamp is emitted. SMIL timing is ``<par>`` directly in ``<body>``
(EPUB 3.3 ``<seq>`` would require ``epub:textref``); clips are ordered
and non-overlapping. SMIL clocks are whole-millisecond (``HH:MM:SS.mmm``):
a clip that collapses to zero length or overlaps after 1 ms rounding is
refused explicitly rather than padded/shifted, since inventing 1 ms per
sub-millisecond span would drift reported durations (e.g. ten 1-frame
spans at 24 kHz span ~0.4 ms, not 10 ms). Real TTS clips are orders of
magnitude longer; a row that collapses at millisecond precision must be
repaired upstream first. EPUB 2 NCX-only sources are converted by generating a
real EPUB 3 ``nav`` from the NCX (labels/order/hrefs preserved), dropping
the OPF ``guide``/``toc`` legacy attributes and preserving NCX bytes except
for mixed-encoding labels replaced with safe titles (#2959).

Source coverage (R6): every ``body`` text node (excluding
``head``/``script``/``style``) is counted once in source order. Blocks
(``p``/``h1``-``h6``/``li``/``blockquote``/...) and containers
(``div``/``section``/...) partition the tree: loose runs beside blocks
get separate targets where the parent permits paragraphs. Otherwise
the container stays one segment so mixed
``lead <p/> tail`` never duplicates or drops nodes. Mapping requires
exact normalized token coverage (NFKC + casefold + word tokens;
case/punctuation intentionally ignored) over contiguous chunks — many
chunks may form one segment. In chunk mode, several segments can
share one highlight only when a single target covers the group.
"""
from bisect import bisect_right
import codecs
from contextvars import ContextVar
import copy
import datetime
from functools import cache, partial
import hashlib
from html import unescape
import io
from itertools import pairwise, zip_longest
import json
import logging
import math
import os
import posixpath
import re
import stat
import sys
import zipfile
from pathlib import PurePosixPath
from urllib.parse import quote, unquote
import unicodedata
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat

import utils  # inserts the repo root on sys.path for alexandria_alignment users
from alexandria_alignment import (
    EPUB_MAX_EXPANDED_BYTES,
    EPUB_MAX_EXPANSION_RATIO,
    EPUB_MAX_MEMBERS,
    EPUB_XML_DECL_MAX_BYTES,
    _decode_epub_markup_text,
    EpubCorruptStreamError,
    EpubMarkupRefusal,
    ForeignLabelSpacing, get_epub_word_text, get_foreign_tag_name,
    cut_xml_subtrees,
    decode_epub_markup,
    encode_epub_markup_as_utf8,
    HTML_PROJECTION_RE, HTML_SKIPPED_TAGS, HTML_BLOCKS, HTML_CONTAINERS,
    get_epub_declared_encoding,
    get_epub_markup_refusal,
    get_epub_navigation_export_bytes,
    get_epub_xml_parser_encoding,
    get_toc_navigation,
    is_toc_navigation,
    is_safe_epub_member_name,
    is_unusable_epub_codec,
    html_hidden_handling_applies,
    is_aria_hidden,
    is_html_foreign_element,
    is_html_hidden,
    is_html_hidden_attrs,
    is_xhtml_break,
    is_xhtml_skipped_tag,
    read_epub_member_chunk,
    repair_sigil_opf_identifier,
    split_xml_tokens,
)
from epub_html5 import Html5Reader
from epub_html5_helper import get_xhtml_stylesheet
from epub_package import (EpubAmbiguousResourceError, EpubResourceError,
                          UnsafeEpubMember, EpubNavigationEvidence,
                          get_epub_manifest, get_epub_navigation_omissions, get_package_without_nav,
                          preflight_retained_members as _preflight_retained_members,
                          validate_retained_member_name as _validate_retained_member_name,
                          EpubMissingSpineResourceError, EpubResourceResolver,
                          EpubXmlEncodingError, check_epub_raw_uri,
                          get_declared_manifest_paths,
                          get_decoded_epub_fragment,
                          get_epub_declaration_refusal,
                          get_epub_encoding_refusal, get_epub_package,
                          get_epub_toc_entries, get_ncx_id, get_ncx_point_target,
                          get_normalized_media_type,
                          get_spine_index_by_key, get_spine_itemrefs,
                          is_html_document, is_linear_spine_item,
                          is_navigation_document, is_ncx_document,
                          parse_epub_xhtml_chapter, parse_epub_xml,
                          split_epub_href, split_epub_navigation_href)
from ruby_text import RUBY_READING_TAG, RUBY_TAG, RubyCollector
from scene_breaks import is_scene_break_ornament
from silent_word_characters import remove_silent_word_characters
from source_normalization import map_recorded_source_normalizations
from qwen_align import (get_normalized_stream, get_stream_chars,
                        get_token_key, get_validated_aligner_tokens,
                        require_exact_coverage, split_sentences,
                        cover_ranges)

MAX_PUBLICATION_XML_BYTES = 2 * 1024**2

MAX_EPUB_READALOUD_XML_BYTES = 8 * 1024 * 1024
MAX_EPUB_READALOUD_CSS_BYTES = 2 * 1024 * 1024
MAX_EPUB_READALOUD_SVG_BYTES = 16 * 1024 * 1024
MAX_INLINE_STACK_CELLS = 1024 * 1024
MAX_SENTENCE_CLONE_BYTES = MAX_EPUB_READALOUD_XML_BYTES
MAX_SENTENCE_SOURCE_CHARS = 200000
# HTML 4 names 252 entities, and a chapter may list them all in its DOCTYPE.
_MAX_XML_ENTITY_DECLARATIONS = 256
_MAX_XML_ATTRIBUTE_DECLARATIONS = 4096
_MAX_XML_ENTITY_TOTAL_VALUE_BYTES = 4096
_MAX_XML_ENTITY_EXPANSION_BYTES = 64 * 1024
_MAX_XML_ENTITY_AMPLIFICATION_FACTOR = 4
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
_DEFAULT_MAX_RETAINED_EPUB_BYTES = 2 * 1024**3
_XML_GENERAL_ENTITY_REF_RE = re.compile(r'&([^#\s&;<>][^\s&;<>]*);')
_XML_GENERAL_ENTITY_REF_BYTES_RE = re.compile(rb'&([^#\s&;<>][^\s&;<>]*);')
_XML_DTD_TOKEN_BYTES_RE = re.compile(rb'<!--|<\?|<!ATTLIST\b|["\'>\]]')
_XML_DTD_CLOSERS = {b'<!--': b'-->', b'<?': b'?>', b'"': b'"', b"'": b"'"}
_XML_ATTLIST_LITERAL_MIN_BYTES = 64
_PREDEFINED_XML_ENTITY_BYTES = frozenset(name.encode('ascii') for name in _PREDEFINED_XML_ENTITIES)
_zstd_error = getattr(getattr(zipfile, 'zstd', None), 'ZstdError', None)
_EXTRA_CORRUPT_ZIP_ERRORS = (
    (_zstd_error,)
    if isinstance(_zstd_error, type) and issubclass(_zstd_error, BaseException)
    else ()
)
_HTML_OR_ENTITY_PROJECTION_RE = re.compile(
    rf'<!ENTITY|{HTML_PROJECTION_RE.pattern}', HTML_PROJECTION_RE.flags)
XHTML_NS = "http://www.w3.org/1999/xhtml"
OPS_NS = "http://www.idpf.org/2007/ops"
SMIL_NS = "http://www.w3.org/ns/SMIL"
OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
CONTAINER_NS = "urn:oasis:names:tc:opendocument:xmlns:container"
EPUB3_MEDIA_TYPE = "application/oebps-package+xml"
SMIL_MEDIA_TYPE = "application/smil+xml"
XHTML_MEDIA_TYPE = "application/xhtml+xml"

_NOTIFIER = "AA2 read-aloud export (source-preserving; generated audio overlay, never a text-only substitute)"

_WORDS_RE = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)
_CLOCK_RE = re.compile(r"(\d+):(\d{2}):(\d{2})(?:\.(\d{1,3}))?")
_MODIFIED_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_ASCII_LOWER = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)

# HTML5 lowercases every name, then gives the tags and attributes of an inline
# svg or math these spellings back. The standard fixes the tables ("adjust SVG
# attributes" and its neighbours), and an XML reader needs the exact case.
_HTML_FOREIGN_NAMES = {name.translate(_ASCII_LOWER): name for name in """
    altGlyph altGlyphDef altGlyphItem animateColor animateMotion animateTransform clipPath feBlend
    feColorMatrix feComponentTransfer feComposite feConvolveMatrix feDiffuseLighting
    feDisplacementMap feDistantLight feDropShadow feFlood feFuncA feFuncB feFuncG feFuncR
    feGaussianBlur feImage feMerge feMergeNode feMorphology feOffset fePointLight
    feSpecularLighting feSpotLight feTile feTurbulence foreignObject glyphRef linearGradient
    radialGradient textPath
    attributeName attributeType baseFrequency baseProfile calcMode clipPathUnits diffuseConstant
    edgeMode filterUnits gradientTransform gradientUnits kernelMatrix kernelUnitLength keyPoints
    keySplines keyTimes lengthAdjust limitingConeAngle markerHeight markerUnits markerWidth
    maskContentUnits maskUnits numOctaves pathLength patternContentUnits patternTransform
    patternUnits pointsAtX pointsAtY pointsAtZ preserveAlpha preserveAspectRatio primitiveUnits
    refX refY repeatCount repeatDur requiredExtensions requiredFeatures specularConstant
    specularExponent spreadMethod startOffset stdDeviation stitchTiles surfaceScale systemLanguage
    tableValues targetX targetY textLength viewBox viewTarget xChannelSelector yChannelSelector
    zoomAndPan definitionURL""".split()}

_BLOCK = HTML_BLOCKS
_CONTAINER = HTML_CONTAINERS | {"body"}
_FLOW_BLOCKS = _BLOCK | _CONTAINER
# Elements whose boundaries #3702 and #3951 newly separate; kept only as a
# fallback when exporting a script saved by an older version of the app.
_LEGACY_JOINED_BLOCKS = frozenset({'summary', 'legend', 'listing', 'xmp'})
_LEGACY_JOINED_CONTAINERS = frozenset({'center', 'details', 'dir', 'form', 'menu', 'search', 'dialog', 'optgroup'})
_LEGACY_JOINED_TAGS = _LEGACY_JOINED_BLOCKS | _LEGACY_JOINED_CONTAINERS | {'option', 'hr'}
_LEGACY_BLOCK = _BLOCK - _LEGACY_JOINED_BLOCKS
_LEGACY_FLOW_BLOCKS = _FLOW_BLOCKS - (_LEGACY_JOINED_BLOCKS | _LEGACY_JOINED_CONTAINERS)
_EXCLUDE = HTML_SKIPPED_TAGS - {"title"}
_XHTML_HEAD = f"{{{XHTML_NS}}}head"
_EXCLUDE_METADATA = _EXCLUDE | {_XHTML_HEAD}
_XHTML_EXCLUDE = HTML_SKIPPED_TAGS | {_XHTML_HEAD}
_XHTML_BODY_EXCLUDE = object()


def _local(tag):
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1]


def _get_html_name(name, is_foreign):
    """Return the exact name HTML5 gives a tag or attribute (#3655)."""
    folded = name.translate(_ASCII_LOWER)
    return _HTML_FOREIGN_NAMES.get(folded, folded) if is_foreign else folded


def _flow_name(tag, excluded):
    """HTMLParser folds names. XML names remain case-sensitive."""
    return get_foreign_tag_name(_local(tag), html=excluded is _EXCLUDE_METADATA)


def _get_excluded_tags(media_type):
    return (_XHTML_EXCLUDE if html_hidden_handling_applies(media_type, xml_well_formed=True)
            else _EXCLUDE_METADATA)


def _get_flow_exclusions(element, excluded):
    if excluded is _XHTML_EXCLUDE and _local(element.tag) == 'body':
        return _XHTML_BODY_EXCLUDE
    return excluded


def _is_head_element(tag, excluded):
    return _namespace(tag) == XHTML_NS and _flow_name(tag, excluded) == 'head'


def _is_title_element(tag, excluded):
    if excluded is _EXCLUDE_METADATA:
        return _flow_name(tag, excluded) == 'title'
    return _namespace(tag) == XHTML_NS and _flow_name(tag, excluded) == 'title'


def _is_skipped_title(tag, excluded, *, skip_titles, in_svg):
    """text/html shows a title only as the label of a graphic outside the head."""
    return (_is_title_element(tag, excluded)
            and (skip_titles or excluded is _EXCLUDE_METADATA and not in_svg))


def _is_excluded_tag(tag, excluded_tags):
    if excluded_tags is not _EXCLUDE and _is_head_element(tag, excluded_tags):
        return True
    if excluded_tags is _XHTML_EXCLUDE or excluded_tags is _XHTML_BODY_EXCLUDE:
        return is_xhtml_skipped_tag(
            _local(tag), _namespace(tag), in_body=excluded_tags is _XHTML_BODY_EXCLUDE)
    return tag in excluded_tags or _flow_name(tag, excluded_tags) in excluded_tags


# --- URI <-> archive-path boundary -------------------------------------
# ZIP member names are decoded archive paths and stay that way. URIs in
# OPF/SMIL/nav attributes are percent-encoded exactly once from those
# decoded paths (path and fragment encoded separately), and resolved
# back by exactly one strict percent-decode. Existing source hrefs are
# preserved verbatim in the output OPF/nav bytes and are never
# re-encoded here, so an already-encoded ``chap%20one.xhtml`` is not
# double-encoded to ``%2520``; a literal ``%`` in a ZIP name encodes to
# ``%25`` (``a%2Fb.xhtml`` -> ``a%252Fb.xhtml``).
# Raw non-ASCII is a valid IRI (EPUBCheck accepts ``café.xhtml`` raw)
# and is accepted on resolution; raw space / ASCII URI-forbidden
# characters and malformed percent escapes are not (RSC-020) and fail
# closed rather than being silently ``unquote``-tolerated.

def _decode_uri_path(raw, what):
    check_epub_raw_uri(raw, what)
    try:
        decoded = unquote(raw, errors="strict")
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"Invalid URI in {what}: {raw!r}") from error
    if "\\" in decoded:
        raise ValueError(f"Invalid URI in {what}: {raw!r}")
    return decoded


def _decode_uri_fragment(raw, what, *, optional=False):
    if isinstance(raw, str) and "#" in raw:
        raise ValueError(f"Invalid URI in {what}: {raw!r}")
    check_epub_raw_uri(raw, what)
    decoded = get_decoded_epub_fragment(raw)
    if decoded is None:
        if optional:
            return None
        raise ValueError(f"Invalid URI in {what}: {raw!r}")
    return decoded


def _decode_nav_href_fragment(href):
    # urlsplit strips tabs and line endings, including XML character references.
    return _decode_uri_fragment(href.partition('#')[2], "nav href", optional=True)


def _encode_uri_path(decoded_path):
    return quote(decoded_path, safe="/")


def _encode_uri_fragment(decoded_fragment):
    return quote(decoded_fragment, safe="")


def _resolve_uri_path(raw_path, base_dir, what):
    decoded = _decode_uri_path(raw_path, what)
    base = base_dir if base_dir else "."
    joined = posixpath.normpath(posixpath.join(base, decoded))
    if joined == ".." or joined.startswith("../") or joined.startswith("/"):
        raise ValueError(f"URI escapes the archive in {what}: {raw_path!r}")
    return joined


def _namespace(tag):
    if isinstance(tag, str) and tag.startswith("{"):
        return tag[1:].split("}", 1)[0]
    return ""


def _is_hidden_element(element, excluded=_XHTML_EXCLUDE):
    if excluded is _EXCLUDE_METADATA:
        # get_xhtml_segments has already dropped hidden from SVG and MathML.
        return is_html_hidden(_flow_name(element.tag, excluded), element.attrib)
    return is_html_hidden_attrs(element.attrib, element_namespace=_namespace(element.tag))


def _read_manifest_items(opf_path, package, namespace):
    """Return each OPF manifest item as a declared-path tuple.

    Every entry is ``(item_id, href, declared_path, media_type, properties,
    media_overlay)`` in document order. :func:`get_spine_documents` and the
    direct-call fallback of :func:`get_xhtml_segments` share this read, so the
    ``declared_paths`` handed to :class:`EpubResourceResolver` cannot drift
    between them (Rule 15). Duplicate ids refuse even when one item has no
    href (#2566); external references refuse exactly as before.
    """
    manifest_items = []
    seen_item_ids = set()
    for item in package.findall(namespace + 'manifest/' + namespace + 'item'):
        item_id, href = item.get('id'), item.get('href')
        # Check the id before skipping an item with no href, so an incomplete
        # item cannot hide a duplicate in either order (#2566).
        if item_id:
            if item_id in seen_item_ids:
                raise ValueError("Retained EPUB has duplicate manifest ids.")
            seen_item_ids.add(item_id)
        if not item_id or not href:
            continue
        parsed = split_epub_href(href)
        if parsed is None or parsed.scheme or parsed.netloc or parsed.query:
            raise ValueError("Retained EPUB has an external manifest reference.")
        if parsed.fragment:
            raise ValueError("Retained EPUB manifest reference must not carry a fragment.")
        declared_path = _resolve_uri_path(parsed.path, str(PurePosixPath(opf_path).parent),
                                          "manifest href")
        manifest_items.append((item_id, href, declared_path,
                               item.get('media-type', ''),
                               item.get('properties', ''),
                               item.get('media-overlay')))
    return manifest_items


def _get_declared_manifest_paths(archive_bytes):
    """Return ``(package_path, declared_paths)`` for a direct caller.

    The builder already holds both values and passes them; this parse is only
    for a caller that names one path without them. It reads the package
    manifest alone, so the resolver is still bound when a spine entry
    elsewhere is missing. The shared package parser refuses the shapes it
    always refused (duplicate manifest ids, an external reference); a direct
    caller that passes no ``declared_paths`` therefore now gets that refusal
    where ``main`` read the exact member. No production caller takes this path.
    """
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        opf_path, package, _ = _get_retained_package(archive)
        namespace = package.tag.split('}')[0] + '}' if '}' in package.tag else ''
        manifest_items = _read_manifest_items(opf_path, package, namespace)
    declared_paths = [declared_path
                      for (_item_id, _href, declared_path, _media_type,
                           _properties, _media_overlay) in manifest_items]
    return opf_path, declared_paths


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


def get_spine_documents(archive_bytes, *, max_xml_bytes=MAX_EPUB_READALOUD_XML_BYTES):
    """Parse spine, manifest and navigation without extracting to disk."""
    if not isinstance(archive_bytes, bytes) or not archive_bytes:
        raise ValueError("Retained EPUB bytes are missing.")
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        opf_path, package, omitted_navigation = _get_retained_package(archive)
        member_index = _get_archive_member_index(archive.infolist())
        namespace = package.tag.split('}')[0] + '}' if '}' in package.tag else ''
        if package.tag != namespace + 'package':
            raise ValueError("Retained EPUB root is not a publication package.")
        if _namespace(package.tag) != OPF_NS:
            raise ValueError("Retained EPUB package is not in the OPF namespace.")
        major = (package.get('version') or '').split('.')[0]
        if major not in ('2', '3'):
            raise ValueError("Retained EPUB package version is unsupported; only EPUB 2 or EPUB 3 sources can be exported.")
        # EPUB3 OUTPUT, not necessarily EPUB3 INPUT: EPUB2 inputs are upgraded
        # on output (version 3.0, manifest media-overlay association,
        # SMIL-clock media:duration, generated nav from NCX). Package/nav
        # metadata is preserved; NCX and resource bytes are retained.
        spine_itemrefs = get_spine_itemrefs(package, namespace)
        spine_index_by_idref = {}
        for idx, itemref in enumerate(spine_itemrefs):
            ref_id = itemref.get('idref')
            if ref_id:
                spine_index_by_idref.setdefault(ref_id, idx)
        # Two passes: every manifest href is collected first so the shared
        # resolver can forbid one item's case recovery from claiming another
        # item's exact file (Rule 15, #2324).
        manifest_items = _read_manifest_items(opf_path, package, namespace)
        manifest = {
            item_id: {"path": declared_path, "declared_path": declared_path,
                      "recovered": False, "media_type": media_type,
                      "properties": properties, "media_overlay": media_overlay,
                      "href": href}
            for (item_id, href, declared_path, media_type,
                 properties, media_overlay) in manifest_items
        }
        resolver = EpubResourceResolver(
            archive.namelist(),
            declared_paths=get_declared_manifest_paths(manifest),
            package_path=opf_path)
        for (item_id, href, declared_path, media_type,
             properties, media_overlay) in manifest_items:
            spine_index = spine_index_by_idref.get(item_id)
            navigation_document = (is_navigation_document(properties)
                                   or is_ncx_document(media_type))
            context = None
            if spine_index is None and navigation_document:
                # Both the EPUB 3 nav document and the EPUB 2 NCX are
                # navigation documents, so an ambiguous match names that
                # context rather than a generic resource.
                context = 'navigation document'
            try:
                resolved_path, recovered = resolver.resolve(
                    declared_path, spine_index=spine_index, context=context)
            except EpubAmbiguousResourceError:
                if not navigation_document and spine_index is not None:
                    raise
                # A navigation document is advisory, in the spine or out of it
                # (#2455's rule, decided for #2461 r7): an ambiguous nav loses
                # only the table of contents. An orphan manifest item is never
                # read by read-aloud, so its ambiguity must not refuse a book
                # with an intact spine either.
                resolved_path, recovered = None, False
            if (spine_index is not None and resolved_path is None
                    and not navigation_document):
                # A spine entry whose member is absent cannot be narrated.
                # Fail loud with the shared #2324 message instead of letting
                # the build read a case variant that belongs to another item
                # (or fail later with a generic missing-document error). A
                # navigation document is skipped by the builder, so it keeps
                # its advisory behaviour.
                raise EpubMissingSpineResourceError(
                    f"Missing EPUB spine resource at spine index {spine_index}: "
                    f"{declared_path!r} is not in the archive",
                    spine_index=spine_index, item_id=item_id,
                    resource=declared_path)
            manifest[item_id]["path"] = (
                resolved_path if resolved_path is not None else declared_path)
            manifest[item_id]["recovered"] = recovered
        spine = []
        for idx, itemref in enumerate(spine_itemrefs):
            idref = itemref.get('idref')
            item = manifest.get(idref) if idref else None
            if item is None:
                raise ValueError("Retained EPUB spine references a missing manifest item.")
            spine.append({"idref": idref, "path": item["path"],
                          "declared_path": item["declared_path"],
                          "media_type": item["media_type"],
                          "media_overlay": itemref.get('media-overlay'),
                          "linear": is_linear_spine_item(itemref)})
        spine_index_by_key = get_spine_index_by_key(
            item["path"] for item in spine)
        metadata = package.find(namespace + 'metadata')
        title = author = language = None
        if metadata is not None:
            DC = '{http://purl.org/dc/elements/1.1/}'
            titles = metadata.findall(DC + 'title')
            creators = metadata.findall(DC + 'creator')
            title = "".join(titles[0].itertext()).strip() if titles else None
            author = "".join(creators[0].itertext()).strip() if creators else None
            language = _get_validated_epub_language(metadata)
        def read_member(path):
            return _read_archive_xml_bounded(
                archive, path, _get_retained_xml_limit(), member_index=member_index)

        def validate_link(path, href):
            parsed = split_epub_navigation_href(href)
            if parsed is not None:
                _resolve_uri_path(parsed.path, posixpath.dirname(path), "nav href")
                _decode_nav_href_fragment(href)

        tocs = []
        entries, decisions = get_epub_toc_entries(
            archive, package, namespace, manifest, resolver=resolver,
            spine_index_by_key=spine_index_by_key, read_member=read_member,
            validate_link=validate_link, on_toc=tocs.append)
        toc = [{"path": path, "fragment": fragment, "label": label}
               for path, fragment, label in entries]
        return (opf_path, package, namespace, manifest, spine,
                {"title": title, "author": author, "language": language or "und", "toc": toc,
                 "toc_status": get_readaloud_toc_status(tocs, decisions),
                 "ncx_selected": decisions[-1][1] == 'selected_epub2_navigation',
                 "source_version": major, "omitted_navigation": omitted_navigation})


def _is_xhtml_break(tag, excluded_tags, *, legacy_joined=False):
    if not legacy_joined and _namespace(tag) == XHTML_NS and _flow_name(tag, excluded_tags) == 'hr':
        return True
    if excluded_tags is _EXCLUDE_METADATA:
        return _flow_name(tag, excluded_tags) == 'br'
    return (excluded_tags in (_XHTML_EXCLUDE, _XHTML_BODY_EXCLUDE)
            and is_xhtml_break(_local(tag), _namespace(tag)))


def _visible_pieces(node, excluded_tags=_EXCLUDE, *, skip_titles=False, in_svg=False,
                    legacy_joined=False, older_ruby=False):
    """Yield visible text-node strings of a subtree in order."""
    labels = ForeignLabelSpacing(html=excluded_tags is _EXCLUDE_METADATA)
    flow_blocks = _LEGACY_FLOW_BLOCKS if legacy_joined else _FLOW_BLOCKS

    def pieces(text):
        if text:
            if labels.consume_text(text):
                yield " "
            yield text

    def walk(element, excluded, depth, in_svg):
        excluded = _get_flow_exclusions(element, excluded)
        if excluded is _XHTML_BODY_EXCLUDE or excluded is _EXCLUDE_METADATA:
            labels.start_element(depth, _namespace(element.tag), _local(element.tag))
        in_svg = in_svg or _flow_name(element.tag, excluded) == 'svg'
        yield from pieces(element.text)
        for child in element:
            if not (_is_skipped_title(child.tag, excluded, skip_titles=skip_titles, in_svg=in_svg)
                    or _is_excluded_tag(child.tag, excluded)
                    or _is_hidden_element(child, excluded)):
                tag = _flow_name(child.tag, excluded)
                block = tag in flow_blocks
                option_sep = not legacy_joined and tag == 'option'
                if block or option_sep or _is_xhtml_break(child.tag, excluded, legacy_joined=legacy_joined):
                    yield " "
                if tag == RUBY_TAG:
                    space, spoken = labels.consume_ruby(
                        _collect_ruby_element(
                            child, excluded, skip_titles=skip_titles, in_svg=in_svg,
                            older_ruby=older_ruby))
                    if space:
                        yield " "
                    if spoken:
                        yield spoken
                else:
                    yield from walk(child, excluded, depth + 1, in_svg)
                if block or option_sep:
                    yield " "
            yield from pieces(child.tail)
        labels.end_element(depth)

    yield from walk(node, excluded_tags, 0, in_svg)


def get_open_group_carry(mapping):
    """The span group a spine document left open, for the next document.

    Returns {"group": first_chunk, "matched_words": n} or None.
    """
    if mapping and mapping[-1].get("open_group"):
        last = mapping[-1]
        return {"group": last["span_group"], "matched_words": last["span_words"][1]}
    return None


def _get_optional_titles(root, segments, toc, path, excluded=_XHTML_EXCLUDE):
    """Navigation labels that script extraction may speak before a segment.

    Extraction inserts a TOC label at its target (the document start, or
    the anchor element) when the text there does not already carry it.
    Returns {segment_index: [label, ...]} for this spine document: the
    segment at or containing the target, else the first one after it.
    """
    targets = [(entry.get("fragment"), entry["label"]) for entry in toc
               if entry.get("path") == path and entry.get("label")]
    if not targets or not segments:
        return {}
    order = {id(element): position for position, element in enumerate(root.iter())}
    starts = [order.get(id(segment["element"]), -1) for segment in segments]
    by_id = {}
    stack = [root]
    while stack:
        element = stack.pop()
        # Skip only hidden subtrees (hidden handling's scope). Ids inside
        # script/style stay indexed exactly as origin/main indexed them, so a
        # hidden-free book speaks the same navigation labels.
        if _is_hidden_element(element, excluded):
            continue
        for key in (element.get("id"), element.get("{http://www.w3.org/XML/1998/namespace}id")):
            if key and key not in by_id:
                by_id[key] = element
        children = list(element)
        if children:
            stack.extend(reversed(children))
    titles = {}
    for fragment, label in targets:
        index = 0
        if fragment is not None:
            anchor = by_id.get(fragment)
            if anchor is None:
                continue
            anchor_at = order[id(anchor)]
            index = next((i for i, segment in enumerate(segments)
                          if starts[i] >= anchor_at
                          or any(node is anchor for node in segment["element"].iter())), None)
            if index is None:
                continue
        titles.setdefault(index, []).append(label)
    return titles


def _get_extraction_toc_targets(toc):
    """Index the same labels used for standalone titles."""
    targets = {}
    for entry in toc:
        targets.setdefault(entry["path"], []).append((entry["fragment"], entry["label"]))
    return targets


def _get_inserted_title_prefixes(archive_bytes, path, media_type, root, segments, get_targets, *,
                                 legacy_joined=False, older_ruby=False):
    """Map real insertion offsets to segment starts in the unlabelled chapter."""
    excluded = _get_excluded_tags(media_type)
    if not _first_visible_body(root, excluded)[0] and (
            excluded is _EXCLUDE_METADATA or _has_direct_text(root, excluded)):
        # A loose bodyless root keeps its existing joined-title policy.
        return {}
    targets = get_targets().get(path, ())
    if not targets:
        return {}
    from routers.script import _get_epub_toc_title_decisions, get_epub_resource_text_with_anchors
    from speech_policy import SCENE_BREAK_MARKER

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        raw = _read_archive_member_bounded(archive, path, _get_retained_xml_limit())
    text, anchors, _, _ = get_epub_resource_text_with_anchors(
        raw, path, media_type.split(';', 1)[0].strip().lower(),
        {fragment for fragment, _ in targets if fragment},
        joined_tags=_LEGACY_JOINED_TAGS if legacy_joined else frozenset(), older_ruby=older_ruby)
    decisions = _get_epub_toc_title_decisions(text, anchors, targets)
    insertions = sorted((row for row in decisions if row['reason'] == 'insert_navigation_label'),
                        key=lambda row: row['position'])
    if not insertions:
        return {}
    # Match original characters in order. Block whitespace and extraction's
    # generated pause carry no spoken words. Keep the original offsets so the
    # speech test sees the exact text before an inline anchor, including spaces.
    def characters(value):
        return ((i, ch) for i, ch in enumerate(value) if not ch.isspace() and ch != SCENE_BREAK_MARKER)

    source = characters(text)
    titles = {}
    start = cursor = 0
    for index, segment in enumerate(segments):
        end = start
        for _, char in characters(segment['text']):
            at, actual = next(source, (None, None))
            if char != actual:
                return titles
            end = at + 1
        spoken_before = False
        while cursor < len(insertions) and insertions[cursor]['position'] < end:
            row = insertions[cursor]
            if not spoken_before:
                spoken_before = bool(get_spoken_words(text[start:row['position']]))
                if not spoken_before:
                    titles.setdefault(index, []).append(row['label'])
            cursor += 1
        if cursor == len(insertions):
            break
        start = end
    return titles


def _collect_ruby_element(ruby, excluded_tags, *, skip_titles=False, in_svg=False, older_ruby=False):
    collector = RubyCollector(older_rule=older_ruby)

    def _walk(node, in_svg):
        tag = _flow_name(node.tag, excluded_tags)
        if (_is_skipped_title(node.tag, excluded_tags, skip_titles=skip_titles, in_svg=in_svg)
                or _is_excluded_tag(node.tag, excluded_tags)
                or _is_hidden_element(node, excluded_tags)):
            return
        in_svg = in_svg or tag == 'svg'
        if node is not ruby:
            collector.start_tag(tag)
        if node.text:
            collector.add(node.text)
        for child in node:
            _walk(child, in_svg)
            if child.tail:
                collector.add(child.tail)
        collector.end_tag(tag)

    _walk(ruby, in_svg)
    return collector


def _visible_text(node, excluded_tags=_EXCLUDE, *, skip_titles=False, in_svg=False,
                  legacy_joined=False, older_ruby=False):
    return " ".join(get_epub_word_text(
        "".join(_visible_pieces(
            node, excluded_tags, skip_titles=skip_titles, in_svg=in_svg,
            legacy_joined=legacy_joined, older_ruby=older_ruby))).split())


def _get_visible_label_text(segment, media_type):
    """Return source visible text for a chapter label, keeping ruby bases over readings."""
    element = segment["element"]
    excluded = (_XHTML_BODY_EXCLUDE if segment.get("in_body")
                else _get_excluded_tags(media_type))
    if not any(_flow_name(node.tag, excluded) == RUBY_READING_TAG for node in element.iter()):
        return segment["text"]
    clone = copy.deepcopy(element)
    for parent in reversed(list(clone.iter())):
        for child in list(parent):
            if _flow_name(child.tag, excluded) == RUBY_READING_TAG:
                _remove_keeping_tail(parent, child)
    return _visible_text(
        clone, excluded,
        skip_titles=bool(segment.get("skip_titles")),
        in_svg=bool(segment.get("in_svg")))


def _get_older_ruby_segments(segments, media_type, *, legacy_joined=False):
    """Return the segments as versions before #4019 read them."""
    older = []
    for segment in segments:
        text = _visible_text(
            segment["element"],
            _XHTML_BODY_EXCLUDE if segment.get("in_body") else _get_excluded_tags(media_type),
            skip_titles=bool(segment.get("skip_titles")), in_svg=bool(segment.get("in_svg")),
            legacy_joined=legacy_joined, older_ruby=True)
        if text:
            older.append({**segment, "text": text})
    return older


def _has_decomposed_reading(root, excluded):
    return any(_flow_name(element.tag, excluded) == RUBY_READING_TAG
               and not unicodedata.is_normalized("NFC", "".join(element.itertext()))
               for element in root.iter())


def _truncate_fallback_label(text, limit=80):
    """Cut a fallback excerpt at a word boundary without splitting a combining sequence."""
    if len(text) <= limit:
        return text
    cut = text.rfind(' ', 0, limit + 1)
    if cut > 0:
        return text[:cut]
    end = limit
    while end > 0 and (unicodedata.combining(text[end])
                       or unicodedata.category(text[end]).startswith('M')):
        end -= 1
    return text[:end] if end > 0 else text[:limit]


def _get_fallback_chapter_label(segments, media_type, chapter_title):
    """Pick a source-text fallback label: heading first, then first clean visible excerpt."""
    if chapter_title:
        return chapter_title
    first_visible = None
    for segment in segments:
        candidate = _get_visible_label_text(segment, media_type)
        if not candidate:
            continue
        if first_visible is None:
            first_visible = candidate
        if '\ufffd' not in candidate:
            return _truncate_fallback_label(candidate)
    return _truncate_fallback_label(first_visible or segments[0]["text"])


def _direct_pieces(node, is_root=True, excluded_tags=_EXCLUDE, *, skip_titles=False,
                   in_svg=False, legacy_joined=False):
    """Text outside BLOCK/CONTAINER descendants (tails of blocks included)."""
    excluded_tags = _get_flow_exclusions(node, excluded_tags)
    flow_blocks = _LEGACY_FLOW_BLOCKS if legacy_joined else _FLOW_BLOCKS
    tag = _flow_name(node.tag, excluded_tags)
    if not is_root and tag in flow_blocks:
        return ""
    in_svg = in_svg or tag == 'svg'
    out = []
    if node.text:
        out.append(node.text)
    for child in node:
        if (_is_skipped_title(child.tag, excluded_tags, skip_titles=skip_titles, in_svg=in_svg)
                or _is_excluded_tag(child.tag, excluded_tags)
                or _is_hidden_element(child, excluded_tags)):
            if child.tail:
                out.append(child.tail)
            continue
        if _flow_name(child.tag, excluded_tags) in flow_blocks:
            if child.tail:
                out.append(child.tail)
            continue
        out.append(_direct_pieces(child, is_root=False, excluded_tags=excluded_tags,
                                  skip_titles=skip_titles, in_svg=in_svg,
                                  legacy_joined=legacy_joined))
        if child.tail:
            out.append(child.tail)
    return "".join(out)


def _has_direct_text(node, excluded_tags=_EXCLUDE, *, skip_titles=False, in_svg=False,
                     legacy_joined=False):
    return bool(" ".join(_direct_pieces(
        node, excluded_tags=excluded_tags, skip_titles=skip_titles, in_svg=in_svg,
        legacy_joined=legacy_joined).split()))


def _has_block_descendant(node, excluded=_XHTML_EXCLUDE, *, legacy_joined=False):
    # origin/main counted any block descendant, including one inside
    # script/style (those subtrees are only skipped when narrating, not when
    # deciding whether a block is a segment root). Metadata, hidden, and
    # skipped <template> subtrees are outside the visible flow.
    if _flow_name(node.tag, excluded) == 'template' and _is_excluded_tag(node.tag, excluded):
        return False
    blocks = _LEGACY_BLOCK if legacy_joined else _BLOCK
    for child in node:
        tag = _flow_name(child.tag, excluded)
        if _is_head_element(child.tag, excluded) or _is_hidden_element(child, excluded):
            continue
        if tag in blocks or _has_block_descendant(child, excluded, legacy_joined=legacy_joined):
            return True
    return False


def _spine_document_media_type(archive_bytes, path):
    """Return the OPF media type for ``path``, or None when it is not a spine item."""
    try:
        _opf, _package, _namespace, _manifest, spine, _meta = get_spine_documents(archive_bytes)
    except (ValueError, KeyError, ET.ParseError, zipfile.BadZipFile):
        return None
    for item in spine:
        # Match the declared path too: main compared the manifest's href, so a
        # caller naming the declared path of a case-recovered item keeps the
        # item's media type (and therefore its hidden handling).
        if item['path'] == path or item.get('declared_path') == path:
            return item['media_type']
    return None


def _first_visible_body(root, excluded=_XHTML_EXCLUDE):
    """Return whether a body exists, the first visible body, and whether it is in head.

    ``get_xhtml_segments`` segments the whole document so that every visible
    body and the flow content around it are narrated in document order. This
    probe still answers whether a visible body exists at all: a body inside a
    hidden ancestor must not count, or its hidden text would be narrated. The
    shared predicate (:func:`_is_hidden_element`, the same one every other
    read-aloud walk uses) decides hidden on the element itself and on each
    ancestor, Rule 15.

    ``saw_body`` distinguishes a bodyless document from one where all
    bodies are hidden. Visible siblings can still provide segments.
    """
    def _has_direct_words(node):
        return bool(get_spoken_words(node.text or '')) or any(
            get_spoken_words(child.tail or '') for child in node)

    saw_body = False
    empty_body = None
    stack = [(root, False, False)]
    while stack:
        element, hidden_ancestor, in_head = stack.pop()
        # XHTML accepts only a literal body inside head; HTMLParser folds BODY there.
        tag = _flow_name(element.tag, excluded)
        is_head = _is_head_element(element.tag, excluded)
        if not is_head and _is_excluded_tag(element.tag, excluded):
            continue
        element_hidden = hidden_ancestor or _is_hidden_element(element, excluded)
        in_head = in_head or is_head
        if tag == 'body':
            saw_body = True
            if not element_hidden:
                if in_head and excluded is _EXCLUDE_METADATA:
                    # Do not let an empty or metadata-only folded BODY mask a later body
                    # or promote a head title to narration.
                    if _local(element.tag) != 'body':
                        spoken = _has_direct_words(element)
                        probe = list(element)
                        while probe and not spoken:
                            node = probe.pop()
                            if (_is_excluded_tag(node.tag, excluded)
                                    or _is_hidden_element(node, excluded)
                                    or _is_title_element(node.tag, excluded)):
                                continue
                            if _has_direct_words(node):
                                spoken = True
                            else:
                                probe.extend(node)
                        if not spoken:
                            continue
                    elif not any(get_spoken_words(piece)
                                 for piece in _visible_pieces(element, excluded, skip_titles=True)):
                        if empty_body is None:
                            empty_body = element
                        continue
                return True, element, in_head
        for child in reversed(list(element)):
            stack.append((child, element_hidden, in_head))
    if empty_body is not None:
        return True, empty_body, True
    return saw_body, None, False


def _get_flow_segments(start, root, saw_body, legacy_bodyless_root, excluded, *, skip_titles=False,
                       legacy_joined=False):
    """Segments read-aloud maps for ``start``'s subtree (see get_xhtml_segments)."""
    segments = []
    blocks = _LEGACY_BLOCK if legacy_joined else _BLOCK
    flow_blocks = _LEGACY_FLOW_BLOCKS if legacy_joined else _FLOW_BLOCKS

    def _emit(el, policy, *, el_skip_titles=False, el_in_svg=False):
        text = _visible_text(el, policy, skip_titles=el_skip_titles, in_svg=el_in_svg,
                             legacy_joined=legacy_joined)
        if not text:
            return
        segment = {"fragment": el.get('id') or None, "text": text, "element": el}
        if policy is _XHTML_BODY_EXCLUDE:
            segment["in_body"] = True
        if el_skip_titles:
            segment["skip_titles"] = True
        if el_in_svg:
            segment["in_svg"] = True
        segments.append(segment)

    def _process_head_bodies(el, policy):
        """In text/html, narrate visible <body> subtrees inside <head> in document order."""
        if _is_hidden_element(el, policy):
            return
        for child in el:
            if _flow_name(child.tag, policy) == 'body':
                _process(child, policy, el_skip_titles=True)
            elif (not _is_title_element(child.tag, policy)
                  and (not _is_excluded_tag(child.tag, policy) or _is_head_element(child.tag, policy))):
                _process_head_bodies(child, policy)

    def _process(el, policy, *, el_skip_titles=False, in_svg=False):
        policy = _get_flow_exclusions(el, policy)
        tag = _flow_name(el.tag, policy)
        if _is_hidden_element(el, policy):
            return
        if policy is _EXCLUDE_METADATA and _is_head_element(el.tag, policy):
            _process_head_bodies(el, policy)
            return
        if (_is_excluded_tag(el.tag, policy)
                or _is_skipped_title(el.tag, policy, skip_titles=el_skip_titles, in_svg=in_svg)):
            return
        in_svg = in_svg or tag == 'svg'
        if tag == 'html':
            # Chunk timing can use the legacy root fragment when head text
            # alone selected it. Keep metadata out of the fragment text.
            direct = _EXCLUDE if legacy_bodyless_root else policy
            if el is root and not saw_body and _has_direct_text(
                    el, direct, skip_titles=el_skip_titles, legacy_joined=legacy_joined):
                _emit(el, policy, el_skip_titles=el_skip_titles)
                # A malformed chapter can hold its title in a later head (#3313).
                title = next((
                    child for head in el if _is_head_element(head.tag, policy)
                    and not _is_hidden_element(head, policy)
                    for child in head if _namespace(child.tag) == XHTML_NS
                    and _flow_name(child.tag, policy) == 'title'
                    and not _is_hidden_element(child, policy)), None)
                if segments and title is not None:
                    segments[-1]["bodyless_title"] = _visible_text(
                        title, policy, legacy_joined=legacy_joined)
                return
            for child in el:
                _process(child, policy, el_skip_titles=el_skip_titles, in_svg=in_svg)
            return
        if tag in flow_blocks:
            if _has_direct_text(el, policy, skip_titles=el_skip_titles, in_svg=in_svg,
                                legacy_joined=legacy_joined):
                _emit(el, policy, el_skip_titles=el_skip_titles, el_in_svg=in_svg)
                return
            if tag in blocks and not _has_block_descendant(
                    el, policy, legacy_joined=legacy_joined):
                _emit(el, policy, el_skip_titles=el_skip_titles, el_in_svg=in_svg)
                return
            for child in el:
                _process(child, policy, el_skip_titles=el_skip_titles, in_svg=in_svg)
            return
        for child in el:
            _process(child, policy, el_skip_titles=el_skip_titles, in_svg=in_svg)

    _process(start, excluded, el_skip_titles=skip_titles)
    return segments


def _has_mixed_flow(element, excluded, *, skip_titles=False, in_svg=False, legacy_joined=False):
    """Only split direct runs beside blocks in containers that accept prose."""
    wrap_parents = ((_SPAN_WRAP_PARENT_TAGS - _LEGACY_JOINED_CONTAINERS)
                    if legacy_joined else _SPAN_WRAP_PARENT_TAGS)
    flow_blocks = _LEGACY_FLOW_BLOCKS if legacy_joined else _FLOW_BLOCKS
    if (_namespace(element.tag) != XHTML_NS
            or _flow_name(element.tag, excluded) not in wrap_parents):
        return False
    return (any(_flow_name(child.tag, excluded) in flow_blocks
                for child in element)
            and _has_direct_text(element, excluded, skip_titles=skip_titles, in_svg=in_svg,
                                 legacy_joined=legacy_joined))


def _get_loose_flow_root(root, excluded=_XHTML_EXCLUDE, *, skip_titles=False, in_svg=False,
                         legacy_joined=False):
    """Give each inline run beside a body one target, even for bare text."""
    flow_blocks = _LEGACY_FLOW_BLOCKS if legacy_joined else _FLOW_BLOCKS
    projected = ET.Element(root.tag, root.attrib)
    projected.tail = root.tail
    run = None
    if root.text and root.text.strip():
        run = ET.SubElement(projected, f'{{{XHTML_NS}}}p')
        run.text = root.text
    else:
        projected.text = root.text
    root_tag = _flow_name(root.tag, excluded)
    for child in root:
        tag = _flow_name(child.tag, excluded)
        if (tag in flow_blocks or _has_block_descendant(child, excluded, legacy_joined=legacy_joined)
                or _is_skipped_title(child.tag, excluded, skip_titles=skip_titles, in_svg=in_svg)
                or (root_tag == 'html' and
                    (_is_excluded_tag(child.tag, excluded) or _is_hidden_element(child, excluded)))):
            run = None
            if child.tail and child.tail.strip():
                block = copy.copy(child)
                block.tail = None
                projected.append(block)
                run = ET.SubElement(projected, f'{{{XHTML_NS}}}p')
                run.text = child.tail
            else:
                projected.append(child)
        else:
            if run is None:
                run = ET.SubElement(projected, f'{{{XHTML_NS}}}p')
            run.append(child)
    return projected


def _get_chapter_segments(root, legacy_bodyless_root=False, excluded=_XHTML_EXCLUDE, *,
                          legacy_joined=False):
    """Return read-aloud's segments for ``root`` and whether a head body supplied them.

    This is the one head-body decision (Rule 15): text extraction asks
    :func:`is_head_body_chapter`, which calls this, so both sides choose the
    same chapter text (#2561).
    """
    saw_body, body, body_in_head = _first_visible_body(root, excluded)
    segments = _get_flow_segments(root, root, saw_body, legacy_bodyless_root, excluded,
                                  legacy_joined=legacy_joined)
    if (excluded is not _EXCLUDE_METADATA and body_in_head
            and not any(get_spoken_words(segment["text"]) for segment in segments)):
        # Older books can place their only body inside a head element.
        # Ornaments outside it carry no timing and do not replace it.
        return _get_flow_segments(body, root, saw_body, legacy_bodyless_root, excluded,
                                  legacy_joined=legacy_joined), True
    return segments, False


_ENTITY_DECLARATION_RE = re.compile('<!ENTITY')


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


def _get_attlist_entity_refs(data, pos):
    """Return the entities that the internal subset's ATTLIST declarations reference.

    Expat expands them before it reports the default. Every step moves forward
    and an unclosed token ends the scan, so the time stays linear.
    """
    refs, in_attlist = set(), False
    while (token := _XML_DTD_TOKEN_BYTES_RE.search(data, pos)) is not None:
        kind, pos = token.group(), token.end()
        closer = _XML_DTD_CLOSERS.get(kind)
        if closer is not None:
            end = data.find(closer, pos)
            if end < 0:
                break  # Malformed: Expat stops at the same token.
            if in_attlist and len(kind) == 1:
                refs.update(
                    ref.group(1)
                    for ref in _XML_GENERAL_ENTITY_REF_BYTES_RE.finditer(data, pos, end)
                )
            pos = end + len(closer)
        elif kind == b']':
            break
        else:
            in_attlist = kind != b'>'
    return refs - _PREDEFINED_XML_ENTITY_BYTES


def _get_attribute_limit(source_bytes):
    """Return how many attributes a parser may emit for ``source_bytes`` of XML.

    A written attribute takes at least five bytes (` a=""`), so only defaults can pass this.
    """
    return max(16 * 1024, source_bytes // 5)


def _validate_xml_entities(markup, resource=None, *, _byte_view=False):
    """Reject billion-laughs, nested, external, or quadratic entity bombs."""
    if '<!ENTITY' not in markup and '<!ATTLIST' not in markup:
        return
    data = encode_epub_markup_as_utf8(markup.lstrip('\ufeff'), preserve_declaration_limit=True)
    label = f": {resource}" if resource else ""
    attlist_entity_refs = set()
    parser = expat.ParserCreate(encoding='utf-8')
    _tighten_expat_amplification(parser)
    entities = {}
    state = {"decls": 0, "value_bytes": 0, "str_entities": {}}
    attlist_defaults, seen_defaults = {}, set()
    attlist_decls = emitted = attributes = 0
    # Growth over the source: at most 4x and 64 KiB for a short document, 2x for a long one.
    limit = len(data) + max(2 * len(data), min(
        _MAX_XML_ENTITY_EXPANSION_BYTES, max(4096, len(data) * _MAX_XML_ENTITY_AMPLIFICATION_FACTOR)))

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
        parser.Parse(data, True)
    except _DoctypeChecked:
        return
    except expat.ExpatError as error:
        if error.code == _EXPAT_AMPLIFICATION_ERROR or 'amplification' in str(error).lower():
            raise UnsafeXmlEntityError(
                f"XML entity expansion exceeds the safety limit{label}.") from error
        # Malformed XML syntax keeps the caller's normal ParseError path.
        return


def _validate_raw_xml_entities(raw, resource=None):
    """Reject unsafe entity DTDs in every text that a reader can take from ``raw``.

    The shared readers follow the declared codec, UTF-8 or Latin-1, and Expat has
    name letters for Latin-1 and UTF-16 that its UTF-8 tables refuse. A name that
    is malformed only for this check would hide the whole DTD from it. So check a
    view in which each non-ASCII byte is a different name letter: of the source,
    and of the decoded text for UTF-16 and codecs that shift ASCII. A name that
    any of those readers accepts is well formed in a view.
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
    # Strip all leading BOMs in linear time: multi-pass chapter recovery
    # (utf-8-sig, declaration normalizer, Expat) can strip up to three leading BOMs.
    decoded = markup.lstrip('\ufeff').encode('utf-8', 'surrogatepass')
    bom_end = 0
    while raw.startswith(codecs.BOM_UTF8, bom_end):
        bom_end += len(codecs.BOM_UTF8)
    raw_view = raw[bom_end:] if bom_end else raw
    for data in dict.fromkeys((decoded, raw_view)):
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


def _get_projected_markup(markup, **rules):
    try:
        return cut_xml_subtrees(markup, omit_hidden=False, **rules).visible
    except ValueError as error:
        # Both chapter readers handle malformed XML through the tree parser.
        raise ET.ParseError(str(error)) from error


def get_literal_xhtml_markup(markup):
    """Quote internal references before ElementTree can expand them."""
    if '<!ENTITY' in markup or '<!ATTLIST' in markup:
        _validate_xml_entities(markup)
    if '<!ENTITY' not in markup:
        return markup
    return _get_projected_markup(markup, literal_entities=True)


def is_head_body_chapter(root):
    """Whether read-aloud narrates only the visible body inside ``root``'s head.

    ``root`` is a parsed chapter whose hidden attributes apply. Raises
    ``RecursionError`` for a document too deeply nested to segment.
    """
    return _get_chapter_segments(root)[1]


def get_head_body_chapter_decision(content, href=None, *, get_fallback_text):
    """Use the overlay decision or, if mapping fails, the words outside the head."""
    try:
        root = _parse_safe_epub_xml(
            encode_epub_markup_as_utf8(get_literal_xhtml_markup(content), preserve_declaration_limit=True), href)
        return is_head_body_chapter(root)
    except (ET.ParseError, EpubXmlEncodingError, RecursionError):
        return not get_spoken_words(get_fallback_text())


def get_xhtml_segments(archive_bytes, path, max_xml_bytes=MAX_EPUB_READALOUD_XML_BYTES,
                       *, media_type=None, declared_paths=None, package_path=None,
                       legacy_bodyless_root=False, legacy_joined=False):
    """Return (root_element, segments[{fragment, text}]) for one spine file.

    The walk starts at the parsed document root, so every visible ``<body>``
    and any visible flow elements beside the bodies are returned in document
    order. The walk skips metadata, scripts, styles, and hidden subtrees.
    A bodyless document can keep its legacy root fragment for loose flow.
    With ``legacy_bodyless_root``, head text can also select that fragment
    for chunk-timed export, with metadata still excluded from the mapped text.
    If the flow walk finds no spoken words, a visible body inside ``head``
    can supply the segments. The surrounding metadata stays out.

    Hidden handling is scoped by the one shared predicate
    (:func:`alexandria_alignment.html_hidden_handling_applies`): it applies
    only to a well-formed ``application/xhtml+xml`` spine item. The media type
    comes from the OPF unless the caller (the read-aloud builder, which
    already has it) passes ``media_type``. The builder also passes
    ``declared_paths`` and ``package_path`` from its manifest; a direct caller
    that omits either gets the missing information from the package. This
    keeps the resolver bound so it cannot recover another item's exact
    file or a reserved OCF member (#2324). That parse uses the shared package
    parser, so it also refuses the package shapes the parser always refused
    (duplicate manifest ids, an external reference) where ``main`` read the
    exact member; only a direct caller takes this path, never the builder.
    Only tests
    and other direct callers go through the ``media_type=None`` path, where
    ``_spine_document_media_type`` reparses the whole OPF (package and nav)
    for each segment call. A caller that omits either resolver argument also
    parses the package manifest once. That is O(spine) in production, where the
    builder passes both, and O(n^2) only for a test or other caller that asks
    for every spine file without them. Every other media type follows
    text/html's own rules, shared with extraction and ``load_epub``: for
    ``hidden`` (:func:`alexandria_alignment.is_html_hidden`, #3304), for CDATA
    and prefixed names (``cut_xml_subtrees``'s ``empty_cdata``, #3299, and
    ``plain_prefixes``) and for a title outside the head
    (:func:`_is_skipped_title`, #3300). Well-formedness is guaranteed
    here: the document has already parsed as XML or this function raised. A
    declaration Expat cannot stream but the shared chapter decode can
    (``shift_jis``, ``euc-jp``, ``gb18030``, ``big5``, ``utf-7``, or UTF-16
    spelled ``utf_16``) is decoded with extraction's rule and parsed as UTF-8
    (:func:`epub_package.parse_epub_xhtml_chapter`, #2450), as is a usable
    declaration Expat misreads (``iso-2022-jp``, or a byte its codec cannot
    decode in text no reader narrates, #2707 review 1); every other
    declaration keeps the refusal above.
    """
    if path.startswith("../") or "\\" in path:
        raise ValueError("Spine path escapes the archive.")
    if media_type is None:
        media_type = _spine_document_media_type(archive_bytes, path)
    excluded = _get_excluded_tags(media_type)
    apply_hidden = excluded is _XHTML_EXCLUDE
    if declared_paths is None or not package_path:
        package_path, manifest_paths = _get_declared_manifest_paths(archive_bytes)
        if declared_paths is None:
            declared_paths = manifest_paths
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        member_index = _get_archive_member_index(archive.infolist())
        resolved_path, _ = EpubResourceResolver(
            archive.namelist(), declared_paths=declared_paths,
            package_path=package_path).resolve(path)
        if resolved_path is None or resolved_path not in member_index:
            raise ValueError(f"Spine document is missing: {path}")
        raw = _read_archive_member_bounded(archive, resolved_path, max_xml_bytes, member_index=member_index)
    try:
        # size-bounded archive member. UTF-32 is refused by name before Expat
        # sees the bytes, so it keeps the shared refusal instead of becoming
        # "Spine document is malformed" (#2448). A valid chapter whose declared
        # codec Expat cannot stream is decoded with the same rule extraction
        # uses, then parsed as UTF-8 (#2450); every other declaration keeps
        # parse_epub_xml's behavior.
        # The XML parser would expand an entity that XHTML extraction keeps
        # literal. It would keep a CDATA section that text/html reads as a
        # comment, and give a meaning to h:title, which has none there.
        construct, rules = (
            (_ENTITY_DECLARATION_RE, {'literal_entities': True}) if apply_hidden
            else (_HTML_OR_ENTITY_PROJECTION_RE,
                  {'empty_cdata': True, 'plain_prefixes': True, 'literal_entities': True}))
        if (b'\0' in raw or _has_non_ascii_preserving_declaration(raw)
                or construct.search(raw.decode('latin-1'))):
            # First, because the refusal below can parse the member.
            _validate_raw_xml_entities(raw, path)
            refusal = get_epub_markup_refusal(raw, path)
            if refusal is not None:
                raise refusal
            try:
                markup = decode_epub_markup(raw, resource=path)
            except EpubMarkupRefusal:
                raise
            except (LookupError, UnicodeError, ValueError):
                if b'\0' in raw or construct.search(raw.decode('latin-1')):
                    raise
                markup = None
            if markup is not None:
                if '<!ENTITY' in markup or '<!ATTLIST' in markup:
                    _validate_xml_entities(markup, path)
                if construct.search(markup):
                    refusal = get_epub_declaration_refusal(raw)
                    if refusal is not None:
                        raise refusal
                    raw = encode_epub_markup_as_utf8(
                        _get_projected_markup(markup, **rules), preserve_declaration_limit=True)
        root = _parse_safe_epub_xhtml_chapter(raw, path)
    except (ET.ParseError, EpubXmlEncodingError) as error:
        # An unprocessable encoding declaration is malformed input here, not
        # an unhandled ValueError (#2370).
        raise ValueError(f"Spine document is malformed: {path}") from error
    if _namespace(root.tag) != XHTML_NS:
        raise ValueError(f"Spine document is not in the XHTML namespace: {path}")
    # The exporter publishes this same tree as case-sensitive XHTML. Normalize
    # HTML once, before checking IDs or selecting any segment or SMIL target.
    html = get_normalized_media_type(media_type) == 'text/html'
    foreign = set()
    seen_ids = set()
    for element in root.iter():
        is_foreign = element in foreign
        if not apply_hidden:
            name = _local(element.tag).lower()
            foreign.update(child for child in element if is_html_foreign_element(
                _local(child.tag).lower(), name, parent_is_foreign=is_foreign))
        if html and _namespace(element.tag) == XHTML_NS:
            tag = f'{{{XHTML_NS}}}{_get_html_name(_local(element.tag), is_foreign)}'
            if tag != element.tag:
                element.tag = tag
            names = {key: key if key.startswith('{') else _get_html_name(key, is_foreign)
                     for key in element.attrib}
            if any(key != name for key, name in names.items()):
                # HTML keeps the first attribute. Extraction uses the last
                # id for TOC anchors and honors any true aria-hidden value.
                attrs = {}
                for key, value in element.items():
                    folded = names[key]
                    if folded == 'aria-hidden' and is_aria_hidden(attrs):
                        continue
                    if folded not in attrs or folded in ('id', 'aria-hidden'):
                        attrs[folded] = value
                element.attrib = attrs
        if not apply_hidden:
            # The published XHTML must hide what no reader narrates, and show
            # the graphic whose hidden attribute text/html ignores.
            for key in [key for key in element.attrib if key.lower() == 'hidden']:
                if is_foreign:
                    del element.attrib[key]
                elif key != 'hidden':
                    element.set('hidden', element.attrib.pop(key))
        element_ids = {element.get('id'),
                       element.get('{http://www.w3.org/XML/1998/namespace}id')}
        for element_id in element_ids - {None, ""}:
            if element_id in seen_ids:
                # Duplicate stable ids would make SMIL references ambiguous.
                raise ValueError(f"Duplicate element id in spine document: {element_id}")
            seen_ids.add(element_id)
    if _is_hidden_element(root, excluded):
        return root, [], ""
    try:
        if _flow_name(root.tag, excluded) == 'html' and _has_direct_text(
                root, excluded, legacy_joined=legacy_joined):
            saw_body, _, in_head = _first_visible_body(root, excluded)
            if saw_body and (not in_head or excluded is _EXCLUDE_METADATA):
                # A chunk can span loose text and the body. Their only
                # common target is html, which cannot take a div wrapper.
                # Never coarsen across multiple bodies. Aligned timing
                # needs separate targets for each inline run.
                if (legacy_bodyless_root and not in_head
                        and sum(_flow_name(el.tag, excluded) == 'body' for el in root.iter()) == 1):
                    text = _visible_text(root, excluded, legacy_joined=legacy_joined)
                    return root, [{"fragment": root.get('id') or None,
                                   "text": text, "element": root}], text
                root = _get_loose_flow_root(root, excluded, legacy_joined=legacy_joined)
        # Give loose prose beside blocks its own target before assigning ids.
        pending = [(root, excluded, False, False, False)]
        while pending:
            el, policy, in_head, skip_titles, in_svg = pending.pop()
            policy = _get_flow_exclusions(el, policy)
            is_head = _is_head_element(el.tag, policy)
            if (_is_hidden_element(el, policy)
                    or _is_excluded_tag(el.tag, policy) and not is_head):
                continue
            in_head = in_head or is_head
            el_tag = _flow_name(el.tag, policy)
            in_svg = in_svg or el_tag == 'svg'
            skip_titles = skip_titles or (
                policy is _EXCLUDE_METADATA
                and in_head
                and el_tag == 'body')
            if ((policy is _XHTML_BODY_EXCLUDE or policy is _EXCLUDE_METADATA)
                    and _has_mixed_flow(el, policy, skip_titles=skip_titles, in_svg=in_svg,
                                        legacy_joined=legacy_joined)):
                projected = _get_loose_flow_root(
                    el, policy, skip_titles=skip_titles, in_svg=in_svg,
                    legacy_joined=legacy_joined)
                el.text, el[:] = projected.text, projected[:]
            pending.extend((child, policy, in_head, skip_titles, in_svg) for child in el)
        segments, _head_body = _get_chapter_segments(
            root, legacy_bodyless_root, excluded, legacy_joined=legacy_joined)
    except RecursionError as error:
        raise ValueError(f"Spine document is too deeply nested to segment: {path}") from error
    full_text = "\n".join(segment["text"] for segment in segments)
    return root, segments, full_text


def get_normalized_words(text):
    """NFKC + casefold tokenization (case/punctuation intentionally ignored)."""
    folded = unicodedata.normalize("NFKC", text or "").casefold()
    folded = folded.replace('\u2019', "'").replace('\u2018', "'")
    words = _WORDS_RE.findall(folded)
    if not any(not word.isascii() for word in words):
        return words
    # Han and kana have no spaces, so a whole run would be one "word" and a
    # chunk cut inside it could never match (#1844). Each Han or kana
    # character is its own token; the joined text is unchanged, so this
    # stays exact and keeps qwen_align's stream equal to "".join(words).
    from project import is_han_or_kana_letter
    split = []
    for word in words:
        if not any(is_han_or_kana_letter(ch) for ch in word):
            split.append(word)
            continue
        run = ""
        for ch in word:
            if is_han_or_kana_letter(ch):
                if run:
                    split.append(run)
                    run = ""
                split.append(ch)
            else:
                run += ch
        if run:
            split.append(run)
    return split


def is_wordless_epub_row(text):
    """A recorded punctuation row has frames but no aligner token."""
    return bool(text.strip()) and not get_token_key(text)


def _get_script_words(text, *, stream=False):
    """Keep one word position for each literal ampersand.

    The script matches "and", but a literal & occupies zero characters
    in Qwen's stream. Keep that slot when slicing a multi-paragraph row.
    """
    text = remove_silent_word_characters(get_epub_word_text(text))
    if '&' not in text:
        return get_normalized_words(text)
    from speech_policy import get_spoken_symbol
    words = []
    for index, part in enumerate(text.split('&')):
        if index:
            words.append('' if stream else get_spoken_symbol('&'))
        words.extend(get_normalized_words(part))
    return words


# For the book that is matched now: its sign rules (see get_inline_sign_text), and the spoken text of each text so far.
_matched_book = ContextVar("matched_book", default=(True, None))


def get_spoken_text(text):
    """The text as the TTS was asked to speak it.

    Script chunks are spoken after speech preparation (symbols verbalized,
    pronunciation respellings applied, #1844), so EPUB text is compared
    after the same preparation rather than raw. One function for both
    sides: the renderer and this mapper must never disagree about it.
    """
    from speech_text import get_speech_normalization
    contextual_breaks, texts = _matched_book.get()
    text, texts = text or "", {} if texts is None else texts
    if text not in texts:
        texts[text] = get_speech_normalization(text, contextual_breaks)["text"]
    return texts[text]


def get_former_entries(script_entries):
    """Return the takes with the words that their texts gave before #3831."""
    from speech_policy import SIGNS_OF_3768
    from speech_text import get_speech_normalization
    return [{**entry, "prepared_text": get_speech_normalization(entry["text"], SIGNS_OF_3768)["text"]}
            if "text" in entry else entry for entry in script_entries]


def get_entries_to_align(*, script_entries, **inputs):
    """Return the takes with the words that match the EPUB, because an aligner needs them before the build."""
    former = get_former_entries(script_entries)
    if former != script_entries:
        try:
            _build_from_either_html(script_entries=script_entries, **inputs)
        except (ValueError, ET.ParseError):
            return former
    return script_entries


def get_spoken_words(text):
    """Normalized words of :func:`get_spoken_text` (see get_normalized_words)."""
    return get_normalized_words(get_spoken_text(text))


def _describe_first_difference(source_words, chunk_words):
    """Name the first word where the EPUB and the spoken script disagree."""
    for position, (book, spoken) in enumerate(zip(source_words, chunk_words)):
        if book != spoken:
            context = " ".join(source_words[max(0, position - 3):position])
            return (f"first difference after {context!r}: EPUB {book!r}, spoken {spoken!r}"
                    if context else f"first difference: EPUB {book!r}, spoken {spoken!r}")
    if len(source_words) > len(chunk_words):
        return f"the spoken script ends before EPUB word {source_words[len(chunk_words)]!r}"
    return "the spoken script continues past the EPUB text"


_HIDDEN_WORDS_NOTE = " The EPUB hides"
# XML has no such character, so a chapter's own text cannot hold this mark.
_HIDDEN_MARK_RE = re.compile('\x01(\\d+)\x01')


def _scan_hidden_elements(read_chapter, path, media_type, legacy_joined, *, older_ruby=False):
    """Collect hidden/<template> word runs for one chapter without scanning visible words yet."""
    root, segments, _full = read_chapter(path, media_type=media_type, legacy_joined=legacy_joined)
    excluded = _get_excluded_tags(media_type)
    order = {id(segment["element"]): number for number, segment in enumerate(segments, 1)}
    hidden, after, started = [], {}, 0
    pending = [(root, excluded)]
    while pending:
        element, policy = pending.pop()
        policy = _get_flow_exclusions(element, policy)
        started = order.get(id(element), started)
        is_template = (_flow_name(element.tag, policy) == 'template'
                       and _is_excluded_tag(element.tag, policy))
        if _is_hidden_element(element, policy) or is_template:
            for node in element.iter():
                for key in [key for key in node.attrib if key.lower() in ('hidden', 'aria-hidden')]:
                    del node.attrib[key]
                if is_template and _flow_name(node.tag, policy) == 'template':
                    node.tag = f'{{{XHTML_NS}}}div'
            tail, element.tail = element.tail, None
            parent = ET.Element(f'{{{XHTML_NS}}}div')
            parent.append(element)
            words = get_spoken_words(_visible_text(
                parent, policy, legacy_joined=legacy_joined, older_ruby=older_ruby))
            # Hide it again from the text around it, and mark its place there.
            element.set('aria-hidden', 'true')
            element.tail = f'\x01{len(hidden)}\x01{tail or ""}'
            after.setdefault(started, []).append(len(hidden))
            hidden.append(words)
        elif _is_head_element(element.tag, policy) or not _is_excluded_tag(element.tag, policy):
            pending.extend((child, policy) for child in reversed(list(element)))
    return segments, excluded, hidden, after


def _place_hidden_runs(segments, excluded, hidden, after, legacy_joined, *, older_ruby=False):
    """Place collected hidden runs among a chapter's visible words."""
    visible, starts = [], []
    runs = [(0, hidden[mark]) for mark in after.get(0, ())]
    for number, segment in enumerate(segments, 1):
        starts.append(len(visible))
        if hidden:
            marked = _visible_text(
                segment["element"], _XHTML_BODY_EXCLUDE if segment.get("in_body") else excluded,
                skip_titles=bool(segment.get("skip_titles")), in_svg=bool(segment.get("in_svg")),
                legacy_joined=legacy_joined, older_ruby=older_ruby)
            if '\x01' in marked:
                pieces = _HIDDEN_MARK_RE.split(marked)
                parts = [get_spoken_words(piece) for piece in pieces[::2]]
                marks = [int(mark) for mark in pieces[1::2]]
                words = get_spoken_words(segment["text"])
                if [word for part in parts for word in part] != words:
                    # The element stands inside a word. Put its words after this segment.
                    parts, marks = [words], []
                for part, mark in zip_longest(parts, marks):
                    visible.extend(part)
                    if mark is not None:
                        runs.append((len(visible), hidden[mark]))
                inside = set(marks)
                runs.extend((len(visible), hidden[mark])
                            for mark in after.get(number, ()) if mark not in inside)
                continue
        visible.extend(get_spoken_words(segment["text"]))
        runs.extend((len(visible), hidden[mark]) for mark in after.get(number, ()))
    return visible, starts, runs


def _find_hidden_words(visible, runs, position, spoken, at, ends):
    """Find the script words at the first mismatch that the EPUB hides.

    ``position`` in ``visible`` and ``at`` in ``spoken`` name one place, and
    ``ends`` holds the end of each chunk in ``spoken``. Returns (start, end)
    in ``spoken``, or None when hidden text does not explain the mismatch.
    """
    while position < len(visible) and at < len(spoken) and visible[position] == spoken[at]:
        position += 1
        at += 1
    for offset, words in reversed(runs):
        # Visible text can repeat the start of the hidden text before it, as
        # after a hidden copy of a heading. The mismatch comes that much later.
        repeated = position - offset
        if not 0 <= repeated <= len(words):
            continue
        start, end = at - repeated, at - repeated + len(words)
        if (start >= 0 and spoken[start:end] == words
                and spoken[end:end + repeated] == visible[offset:position]):
            return start, end
        if repeated:
            continue
        # The user may have removed some of these chunks already. Look for
        # the others in order, and require the visible text after them.
        text = f" {' '.join(words + visible[position:])} "
        hidden_end = len(' '.join(words)) + 1
        cursor, end = 0, at
        for chunk_end in ends[bisect_right(ends, at):]:
            if chunk_end == end:
                continue
            part = f" {' '.join(spoken[end:chunk_end])} "
            found = text.find(part, cursor)
            if not 0 <= found < hidden_end:
                break
            cursor = found + len(part) - 1
            if cursor > hidden_end:
                end += text.count(' ', found, hidden_end)
                break
            end = chunk_end
        if end > at and (position == len(visible) or spoken[end:end + 1] == [visible[position]]):
            return at, end
    return None


def _describe_hidden_words(read_chapter, chapters, segment_index, script_entries, chunk, matched_words, *,
                           older_ruby=False):
    """Say what helps when the script holds words that the EPUB hides.

    ``chapters`` are the (path, media type, legacy_joined) rows of the last
    synchronized chapter and of those read after it. The mismatch is at
    ``segment_index`` of the last row, or at that chapter's end for None, ``matched_words``
    into ``chunk``. Returns '' when hidden text does not explain it.
    """
    visible, starts, runs, offset = [], [], [], 0
    try:
        scanned = [(*_scan_hidden_elements(read_chapter, *chapter, older_ruby=older_ruby), chapter[2])
                   for chapter in chapters]
        if not any(words for _, _, hidden, _, _ in scanned for words in hidden):
            return ""
        for chapter in scanned:
            offset = len(visible)
            words, starts, hidden_runs = _place_hidden_runs(*chapter, older_ruby=older_ruby)
            visible.extend(words)
            for place, hidden_words in hidden_runs:
                if runs and runs[-1][0] == offset + place:
                    runs[-1][1].extend(hidden_words)
                elif hidden_words:
                    runs.append((offset + place, list(hidden_words)))
    except RecursionError:
        # Segmenting skips a hidden element, however deep it is nested.
        return ""
    if not runs:
        return ""
    position = len(visible) if segment_index is None else offset + starts[segment_index]
    spoken, ends = [], []
    for entry in script_entries:
        spoken.extend(_get_script_words(entry["prepared_text"]))
        ends.append(len(spoken))
    found = _find_hidden_words(
        visible, runs, position, spoken, (ends[chunk - 1] if chunk else 0) + matched_words, ends)
    if found is None:
        return ""
    start, end = found
    first, last = bisect_right(ends, start), bisect_right(ends, end - 1)
    if first == last:
        chunks, those, whose = f"chunk {script_entries[first]['index'] + 1}", "that chunk", "its"
    else:
        chunks, those, whose = (f"chunks {script_entries[first]['index'] + 1} to "
                                f"{script_entries[last]['index'] + 1}"), "those chunks", "their"
    if start == (ends[first - 1] if first else 0) and end == ends[last]:
        note = f"the words in audio {chunks}, so the export leaves them out. Delete {those}"
    else:
        words = spoken[start:end]
        if len(words) > 12:
            words = words[:6] + ['...'] + words[-6:]
        note = (f"{' '.join(words)!r} in audio {chunks}, so the export leaves it out. "
                f"Take it out of {those} and generate {whose} audio again")
    return (f"{_HIDDEN_WORDS_NOTE} {note}. If an older version of the app imported this book, "
            "you can also import it again and generate a new script.")


_ALIGNMENT_EXACT_MAX_WORDS = 25_000
_ALIGNMENT_EXACT_MAX_PAIRS = 600_000
_ALIGNMENT_EXACT_MAX_DENSITY = 48
_ALIGNMENT_SAMPLE_BUDGET = 120


def _sample_alignment_windows(words, limit, windows=4):
    """Return evenly spaced contiguous windows summing to at most ``limit`` words."""
    if len(words) <= limit:
        return [words]
    if limit <= windows:
        return [words[:limit]]
    result = []
    span = len(words)
    base, extra = divmod(limit, windows)
    for idx in range(windows):
        size = base + (1 if idx < extra else 0)
        if not size:
            continue
        start = 0 if windows == 1 else (span - size) * idx // (windows - 1)
        result.append(words[start:start + size])
    return result


def get_word_alignment_score(source_words, script_words):
    """Simple ratio via difflib; high only when texts genuinely agree.

    Uses exact ``SequenceMatcher(..., autojunk=False)`` for normal book
    paragraphs. When heavy token repetition or huge inputs would trigger
    ``difflib``'s cubic blowup (#3763), scores proportional contiguous windows
    independently (avoiding artificial seam matches) so refusal hints finish
    in milliseconds.
    """
    import difflib
    from collections import Counter

    if not source_words and not script_words:
        return 1.0
    if not source_words or not script_words:
        return 0.0
    if source_words == script_words:
        return 1.0
    source_counts = Counter(source_words)
    script_counts = Counter(script_words)
    pairs = sum(count * script_counts[word]
                for word, count in source_counts.items()
                if word in script_counts)
    if not pairs:
        return 0.0
    total = len(source_words) + len(script_words)
    max_len = max(len(source_words), len(script_words))
    if (total <= _ALIGNMENT_EXACT_MAX_WORDS
            and pairs <= _ALIGNMENT_EXACT_MAX_PAIRS
            and pairs <= _ALIGNMENT_EXACT_MAX_DENSITY * max_len):
        return difflib.SequenceMatcher(
            None, source_words, script_words, autojunk=False).ratio()
    limit_a = min(
        len(source_words),
        max(1, round(_ALIGNMENT_SAMPLE_BUDGET * len(source_words) / total)),
    )
    limit_b = min(len(script_words), max(1, _ALIGNMENT_SAMPLE_BUDGET - limit_a))
    windows_a = _sample_alignment_windows(source_words, limit_a)
    windows_b = _sample_alignment_windows(script_words, limit_b, windows=len(windows_a))
    if len(windows_a) != len(windows_b):
        windows_a = [source_words[:limit_a]]
        windows_b = [script_words[:limit_b]]
    matched = 0
    sampled_total = 0
    for win_a, win_b in zip(windows_a, windows_b, strict=True):
        sampled_total += len(win_a) + len(win_b)
        matcher = difflib.SequenceMatcher(None, win_a, win_b, autojunk=False)
        matched += sum(block.size for block in matcher.get_matching_blocks())
    return (2.0 * matched / sampled_total) if sampled_total else 0.0


def _get_span_group(segment_words, first, script_words, cursor, *, carried=None,
                    title_words=None, interior_titles=None, allow_open_end=False, spine_segments=None,
                    source_normalizations=None, initial_consumed=None):
    """Smallest segment run from ``first`` that ends with a chunk boundary.

    Segments and chunks are consumed together until their concatenated
    words are equal and end at the same place, whatever the shape: the
    first chunk may overrun the first segment, or a later chunk may run
    on into the next segment (#1844). Returns
    ([(segment_index, word_start, word_end)], end_chunk, is_open,
    used_record_indexes, spoken_overrides), or
    (None, cursor, False, (), {}) when the words disagree or no common
    boundary is reached. ``initial_consumed`` is read-only input; the new
    consumed indexes and rewritten spoken texts are returned for the
    caller to commit only on success (Rule 17).

    ``allow_open_end``: when this document's segments run out while the
    last chunk still has words, the group stays open (``is_open``) for the
    next spine document to finish — a chapter split across files.
    ``carried`` = (group_first_chunk, book_words_already_matched) resumes
    such a group: word offsets continue from the previous document so
    one group keeps one word numbering across files.
    ``title_words`` (#2560) are a navigation label's words spoken at the
    start of the group's first chunk ahead of any segment: they must match
    those chunk words, no member owns them, and a lone segment they lead is
    returned as a group so its word window leaves them out. On a retry,
    interior_titles supplies extraction's exact insertions between segments.
    These words also fall outside both adjacent highlight windows.
    """
    if carried is not None:
        group_start, matched = carried
        spoken = [w for words in script_words[group_start:cursor] for w in words]
        book = spoken[:matched]
        checked = len(book)
    else:
        book, spoken = list(title_words or ()), []
        checked = 0
    members = []
    end = cursor
    trial_consumed = set(initial_consumed or ())
    local_overrides = {}

    def _try_words(candidate_words):
        nonlocal end, checked
        book.extend(candidate_words)
        while len(spoken) < len(book) and end < len(script_words):
            spoken.extend(script_words[end])
            end += 1
        common = min(len(book), len(spoken))
        if book[checked:common] != spoken[checked:common]:
            return False
        checked = common
        return len(spoken) >= len(book)

    for index in range(first, len(segment_words)):
        words = segment_words[index]
        if not words:
            continue
        if interior_titles and index > first:
            for label in interior_titles.get(index, ()):
                if not _try_words(get_spoken_words(label)):
                    return None, cursor, False, (), {}
        saved_book, saved_spoken, saved_end, saved_checked = (
            len(book), len(spoken), end, checked)
        if not _try_words(words):
            if not (source_normalizations and spine_segments is not None):
                return None, cursor, False, (), {}
            del book[saved_book:]
            del spoken[saved_spoken:]
            end, checked = saved_end, saved_checked
            mapped_text, used = map_recorded_source_normalizations(
                spine_segments[index]["text"], source_normalizations,
                consumed=trial_consumed)
            if not used:
                return None, cursor, False, (), {}
            mapped_spoken = get_spoken_text(mapped_text)
            mapped_words = get_normalized_words(mapped_spoken)
            if not mapped_words:
                trial_consumed.update(used)
                continue
            if not _try_words(mapped_words):
                return None, cursor, False, (), {}
            trial_consumed.update(used)
            local_overrides[index] = mapped_spoken
            words = mapped_words
        members.append((index, saved_book, saved_book + len(words)))
        if len(spoken) == len(book):
            # A lone segment exactly covered by whole chunks is the plain
            # case, not a group, unless it finishes a carried group.
            if len(members) > 1 or carried is not None or title_words:
                return members, end, False, trial_consumed, local_overrides
            return None, cursor, False, (), {}
    if allow_open_end and members and len(spoken) > len(book):
        return members, end, True, trial_consumed, local_overrides
    return None, cursor, False, (), {}


def _get_title_prefixed_groups(insertions, skipped_labels, segment_index, segment_words,
                               script_words, cursor, *, allow_span, spine_segments,
                               source_normalizations, initial_consumed):
    """Navigation labels spoken at the start of the chunk before their segment (#2560).

    The caller supplies only extracted insertions at this segment's start.
    Its text and any following segments must end on a real chunk boundary
    inside the document. Return every distinct fit so ambiguity can refuse.
    """
    chunk = script_words[cursor]
    found = []
    remaining = (tuple(get_spoken_words(label)) for label in insertions.get(segment_index, ()))
    # Earlier whole title chunks can consume separate insertions at this
    # boundary. The combined chunk needs an insertion still ahead of them.
    for skipped in skipped_labels:
        if not any(words == skipped for words in remaining):
            return found
    for words in dict.fromkeys(remaining):
        if not words or len(chunk) <= len(words) or tuple(chunk[:len(words)]) != words:
            continue
        members, end, _is_open, used, overrides = _get_span_group(
            segment_words, segment_index, script_words, cursor, title_words=words,
            interior_titles=insertions,
            spine_segments=spine_segments, source_normalizations=source_normalizations,
            initial_consumed=initial_consumed)
        if members and (allow_span or len(members) == 1):
            found.append((members, end, used, overrides))
    return found


_JOINED_WORDS_NOTE = (
    " The script has the same letters with other word breaks. If an older version of the app "
    "imported this book, import it again and generate a new script.")


def _describe_joined_words(segment_words, segment_index, spoken):
    """Say so when the script has the EPUB's letters but other word breaks (#3702)."""
    book = ''.join(word for words in segment_words[segment_index:segment_index + 20]
                   for word in words)
    said = ''.join(spoken)
    if not said or not (book.startswith(said) or said.startswith(book)):
        return ''
    return _JOINED_WORDS_NOTE


_TABLE_PARTS = {'table', 'thead', 'tbody', 'tfoot', 'tr', 'td', 'th', 'caption'}
_LIST_PARTS = {'ul', 'ol', 'dl', 'li', 'dt', 'dd'}
_GROUP_CONTAINER_TAGS = _TABLE_PARTS | _LIST_PARTS | {'details', 'fieldset'}


def _get_labels_before_words(labels, segment_words):
    """Move the navigation labels of a silent ornament to the next segment with words, or to the end."""
    moved = {}
    for index, names in sorted((labels or {}).items()):
        while index < len(segment_words) and not segment_words[index]:
            index += 1
        moved.setdefault(index, []).extend(names)
    return moved


def _get_structure_hint(elements):
    # Even a case mismatch in XML should tell the reader what to split.
    tags = {_local(el.tag).lower() for el in elements if _namespace(el.tag) == XHTML_NS}
    hints = []
    if tags & _TABLE_PARTS:
        hints.append("Split the chunk between table cells.")
    if tags & _LIST_PARTS:
        hints.append("Split the chunk between list items.")
    return " " + " ".join(hints) if hints else ""


class _LazyWords:
    """Compute spoken or script words per item on demand and cache each index."""
    __slots__ = ("_items", "_extract", "_cache")

    def __init__(self, items, extract):
        self._items = items
        self._extract = extract
        self._cache = {}

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self._items)))]
        if index < 0:
            index += len(self._items)
        if not 0 <= index < len(self._items):
            raise IndexError(index)
        words = self._cache.get(index)
        if words is None:
            words = self._extract(self._items[index])
            self._cache[index] = words
        return words

    def __iter__(self):
        for i in range(len(self._items)):
            yield self[i]


def _get_mismatch(message, chunk, words=0):
    """Return a refusal that records how many chunks, and words of the next one, fitted before it."""
    error = ValueError(message)
    error.fitted = (chunk, words)
    return error


def map_spine_to_chunks(spine_segments, script_entries, *, start=0, threshold=None, require_full_coverage=False,
                        allow_span=False, optional_titles=None, carry=None, allow_open_end=False,
                        source_normalizations=None, initial_consumed_normalizations=None,
                        allow_joined_title=False, get_inserted_titles=None, get_hidden_note=None):
    """Map each spine segment to a contiguous chunk range or fail closed.

    script_entries: [{index, prepared_text, start_frame, end_frame}]
    Matching is sequential and monotonic with exact normalized token
    coverage: similarity is only a search hint, never authority for
    different actual spoken text. A changed word fails even at high ratio.
    Coverage must be exact and contiguous from ``cursor``: leading,
    interior or trailing dropped chunks (including missing/corrupt clip
    rows, which never reach ``script_entries``) fail closed rather than
    fabricating positions. ``threshold`` is retained for backwards
    compatibility but ignored; exact coverage is the authority.

    Many chunks may form one segment (split). One chunk spanning
    multiple segments has no exact segment boundary and is refused
    explicitly with a spanning error — inventing sub-paragraph timing
    would fabricate positions. With ``allow_span`` (#1844) the smallest
    run of segments whose combined words end exactly on a chunk
    boundary becomes one span group instead: every member row carries
    the group's chunk range and frames plus ``span_group`` (the group's
    first chunk) and ``span_words`` (its [start, end) word offsets in
    the group's concatenated chunk words). No frame inside the group is
    invented here; callers either time members from aligned tokens or
    highlight the whole group as one block.

    ``optional_titles`` maps a segment index to navigation labels that
    script extraction may have spoken just before it (a TOC title it
    inserted because the chapter body has no matching heading). Only when
    that segment fails to map, and the chunk at the cursor is exactly one
    of those labels, is the chunk consumed with no highlight and the
    segment retried; a heading that is really in the text always maps
    first. For labels within a longer chunk, ``get_inserted_titles``
    supplies actual insertions at the segment start. When a label fits
    (#2560), the segment, or the smallest run of segments that ends on a
    chunk boundary, takes the whole chunk range; its rows carry
    ``span_words`` that leave the label's words out, so aligned timing
    never gives them to the text (:func:`_get_title_prefixed_groups`).

    Chunk-timed exports may also map a bodyless root's title and visible
    flow together when its title matches a navigation label, the first
    chunk starts with the title and some flow, and the contiguous chunks
    cover exactly the title followed by the flow.

    ``allow_open_end`` lets the last span group stay open when the
    document ends inside a chunk (a chapter split across files); its rows
    carry ``crosses_document``. Pass :func:`get_open_group_carry` of that
    mapping as ``carry`` for the next document, which finishes the group
    first. Only aligned (Qwen) timing can place such a split; chunk-timed
    builds refuse it.

    ``source_normalizations`` are recorded preprocessing rewrites; a segment
    that does not match its raw spine words is retried through the shared
    mapping helper and, when it matches, its rewritten spoken text is carried
    on the row as ``spoken_text``. ``initial_consumed_normalizations`` is
    read-only input; the returned consumed set is the caller's to carry into
    the next spine document (Rule 17).

    ``get_hidden_note`` takes a segment index, a chunk and the words already
    matched in it. It returns what a refusal at that place adds when the EPUB
    hides the script's words there (:func:`_describe_hidden_words`), or ''.

    Returns (mapping, end_cursor, consumed_normalizations), retaining each
    row's original segment_index.
    """
    if not spine_segments:
        raise ValueError("Spine document has no readable segments.")
    if not script_entries:
        raise ValueError("There are no script entries with audio to synchronize.")
    if not isinstance(start, int) or start < 0 or start > len(script_entries):
        raise ValueError("Spine mapping cursor is invalid.")
    script_words = _LazyWords(script_entries, lambda entry: _get_script_words(entry["prepared_text"]))
    # EPUB text is compared as it would be spoken (#1844), the way every
    # script chunk was: prepared_text is already speech-prepared.
    segment_words = _LazyWords(spine_segments, lambda segment: get_spoken_words(segment["text"]))
    inserted_titles = None
    skipped_labels = {}
    optional_titles = _get_labels_before_words(optional_titles, segment_words)
    mapping = []
    cursor = start
    segment_index = -1
    consumed = set(initial_consumed_normalizations or ())
    initial_consumed_count = len(consumed)

    def _append_group(members, group_start, group_end, crosses, still_open=False,
                      spoken_overrides=None):
        for member_index, word_start, word_end in members:
            member = spine_segments[member_index]
            row = {"fragment": member["fragment"], "text": member["text"],
                   "segment_index": member_index,
                   "chunk_indexes": list(range(group_start, group_end)),
                   "start_frame": script_entries[group_start]["start_frame"],
                   "end_frame": script_entries[group_end - 1]["end_frame"],
                   "span_group": group_start,
                   "span_words": (word_start, word_end)}
            if spoken_overrides and member_index in spoken_overrides:
                row["spoken_text"] = spoken_overrides[member_index]
            if crosses:
                row["crosses_document"] = True
            if still_open:
                row["open_group"] = True
            mapping.append(row)

    def _get_note(index, chunk, matched_words=0):
        return get_hidden_note(index, chunk, matched_words) if get_hidden_note is not None else ""

    def _match_chunks(target_words):
        combined = []
        for candidate in range(cursor, len(script_entries)):
            combined.extend(script_words[candidate])
            if len(combined) > len(target_words):
                return None
            if combined == target_words:
                return candidate + 1
        return None

    if carry is not None:
        # Finish the span group the previous spine document left open.
        group_start, matched = carry["group"], carry["matched_words"]
        if not (0 <= group_start < start <= len(script_entries)):
            raise ValueError("Spine mapping carry is invalid.")
        members, group_end, still_open, used, carry_overrides = _get_span_group(
            segment_words, 0, script_words, start, carried=(group_start, matched),
            allow_open_end=allow_open_end, spine_segments=spine_segments,
            source_normalizations=source_normalizations,
            initial_consumed=consumed)
        if not members:
            first_text = next((s["text"] for s, w in zip(spine_segments, segment_words) if w), "")
            raise _get_mismatch(
                f"A script chunk continues past the end of the previous EPUB file, but the "
                f"next file does not start with its remaining words (next file starts "
                f"{first_text[:80]!r}).{_get_note(0, group_start, matched)}", group_start, matched)
        consumed.update(used)
        _append_group(members, group_start, group_end, True, still_open,
                      spoken_overrides=carry_overrides)
        segment_index = members[-1][0]
        cursor = group_end
        if still_open:
            return mapping, cursor, consumed
    while segment_index + 1 < len(spine_segments):
        segment_index += 1
        segment = spine_segments[segment_index]
        source_words = segment_words[segment_index]
        if not source_words:
            # A separately recorded turn can use its own frames. A silent
            # ornament without a matching audio row keeps no highlight.
            if (cursor < len(script_entries) and not script_words[cursor]
                    and script_entries[cursor]["prepared_text"].strip() in
                    (segment["text"].strip(), get_spoken_text(segment["text"]).strip())):
                entry = script_entries[cursor]
                mapping.append({"fragment": segment["fragment"], "text": segment["text"],
                                "segment_index": segment_index, "chunk_indexes": [cursor],
                                "start_frame": entry["start_frame"], "end_frame": entry["end_frame"],
                                "wordless": True})
                cursor += 1
            continue
        if cursor >= len(script_entries):
            if source_normalizations:
                mapped_text, used = map_recorded_source_normalizations(
                    segment["text"], source_normalizations, consumed=consumed)
                if used and not get_spoken_words(mapped_text):
                    consumed.update(used)
                    continue
            raise _get_mismatch(
                f"No unambiguous synchronization for spine text: {segment['text'][:80]!r} "
                f"(script exhausted)", cursor)
        end_candidate = _match_chunks(source_words)
        mapped_spoken = None
        if end_candidate is None and source_normalizations:
            mapped_text, used = map_recorded_source_normalizations(
                segment["text"], source_normalizations, consumed=consumed)
            if used:
                candidate_spoken = get_spoken_text(mapped_text)
                mapped_words = get_normalized_words(candidate_spoken)
                if not mapped_words:
                    consumed.update(used)
                    continue
                end_candidate = _match_chunks(mapped_words)
                if end_candidate is not None:
                    consumed.update(used)
                    mapped_spoken = candidate_spoken
        if end_candidate is None and allow_joined_title and (title := segment.get("bodyless_title")):
            title_words = get_spoken_words(title)
            labels = optional_titles.get(segment_index, ())
            first_chunk = script_words[cursor]
            if (title_words and len(first_chunk) > len(title_words)
                    and first_chunk[:len(title_words)] == title_words
                    and any(title_words == get_spoken_words(label) for label in labels)):
                end_candidate = _match_chunks(title_words + source_words)
        if end_candidate is None:
            # A chunk runs on past this segment: the first chunk overruns
            # it, or a later chunk carries on into the next segment.
            members, group_end, still_open, used, group_overrides = (
                _get_span_group(segment_words, segment_index, script_words, cursor,
                                allow_open_end=allow_open_end,
                                spine_segments=spine_segments,
                                source_normalizations=source_normalizations,
                                initial_consumed=consumed)
                if allow_span else (None, cursor, False, (), {}))
            if not members and inserted_titles is None and get_inserted_titles is not None:
                # A span can reach a label several chunks past the cursor.
                # Cache the document's insertions independently of that cursor.
                inserted_titles = _get_labels_before_words(get_inserted_titles(), segment_words)
            if not members and allow_span and inserted_titles:
                # A single chunk can cover the preceding paragraph, an
                # inserted title and its paragraph. Require exact book order
                # and a real chunk boundary within this file.
                members, group_end, still_open, used, group_overrides = _get_span_group(
                    segment_words, segment_index, script_words, cursor,
                    interior_titles=inserted_titles, spine_segments=spine_segments,
                    source_normalizations=source_normalizations, initial_consumed=consumed)
            if members:
                consumed.update(used)
                _append_group(members, cursor, group_end, still_open, still_open,
                              spoken_overrides=group_overrides)
                segment_index = members[-1][0]
                cursor = group_end
                if still_open:
                    break
                continue
            titles = optional_titles.get(segment_index, ())
            actual_titles = (inserted_titles or {}).get(segment_index, ())
            skipped = skipped_labels.get(segment_index, ())
            if any(get_spoken_words(label) == script_words[cursor]
                   for label in (actual_titles or titles)[len(skipped):]):
                # An inserted navigation title was spoken here: its audio
                # plays without a highlight, then this segment is retried.
                skipped_labels.setdefault(segment_index, []).append(tuple(script_words[cursor]))
                cursor += 1
                segment_index -= 1
                continue
            prefixed = _get_title_prefixed_groups(
                inserted_titles or {}, skipped,
                segment_index, segment_words, script_words, cursor, allow_span=allow_span,
                spine_segments=spine_segments,
                source_normalizations=source_normalizations, initial_consumed=consumed)
            if len(prefixed) > 1:
                raise _get_mismatch(
                    f"More than one navigation label fits the start of audio chunk "
                    f"{script_entries[cursor]['index'] + 1} in book order before spine text "
                    f"{segment['text'][:80]!r}; refusing to choose one.", cursor)
            if prefixed:
                (members, group_end, used, group_overrides), = prefixed
                consumed.update(used)
                _append_group(members, cursor, group_end, False,
                              spoken_overrides=group_overrides)
                if len(members) == 1:
                    # A lone paragraph is an ordinary row; only its word
                    # window (which leaves the label's words out) is kept.
                    del mapping[-1]["span_group"]
                segment_index = members[-1][0]
                cursor = group_end
                continue
            element = segment.get("element")
            structure = _get_structure_hint(element.iter()) if element is not None else ""
            probe = [w for words in script_words[cursor:cursor + 3] for w in words]
            if len(probe) > len(source_words) and probe[:len(source_words)] == source_words:
                raise _get_mismatch(
                    f"One script chunk spans multiple spine segments "
                    f"(first spine text {segment['text'][:80]!r} continues beyond one segment); "
                    f"supported mapping is one segment per contiguous chunk range "
                    f"— re-split the chunk or re-align the script.{structure}"
                    f"{_get_note(segment_index, cursor)}", cursor, len(source_words))
            hint = get_word_alignment_score(source_words, probe) if probe else 0.0
            fitted = next((position for position, (book, spoken) in enumerate(zip(source_words, probe, strict=False))
                           if book != spoken), min(len(source_words), len(probe)))
            raise _get_mismatch(
                f"No unambiguous synchronization for spine text: {segment['text'][:80]!r} "
                f"(no exact contiguous normalized coverage; partial hint {hint:.2f}; "
                f"{_describe_first_difference(source_words, probe)}, "
                f"at audio chunk {script_entries[cursor]['index'] + 1} in book order){structure}"
                f"{_get_note(segment_index, cursor)}"
                f"{_describe_joined_words(segment_words, segment_index, script_words[cursor])}",
                cursor, fitted)
        chunk_indexes = list(range(cursor, end_candidate))
        row = {"fragment": segment["fragment"], "text": segment["text"],
               "segment_index": segment_index,
               "chunk_indexes": chunk_indexes,
               "start_frame": script_entries[cursor]["start_frame"],
               "end_frame": script_entries[end_candidate - 1]["end_frame"]}
        if mapped_spoken is not None:
            row["spoken_text"] = mapped_spoken
        mapping.append(row)
        cursor = end_candidate
    for label in optional_titles.get(len(segment_words), ()):
        if script_words[cursor:cursor + 1] == [get_spoken_words(label)]:
            cursor += 1  # Only a silent ornament follows this title in its file.
    if (cursor == start and not mapping and len(consumed) == initial_consumed_count
            and not any(is_scene_break_ornament(segment["text"]) for segment in spine_segments)):
        raise ValueError("No spine text could be synchronized.")
    if require_full_coverage:
        used = {index for row in mapping for index in row["chunk_indexes"]}
        first, last = min(used), max(used)
        gap = [i for i in range(first, last + 1) if i not in used]
        if gap:
            raise ValueError(f"Script entries {gap} have no unambiguous spine match; failing closed.")
        missing = [entry["index"] for entry in script_entries if entry["index"] not in used]
        if missing:
            raise ValueError(
                f"Script entries {missing} have no unambiguous spine match; failing closed.")
    return mapping, cursor, consumed


def _frame_to_ms(frame, sample_rate):
    return (frame * 1000 + sample_rate // 2) // sample_rate


def _format_clock_ms(ms):
    hours, rem = divmod(int(ms), 3600000)
    minutes, rem = divmod(rem, 60000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _parse_clock_ms(value):
    m = re.fullmatch(r"(\d+):(\d{2}):(\d{2})(?:\.(\d{1,3}))?", (value or "").strip())
    if not m:
        raise ValueError(f"Invalid SMIL clock value: {value!r}")
    hours, minutes, seconds = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if minutes > 59 or seconds > 59:
        raise ValueError(f"Invalid SMIL clock value: {value!r}")
    frac = (m.group(4) or "0").ljust(3, "0")
    return (hours * 3600 + minutes * 60 + seconds) * 1000 + int(frac)


def _clip_bounds_ms(mapping, sample_rate):
    """Ordered, non-overlapping (begin_ms, end_ms) at 1 ms SMIL quantum.

    A clip that collapses to zero or overlaps after rounding is
    refused: padding or shifting it would invent drifted durations.
    """
    bounds = []
    prev_end = None
    for row in mapping:
        begin = _frame_to_ms(int(row["start_frame"]), int(sample_rate))
        end = _frame_to_ms(int(row["end_frame"]), int(sample_rate))
        if prev_end is not None and begin < prev_end:
            raise ValueError(
                "SMIL clips overlap after 1 ms rounding (begin "
                f"{begin} ms is before previous end {prev_end} ms); refusing "
                "to shift clips and invent timing.")
        if end <= begin:
            raise ValueError(
                "SMIL clip is below the 1 ms clock quantum "
                f"({begin}-{end} ms); refusing to invent a 1 ms span.")
        bounds.append((begin, end))
        prev_end = end
    return bounds


def _overlay_duration_ms(mapping, sample_rate):
    return sum(end - begin for begin, end in _clip_bounds_ms(mapping, sample_rate))


def build_smil_document(mapping, audio_filename, sample_rate, *, existing_ids,
                        spine_relpath=None, smil_relpath=None):
    """Build one SMIL file for one spine document.

    ``spine_relpath`` is the XHTML path and ``smil_relpath`` the SMIL path
    (both archive-relative). ``text src`` resolves to the SPECIFIC citing
    XHTML file (e.g. ``ch1.xhtml#frag`` relative to the SMIL).
    """
    if not mapping:
        raise ValueError("SMIL document would be empty.")
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("SMIL sample rate is invalid.")
    bounds = _clip_bounds_ms(mapping, sample_rate)
    ET.register_namespace('', SMIL_NS)
    ET.register_namespace('epub', OPS_NS)
    root = ET.Element(f"{{{SMIL_NS}}}smil", version="3.0")
    body = ET.SubElement(root, f"{{{SMIL_NS}}}body")
    used = set(existing_ids or set())
    for position, (row, (begin_ms, end_ms)) in enumerate(zip(mapping, bounds), 1):
        fragment = row.get("fragment")
        if fragment is None:
            n = position
            while True:
                cand = f"aa2-p-{n:04d}"
                if cand not in used:
                    fragment = cand
                    break
                n += 1
        used.add(fragment)
        par = ET.SubElement(body, f"{{{SMIL_NS}}}par", id=f"aa2-par-{position:04d}")
        if spine_relpath is not None and smil_relpath is not None:
            smil_dir = str(PurePosixPath(smil_relpath).parent)
            spine_rel = (posixpath.relpath(spine_relpath, smil_dir)
                         if smil_dir != '.' else spine_relpath)
            text_src = f"{_encode_uri_path(spine_rel)}#{_encode_uri_fragment(fragment)}"
        else:
            text_src = f"#{_encode_uri_fragment(fragment)}"
        ET.SubElement(par, f"{{{SMIL_NS}}}text", src=text_src)
        ET.SubElement(par, f"{{{SMIL_NS}}}audio", src=_encode_uri_path(audio_filename),
                      clipBegin=_format_clock_ms(begin_ms),
                      clipEnd=_format_clock_ms(end_ms))
    return ET.tostring(root, encoding="unicode")


# --- Sentence-level fragments (#1844) ------------------------------------
# When aligned_rows is supplied, each mapped segment's source text is
# split into sentences and each sentence gets its own fragment id inside
# the mapped element. Element ids, inline markup and tails are
# preserved; every source character appears exactly once. The sentence
# splitter and span redistribution adapt ReadAloudMaker (MIT), with AA2
# remaining the authority for segment mapping and clip validation.


def _is_textless_element(node):
    if node.text:
        return False
    for child in node:
        if child.tail:
            return False
        if not _is_textless_element(child):
            return False
    return True


def _clone_atom(source, emitted_ids):
    clone = copy.deepcopy(source)
    clone.tail = None
    xml_id = "{http://www.w3.org/XML/1998/namespace}id"
    # Clone-local semantics (mirrors _inline_copy_attributes): id and
    # xml:id with the same value on one element are both kept; the
    # clone's ids are merged into emitted_ids only after the element.
    for element in clone.iter():
        clone_ids = set()
        for key in list(element.attrib.keys()):
            if key == "id" or key == xml_id:
                value = element.attrib[key]
                if value in emitted_ids:
                    del element.attrib[key]
                else:
                    clone_ids.add(value)
        emitted_ids.update(clone_ids)
    return clone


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
    readalong_export = sys.modules.get("readalong_export")
    max_retained_bytes = getattr(
        readalong_export, "MAX_RETAINED_EPUB_BYTES", _DEFAULT_MAX_RETAINED_EPUB_BYTES)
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
        from readalong_export import _open_retained_epub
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


def _svg_has_text(stream, cancel_check=None, resource=None, *,
                  max_bytes=None, compress_size=None, member=None):
    """Streaming SVG text probe with a bounded no-tree Expat parser.

    Uses ``xml.parsers.expat`` with lightweight callbacks (never a
    DOM/tree): text characters are inspected as events arrive, elements
    are not retained, and the stream is consumed in 64 KiB chunks under
    a tight per-member SVG byte cap (default :func:`_get_retained_svg_limit`)
    and expansion-ratio guard. Internal DTD entity declarations are
    validated by the shared :func:`_check_xml_entity_decl` policy and
    quadratic entity amplification is rejected before Expat expands
    attributes or text; bounded internal entities expand normally so
    markup inside entities matches ``ET.XMLParser``, while
    ``SkippedEntityHandler`` raises ``ET.ParseError`` on undeclared
    external-DTD entities. Malformed XML raises ``ET.ParseError``; a declaration
    Expat cannot honour raises ``EpubXmlEncodingError``.
    """
    limit = _get_retained_svg_limit() if max_bytes is None else max_bytes
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("SVG byte limit must be a positive integer.")
    if compress_size is not None and (
            isinstance(compress_size, bool) or not isinstance(compress_size, int) or compress_size < 0):
        raise ValueError("SVG compressed size must be a nonnegative integer.")

    def _read_chunk(size):
        if member is not None:
            return _read_member_chunk(stream, member, size)
        try:
            return stream.read(size)
        except _EXTRA_CORRUPT_ZIP_ERRORS as error:
            raise EpubCorruptStreamError('Corrupt EPUB ZSTANDARD stream') from error

    label = f": {resource}" if resource else ""
    first_limit = min(EPUB_XML_DECL_MAX_BYTES + 3, limit + 1)
    chunk = _read_chunk(first_limit)
    total_read = len(chunk)
    if total_read > limit:
        raise ValueError(f"SVG document exceeds {limit}-byte limit{label}.")
    if compress_size is not None and _exceeds_expansion_ratio(
            total_read, compress_size, EPUB_MAX_EXPANSION_RATIO):
        raise ValueError(f"SVG document has an excessive expansion ratio{label}.")
    if chunk:
        # Validate DTD entities before the markup refusal below can parse a damaged prefix.
        _validate_raw_xml_entities(chunk, resource)
        # ``partial``: this is a bounded slice, so a BOM-less UTF-16 document
        # cut mid code unit is not truncated input (review 6 NIT-2).
        refusal = get_epub_markup_refusal(chunk, resource, partial=True)
        if refusal is not None:
            raise refusal
        refusal = get_epub_declaration_refusal(chunk)
        if refusal is not None:
            raise refusal

    # Determine stream decoding mode matching Expat so non-ASCII entity names
    # (UTF-8, UTF-16, or declared single-byte codecs) match.
    if chunk.startswith(codecs.BOM_UTF16_LE):
        scan_codec, scan_skip = 'utf-16-le', 2
    elif chunk.startswith(codecs.BOM_UTF16_BE):
        scan_codec, scan_skip = 'utf-16-be', 2
    elif b'\x00' in chunk[:64] and len(chunk) >= 2:
        scan_codec = 'utf-16-le' if chunk[1] == 0 else 'utf-16-be'
        scan_skip = 0
    elif chunk.startswith(codecs.BOM_UTF8):
        scan_codec, scan_skip = 'utf-8', 3
    else:
        declared, present, unterminated = get_epub_declared_encoding(chunk)
        if present and declared and not unterminated and not is_unusable_epub_codec(declared):
            codec_name = codecs.lookup(declared).name
            scan_codec = 'utf-8' if codec_name in _UTF16_32_CODECS else codec_name
        else:
            scan_codec = 'utf-8'
        scan_skip = 0
    try:
        scan_decoder = codecs.getincrementaldecoder(scan_codec)('replace')
    except LookupError:
        scan_codec = 'utf-8'
        scan_decoder = codecs.getincrementaldecoder('utf-8')('replace')

    found = False
    text_depth = 0
    entities = {}
    entity_state = {"decls": 0, "value_bytes": 0, "str_entities": {}}
    seen_attlist_attrs = set()
    attlist_defaults = {}
    entity_growth = 0
    attlist_total_growth = 0
    attlist_decls = attributes = emitted_chars = 0
    entity_tail = ""
    current_chunk_text = ""
    current_window_tail = ""
    max_entity_token = 0
    chunk_start_offset = 0

    def _scan_entity_growth(raw_slice):
        nonlocal entity_growth, entity_tail, current_chunk_text, current_window_tail
        if not raw_slice:
            current_chunk_text = ""
            current_window_tail = entity_tail
            return
        piece = scan_decoder.decode(raw_slice, False)
        current_chunk_text = piece
        window = entity_tail + piece
        current_window_tail = window
        if not any(entities.values()):
            return
        str_entities = entity_state["str_entities"]
        for match in _XML_GENERAL_ENTITY_REF_RE.finditer(window):
            if match.end() <= len(entity_tail):
                continue
            add = str_entities.get(match.group(1), 0)
            if add:
                entity_growth += add
                if entity_growth > _MAX_XML_ENTITY_EXPANSION_BYTES:
                    raise UnsafeXmlEntityError(
                        f"XML entity expansion exceeds the safety limit{label}.")
        entity_tail = window[-max_entity_token:] if max_entity_token else ""

    def start_element(tag, attrs):
        nonlocal text_depth, entity_growth, attlist_total_growth, attributes
        attributes += len(attrs)
        if attributes > _get_attribute_limit(total_read):
            raise UnsafeXmlEntityError(
                f"XML ATTLIST default expansion exceeds the safety limit{label}.")
        local = tag.rsplit("}", 1)[-1]
        add = attlist_defaults.get(local, 0)
        if add:
            attlist_total_growth += add
            if any(entities.values()) or add >= _XML_ATTLIST_LITERAL_MIN_BYTES:
                entity_growth += add
                if entity_growth > _MAX_XML_ENTITY_EXPANSION_BYTES:
                    raise UnsafeXmlEntityError(
                        f"XML entity expansion exceeds the safety limit{label}.")
            if attlist_total_growth > max(_MAX_XML_ENTITY_EXPANSION_BYTES, total_read * 2):
                raise UnsafeXmlEntityError(
                    f"XML ATTLIST default expansion exceeds the safety limit{label}.")
        if local == "text":
            text_depth += 1

    def end_element(tag):
        nonlocal text_depth
        if tag.rsplit("}", 1)[-1] == "text":
            text_depth -= 1

    def char_data(data):
        nonlocal found, emitted_chars
        if entities:
            emitted_chars += len(data.encode("utf-8"))
            if emitted_chars > total_read + max(_MAX_XML_ENTITY_EXPANSION_BYTES, total_read * 2):
                raise UnsafeXmlEntityError(
                    f"XML entity expansion exceeds the safety limit{label}.")
        if text_depth and data and data.strip():
            found = True

    def skipped_entity(name, is_parameter_entity):
        if is_parameter_entity:
            return
        # Undeclared, for example &nbsp; under an external DTD: malformed, as in the tree parser.
        raise ET.ParseError(f"undefined entity &{name};{label}")

    def entity_decl(name, is_parameter_entity, value, _base, system_id, public_id, notation_name):
        nonlocal max_entity_token, entity_growth, entity_tail
        is_new = name not in entity_state["str_entities"]
        _check_xml_entity_decl(
            entities, entity_state, name, is_parameter_entity, value,
            system_id, public_id, notation_name, resource)
        if is_parameter_entity:
            return
        max_entity_token = max(max_entity_token, len(name) + 2)
        add = entity_state["str_entities"].get(name, 0)
        if is_new and add > 0:
            refs = current_chunk_text.count(f"&{name};")
            if refs:
                entity_growth += refs * add
                if entity_growth > _MAX_XML_ENTITY_EXPANSION_BYTES:
                    raise UnsafeXmlEntityError(
                        f"XML entity expansion exceeds the safety limit{label}.")
            entity_tail = current_window_tail[-max_entity_token:] if max_entity_token else ""

    def attlist_decl(elname, attname, _typ, default, _required):
        nonlocal attlist_decls
        attlist_decls += 1
        if attlist_decls > _MAX_XML_ATTRIBUTE_DECLARATIONS:
            raise UnsafeXmlEntityError(f"XML document declares too many attributes{label}.")
        if default is None:
            return
        key = (elname, attname)
        if key in seen_attlist_attrs:
            return
        seen_attlist_attrs.add(key)
        local = elname.rsplit(":", 1)[-1]
        dbytes = len(default.encode("utf-8")) + max(
            0, len(attname.encode("utf-8")) - _XML_ATTLIST_FREE_NAME_BYTES)
        total = attlist_defaults.get(local, 0) + dbytes
        attlist_defaults[local] = total
        if total > _MAX_XML_ENTITY_EXPANSION_BYTES:
            raise UnsafeXmlEntityError(
                f"XML ATTLIST default expansion exceeds the safety limit{label}.")

    parser = expat.ParserCreate(
        encoding=get_epub_xml_parser_encoding(chunk),
        namespace_separator="}",
    )
    _tighten_expat_amplification(parser)
    # Expat 2.6 delays a long token. The entity handler could then run megabytes
    # after its declaration, and the references in between would go uncounted.
    if hasattr(parser, "SetReparseDeferralEnabled"):
        parser.SetReparseDeferralEnabled(False)
    parser.StartElementHandler = start_element
    parser.EndElementHandler = end_element
    parser.CharacterDataHandler = char_data
    parser.EntityDeclHandler = entity_decl
    parser.AttlistDeclHandler = attlist_decl
    parser.SkippedEntityHandler = skipped_entity

    # Feed the FULL document before final Parse(b"", True): an early-found text
    # element must not turn close into an incomplete-document ParseError.
    try:
        while True:
            if cancel_check is not None and cancel_check():
                raise _ExportCancelledError("EPUB read-aloud cancelled.")
            if not chunk:
                break
            scan_slice = chunk[scan_skip:] if chunk_start_offset == 0 and scan_skip else chunk
            _scan_entity_growth(scan_slice)
            parser.Parse(chunk, False)
            chunk_start_offset += len(chunk)
            # Growing reads keep the time linear when one token spans many of them.
            next_limit = min(max(64 * 1024, min(total_read // 2, 1024 * 1024)),
                             limit - total_read + 1)
            chunk = _read_chunk(next_limit)
            total_read += len(chunk)
            if total_read > limit:
                raise ValueError(f"SVG document exceeds {limit}-byte limit{label}.")
            if (compress_size is not None
                    and _exceeds_expansion_ratio(
                        total_read, compress_size, EPUB_MAX_EXPANSION_RATIO)):
                raise ValueError(f"SVG document has an excessive expansion ratio{label}.")
        parser.Parse(b"", True)
    except expat.ExpatError as error:
        if error.code == _EXPAT_AMPLIFICATION_ERROR or 'amplification' in str(error).lower():
            raise UnsafeXmlEntityError(
                f"XML entity expansion exceeds the safety limit{label}.") from error
        parse_error = ET.ParseError(str(error))
        parse_error.code = error.code
        parse_error.position = (error.lineno, error.offset)
        raise parse_error from error
    except (LookupError, ValueError) as error:
        # An Expat refusal class that remains (an unknown name or a codec it
        # cannot stream) is the same malformed input as at the tree sites, so
        # callers can skip it (Rule 15).
        refusal = get_epub_encoding_refusal(error)
        if refusal is not None:
            raise refusal from error
        raise
    return found


def _stream_retained_member(source_archive, out_archive, name, cancel_check=None,
                            *, max_bytes=None, max_ratio=EPUB_MAX_EXPANSION_RATIO,
                            compress_type=zipfile.ZIP_DEFLATED):
    """Stream one retained asset with known-size ZipInfo and ratio/size caps.

    Supplying the declared ``file_size`` lets zipfile choose ZIP64
    headers correctly for large members (the supported known-size
    API); unknown-size streaming would fail above ZIP64_LIMIT.
    Payload is copied in 1 MiB chunks with cancellation polls, byte-budget
    checks, and per-chunk expansion-ratio enforcement — never a whole-asset
    RAM copy.
    """
    if not isinstance(name, str) or not name or not is_safe_epub_member_name(name):
        raise ValueError("Unsafe EPUB archive member: %s" % name)
    budget = _get_retained_archive_limit() if max_bytes is None else max_bytes
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("Retained EPUB stream budget must be a nonnegative integer.")
    _validate_max_ratio(max_ratio)
    info = source_archive.getinfo(name)
    _validate_zip_member_entry(info, allow_directory=False, max_ratio=max_ratio)
    if info.file_size > budget:
        raise ValueError("Retained EPUB expands beyond the archive limit.")
    zinfo = zipfile.ZipInfo(name, date_time=info.date_time)
    zinfo.compress_type = compress_type
    zinfo.file_size = info.file_size
    zinfo.compress_size = 0
    zinfo.header_offset = 0
    zinfo.internal_attr = info.internal_attr
    zinfo.external_attr = info.external_attr
    zinfo.create_system = info.create_system
    copy_cap = min(info.file_size, budget)
    with source_archive.open(info) as src, out_archive.open(
            zinfo, 'w', force_zip64=info.file_size > zipfile.ZIP64_LIMIT) as dst:
        copied = 0
        while True:
            if cancel_check is not None and cancel_check():
                raise _ExportCancelledError("EPUB read-aloud cancelled.")
            step = min(1024 * 1024, copy_cap - copied + 1)
            block = _read_member_chunk(src, info, step)
            if not block:
                break
            copied += len(block)
            if copied > info.file_size:
                raise ValueError("EPUB archive member disagrees with its declared size: %s" % name)
            if copied > budget:
                raise ValueError("Retained EPUB expands beyond the archive limit.")
            if _exceeds_expansion_ratio(copied, info.compress_size, max_ratio):
                raise ValueError("Retained EPUB member has an excessive expansion ratio: %s" % name)
            dst.write(block)
        if copied != info.file_size:
            raise ValueError("EPUB archive member disagrees with its declared size: %s" % name)
    return copied


def _inline_events(element, excluded=_XHTML_EXCLUDE, *, skip_titles=False, in_svg=False,
                   legacy_joined=False):
    """Flatten one segment element into text/open/close/atom events.

    Block or container descendants make the structure ambiguous for
    sentence spans; those refuse explicitly instead of risking a
    malformed book. Textless inline elements (img/br, empty <em>, and
    metadata/script/style) surface as atoms so they survive redistribution
    exactly once; their tails remain separate text events.

    A hidden element is skipped exactly like ``_EXCLUDE``, so it emits no
    atom and no clone. Adjacent text events are coalesced: removing the
    hidden element leaves its text node's tail next to the preceding text,
    where the same document with the hidden subtrees physically deleted has
    one text node. Coalescing makes the event stream match that document
    event for event, without changing any emitted span.
    """
    events = []
    labels = ForeignLabelSpacing(html=excluded is _EXCLUDE_METADATA)
    flow_blocks = _LEGACY_FLOW_BLOCKS if legacy_joined else _FLOW_BLOCKS

    def add_text(value, in_ruby):
        # Soft spaces count in sentence offsets but have no source to clone.
        if not in_ruby and labels.consume_text(value):
            events.append(("space", None))
        if events and events[-1][0] == "text":
            events[-1] = ("text", events[-1][1] + value)
        else:
            events.append(("text", value))

    def mark_empty_boundaries(node, depth):
        # Even a textless subtree can separate two runs inside a larger
        # graphic. Keep it as one atom when reconstructing the document.
        labels.start_element(depth, _namespace(node.tag), _local(node.tag))
        for child in node:
            if not ((skip_titles and _is_title_element(child.tag, excluded))
                    or _is_excluded_tag(child.tag, excluded)
                    or _is_hidden_element(child, excluded)):
                mark_empty_boundaries(child, depth + 1)
        labels.end_element(depth)

    def walk(node, depth, in_ruby=False, in_svg=False):
        in_svg = in_svg or _flow_name(node.tag, excluded) == 'svg'
        if not in_ruby and (excluded is _XHTML_BODY_EXCLUDE or excluded is _EXCLUDE_METADATA):
            labels.start_element(depth, _namespace(node.tag), _local(node.tag))
        if node.text:
            add_text(node.text, in_ruby)
        for child in node:
            tag = _flow_name(child.tag, excluded)
            if (_is_skipped_title(child.tag, excluded, skip_titles=skip_titles, in_svg=in_svg)
                    or _is_excluded_tag(child.tag, excluded)
                    or not isinstance(child.tag, str)):
                events.append(("atom", child))
            elif _is_hidden_element(child, excluded):
                # A hidden subtree carries no spoken text. Skip it exactly
                # like _EXCLUDE in _visible_pieces: no atom and no clone, so
                # the span output matches origin/main on the tree with the
                # hidden subtrees physically removed (only the tail stays).
                pass
            elif tag in flow_blocks:
                raise ValueError(
                    "Sentence spans are unsupported inside a coarsened "
                    "container with nested blocks; refusing to guess.")
            elif _is_textless_element(child):
                if not in_ruby and (excluded is _XHTML_BODY_EXCLUDE or excluded is _EXCLUDE_METADATA):
                    mark_empty_boundaries(child, depth + 1)
                kind = ("break" if _is_xhtml_break(child.tag, excluded, legacy_joined=legacy_joined)
                        else "atom")
                events.append((kind, child))
            else:
                # Keep every source character for cloning, but let only
                # the spoken form affect the surrounding label gaps.
                ruby = not in_ruby and tag == RUBY_TAG
                if ruby:
                    space, _ = labels.consume_ruby(
                        _collect_ruby_element(
                            child, excluded, skip_titles=skip_titles, in_svg=in_svg))
                    if space:
                        events.append(("space", None))
                if not legacy_joined and tag == 'option':
                    events.append(("space", None))
                events.append(("open", child))
                walk(child, depth + 1, in_ruby or ruby, in_svg)
                events.append(("close", child))
                if not legacy_joined and tag == 'option':
                    events.append(("space", None))
            if child.tail:
                add_text(child.tail, in_ruby)
        if not in_ruby:
            labels.end_element(depth)

    walk(element, 0, False, in_svg)
    return events


def _inline_copy_attributes(source, destination, emitted_ids):
    """Copy element attributes into a clone.

    First clone wins per id value so redistribution never duplicates
    an id. Within one clone, id+lines with the same value (id="x"
    and xml:id="x" on one element) are both kept, so `emitted_ids`
    records clone-local values and merges them afterwards.
    """
    clone_ids = set()
    for key, value in source.attrib.items():
        id_like = (key == "id"
                   or key == "{http://www.w3.org/XML/1998/namespace}id")
        if id_like and value in emitted_ids:
            continue
        if id_like:
            clone_ids.add(value)
        destination.set(key, value)
    emitted_ids.update(clone_ids)


def _event_index(events):
    """Index events by text cursor with inline-stack snapshots (bisect)."""
    if len(events) > MAX_INLINE_STACK_CELLS:
        raise ValueError("Sentence inline event count exceeds its stack work budget.")
    infos = []
    cursor = 0
    stack = []
    positions = []
    stack_cells = 0
    for kind, value in events:
        stack_cells += len(stack)
        if stack_cells > MAX_INLINE_STACK_CELLS:
            raise ValueError("Sentence inline stack exceeds its work budget.")
        if kind == "text":
            infos.append({"kind": kind, "value": value, "pos": cursor,
                          "end": cursor + len(value), "stack": tuple(stack)})
            positions.append(cursor)
            cursor += len(value)
        elif kind == "open":
            infos.append({"kind": kind, "value": value, "pos": cursor,
                          "end": cursor, "stack": tuple(stack)})
            positions.append(cursor)
            stack.append(value)
        elif kind == "close":
            infos.append({"kind": kind, "value": value, "pos": cursor,
                          "end": cursor, "stack": tuple(stack)})
            positions.append(cursor)
            if stack and stack[-1] is value:
                stack.pop()
        else:
            infos.append({"kind": kind, "value": value, "pos": cursor,
                          "end": cursor, "stack": tuple(stack)})
            positions.append(cursor)
            if kind in ("break", "space"):
                cursor += 1
    return infos, cursor, positions


def _get_span_event_range(infos, flat_len, positions, start, end):
    """Return ``(first, last)`` event indexes overlapping ``[start, end)``."""
    import bisect as _bisect
    first = _bisect.bisect_left(positions, start)
    if first > 0:
        prev = infos[first - 1]
        if prev["kind"] == "text" and prev["end"] > start and prev["pos"] < end:
            first -= 1
    last = None
    probe = first
    while probe < len(infos):
        info = infos[probe]
        if info["kind"] == "text":
            if info["end"] > start and info["pos"] < end:
                last = probe
            elif info["pos"] >= end:
                break
        else:
            if start <= info["pos"] < end:
                last = probe
            elif info["pos"] == flat_len and end == flat_len and start <= info["pos"]:
                last = probe
            elif info["pos"] >= end:
                break
        probe += 1
    return first, last


def _emit_sentence_span(element, events, start, end, span_id, emitted_ids,
                        indexed=None, clone_budget=None):
    from xml.sax.saxutils import escape
    if clone_budget is None:
        clone_budget = MAX_SENTENCE_CLONE_BYTES
    clone_bytes = 0
    def charge(size):
        nonlocal clone_bytes
        if clone_bytes + size > clone_budget:
            raise ValueError("Sentence inline clone expansion exceeds its byte budget.")
        clone_bytes += size

    charge(128 + len(span_id.encode("utf-8")))
    span = ET.Element(f"{{{XHTML_NS}}}span")
    span.set("id", span_id)
    emitted_ids.add(span_id)

    if indexed is None:
        indexed = _event_index(events)
    infos, flat_len, positions = indexed

    first, last = _get_span_event_range(infos, flat_len, positions, start, end)
    if last is None:
        return None, clone_bytes

    source_stack = list(infos[first]["stack"])
    output_stack = []
    emitted = False

    def container():
        return output_stack[-1][1] if output_stack else span

    def append_text(value):
        charge(len(escape(value).encode("utf-8")))
        node = container()
        if len(node):
            node[-1].tail = (node[-1].tail or "") + value
        else:
            node.text = (node.text or "") + value

    def sync():
        common = 0
        while (common < len(output_stack) and common < len(source_stack)
               and output_stack[common][0] is source_stack[common]):
            common += 1
        del output_stack[common:]
        for source in source_stack[common:]:
            # Charge before cloning. A standalone empty-node serialization
            # includes all escaped attributes and namespace overhead; extra
            # room covers the closing tag once the node contains children.
            empty = ET.Element(source.tag, source.attrib)
            charge(len(ET.tostring(empty, encoding="utf-8"))
                   + len(str(source.tag).encode("utf-8")) + 128)
            created = ET.SubElement(container(), source.tag)
            _inline_copy_attributes(source, created, emitted_ids)
            output_stack.append((source, created))

    for probe in range(first, last + 1):
        info = infos[probe]
        kind, value = info["kind"], info["value"]
        if kind == "text":
            seg_start = info["pos"]
            seg_end = info["end"]
            if seg_end > start and seg_start < end:
                sync()
                first_off = max(start, seg_start) - seg_start
                last_off = min(end, seg_end) - seg_start
                append_text(value[first_off:last_off])
                emitted = True
        elif kind == "open":
            source_stack.append(value)
        elif kind == "close":
            if output_stack and output_stack[-1][0] is value:
                output_stack.pop()
            if source_stack and source_stack[-1] is value:
                source_stack.pop()
        elif kind in ("atom", "break"):
            sync()
            charge(len(ET.tostring(value, encoding="utf-8")) + 128)
            clone = _clone_atom(value, emitted_ids)
            container().append(clone)
            output_stack.append((value, clone))
            output_stack.pop()
            emitted = True

    return (span if emitted else None), clone_bytes


def _validated_aligned_row(aligned_rows, index):
    if aligned_rows is None or index >= len(aligned_rows):
        raise ValueError("Qwen alignment is incomplete; refusing to mix timings.")
    aligned = aligned_rows[index]
    if not isinstance(aligned, dict) or not isinstance(aligned.get("tokens"), list):
        raise ValueError("Qwen alignment is incomplete; refusing to mix timings.")
    return aligned["tokens"]


_SPAN_WRAP_REFUSED_TAGS = {'li', 'dt', 'dd', 'tr', 'td', 'th', 'caption', 'thead', 'tbody',
                           'tfoot', 'figcaption', 'summary', 'legend', 'option'}
# Block containers that may be split in two around a chunk's blocks (#1844).
_SPAN_SPLIT_TAGS = {'div', 'section', 'article', 'main', 'aside', 'blockquote'}
# Containers whose content model accepts a <div> wrapper.
_SPAN_WRAP_PARENT_TAGS = {'body', 'div', 'section', 'article', 'main', 'header', 'footer',
                          'aside', 'blockquote', 'figure', 'nav', 'fieldset',
                          'center', 'details', 'form', 'search', 'dialog'}


def _apply_span_group_wrappers(root, segments, mapping, assigned, excluded=_XHTML_EXCLUDE):
    """Collapse each chunk span group into one row on a single target.

    Use a whole table or list part directly when it contains exactly the
    group's blocks in order. A div around cells or items would be invalid,
    and repeating the group's audio on each block would replay it.

    CPU (chunk-timed) mode only (#1844): the group's blocks are
    highlighted together for the group's real chunk frames; nothing
    inside the group is timed. Mutates ``root`` (container splits and
    wrapper insertion) and reserves the wrapper id in ``assigned``. The
    wrapper goes inside the blocks' nearest common container, around the
    consecutive children that hold them (so a heading nested in its own
    div still groups with the next paragraph). When the chunk's blocks
    open or close a container that also holds other blocks (a heading
    followed by one div holding the whole chapter), that container is
    split in two first: the copy keeps its tag and attributes except the
    id. It refuses, naming the rule and the tag outline (never book
    text), when a wrapper would still take text from outside the group
    or the container cannot take a div.
    """
    parents = {child: parent for parent in root.iter() for child in parent}
    # Ignore silent dividers, but a separately timed ornament must
    # keep its own highlight.
    segment_elements = (
        {id(segment["element"]) for segment in segments if get_spoken_words(segment["text"])}
        if any(row.get("span_group") is not None for row in mapping) else set())
    segment_elements.update(id(segments[row["segment_index"]]["element"])
                            for row in mapping if row.get("wordless"))
    xml_id = "{http://www.w3.org/XML/1998/namespace}id"

    group_number = 0

    def _prepare_group_target(target):
        nonlocal group_number
        fragment = target.get("id") or target.get(xml_id)
        if not fragment:
            group_number += 1
            while f"aa2-g-{group_number:04d}" in assigned:
                group_number += 1
            fragment = f"aa2-g-{group_number:04d}"
            assigned.add(fragment)
        target.set("id", fragment)
        return fragment

    def _chain(el):
        chain = [el]
        while chain[-1] in parents:
            chain.append(parents[chain[-1]])
        return chain[::-1]

    def _segment_ids_under(el):
        return {id(node) for node in el.iter() if id(node) in segment_elements}

    def _outline(el):
        classes = (el.get("class") or "").split()
        return _local(el.tag) + ("." + classes[0] if classes else "")

    def _split_off(container, member_ids, at_start):
        """Move the group's blocks at one end of ``container`` into a copy."""
        if _flow_name(container.tag, excluded) not in _SPAN_SPLIT_TAGS or container not in parents:
            return container
        kids = list(container)
        held = [i for i, kid in enumerate(kids) if id(kid) in member_ids]
        if not held:
            return container
        cut = held[-1] + 1 if at_start else held[0]
        moved = kids[:cut] if at_start else kids[cut:]
        if not moved or len(moved) == len(kids):
            return container
        if any(_segment_ids_under(kid) - member_ids for kid in moved):
            return container
        copy = ET.Element(container.tag, {key: value for key, value in container.attrib.items()
                                          if key not in ("id", xml_id)})
        for kid in moved:
            container.remove(kid)
            copy.append(kid)
            parents[kid] = copy
        holder = parents[container]
        position = list(holder).index(container)
        if at_start:
            copy.text, container.text = container.text, None
            holder.insert(position, copy)
        else:
            copy.tail, container.tail = container.tail, None
            holder.insert(position + 1, copy)
        parents[copy] = holder
        return copy

    out = []
    index = 0
    while index < len(mapping):
        row = mapping[index]
        if row.get("span_group") is None:
            out.append(row)
            index += 1
            continue
        group = [row]
        while index + len(group) < len(mapping) and \
                mapping[index + len(group)].get("span_group") == row["span_group"]:
            group.append(mapping[index + len(group)])
        index += len(group)
        elements = [segments[member["segment_index"]]["element"] for member in group]
        member_ids = {id(el) for el in elements}
        chains = [_chain(el) for el in elements]
        depth = 0
        while (all(len(chain) > depth + 1 for chain in chains)
               and len({id(chain[depth]) for chain in chains}) == 1):
            depth += 1
        parent = chains[0][depth - 1] if depth else None
        combined = {"text": " ".join(member["text"] for member in group),
                    "segment_index": row["segment_index"],
                    "chunk_indexes": list(row["chunk_indexes"]),
                    "start_frame": row["start_frame"], "end_frame": row["end_frame"],
                    "span_group": row["span_group"]}
        if (parent is not None and _namespace(parent.tag) == XHTML_NS
                and _flow_name(parent.tag, excluded) in _GROUP_CONTAINER_TAGS
                and [node for node in parent.iter() if id(node) in segment_elements] == elements):
            out.append(dict(combined, fragment=_prepare_group_target(parent)))
            continue
        tops = [chain[depth] for chain in chains]
        if parent is not None and tops[0] is not tops[-1]:
            first_top, last_top = tops[0], tops[-1]
            new_last = _split_off(last_top, member_ids, at_start=True)
            new_first = _split_off(first_top, member_ids, at_start=False)
            tops = [new_first if top is first_top else new_last if top is last_top else top
                    for top in tops]
        children = list(parent) if parent is not None else []
        positions = [children.index(top) if top in children else -1 for top in tops]
        wrapped = set()
        if parent is not None and -1 not in positions:
            for child in children[positions[0]:positions[-1] + 1]:
                wrapped |= _segment_ids_under(child)
        reason = None
        if parent is None or -1 in positions or positions != sorted(positions):
            reason = "the blocks share no container in reading order"
        elif _flow_name(parent.tag, excluded) not in _SPAN_WRAP_PARENT_TAGS:
            reason = f"their shared container <{_local(parent.tag)}> cannot hold a wrapper"
        elif any(_flow_name(top.tag, excluded) in _SPAN_WRAP_REFUSED_TAGS for top in tops):
            reason = "a block is a list item or table part"
        elif wrapped != member_ids:
            foreign = [node for child in children[positions[0]:positions[-1] + 1]
                       for node in child.iter() if id(node) in wrapped - member_ids]
            reason = ("a wrapper would also take text from outside this chunk ("
                      + ", ".join(_outline(node) for node in foreign[:5]) + ")")
        if reason is not None:
            layout = []
            for top in dict.fromkeys(tops):
                inside = [el for el in elements if el is top or top in _chain(el)]
                path = _outline(top) if inside == [top] else \
                    _outline(top) + " > " + "/".join(dict.fromkeys(_outline(el) for el in inside))
                blocks = len(_segment_ids_under(top))
                if blocks > len(inside):
                    path += f" (holds {blocks} text blocks, {len(inside)} in this chunk)"
                layout.append(path)
            where = _outline(parent) if parent is not None else "?"
            structure = _get_structure_hint(node for chain in chains for node in chain)
            raise ValueError(
                f"One script chunk spans multiple spine segments that cannot be grouped under one wrapper "
                f"(first spine text {row['text'][:80]!r}): {reason}. Layout inside {where}: "
                f"{' + '.join(layout)}.{structure} Re-split the chunk or use Qwen mode.")
        wrapper = ET.Element(f"{{{XHTML_NS}}}div")
        first, last = positions[0], positions[-1]
        for child in children[first:last + 1]:
            parent.remove(child)
            wrapper.append(child)
            parents[child] = wrapper
        parent.insert(first, wrapper)
        parents[wrapper] = parent
        out.append(dict(combined, fragment=_prepare_group_target(wrapper)))
    return out


def _merge_svg_sentence_spans(spans_out, indexed, excluded=_XHTML_EXCLUDE):
    """Merge sentence spans that share an outermost visible SVG-namespace element."""
    if len(spans_out) <= 1:
        return spans_out
    infos, flat_len, positions = indexed

    def outermost_svg(stack):
        for ancestor in stack:
            if (_flow_name(ancestor.tag, excluded) == 'svg'
                    or _namespace(ancestor.tag) == 'http://www.w3.org/2000/svg'):
                return id(ancestor)
        return None

    svg_span_bounds = {}
    for idx, (start, end, _fs, _fe) in enumerate(spans_out):
        first, last = _get_span_event_range(infos, flat_len, positions, start, end)
        if last is None:
            continue
        for info in infos[first:last + 1]:
            kind = info["kind"]
            if (kind == "text" and info["end"] > start and info["pos"] < end) or kind in ("atom", "break"):
                svg_id = outermost_svg(info["stack"])
                if svg_id is not None:
                    lo, hi = svg_span_bounds.get(svg_id, (idx, idx))
                    svg_span_bounds[svg_id] = (min(lo, idx), max(hi, idx))
    intervals = sorted((lo, hi) for lo, hi in svg_span_bounds.values() if lo < hi)
    if not intervals:
        return spans_out
    merged = [intervals[0]]
    for lo, hi in intervals[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    result = []
    cursor = 0
    for lo, hi in merged:
        result.extend(spans_out[cursor:lo])
        result.append((spans_out[lo][0], spans_out[hi][1], spans_out[lo][2], spans_out[hi][3]))
        cursor = hi + 1
    result.extend(spans_out[cursor:])
    return result


def _sentence_rows_for_segment(segment, row, script_entries, aligned_rows,
                               sample_rate, next_id, emitted_ids,
                               cancel_check=None, clone_budget=None, excluded=_XHTML_EXCLUDE,
                               legacy_joined=False):
    """Split one segment into sentence rows using actual aligned tokens."""
    element = segment["element"]
    if row.get("wordless"):
        if _validated_aligned_row(aligned_rows, row["chunk_indexes"][0]):
            raise ValueError("Unexpected aligned tokens for a wordless paragraph.")
        return [row], 0
    try:
        events = _inline_events(
            element, excluded,
            skip_titles=bool(segment.get("skip_titles")),
            in_svg=bool(segment.get("in_svg")),
            legacy_joined=legacy_joined)
        flat = "".join(value if kind == "text" else " "
                       for kind, value in events if kind in ("text", "break", "space"))
    except ValueError:
        # Coarsened container with nested blocks: only a single
        # spoken sentence can be targeted at the existing mapped
        # element (I3); multi-sentence redistribution stays refused.
        events = None
        flat = segment["text"]
    if len(flat) > MAX_SENTENCE_SOURCE_CHARS:
        raise ValueError("Sentence source segment exceeds its character work budget.")
    ranges = cover_ranges(flat, split_sentences(flat))
    if not ranges:
        raise ValueError("Sentence split found no sentences in a spoken segment.")
    # Fold punctuation-only ranges (empty normalized span, no
    # aligned tokens possible) into the adjacent spoken range so
    # every character is preserved exactly once without inventing
    # timestamps. Separately recorded wordless turns returned above.
    ranges = [list(r) for r in ranges]
    _stream_probe, _idx_probe = get_normalized_stream(flat)
    import bisect as _bisect_probe
    spoken_ranges = []
    for i, (s, e) in enumerate(ranges):
        ns = _bisect_probe.bisect_left(_idx_probe, s)
        ne = _bisect_probe.bisect_right(_idx_probe, e - 1) if e > s else ns
        if ne > ns:
            spoken_ranges.append(i)
    if not spoken_ranges:
        raise ValueError("Segment has no alignable characters; refusing to guess timings.")
    if events is None and len(spoken_ranges) != 1:
        raise ValueError(
            "Sentence spans are unsupported inside a coarsened "
            "container with nested blocks; refusing to guess.")
    spoken_range_ids = set(spoken_ranges)
    for i, (s, e) in enumerate(ranges):
        _ensure_not_cancelled(cancel_check)
        if i in spoken_range_ids:
            continue
        neighbor = _bisect_probe.bisect_left(spoken_ranges, i)
        prev_idx = spoken_ranges[neighbor - 1] if neighbor else None
        next_idx = spoken_ranges[neighbor] if neighbor < len(spoken_ranges) else None
        target = prev_idx if prev_idx is not None else next_idx
        if target < i:
            ranges[target][1] = max(ranges[target][1], e)
        else:
            ranges[target][0] = min(ranges[target][0], s)
    ranges = [tuple(ranges[i]) for i in spoken_ranges]

    # Merge the rows' tokens into segment-normalized token spans.
    segment_stream, flat_indices = _stream_probe, _idx_probe
    stream_spans = []  # (token, norm_start, norm_end, frame_start, frame_end)
    stream_offset = 0
    for chunk_index in row["chunk_indexes"]:
        _ensure_not_cancelled(cancel_check)
        entry = script_entries[chunk_index]
        tokens = _validated_aligned_row(aligned_rows, chunk_index)
        row_text = entry["prepared_text"]
        if not tokens and is_wordless_epub_row(row_text):
            continue
        row_duration = (entry["end_frame"] - entry["start_frame"]) / float(sample_rate)
        validated = get_validated_aligner_tokens(
            tokens, row_duration, enforce_slice_limit=False)
        row_spans = require_exact_coverage(row_text, validated)
        row_stream, row_indices = get_normalized_stream(row_text)
        if len(row_stream) == 0:
            raise ValueError("Spoken row has no alignable characters.")
        import bisect as _bisect
        for token, char_start, char_end in row_spans:
            _ensure_not_cancelled(cancel_check)
            norm_start = _bisect.bisect_left(row_indices, char_start)
            norm_end = _bisect.bisect_right(row_indices, char_end - 1)
            if norm_start >= norm_end or norm_start >= len(row_indices):
                raise ValueError("Aligned token cannot be located in the spoken text.")
            frame_start = entry["start_frame"] + int(round(token["start_time"] * sample_rate))
            frame_end = entry["start_frame"] + int(round(token["end_time"] * sample_rate))
            if frame_end > entry["end_frame"] or frame_start < entry["start_frame"]:
                raise ValueError("Aligned token escapes its spoken row's frame bounds.")
            stream_spans.append((token, stream_offset + norm_start,
                                 stream_offset + norm_end, frame_start, frame_end))
        stream_offset += len(row_stream)

    if row.get("span_words") is not None:
        # #1844: this segment is one member of a chunk span group; keep
        # only the aligned tokens inside its word window. A token that
        # straddles the window edge has no honest owner and refuses.
        # Stream lengths: qwen_align leaves apostrophes and underscores out.
        group_words = [get_stream_chars(w) for i in row["chunk_indexes"]
                       for w in _get_script_words(script_entries[i]["prepared_text"], stream=True)]
        word_start, word_end = row["span_words"]
        window_start = sum(len(w) for w in group_words[:word_start])
        window_end = window_start + sum(len(w) for w in group_words[word_start:word_end])
        sliced = []
        for token, norm_start, norm_end, frame_start, frame_end in stream_spans:
            if norm_end <= window_start or norm_start >= window_end:
                continue
            if norm_start < window_start or norm_end > window_end:
                raise ValueError("An aligned token crosses a block boundary inside one chunk; "
                                 "refusing to split it.")
            sliced.append((token, norm_start - window_start, norm_end - window_start,
                           frame_start, frame_end))
        stream_spans = sliced

    # The segment's source stream must equal the spoken stream exactly.
    spoken = "".join(get_token_key(t.get("text")) for t, _, _, _, _ in stream_spans)
    expected_spoken = row.get("spoken_text") or get_spoken_text(segment["text"])
    if spoken != segment_stream and stream_spans \
            and spoken == get_normalized_stream(expected_spoken)[0]:
        # #1844: speech preparation changed this segment's words (a
        # verbalized symbol, a respelled name, a ruby reading spoken in
        # place of its base: segment["text"] is the ruby-aware visible
        # text, flat keeps every XHTML character), so its sentences have no
        # character mapping onto the audio. Highlight the whole segment
        # from its first to its last aligned token instead of guessing
        # where a sentence boundary falls inside a rewritten word.
        frame_start = min(span[3] for span in stream_spans)
        frame_end = max(span[4] for span in stream_spans)
        if frame_end <= frame_start:
            raise ValueError("Aligned segment has no positive duration.")
        if frame_start < row["start_frame"] or frame_end > row["end_frame"]:
            raise ValueError("Segment clip escapes its frame bounds.")
        return [{"fragment": None, "text": segment["text"],
                 "segment_index": row["segment_index"],
                 "chunk_indexes": list(row["chunk_indexes"]),
                 "start_frame": frame_start, "end_frame": frame_end}], 0
    if spoken != segment_stream:
        raise ValueError(
            "Aligned tokens do not correspond to the segment text; the "
            "source and spoken streams disagree.")

    # Map sentence char ranges (original flat coords) to stream coords,
    # then derive frame bounds in one linear walk so single- and
    # multi-sentence clips both come from actual token frames.
    import bisect
    fragments = []
    for start, end in ranges:
        if start >= len(flat) or end - 1 >= len(flat):
            raise ValueError("Sentence range escapes the segment text.")
        norm_start = bisect.bisect_left(flat_indices, start)
        norm_end = bisect.bisect_right(flat_indices, end - 1)
        fragments.append((norm_start, norm_end))

    spans_out = []
    span_index = 0
    span_count = len(stream_spans)
    previous_frame_end = None
    for (start, end), (span_start, span_end) in zip(ranges, fragments):
        _ensure_not_cancelled(cancel_check)
        while span_index < span_count and stream_spans[span_index][2] <= span_start:
            span_index += 1
        frame_start = None
        frame_end = None
        probe = span_index
        while probe < span_count and stream_spans[probe][1] < span_end:
            _t, _s, _e, fs, fe = stream_spans[probe]
            if _e > span_start:
                frame_start = fs if frame_start is None else min(frame_start, fs)
                frame_end = fe if frame_end is None else max(frame_end, fe)
            probe += 1
        if frame_start is None:
            raise ValueError("Sentence has no aligned tokens.")
        if frame_end <= frame_start:
            raise ValueError("Aligned sentence has no positive duration.")
        if previous_frame_end is not None and frame_start < previous_frame_end:
            raise ValueError("Aligned sentence times go backwards; refusing to repair them.")
        if frame_start < row["start_frame"] or frame_end > row["end_frame"]:
            raise ValueError("Sentence clip escapes the segment frame bounds.")
        spans_out.append((start, end, frame_start, frame_end))
        previous_frame_end = frame_end

    # A standalone graphic is one target. Splitting its labels across
    # sentence spans would duplicate the graphic and its internal references.
    if (len(ranges) == 1 or (
            len(element) == 1
            and (_flow_name(element[0].tag, excluded) == 'svg'
                 or _namespace(element[0].tag) == 'http://www.w3.org/2000/svg')
            and not (element.text or '').strip() and not (element[0].tail or '').strip())):
        frame_start, frame_end = spans_out[0][2], spans_out[-1][3]
        return [{"fragment": None, "text": segment["text"],
                 "segment_index": row["segment_index"],
                 "chunk_indexes": list(row["chunk_indexes"]),
                 "start_frame": frame_start,
                 "end_frame": frame_end}], 0

    if events is None:
        raise ValueError(
            "Sentence spans are unsupported inside a coarsened "
            "container with nested blocks; refusing to guess.")
    indexed = _event_index(events)
    spans_out = _merge_svg_sentence_spans(spans_out, indexed, excluded)
    if len(spans_out) == 1:
        frame_start, frame_end = spans_out[0][2], spans_out[-1][3]
        return [{"fragment": None, "text": segment["text"],
                 "segment_index": row["segment_index"],
                 "chunk_indexes": list(row["chunk_indexes"]),
                 "start_frame": frame_start,
                 "end_frame": frame_end}], 0
    element.text = None
    for child in list(element):
        element.remove(child)
    rows = []
    if clone_budget is None:
        clone_budget = MAX_SENTENCE_CLONE_BYTES
    clone_bytes = 0
    for start, end, frame_start, frame_end in spans_out:
        span_id = next_id()
        emitted_ids.add(span_id)
        span, used_bytes = _emit_sentence_span(
            element, events, start, end, span_id, emitted_ids,
            indexed=indexed, clone_budget=clone_budget - clone_bytes)
        clone_bytes += used_bytes
        if span is None:
            raise ValueError("Sentence span could not be emitted; refusing to guess.")
        element.append(span)
        rows.append({"fragment": span_id, "text": segment["text"],
                     "segment_index": row["segment_index"],
                     "chunk_indexes": list(row["chunk_indexes"]),
                     "start_frame": frame_start, "end_frame": frame_end})
    return rows, clone_bytes


def validate_retained_nav_count(nav_items):
    if len(nav_items) > 1:
        raise ValueError("Retained EPUB must declare exactly one nav item.")


def get_readaloud_toc_status(tocs, decisions):
    """An unlabelled link still counts in a retained nav, even without a spoken title."""
    if tocs:
        return 'links' if any(_local(a.tag) == 'a' and a.get('href') for a in tocs[0].iter()) else 'empty'
    return decisions[0][1]


def get_readaloud_navigation_points(archive, manifest, opf_path, spine, *, toc_status,
                                    ncx_selected, omitted, resolver=None,
                                    prepare_navigation=get_epub_navigation_export_bytes):
    """Return NCX points to convert and the path of any page they must replace."""
    replacement = None
    nav = next((item for item in manifest.values() if is_navigation_document(item['properties'])), None)
    # Check both import and export. A readable TOC can lose its internal
    # DTD when we add the publication doctype.
    malformed = toc_status == 'missing_or_malformed_navigation'
    if nav:
        path = nav['path']
        if resolver is not None:
            path, _ = resolver.resolve(path, context='navigation document')
        if path not in archive.namelist():
            raise ValueError(f"Built EPUB manifest references a missing file: {nav['path']}")
        # A contradicted declaration can lose its spoken titles yet still
        # export as UTF-8. Test the same bytes we would retain before deciding
        # to discard a page or warn that it cannot be published.
        raw = _read_archive_xml_bounded(archive, path, _get_retained_xml_limit())
        try:
            raw = prepare_navigation(raw, path)
            page = _normalize_retained_xhtml(raw, path)
            # Filling a readable page from the NCX serializes it before
            # the doctype is added. Only a malformed page can be replaced.
            if malformed:
                root = _parse_safe_epub_xml(_ensure_html5_doctype(page), path)
                toc = get_toc_navigation(root)
                toc_status = get_readaloud_toc_status([toc], []) if toc is not None else 'no_usable_toc_entries'
            elif ncx_selected:
                # The NCX fill parses the page before replacing its list.
                _parse_safe_epub_xml(page, path)
            elif toc_status == 'links':
                # Link repairs can serialize away the DTD before validation.
                retained = set(archive.namelist()) - omitted
                link_resolver = resolver or EpubResourceResolver(
                    retained, declared_paths=get_declared_manifest_paths(manifest), package_path=opf_path)
                page = _repair_recovered_nav_links(page, path, link_resolver, retained_names=retained)
                root = _parse_built_xhtml(_ensure_html5_doctype(page), path)
                toc = get_toc_navigation(root)
                if toc is not None and get_readaloud_toc_status([toc], []) == 'empty':
                    # Only a fully usable NCX may replace the lost links. An
                    # advisory NCX must not block the chapter fallback.
                    try:
                        points = _read_ncx_points(archive, manifest, opf_path, get_ncx_id(manifest, spine),
                                                  resolver, prepare_navigation=prepare_navigation)
                    except ValueError:
                        points = []
                    pending = list(points)
                    while pending:
                        point = pending.pop()
                        if point['full'] not in retained:
                            return [], None
                        pending.extend(point['children'])
                    return points, None
        except (ET.ParseError, EpubXmlEncodingError, EpubMarkupRefusal) as error:
            if not malformed or not ncx_selected:
                if isinstance(error, EpubMarkupRefusal):
                    raise
                raise ValueError(f"Built EPUB XHTML is malformed: {path}") from error
            replacement = path
    skipped = " Skipped navigation: " + ", ".join(sorted(omitted)) if omitted else ""
    if nav and not ncx_selected:
        if toc_status == 'empty':
            raise ValueError("Built EPUB nav document has no toc links." + skipped)
        if toc_status == 'no_usable_toc_entries':
            raise ValueError("Built EPUB nav document has no epub:type toc nav element." + skipped)
        return [], None
    points = _read_ncx_points(archive, manifest, opf_path, get_ncx_id(manifest, spine), resolver,
                              prepare_navigation=prepare_navigation)
    if not points:
        raise ValueError(
            "Retained EPUB has no navigation document and no NCX to convert; "
            "cannot produce a valid EPUB 3 package." + skipped)
    return points, replacement


def validate_readaloud_spine(spine_refs):
    if len(spine_refs) != len(set(spine_refs)):
        raise ValueError("Built EPUB spine has duplicate itemrefs.")


class MissingNavTarget(ValueError):
    """A local link has no target. Invalid or ambiguous URIs remain errors."""


def validate_readaloud_link(nav_path, href, names, *, resolver=None):
    """Check the original link, allowing case recovery only before publication."""
    parsed = split_epub_navigation_href(href)
    if parsed is None:
        raise ValueError("Built EPUB nav link is external.")
    target = (nav_path if not parsed.path and parsed.fragment
              else _resolve_uri_path(parsed.path, posixpath.dirname(nav_path), "nav href"))
    if resolver is not None:
        resolved, _ = resolver.resolve_navigation_target(target)
        if resolved is None and resolver.has_missing_declaration(target):
            raise ValueError(f"Built EPUB manifest references a missing file: {target}")
        target = resolved
    if target not in names:
        raise MissingNavTarget(f"Built EPUB nav link is unresolved: {href}")


def _parse_built_xhtml(raw, path):
    try:
        return _parse_safe_epub_xml(raw, path)
    except (ET.ParseError, EpubXmlEncodingError) as error:
        raise ValueError("Built EPUB XHTML is malformed.") from error


def validate_epub_readaloud(archive_bytes):
    """Re-parse a built EPUB and validate SMIL/manifest/XHTML bindings.

    Bounded EPUB 3.3 checks (not a full EPUBCheck clone): mimetype and
    manifest/ref resolution, ``media-overlay`` attribute association with
    no ``properties`` token, exactly one ``nav``, one ``dcterms:modified``,
    SMIL-clock durations equal to active-clip sums (one unrefined
    publication sum, one refined value per SMIL), SMIL structure and
    exact XHTML/audio associations, unique ids, and global clip ordering.
    """
    if not isinstance(archive_bytes, bytes) or not archive_bytes:
        raise ValueError("Built EPUB is empty.")
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        infos = archive.infolist()
        member_index = _get_archive_member_index(infos)
        names = archive.namelist()
        if not names or names[0] != 'mimetype':
            raise ValueError("Built EPUB mimetype must be first.")
        if len(names) != len(set(names)):
            raise ValueError("Built EPUB has duplicate members.")
        _preflight_readaloud_archive(infos, allow_large_audio=True)
        _validate_archive_package_entities(archive, member_index)
        opf_path, package = get_epub_package(
            archive, max_xml_bytes=MAX_PUBLICATION_XML_BYTES, require_unique=True)
        namespace = package.tag.split('}')[0] + '}' if '}' in package.tag else ''
        if package.tag != namespace + 'package' or _namespace(package.tag) != OPF_NS:
            raise ValueError("Built EPUB package is not in the OPF namespace.")
        if (package.get('version') or '').split('.')[0] != '3':
            raise ValueError("Built EPUB must be EPUB 3 output.")
        manifest = {}
        for item in package.findall(namespace + 'manifest/' + namespace + 'item'):
            item_id = item.get('id')
            href = item.get('href') or ''
            if not item_id or not href:
                raise ValueError("Built EPUB manifest item is missing id or href.")
            if item_id in manifest:
                raise ValueError("Built EPUB has a duplicate manifest id.")
            if item.get('fallback') is not None:
                raise ValueError("Built EPUB manifest must not use fallback chains.")
            parsed = split_epub_href(href)
            if (parsed is None or parsed.scheme or parsed.netloc
                    or parsed.query or parsed.fragment):
                raise ValueError("Built EPUB manifest has an external/fragment reference.")
            path = _resolve_uri_path(parsed.path, str(PurePosixPath(opf_path).parent),
                                     "manifest href")
            if path not in names:
                raise ValueError("Built EPUB manifest references a missing file.")
            if 'media-overlay' in split_xml_tokens(item.get('properties')):
                raise ValueError(
                    "Built EPUB uses media-overlay as a properties token; "
                    "EPUB 3 requires the media-overlay attribute.")
            if item.get('media-overlay') is not None and item.get('media-type') != XHTML_MEDIA_TYPE:
                raise ValueError("Built EPUB media-overlay attribute is only valid on XHTML items.")
            manifest[item_id] = (path, item.get('media-type', ''), item.get('properties', ''),
                                 item.get('media-overlay'), href)
        if not manifest:
            raise ValueError("Built EPUB manifest is empty.")
        nav_ids = [i for i, (_p, _m, props, _o, _h) in manifest.items()
                   if is_navigation_document(props)]
        if len(nav_ids) != 1:
            raise ValueError("Built EPUB must declare exactly one nav item.")
        spine_refs = []
        for itemref in get_spine_itemrefs(package, namespace):
            if itemref.get('media-overlay') is not None:
                raise ValueError("EPUB3 spine must not carry media-overlay; use manifest association.")
            idref = itemref.get('idref')
            if idref not in manifest:
                raise ValueError("Built EPUB spine references a missing manifest item.")
            spine_refs.append(idref)
        validate_readaloud_spine(spine_refs)
        xhtml_to_smil = {}
        smil_id_to_path = {}
        for item_id, (path, media, _props, overlay, _href) in manifest.items():
            if overlay is not None:
                smil_id = overlay
                if smil_id not in manifest:
                    raise ValueError("Built EPUB media-overlay names a missing SMIL.")
                if manifest[smil_id][1] != SMIL_MEDIA_TYPE:
                    raise ValueError("Built EPUB media-overlay does not name a SMIL item.")
                if path in xhtml_to_smil and xhtml_to_smil[path] != smil_id:
                    raise ValueError("Built EPUB XHTML names two overlays.")
                xhtml_to_smil[path] = smil_id
                smil_id_to_path[smil_id] = path
        smil_paths = [path for path, media, _p, _o, _h in manifest.values() if media == SMIL_MEDIA_TYPE]
        if not smil_paths:
            raise ValueError("Built EPUB has no SMIL media overlays.")
        associated = set(xhtml_to_smil.values())
        for item_id, (path, media, _props, _o, _h) in manifest.items():
            if media == SMIL_MEDIA_TYPE and item_id not in associated:
                raise ValueError("Built EPUB SMIL is not associated with any XHTML.")
        for member in names:
            _validate_retained_member_name(member)
            if member.endswith('.smil') and member not in smil_paths:
                raise ValueError(f"Built EPUB contains an undeclared SMIL file: {member}")
        xhtml_ids = {}
        xhtml_roots = {}
        for path, media, _props, _o, _h in manifest.values():
            if media == XHTML_MEDIA_TYPE and path:
                raw = _read_archive_member_bounded(
                    archive, path, _get_retained_xml_limit(), member_index=member_index)
                root = _parse_built_xhtml(raw, path)
                ids = set()
                for el in root.iter():
                    if el.tag == f"{{{XHTML_NS}}}meta":
                        # Use Expat's reading of retained bytes. Check only the
                        # attributes so nested markup and tails are never rescanned.
                        markup = ET.tostring(ET.Element('meta', el.attrib), encoding='unicode')
                        if _normalize_meta_charset_to_utf8(markup) != markup:
                            raise ValueError("Built EPUB XHTML declares a non-UTF-8 meta charset.")
                    # Equal aliases on one element are fine; clashes across
                    # elements make overlay fragments ambiguous in XML.
                    element_ids = {el.get('id'), el.get('{http://www.w3.org/XML/1998/namespace}id')}
                    for el_id in element_ids - {None, ""}:
                        if el_id in ids:
                            raise ValueError("Built EPUB XHTML has a duplicate id.")
                        ids.add(el_id)
                xhtml_ids[path] = ids
                xhtml_roots[path] = root
        nav_path = manifest[nav_ids[0]][0]
        nav_root = xhtml_roots.get(nav_path)
        if nav_root is None:
            raise ValueError("Built EPUB nav document is not an XHTML manifest item.")
        for _, section in _iter_auxiliary_navigation(nav_root):
            for link in section.iter():
                if _local(link.tag) == 'a':
                    validate_readaloud_link(nav_path, link.get('href') or '', names)
        toc_links = 0
        labelled_toc_entries = 0
        toc_nav = get_toc_navigation(nav_root)
        if toc_nav is None:
            raise ValueError("Built EPUB nav document has no epub:type toc nav element.")
        if any(el is not toc_nav and is_toc_navigation(el) for el in nav_root.iter()):
            raise ValueError("Built EPUB nav document has multiple toc nav elements.")
        toc_error = _get_toc_list_error(toc_nav)
        if toc_error:
            raise ValueError(toc_error)
        for a in toc_nav.iter():
            if _local(a.tag) == 'a':
                href = _get_toc_href_target(a)
                if not href:
                    raise ValueError("Built EPUB toc link has an empty href.")
                validate_readaloud_link(nav_path, href, names)
                toc_links += 1
                if ''.join(a.itertext()).strip():
                    labelled_toc_entries += 1
        if not toc_links:
            raise ValueError("Built EPUB nav document has no toc links.")
        metadata = package.find(namespace + 'metadata')
        if metadata is None:
            raise ValueError("Built EPUB lacks package metadata.")
        mods = [m for m in metadata.findall(namespace + 'meta')
                if m.get('property') == 'dcterms:modified']
        if len(mods) != 1:
            raise ValueError("Built EPUB must have exactly one dcterms:modified.")
        if not _MODIFIED_RE.match((mods[0].text or '').strip()):
            raise ValueError("Built EPUB dcterms:modified must be a UTC timestamp.")
        durations = [m for m in metadata.findall(namespace + 'meta')
                     if m.get('property') == 'media:duration']
        unrefined = [m for m in durations if (m.get('refines') or '') == '']
        refined = [m for m in durations if (m.get('refines') or '') != '']
        smil_ids = {i for i, (_p, media, _pr, _o, _h) in manifest.items() if media == SMIL_MEDIA_TYPE}
        if len(unrefined) != 1:
            raise ValueError("Built EPUB must have exactly one unrefined media:duration.")
        if len(refined) != len(smil_ids):
            raise ValueError("Built EPUB must refine one media:duration per SMIL.")
        seen_refines = set()
        for m in refined:
            ref = (m.get('refines') or '')
            if not ref.startswith('#') or ref[1:] not in smil_ids or ref[1:] in seen_refines:
                raise ValueError("Built EPUB media:duration refines must name each SMIL once.")
            seen_refines.add(ref[1:])
        audio_paths = {path for path, media, _p, _o, _h in manifest.values()
                       if (media or '').startswith('audio/')}
        if not audio_paths:
            raise ValueError("Built EPUB declares no audio in the manifest.")
        spine_order = {manifest[ref][0]: idx for idx, ref in enumerate(spine_refs)}
        clip_events = []  # (spine_index, begin_ms, end_ms) in overlap order
        per_smil_ms = {}
        for smil_id, xhtml_path in smil_id_to_path.items():
            smil_path = manifest[smil_id][0]
            raw = _read_archive_member_bounded(
                archive, smil_path, _get_retained_xml_limit(), member_index=member_index)
            try:
                # size-bounded archive member.
                smil_root = _parse_safe_epub_xml(raw, smil_path)
            except (ET.ParseError, EpubXmlEncodingError) as error:
                raise ValueError("Built EPUB SMIL is malformed.") from error
            if not smil_root.get('version'):
                raise ValueError("Built EPUB SMIL lacks a version.")
            if smil_root.tag != f"{{{SMIL_NS}}}smil":
                raise ValueError("Built EPUB SMIL root is invalid.")
            if smil_root.get('{http://www.w3.org/XML/1998/namespace}lang') is not None:
                raise ValueError("Built EPUB SMIL must not carry xml:lang.")
            ids = set()
            for el in smil_root.iter():
                el_id = el.get('id')
                if el_id:
                    if el_id in ids:
                        raise ValueError("Built EPUB SMIL has a duplicate id.")
                    ids.add(el_id)
                if _local(el.tag) == 'seq' and el.get('{%s}textref' % OPS_NS) is None:
                    raise ValueError("Built EPUB SMIL <seq> requires epub:textref.")
            total_ms = 0
            prev_begin = None
            prev_end = None
            pars = list(smil_root.iter(f"{{{SMIL_NS}}}par"))
            if not pars:
                raise ValueError("Built EPUB SMIL has no timing groups.")
            for par in pars:
                if par.get('text') is not None:
                    raise ValueError("Built EPUB SMIL has a stray par text attribute.")
                texts = [c for c in par if c.tag == f"{{{SMIL_NS}}}text"]
                audios = [c for c in par if c.tag == f"{{{SMIL_NS}}}audio"]
                if len(texts) != 1 or len(audios) != 1:
                    raise ValueError("Built EPUB SMIL <par> must hold one text and one audio.")
                text = texts[0]
                audio = audios[0]
                src = text.get('src') or ''
                if '#' not in src or '://' in src:
                    raise ValueError("Built EPUB SMIL text reference is invalid.")
                file_part, fragment = src.split('#', 1)
                if not file_part or not fragment:
                    raise ValueError("Built EPUB SMIL text reference is invalid.")
                if '?' in file_part:
                    raise ValueError("Built EPUB SMIL text reference is invalid.")
                cited = _resolve_uri_path(file_part,
                                          str(PurePosixPath(smil_path).parent),
                                          "SMIL text href")
                if cited != xhtml_path:
                    raise ValueError(
                        f"Built EPUB SMIL cites the wrong XHTML file: {cited} != {xhtml_path}")
                fragment = _decode_uri_fragment(fragment, "SMIL text href")
                if fragment not in xhtml_ids[cited]:
                    raise ValueError(f"Built EPUB SMIL fragment is unresolved: {fragment} in {cited}")
                asrc = audio.get('src') or ''
                if not asrc or asrc.startswith('/'):
                    raise ValueError("Built EPUB SMIL audio reference is invalid.")
                audio_parsed = split_epub_href(asrc)
                if (audio_parsed is None or audio_parsed.scheme or audio_parsed.netloc
                        or audio_parsed.query or audio_parsed.fragment):
                    raise ValueError("Built EPUB SMIL audio reference is invalid.")
                audio_path = _resolve_uri_path(audio_parsed.path,
                                               str(PurePosixPath(smil_path).parent),
                                               "SMIL audio href")
                if audio_path not in audio_paths:
                    raise ValueError(f"Built EPUB audio is not declared in the manifest: {audio_path}")
                if audio_path not in names:
                    raise ValueError(f"Built EPUB audio is missing: {audio_path}")
                if not (audio.get('clipBegin') and audio.get('clipEnd')):
                    raise ValueError("Built EPUB SMIL clip lacks begin or end.")
                begin_ms = _parse_clock_ms(audio.get('clipBegin'))
                end_ms = _parse_clock_ms(audio.get('clipEnd'))
                if not (end_ms > begin_ms):
                    raise ValueError("Built EPUB SMIL clip is not ordered.")
                if prev_begin is not None and begin_ms < prev_begin:
                    raise ValueError("Built EPUB SMIL clips are not ordered.")
                if prev_end is not None and begin_ms < prev_end:
                    raise ValueError("Built EPUB SMIL clips overlap.")
                prev_begin = begin_ms
                prev_end = end_ms
                total_ms += end_ms - begin_ms
                clip_events.append((spine_order.get(xhtml_path, -1), begin_ms, end_ms))
            per_smil_ms[smil_id] = total_ms
        for m in refined:
            ref = (m.get('refines') or '')[1:]
            if _parse_clock_ms(m.text or '') != per_smil_ms[ref]:
                raise ValueError("Built EPUB overlay duration must equal active-clip sum.")
        if _parse_clock_ms(unrefined[0].text or '') != sum(per_smil_ms.values()):
            raise ValueError("Built EPUB publication duration must equal overlay sum.")
        clip_events.sort(key=lambda row: (row[0], row[1], row[2]))
        for prev, cur in pairwise(clip_events):
            if cur[0] == prev[0]:
                continue
            if cur[1] < prev[2]:
                raise ValueError("Built EPUB SMIL clips overlap across documents.")
        return {"smil_files": len(smil_paths), "files": len(names),
                "toc_links": toc_links, "labelled_toc_entries": labelled_toc_entries}


def _fresh_id(by_id, base):
    n = 1
    while True:
        cand = f"{base}-{n:03d}"
        if cand not in by_id:
            return cand
        n += 1


def _stepped_path(path, taken):
    """Return `path`, or a `_N` variant absent from `taken`."""
    if path not in taken:
        return path
    base = PurePosixPath(path)
    for n in range(2, 1000):
        cand = PurePosixPath(base.parent, f"{base.stem}_{n}{base.suffix}").as_posix()
        if cand not in taken:
            return cand
    raise ValueError("Too many filename collisions.")


def _relative_to_opf(target, base_dir):
    """Percent-encoded href for a decoded archive path, relative to the OPF."""
    rel = posixpath.relpath(target, base_dir) if base_dir else target
    return _encode_uri_path(rel)


def _ensure_html5_doctype(data):
    """Ensure an XHTML byte string carries the HTML 5 doctype (idempotent)."""
    if b'<!DOCTYPE html>' in data:
        return data
    decl_end = data.find(b'?>')
    if decl_end != -1:
        rest = data[decl_end + 2:]
        stripped = rest.lstrip()
        if stripped.startswith(b'<!DOCTYPE'):
            gt = stripped.find(b'>')
            if gt != -1:
                return data[:decl_end + 2] + b'\n<!DOCTYPE html>' + stripped[gt + 1:]
        return data[:decl_end + 2] + b'\n<!DOCTYPE html>' + rest
    if data.startswith(b'<!DOCTYPE'):
        gt = data.find(b'>')
        if gt != -1:
            return data[:gt + 1] + data[gt + 1:]
    return b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n' + data


def _opf_dir(opf_path):
    parent = str(PurePosixPath(opf_path).parent)
    return '' if parent == '.' else parent


def get_ncx_points(archive_bytes, manifest, opf_path, *, ncx_id=None,
                   prepare_navigation=get_epub_navigation_export_bytes):
    """Return nested NCX toc as [{label, href(path+fragment), children}] or []."""
    if ncx_id is None:
        ncx_id = get_ncx_id(manifest)
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        return _read_ncx_points(archive, manifest, opf_path, ncx_id, prepare_navigation=prepare_navigation)


def _read_ncx_points(archive, manifest, opf_path, ncx_id, resolver=None, *, prepare_navigation):
    if ncx_id is None:
        return []
    ncx_path = manifest[ncx_id]['path']
    if resolver is None:
        # Publication already resolved every declared manifest path.
        resolver = EpubResourceResolver(
            archive.namelist(), declared_paths=get_declared_manifest_paths(manifest), package_path=opf_path)
    else:
        # Import still has the spelling from the manifest.
        ncx_path, _ = resolver.resolve(ncx_path, context='navigation document')
    member_index = _get_archive_member_index(archive.infolist())
    if ncx_path not in member_index:
        return []
    raw = _read_archive_xml_bounded(
        archive, ncx_path, _get_retained_xml_limit(), member_index=member_index)
    if prepare_navigation is get_epub_navigation_export_bytes:
        read = partial(_read_archive_xml_bounded, archive, max_bytes=_get_retained_xml_limit(),
                       member_index=member_index)
        prepare_navigation = partial(prepare_navigation, evidence=EpubNavigationEvidence(
            read, resolver, manifest, None))
    raw = prepare_navigation(raw, ncx_path)
    try:
        # The bounded NCX uses the same strict multi-byte retry as a nav.
        root = _parse_safe_epub_xhtml_chapter(
            raw, ncx_path,
            errors='strict', package=True)
    except EpubMarkupRefusal:
        # The BOM fixes the codec. Keep the member-specific decode failure.
        if get_epub_xml_parser_encoding(raw):
            raise
        return []
    except (ET.ParseError, EpubXmlEncodingError):
        # Advisory navigation, in the spine or out of it (#2461's rule; review
        # gate 2 MEDIUM-1): an NCX the shared decode refuses, or that does not
        # parse, drops only the table of contents, as origin/main did.
        return []
    nav_map = root.find('.//{%s}navMap' % 'http://www.daisy.org/z3986/2005/ncx/')
    if nav_map is None:
        # Namespace-less or alternate NCX namespace: fall back to local name.
        for el in root.iter():
            if _local(el.tag) == 'navMap':
                nav_map = el
                break
    if nav_map is None:
        return []
    ncx_dir = str(PurePosixPath(ncx_path).parent)

    def _parse_points(parent):
        points = []
        for point in parent:
            if _local(point.tag) != 'navPoint':
                continue
            label, href = get_ncx_point_target(point)
            children = _parse_points(point)
            # Promote children of an unusable group in reading order. Keep
            # nested leaf links even if the source gives them no label.
            target = _parse_target(label, href, children) if href else None
            if target and (label or (parent is not nav_map and not children)):
                points.append(target)
            else:
                points.extend(children)
        return points

    def _parse_target(label, href, children):
        parsed_href = split_epub_href(href)
        if (parsed_href is None or parsed_href.scheme or parsed_href.netloc
                or parsed_href.query):
            raise ValueError("Retained EPUB NCX has an external NCX reference.")
        full = _resolve_uri_path(parsed_href.path, ncx_dir, "NCX href")
        resolved_full, _ = resolver.resolve_navigation_target(full)
        if resolved_full is not None:
            full = resolved_full
        return {"label": label, "href": href, "full": full,
                "fragment": _decode_uri_fragment(parsed_href.fragment, "NCX href") or None,
                "children": children}

    try:
        return _parse_points(nav_map)
    except RecursionError as error:
        raise ValueError("Retained EPUB NCX nesting is too deep to convert.") from error


def _nav_links_href(full, fragment, nav_dir):
    rel = posixpath.relpath(full, nav_dir) if nav_dir not in ('', '.') else full
    encoded = _encode_uri_path(rel)
    return f"{encoded}#{_encode_uri_fragment(fragment)}" if fragment else encoded


def _iter_auxiliary_navigation(root):
    for parent in list(root.iter()):
        for nav in list(parent):
            if (_local(nav.tag) == 'nav' and not is_toc_navigation(nav)
                    and {'landmarks', 'page-list'}.intersection(split_xml_tokens(nav.get(f'{{{OPS_NS}}}type')))):
                yield parent, nav


def _get_recovered_nav_href(href, nav_dir, resolver):
    parsed = split_epub_navigation_href(href)
    if parsed is None or not parsed.path:
        return None
    target = _resolve_uri_path(parsed.path, nav_dir, "nav href")
    resolved, recovered = resolver.resolve_navigation_target(target)
    fragment = _decode_nav_href_fragment(href)
    if not recovered or resolved is None:
        return None
    repaired = _nav_links_href(resolved, fragment, nav_dir)
    if fragment is None:
        # Repair only the chapter path. The original fragment has no UTF-8 spelling.
        repaired += '#' + parsed.fragment
    return repaired


def _remove_keeping_tail(parent, child):
    """Remove `child` but keep the text that follows it (ElementTree stores it on `child.tail`)."""
    tail = child.tail or ''
    if tail:
        children = list(parent)
        index = children.index(child)
        if index:
            previous = children[index - 1]
            previous.tail = (previous.tail or '') + tail
        else:
            parent.text = (parent.text or '') + tail
    parent.remove(child)


def _get_toc_href_target(element):
    """Return a TOC link's raw href when it carries a target under the EPUB URI contract."""
    href = element.get('href') or ''
    return href if href.strip(_ASCII_WHITESPACE) else ''


def _has_toc_label_content(element):
    """Whether a TOC label element holds visible text or a graphic alternative."""
    if ''.join(element.itertext()).strip():
        return True
    return any(
        _local(node.tag) == 'svg'
        or (_local(node.tag) == 'img' and bool((node.get('alt') or '').strip()))
        for node in element.iter())


def _get_toc_list_error(toc):
    """Return the first EPUB 3 list-model error for ``toc``, or None when valid."""
    lists = [el for el in toc.iter() if _local(el.tag) in ('ol', 'ul')]
    if not lists:
        return None  # Preserve the legacy list-free navigation contract.
    headings = ('h1', 'h2', 'h3', 'h4', 'h5', 'h6')
    children = list(toc)
    if (any(_local(el.tag) == 'ul' for el in lists)
            or (toc.text or '').strip()
            or any((child.tail or '').strip() for child in children)
            or not (len(children) == 1 and _local(children[0].tag) == 'ol'
                    or (len(children) == 2 and _namespace(children[0].tag) == XHTML_NS
                        and _local(children[0].tag) in headings
                        and _local(children[1].tag) == 'ol'))):
        return "Built EPUB toc must use an ordered list."
    for parent in toc.iter():
        if _local(parent.tag) == 'a' and not _get_toc_href_target(parent):
            return "Built EPUB toc link has an empty href."
        if _local(parent.tag) == 'li':
            if (parent.text or '').strip() or not len(parent) or _local(parent[0].tag) not in ('a', 'span'):
                return "Built EPUB toc must use an ordered list."
            if not _has_toc_label_content(parent[0]):
                return "Built EPUB toc item has an empty label."
            if any((child.tail or '').strip() for child in parent):
                return "Built EPUB toc item has text after its label or sublist."
            if len(parent) > 2 or (len(parent) == 2 and _local(parent[1].tag) != 'ol'):
                return "Built EPUB toc must use an ordered list."
            if _local(parent[0].tag) == 'span' and len(parent) == 1:
                return "Built EPUB toc leaf span is not allowed without a nested list."
        if parent is not toc and any(_local(child.tag) == 'ol' for child in parent):
            if _local(parent.tag) not in ('ol', 'li') or len(parent.findall('{*}ol')) > 1:
                return "Built EPUB toc must use an ordered list."
    if any(not len(group) or (group.text or '').strip() or any(
            _local(li.tag) != 'li' or (li.tail or '').strip() for li in group) for group in lists):
        return "Built EPUB toc must use an ordered list."
    return None


def _needs_toc_list_repair(toc):
    """A list-based TOC needs a single direct ol containing valid EPUB 3 items."""
    return _get_toc_list_error(toc) is not None


def _repair_leaf_toc_spans(toc):
    """Turn surviving leaf span labels into links to the first live entry after them."""
    nodes = list(toc.iter())
    leaf_spans = {
        el[0] for el in nodes
        if _local(el.tag) == 'li' and len(el) == 1 and _local(el[0].tag) == 'span'
    }
    if not leaf_spans:
        return
    ns = f'{{{XHTML_NS}}}'
    nested_by_span = {}

    def _promote(node, target_href):
        for desc in nested_by_span[node]:
            desc.tag = ns + 'span'
            desc.attrib.pop('href', None)
        node.tag = ns + 'a'
        node.set('href', target_href)

    # Promote leaf spans that already carry a live nested link first so
    # remaining unlinked spans can bind to them in pass 2.
    for node in nodes:
        if node not in leaf_spans or not _has_toc_label_content(node):
            continue
        nested_links = [desc for desc in node.iter() if _local(desc.tag) == 'a']
        nested_by_span[node] = nested_links
        nested_href = next(
            (href for desc in nested_links if (href := _get_toc_href_target(desc))),
            '')
        if nested_href:
            _promote(node, nested_href)
            leaf_spans.remove(node)
    if not leaf_spans:
        return
    inside_leaf = set()
    for span in leaf_spans:
        for desc in span.iter():
            if desc is not span:
                inside_leaf.add(desc)
    prev_href = {}
    last = None
    for node in nodes:
        if node in leaf_spans:
            prev_href[node] = last
        elif node not in inside_leaf and _local(node.tag) == 'a':
            href = _get_toc_href_target(node)
            if href:
                last = href
    next_href = {}
    upcoming = None
    for node in reversed(nodes):
        if node in leaf_spans:
            next_href[node] = upcoming
        elif node not in inside_leaf and _local(node.tag) == 'a':
            href = _get_toc_href_target(node)
            if href:
                upcoming = href
    for node in nodes:
        if node not in leaf_spans or node not in nested_by_span:
            continue
        target_href = next_href.get(node) or prev_href.get(node)
        if target_href:
            _promote(node, target_href)


def _repair_toc_list(toc, *, repair_leaf_spans=True, keep_empty_list=False):
    """Fold wrappers and lists from the leaves up, keeping labels in source order."""
    if not _needs_toc_list_repair(toc):
        return False
    ns = f'{{{XHTML_NS}}}'
    # Keep inline markup inside labels intact. Only unfold wrappers on
    # the paths to links, items and lists.
    headings = ('h1', 'h2', 'h3', 'h4', 'h5', 'h6')
    nodes = list(toc.iter())
    structural = set()
    for node in reversed(nodes):
        if (_local(node.tag) in ('li', 'ol', 'ul')
                or any(child in structural for child in node)
                or (_local(node.tag) in ('div', 'section', 'p') and any(_local(c.tag) == 'a' for c in node))):
            structural.add(node)

    def is_single_link(el):
        return (len(el) == 1 and _local(el[0].tag) == 'a'
                and not (el.text or '').strip() and not (el[0].tail or '').strip())

    def get_text_label(text):
        label = ET.Element(ns + 'span')
        label.text = text
        return label

    def repair_empty_links(root_el):
        for parent in reversed(list(root_el.iter())):
            for child in list(parent):
                if _local(child.tag) == 'a' and not _get_toc_href_target(child):
                    if _has_toc_label_content(child):
                        child.tag = ns + 'span'
                        child.attrib.pop('href', None)
                    else:
                        _remove_keeping_tail(parent, child)

    def get_list_items(parts, *, top=False):
        items = []
        group = None
        for child in parts:
            tag = _local(child.tag)
            if tag == 'ol':
                if not len(child):
                    continue
                # Lift an unlabelled leading sublist into its parent.
                if not items or (top and group is None):
                    items.extend(child)
                    continue
                previous = items[-1].find(ns + 'ol')
                if previous is None:
                    items[-1].append(child)
                else:
                    previous.extend(child)
                group = None
            elif group is not None and (tag == 'li' or (tag == 'a' and group[0].tag == ns + 'span')):
                if tag == 'a':
                    link = child
                    child = ET.Element(ns + 'li')
                    child.append(link)
                nested = group.find(ns + 'ol')
                if nested is None:
                    nested = ET.SubElement(group, ns + 'ol')
                nested.append(child)
            elif tag == 'li':
                items.append(child)
            else:
                li = ET.Element(ns + 'li')
                li.append(child)
                items.append(li)
                group = li if tag == 'span' or top else None
        return items

    # Each node contributes once to its parent. Store the tail separately
    # before moving the node, since it follows the entire original subtree.
    contents = {}
    for node in reversed(nodes):
        tag = _local(node.tag)
        if node not in structural:
            continue
        parts = []
        if (node.text or '').strip():
            parts.append(get_text_label(node.text))
        for child in node:
            if child in contents:
                parts.extend(contents.pop(child))
            elif _local(child.tag) == 'a':
                if _has_toc_label_content(child):
                    if not _get_toc_href_target(child):
                        child.tag = ns + 'span'
                        child.attrib.pop('href', None)
                    parts.append(child)
            elif node is toc and _namespace(child.tag) == XHTML_NS and _local(child.tag) in headings:
                parts.append(child)
            elif is_single_link(child):
                if _has_toc_label_content(child[0]):
                    if not _get_toc_href_target(child[0]):
                        child[0].tag = ns + 'span'
                        child[0].attrib.pop('href', None)
                    parts.append(child[0])
            elif _local(child.tag) in ('img', 'svg'):
                if _has_toc_label_content(child):
                    label = ET.Element(ns + 'span')
                    label.append(child)
                    parts.append(label)
            elif _has_toc_label_content(child):
                child.tag = ns + 'span'
                parts.append(child)
            if (child.tail or '').strip():
                parts.append(get_text_label(child.tail))
            child.tail = None
        if node is toc:
            lists = {el for el in parts if _local(el.tag) == 'ol'}
            ordered = next((el for el in parts if el in lists and len(el)), None)
            toc.text = None
            if lists and ordered is None:
                non_lists = [el for el in parts if el not in lists]
                if not keep_empty_list and any(
                        _local(desc.tag) == 'a' and _get_toc_href_target(desc)
                        and _has_toc_label_content(desc)
                        for el in non_lists for desc in el.iter()):
                    # With only empty lists, keep the original list-free links.
                    toc[:] = non_lists
                else:
                    first_ol = next((el for el in parts if el in lists), None)
                    toc[:] = non_lists + ([first_ol] if first_ol is not None else [])
                repair_empty_links(toc)
                return True
            toc[:] = []
            if (parts and _local(parts[0].tag) in headings
                    and all(el in lists for el in parts[1:]) and sum(1 for el in lists if len(el)) == 1):
                toc.append(parts.pop(0))
            converted = []
            for el in parts:
                if _local(el.tag) in headings:
                    if is_single_link(el):
                        el = el[0]
                        if not _get_toc_href_target(el):
                            el.tag = ns + 'span'
                            el.attrib.pop('href', None)
                    else:
                        el.tag = ns + 'span'
                    if not _has_toc_label_content(el):
                        continue
                converted.append(el)
            items = get_list_items(converted, top=True)
            if items:
                outer = ET.SubElement(toc, ns + 'ol')
                if ordered is not None and not any(ordered in li for li in items):
                    outer.attrib.update(ordered.attrib)
                outer[:] = items
        elif tag in ('ol', 'ul'):
            node.tag = ns + 'ol'
            node.text = None
            node[:] = get_list_items(parts)
            contents[node] = [node]
        elif tag == 'li':
            items = get_list_items(parts)
            if items:
                items[0].attrib.update(node.attrib)
            contents[node] = items
        elif parts and _local(parts[0].tag) in ('span', 'a') and len(parts) > 1:
            contents[node] = get_list_items(parts, top=True)
        else:
            contents[node] = parts
    repair_empty_links(toc)
    if repair_leaf_spans:
        _repair_leaf_toc_spans(toc)
    return True


def _prepare_fallback_toc_list(toc):
    """Keep independent labels when replacing unusable links with NCX or chapter links."""
    ns = f'{{{XHTML_NS}}}'
    emptied = set()
    for parent in reversed(list(toc.iter())):
        before = len(parent)
        for child in list(parent):
            if _local(child.tag) == 'a' and not _get_toc_href_target(child):
                child.tag = ns + 'span'
                child.attrib.pop('href', None)
            elif _local(child.tag) == 'a' or child in emptied:
                _remove_keeping_tail(parent, child)
            elif (_local(child.tag) == 'li' and len(child) == 1 and _local(child[0].tag) == 'ol'
                  and not (child.text or '').strip()):
                # An item whose only label was a dead link would start with
                # its sublist. Lift the sublist's items, as list repair does.
                index = list(parent).index(child)
                parent[index:index + 1] = list(child[0])
        if not len(parent) and not (parent.text or '').strip():
            if _local(parent.tag) in ('ol', 'ul'):
                if parent not in toc:
                    emptied.add(parent)
            elif before:
                emptied.add(parent)
        elif before and not len(parent) and _local(parent.tag) == 'li' and (parent.text or '').strip():
            ET.SubElement(parent, ns + 'span').text = parent.text
            parent.text = None
    ordered = toc.find(ns + 'ol')
    if ordered is None:
        ordered = ET.SubElement(toc, ns + 'ol')
    return ordered


def _repair_recovered_nav_links(nav_bytes, nav_path, resolver, *, retained_names=None,
                                fallback_chapters=()):
    """Repair paths, keep usable groups and drop links to missing files."""
    try:
        root = _parse_safe_epub_xml(nav_bytes, nav_path)
    except (ET.ParseError, EpubXmlEncodingError):
        return nav_bytes
    nav_dir = _opf_dir(nav_path)
    changed = False
    toc = get_toc_navigation(root)

    if retained_names is not None:
        emptied = set()
        if toc is not None:
            # A nested TOC contributed links to the selected TOC at import.
            # Keep those children in place. Separate TOCs supplied no titles.
            selected = set(toc.iter())
            for parent in list(root.iter()):
                for child in list(parent):
                    if child is not toc and is_toc_navigation(child):
                        if child in selected:
                            child.tag = f'{{{XHTML_NS}}}div'
                            child.attrib.pop(f'{{{OPS_NS}}}type', None)
                        else:
                            _remove_keeping_tail(parent, child)
                        changed = True
            changed = _repair_toc_list(toc, repair_leaf_spans=False) or changed
        sections = list(_iter_auxiliary_navigation(root))
        if toc is not None:
            sections.append((None, toc))
        for parent, nav in sections:
            removed = set()
            dropped = False
            for container in reversed(list(nav.iter())):
                before = len(container)
                for child in list(container):
                    if child in removed:
                        _remove_keeping_tail(container, child)
                    elif _local(child.tag) == 'a':
                        href = child.get('href') or ''
                        if nav is toc and not _get_toc_href_target(child):
                            if _has_toc_label_content(child):
                                child.tag = f'{{{XHTML_NS}}}span'
                                child.attrib.pop('href', None)
                            else:
                                _remove_keeping_tail(container, child)
                                removed.add(child)
                            changed = True
                            continue
                        try:
                            repaired = _get_recovered_nav_href(href, nav_dir, resolver)
                            if repaired is not None:
                                child.set('href', repaired)
                                changed = True
                            validate_readaloud_link(nav_path, child.get('href') or '', retained_names)
                        except ValueError as error:
                            if nav is toc and (fallback_chapters is None or not isinstance(error, MissingNavTarget)):
                                raise
                            dropped = True
                            # A broken group link can still label surviving children.
                            if _local(container.tag) == 'li' and any(
                                    _local(el.tag) == 'ol' and el not in removed for el in container):
                                child.tag = f'{{{XHTML_NS}}}span'
                                child.attrib.pop('href', None)
                                changed = True
                            else:
                                _remove_keeping_tail(container, child)
                                removed.add(child)
                if before and not len(container) and _local(container.tag) in ('li', 'ol'):
                    if nav is toc and (container.text or '').strip():
                        ET.SubElement(container, f'{{{XHTML_NS}}}span').text = container.text
                        container.text = None
                    else:
                        removed.add(container)
                elif nav is not toc and before > len(container) and _local(container.tag) == 'li':
                    if not any(_local(child.tag) in ('a', 'ol') for child in container):
                        removed.add(container)
            if dropped:
                changed = True
                if not any(_local(a.tag) == 'a' and a.get('href') for a in nav.iter()):
                    if nav is toc:
                        # The only link was dead. Give each narrated file a
                        # real target, without attaching the dead link's label.
                        ordered = _prepare_fallback_toc_list(nav)
                        for path, title in fallback_chapters:
                            li = ET.SubElement(ordered, f'{{{XHTML_NS}}}li')
                            href = _nav_links_href(path, None, nav_dir)
                            ET.SubElement(li, f'{{{XHTML_NS}}}a', href=href).text = title
                        _repair_toc_list(nav)
                    else:
                        _remove_keeping_tail(parent, nav)
                        if not len(parent) and not (parent.text or '').strip():
                            emptied.add(parent)
            if nav is toc:
                # Run after dead-link removal and fallback insertion so leaf
                # spans never bind to a deleted link.
                changed = _repair_toc_list(nav) or changed
        if emptied:
            for wrapper in reversed(list(root.iter())):
                for child in list(wrapper):
                    if child in emptied and _local(child.tag) in ('section', 'div'):
                        _remove_keeping_tail(wrapper, child)
                        if not len(wrapper) and not (wrapper.text or '').strip():
                            emptied.add(wrapper)
    # Standalone case repair has no publication file set.
    for el in root.iter():
        if not is_toc_navigation(el) or (el is toc and retained_names is not None):
            continue
        for link in el.iter():
            if _local(link.tag) == 'a':
                repaired = _get_recovered_nav_href(link.get('href') or '', nav_dir, resolver)
                if repaired is not None:
                    link.set('href', repaired)
                    changed = True
    if not changed:
        return nav_bytes
    ET.register_namespace('', XHTML_NS)
    ET.register_namespace('epub', OPS_NS)
    nav_xml = ET.tostring(root, encoding="unicode")
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n' + nav_xml).encode("utf-8")


class _ExportCancelledError(ValueError):
    """Cancellation signal that fallback ValueError handlers must never catch."""


def _ensure_not_cancelled(cancel_check):
    if cancel_check is not None and cancel_check():
        raise _ExportCancelledError("EPUB read-aloud cancelled.")


def _check_untyped_omissions(package, opf_path, manifest, omitted_ids, omitted_paths,
                             output_members, retained_stream, container, audio_path, smil_paths):
    """Prove omission for static packages; opaque dependency formats require a source repair."""
    def refuse(detail):
        raise ValueError(f"Cannot omit {', '.join(sorted(omitted_paths))}: {detail}. "
                         "Set the correct manifest media type in the source EPUB and reimport.")

    if len(list(container.iter(f'{{{CONTAINER_NS}}}rootfile'))) != 1:
        refuse("another rendition may depend on the resource")
    # OCF link hrefs resolve against the archive root, including when the
    # package document lives in a subdirectory. Reject unfamiliar metadata
    # because it can carry references or change the base for descendants.
    ocf = f'{{{CONTAINER_NS}}}'
    container_attrs = {
        ocf + 'container': {'version'}, ocf + 'rootfiles': set(),
        ocf + 'rootfile': {'full-path', 'media-type'}, ocf + 'links': set(),
        ocf + 'link': {'href', 'rel', 'media-type'},
    }
    # The generated package document is a valid OCF link target and cannot
    # list itself in its own manifest. Still require the target in the output.
    container_link_paths = {opf_path}
    container_link_paths.update(item['path'] for key, item in manifest.items()
                                if key not in omitted_ids)
    for node in container.iter():
        if node.tag not in container_attrs or set(node.attrib) - container_attrs[node.tag]:
            refuse("the container contains metadata whose dependencies cannot be verified")
        if node.tag == ocf + 'link':
            href = node.get('href', '').strip()
            target = split_epub_href(href)
            # EPUB 3.3 requires a path-only OCF link, even when its target
            # exists. Reject delimiters themselves, including empty suffixes.
            if (not target or target.scheme or target.netloc or not target.path
                    or '?' in href or '#' in href):
                refuse("the container contains an unsupported link")
            path = _resolve_uri_path(target.path, '', 'container link')
            if path not in container_link_paths or path not in output_members and path not in retained_stream:
                refuse(f"the container references {path}")
    # Opaque retained resources (CSS, scripts, other packages, etc.) can
    # express dependencies outside XML URL attributes.
    raster_paths = {item['path'] for item in manifest.values()
                    if item.get('media_type') in ('image/jpeg', 'image/png', 'image/gif')}
    for path in retained_stream:
        if path not in raster_paths:
            refuse(f"dependencies of {path} cannot be verified")
    if omitted_paths.intersection(output_members) or 'mimetype' in omitted_paths:
        refuse("a generated package member uses the same path")
    for item_id, item in manifest.items():
        if item_id not in omitted_ids and item['path'] in omitted_paths:
            refuse("another manifest item uses the same ZIP member")
    package_tags = {f'{{{OPF_NS}}}{name}' for name in
                    ('package', 'manifest', 'spine', 'itemref', 'metadata', 'meta')}
    for element in package.iter():
        if element.tag == f'{{{OPF_NS}}}item':
            if not re.fullmatch(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+/[A-Za-z0-9!#$%&'*+.^_`|~-]+",
                                element.get('media-type', '')):
                refuse("another manifest declaration needs repair")
        elif element.tag not in package_tags and _namespace(element.tag) != DC_NS:
            refuse("the package contains additional dependencies")
        for attr in ('refines', 'content', 'scheme', 'handler', 'toc', 'unique-identifier'):
            value = element.get(attr)
            if value and (value in omitted_ids or attr == 'refines' and
                          (not value.startswith('#') or unquote(value[1:]) in omitted_ids)):
                refuse("package metadata may depend on the removed resource")
        if element.get('{http://www.w3.org/XML/1998/namespace}base') is not None:
            refuse("the package uses a base URI")
    # Only permit static HTML whose references we can enumerate. In
    # particular, a base URL, style, script or srcset needs another resolver.
    tags = set("html head title body section article div span p h1 h2 h3 h4 h5 h6 "
               "nav ol ul li a br em strong small i b blockquote hr img".split())
    allowed_tags = {f'{{{XHTML_NS}}}{tag}' for tag in tags}
    attrs = {'id', 'class', 'title', 'alt', 'lang', 'dir', 'href', 'src',
             f'{{{OPS_NS}}}type', '{http://www.w3.org/XML/1998/namespace}lang'}
    content_paths = set(output_members) - smil_paths - {audio_path, opf_path, 'META-INF/container.xml'}
    destinations = content_paths | raster_paths
    for path in sorted(content_paths):
        data = output_members[path]
        if re.search(br"<\?(?!xml\s)|<!ENTITY|<!DOCTYPE(?! html>)", data, re.I):
            refuse(f"{path} contains additional XML dependencies")
        root = _parse_safe_epub_xml(data, path)
        for node in root.iter():
            if node.tag not in allowed_tags or set(node.attrib) - attrs:
                refuse(f"{path} contains markup whose dependencies cannot be verified")
            for attr in ('href', 'src'):
                if attr not in node.attrib:
                    continue
                target = split_epub_href(node.get(attr).strip())
                if target is None:
                    refuse(f"{path} contains an invalid reference")
                if target.scheme and target.scheme.lower() not in ('http', 'https', 'mailto'):
                    refuse(f"{path} contains an unsupported link scheme")
                if target.scheme or target.netloc or not target.path:
                    continue
                resolved = _resolve_uri_path(target.path, _opf_dir(path), path)
                if resolved not in destinations:
                    refuse(f"{path} references {resolved}")


def _get_clearer_refusal(refusal, older):
    """Return the refusal of the new or of the older reading that helps the user more."""
    # Where only the old word breaks stop the new reading, the old
    # reading goes on to the place that really differs.
    # Only the old reading can match hidden words that are glued too.
    if (_JOINED_WORDS_NOTE in str(refusal)
            or _HIDDEN_WORDS_NOTE in str(older) and _HIDDEN_WORDS_NOTE not in str(refusal)):
        return older
    return refusal


def _get_further_refusal(refusal, older):
    """Return the refusal of the ruby rule that fits more of the script."""
    fitted, older_fitted = (getattr(error, "fitted", None) for error in (refusal, older))
    # A refusal without this mark comes after every word has fitted.
    if fitted is not None and (older_fitted is None or older_fitted > fitted):
        return older
    return _get_clearer_refusal(refusal, older)


def _get_xhtml_book(archive_bytes, cancel_check=None, on_warning=None):
    """Return the book with its HTML chapters as XHTML, or None if it has none."""
    opf_path, package, namespace, _manifest, spine, _meta = get_spine_documents(archive_bytes)
    items = {item.get('id'): item for item in package.findall(namespace + 'manifest/' + namespace + 'item')}
    buffer = io.BytesIO(archive_bytes)
    written, stylesheets = {}, {}
    with zipfile.ZipFile(buffer, 'a') as archive, Html5Reader() as html5_reader:
        member_index = _get_archive_member_index(archive.infolist())
        read = partial(_read_archive_member_bounded, archive, member_index=member_index)

        def get_stylesheet(chapter_dir, href):
            # A name in capitals selects nothing in XHTML. Other chapters may
            # use the stylesheet as it is, so link to a copy (#3651).
            try:
                parsed = split_epub_href(href.strip())
                if parsed is None or parsed.scheme or parsed.netloc or not parsed.path:
                    return href
                path = _resolve_uri_path(parsed.path, chapter_dir, 'stylesheet link')
                if path not in stylesheets:
                    css = read(path, _get_retained_css_limit()).decode('utf-8-sig')
                    copy = get_xhtml_stylesheet(css)
                    stylesheets[path] = path
                    if copy != css:
                        stylesheets[path] = _stepped_path(path, {*member_index, *written})
                        written[stylesheets[path]] = copy.encode('utf-8')
                        item_id = _fresh_id(items, 'aa2-css')
                        items[item_id] = ET.SubElement(package.find(namespace + 'manifest'), namespace + 'item', {
                            'id': item_id, 'media-type': 'text/css',
                            'href': _relative_to_opf(stylesheets[path], _opf_dir(opf_path))})
            except (KeyError, ValueError):
                return href
            return href if stylesheets[path] == path else _encode_uri_path(
                posixpath.relpath(stylesheets[path], chapter_dir or '.'))

        for item in spine:
            _ensure_not_cancelled(cancel_check)
            path = item['path']
            if item['linear'] is False:
                continue
            media_type = item['media_type'] or ''
            if (not is_html_document(media_type)
                    or get_normalized_media_type(media_type) == XHTML_MEDIA_TYPE):
                continue
            raw = _read_archive_xml_bounded(
                archive, path, _get_retained_xml_limit(), member_index=member_index)
            chapter = html5_reader.get_chapter(
                raw, media_type, path, on_warning=on_warning,
                get_stylesheet=partial(get_stylesheet, posixpath.dirname(path)))
            if chapter is not None:
                written[path] = chapter.xhtml
                items[item['idref']].set('media-type', XHTML_MEDIA_TYPE)
        if not written:
            return None
        written[opf_path] = ET.tostring(package, encoding='utf-8', xml_declaration=True)
        for path, data in written.items():
            if path in member_index:
                archive.filelist.remove(archive.NameToInfo.pop(path))
            archive.writestr(path, data)
    return buffer.getvalue()


def build_epub_readaloud(*, script_entries, **inputs):
    """Build a source-preserving EPUB 3 read-aloud archive (see _build_from_either_html).

    A book that was cut before #3831 has takes with other words, such as
    "star" for "――☆――". If the EPUB does not fit today's words, both are read
    the way they were then. This takes as long again, so a book that reads the
    same both ways is refused at once.
    """
    from speech_policy import SIGNS_OF_3768
    from speech_text import get_speech_normalization
    texts = {}
    today = _matched_book.set((True, texts))
    try:
        return _build_from_either_html(script_entries=script_entries, **inputs)
    except _ExportCancelledError:
        raise
    except ValueError as refusal:
        former = get_former_entries(script_entries)
        former_texts = {text: get_speech_normalization(text, SIGNS_OF_3768)["text"] for text in texts}
        if (former, former_texts) == (script_entries, texts):
            raise
        _matched_book.set((SIGNS_OF_3768, former_texts))
        try:
            return _build_from_either_html(script_entries=former, **inputs)
        except _ExportCancelledError:
            raise
        except ValueError:
            raise refusal from None
    finally:
        _matched_book.reset(today)


def _build_from_either_html(*, retained_epub_bytes, cancel_check=None, **options):
    """Build the archive with the sign rules of :data:`_matched_book`.

    retained_epub_bytes: exact bytes from the upload retention.
    The other arguments and the result: see :func:`_build_epub_readaloud`.

    ``text/html`` chapters are read as a browser reads them. An older script,
    or one made without the HTML parser, can have the words of the older
    reading, so a book that does not fit is read again as it is.
    """
    build = partial(_build_by_either_ruby_rule, cancel_check=cancel_check, **options)
    book, refusal, warnings = None, None, []
    try:
        book = _get_xhtml_book(retained_epub_bytes, cancel_check, warnings.append)
        if book is not None:
            epub_bytes, report = build(retained_epub_bytes=book)
            report['source_sha256'] = hashlib.sha256(retained_epub_bytes).hexdigest()
            return epub_bytes, report
    except _ExportCancelledError:
        raise
    except Exception as error:
        refusal = error
        if not isinstance(error, ValueError):  # a fault of the app, and not a book that does not fit
            logging.getLogger("AlexandriaUI").warning("The export reads the HTML chapters as they are.", exc_info=error)
    try:
        return build(retained_epub_bytes=retained_epub_bytes)
    except _ExportCancelledError:
        raise
    except ValueError as error:
        if isinstance(refusal, ValueError) and book is not None:
            error = _get_clearer_refusal(refusal, error)
        if warnings:
            error.args = (f'{error} ({warnings[0]})',)
        raise error from None


def _build_by_either_ruby_rule(**options):
    """Build with today's ruby rule, then with the rule from before #4019.

    One version of the app read the whole book, so one rule fits its whole
    script. A chapter alone cannot tell: its new reading can equal the
    navigation label that an older script speaks before the old words.
    """
    decomposed = []
    try:
        return _build_epub_readaloud(on_decomposed_reading=decomposed.append, **options)
    except _ExportCancelledError:
        raise
    except ValueError as refusal:
        if not decomposed:
            raise
        try:
            return _build_epub_readaloud(older_ruby=True, **options)
        except _ExportCancelledError:
            raise
        except ValueError as older:
            raise _get_further_refusal(refusal, older) from None


def _build_epub_readaloud(*, retained_epub_bytes, audio_bytes, audio_filename, script_entries,
                          cancel_check=None, aligned_rows=None, source_normalizations=None,
                          older_ruby=False, on_decomposed_reading=None):
    """Build the archive from the chapters as they are.

    audio_bytes: exported MP3 bytes bound to the sidecar timeline.
    script_entries: [{index, prepared_text, start_frame, end_frame}]
    aligned_rows: optional (Qwen mode) list parallel to script_entries;
        each entry is {"tokens": [{text, start_time, end_time}]} with
        row-relative seconds. Spoken rows require tokens. Wordless rows
        use their recorded frame bounds. None keeps chunk timing.
    older_ruby: read every chapter by the ruby rule from before #4019.
    on_decomposed_reading: called with the path of each chapter that this rule reads differently.
    Returns (epub_bytes, report).
    """
    if not script_entries:
        raise ValueError("There are no script entries with audio to synchronize.")
    _ensure_not_cancelled(cancel_check)
    for entry in script_entries:
        if not isinstance(entry.get("prepared_text"), str) or not entry["prepared_text"].strip():
            raise ValueError(f"Script entry {entry.get('index')} has no spoken text to synchronize.")
        if not isinstance(entry.get("start_frame"), int) or isinstance(entry.get("start_frame"), bool) \
                or not isinstance(entry.get("end_frame"), int) or isinstance(entry.get("end_frame"), bool) \
                or entry["end_frame"] <= entry["start_frame"]:
            raise ValueError(f"Script entry {entry.get('index')} has invalid frame bounds.")
    sample_rate = script_entries[0].get("sample_rate") if script_entries else None
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("Script entries lack their PCM sample rate.")
    for entry in script_entries:
        rate = entry.get("sample_rate")
        if rate is not None and rate != sample_rate:
            raise ValueError("Script entries must share one PCM sample rate.")
    # get_spine_documents preflights the directory before opening the package.
    (opf_path, package, namespace, manifest, spine, meta) = get_spine_documents(retained_epub_bytes)
    if not spine:
        raise ValueError("Retained EPUB has no spine documents.")
    declared_paths = get_declared_manifest_paths(manifest)
    for item in package.findall(namespace + 'manifest/' + namespace + 'item'):
        if item.get('fallback') is not None:
            raise ValueError("Retained EPUB manifest fallback chains are unsupported; failing closed.")
    get_targets = cache(partial(_get_extraction_toc_targets, meta["toc"]))
    output_members = {}
    smil_records = []
    omitted_ids = set()
    omitted_paths = set()
    skipped_spine_items = []
    chapter_titles = {}
    encoding_warnings = []
    modified_xhtml = {}
    cursor = 0
    carry = None  # a span group the previous spine document left open
    consumed_normalizations = set()
    def read_chapter(path, *, media_type, legacy_joined=False):
        root, segments, full = get_xhtml_segments(
            retained_epub_bytes, path, media_type=media_type, declared_paths=declared_paths,
            package_path=opf_path, legacy_bodyless_root=aligned_rows is None, legacy_joined=legacy_joined)
        if older_ruby:
            segments = _get_older_ruby_segments(segments, media_type, legacy_joined=legacy_joined)
        return root, segments, full

    recent_chapters = []  # the last synchronized one and those read after it

    def get_hidden_note(segment_index, chunk, matched_words):
        return _describe_hidden_words(read_chapter, recent_chapters, segment_index,
                                      script_entries, chunk, matched_words, older_ruby=older_ruby)

    def _sync_chapter(spine_path, mtype, ch_root, ch_segments, *,
                      start_cursor, start_carry, start_consumed, legacy_joined):
        ch_mapping, ch_cursor, ch_consumed = map_spine_to_chunks(
            ch_segments, script_entries, start=start_cursor, allow_span=True,
            optional_titles=_get_optional_titles(ch_root, ch_segments, meta.get("toc") or [],
                                                 spine_path, _get_excluded_tags(mtype)),
            carry=start_carry, allow_open_end=True,
            source_normalizations=source_normalizations,
            initial_consumed_normalizations=start_consumed,
            allow_joined_title=aligned_rows is None,
            get_inserted_titles=(partial(_get_inserted_title_prefixes, retained_epub_bytes,
                                         spine_path, mtype, ch_root, ch_segments, get_targets,
                                         legacy_joined=legacy_joined, older_ruby=older_ruby)
                                 if meta["toc"] else None),
            get_hidden_note=get_hidden_note)
        if not ch_mapping:
            return ch_mapping, ch_cursor, start_carry, ch_consumed, set()
        ch_carry = get_open_group_carry(ch_mapping)
        if aligned_rows is None and any(row.get("crosses_document") for row in ch_mapping):
            raise ValueError(
                f"A script chunk continues from one EPUB file into the next (a chapter split "
                f"across files, at {spine_path!r}). Chunk-timed mode has no timing "
                f"inside a chunk to split its audio between the files; build in Qwen mode, "
                f"which times each file from aligned words."
                f"{get_hidden_note(None, ch_carry['group'], ch_carry['matched_words'])}")
        xml_local = '{http://www.w3.org/XML/1998/namespace}id'
        ch_existing_ids = set()
        for el in ch_root.iter():
            if el.get('id'):
                ch_existing_ids.add(el.get('id'))
            if el.get(xml_local):
                ch_existing_ids.add(el.get(xml_local))
        assigned = set(ch_existing_ids)
        if aligned_rows is not None:
            if len(aligned_rows) != len(script_entries):
                raise ValueError("Qwen alignment does not cover every script entry.")
            counter = [0]

            def next_id():
                counter[0] += 1
                while True:
                    _ensure_not_cancelled(cancel_check)
                    cand = f"aa2-p-{counter[0]:04d}"
                    if cand not in assigned:
                        assigned.add(cand)
                        return cand
                    counter[0] += 1

            # `assigned` is reserved for collision avoidance only; original
            # ids are NOT considered emitted, so inline clones preserve
            # them exactly once (#1844 P7). Emitted ids track what the
            # reconstruction actually wrote.
            emitted_ids = set()
            expanded = []
            clone_bytes = 0
            for row in ch_mapping:
                _ensure_not_cancelled(cancel_check)
                segment = ch_segments[row["segment_index"]]
                sentence_rows, used_bytes = _sentence_rows_for_segment(
                    segment, row, script_entries, aligned_rows, sample_rate,
                    next_id, emitted_ids, cancel_check=cancel_check,
                    excluded=(_XHTML_BODY_EXCLUDE if segment.get("in_body")
                              else _get_excluded_tags(mtype)),
                    clone_budget=MAX_SENTENCE_CLONE_BYTES - clone_bytes,
                    legacy_joined=legacy_joined)
                clone_bytes += used_bytes
                expanded.extend(sentence_rows)
            ch_mapping = expanded
            for row in ch_mapping:
                _ensure_not_cancelled(cancel_check)
                if row["fragment"] is None:
                    segment = ch_segments[row["segment_index"]]
                    existing_frag = segment["fragment"]
                    if existing_frag is not None:
                        row["fragment"] = existing_frag
                        continue
                    cand = next_id()
                    segment["element"].set('id', cand)
                    row["fragment"] = cand
        else:
            ch_mapping = _apply_span_group_wrappers(
                ch_root, ch_segments, ch_mapping, assigned, _get_excluded_tags(mtype))
            for position, row in enumerate(ch_mapping, 1):
                if row.get("fragment") is not None and row.get("span_group") is not None:
                    continue
                segment = ch_segments[row["segment_index"]]
                frag = segment["fragment"]
                if frag is None:
                    n = position
                    while True:
                        cand = f"aa2-p-{n:04d}"
                        if cand not in assigned:
                            frag = cand
                            break
                        n += 1
                    segment["element"].set('id', frag)
                assigned.add(frag)
                row["fragment"] = frag
        return ch_mapping, ch_cursor, ch_carry, ch_consumed, ch_existing_ids

    ET.register_namespace('', XHTML_NS)
    ET.register_namespace('epub', OPS_NS)
    for spine_item in spine:
        _ensure_not_cancelled(cancel_check)
        if spine_item.get("linear") is False:
            # ``get_spine_documents`` applied the shared is_linear_spine_item
            # decision (Rule 15); a linear="no" document is outside the primary
            # reading order and is never narrated.
            if (is_html_document(spine_item["media_type"])
                    and not is_navigation_document(manifest[spine_item["idref"]]["properties"])):
                skipped_spine_items.append({
                    "resource": spine_item["path"], "reason": "non_linear_spine_item",
                    "message": "Chapter is outside the primary reading order."})
            continue
        mtype = spine_item["media_type"] or ''
        manifest_item = manifest.get(spine_item["idref"], {})
        if is_navigation_document(manifest_item.get("properties")):
            continue
        if get_normalized_media_type(mtype) == 'image/svg+xml':
            # Streaming text probe (no whole-document materialization,
            # no tree): text-free SVGs under the tight SVG byte cap and
            # archive budget are tolerated; any <text> content, oversize
            # SVG, excessive expansion ratio, or unsafe DTD entity fails
            # closed. Malformed XML keeps the original tolerant skip;
            # missing members likewise. An SVG spine item is never narrated
            # (this probe only asks whether it has <text>), so a member the
            # shared decode refuses is skipped like a malformed one and
            # named in the report, instead of failing the whole export of a
            # book origin/main exported (review gate 2b MEDIUM-1; the same
            # rule as navigation, r9). The shared decode still refuses the
            # bytes, so no U+0000 reaches narration.
            with zipfile.ZipFile(io.BytesIO(retained_epub_bytes)) as _src:
                try:
                    _info = _src.getinfo(spine_item["path"])
                except KeyError:
                    continue
                if _info.is_dir() or (_info.flag_bits & 0x1):
                    continue
                _validate_zip_member_entry(_info, allow_directory=False)
                _svg_limit = _get_retained_svg_limit()
                if _info.file_size > _svg_limit:
                    raise ValueError(
                        f"SVG spine document exceeds {_svg_limit}-byte limit: {spine_item['path']}")
                try:
                    with _src.open(_info) as _stream:
                        if _svg_has_text(_stream, cancel_check=cancel_check,
                                         resource=spine_item["path"],
                                         max_bytes=_svg_limit,
                                         compress_size=_info.compress_size,
                                         member=_info):
                            raise ValueError(
                                "SVG spine documents with text are unsupported; failing closed.")
                except EpubMarkupRefusal as error:
                    skipped_spine_items.append({
                        "resource": spine_item["path"],
                        "reason": "refused_svg_markup",
                        "message": str(error)})
                    continue
                except (KeyError, ET.ParseError, EpubXmlEncodingError):
                    continue
            continue
        if not is_html_document(mtype):
            # Cover / non-content spine items keep no overlay. The shared
            # predicate accepts text/html and XHTML with case/parameter
            # variants exactly as extraction does (Rule 15). A blank, blank
            # after normalization or missing media type is not an (X)HTML
            # declaration either: extraction skips that member, so export
            # skips it too, never guessing a type from the href (#2528,
            # #2554). Only the source archive retains the untyped item; the report
            # names it because a reader that guesses would narrate it.
            if not get_normalized_media_type(mtype):
                omitted_ids.add(spine_item["idref"])
                omitted_paths.add(spine_item["path"])
                skipped_spine_items.append({
                    "resource": spine_item["path"],
                    "reason": "blank_media_type",
                    "message": "Spine item declares no media type; it is not "
                               "narrated, as in text extraction."})
            continue
        root, segments, _full = read_chapter(spine_item["path"], media_type=mtype)
        recent_chapters.append((spine_item["path"], mtype, False))
        if on_decomposed_reading is not None and _has_decomposed_reading(root, _get_excluded_tags(mtype)):
            on_decomposed_reading(spine_item["path"])
        if not segments:
            # Image-only / empty XHTML (cover, title page): no narration
            # required and no chunks consumed; real visible text still maps.
            continue

        try:
            synced = _sync_chapter(
                spine_item["path"], mtype, root, segments,
                start_cursor=cursor, start_carry=carry,
                start_consumed=consumed_normalizations, legacy_joined=False)
        except (_ExportCancelledError, EpubMarkupRefusal, EpubXmlEncodingError,
                UnsafeEpubMember, EpubResourceError):
            raise
        except ValueError as primary_error:
            _ensure_not_cancelled(cancel_check)
            # #3702: a script saved by an older version may lack spaces at
            # newly separated block/option boundaries. Retry that exact old
            # boundary rule for this chapter only; every other mismatch still
            # refuses.
            excluded_tags = _get_excluded_tags(mtype)
            if not any(_flow_name(el.tag, excluded_tags) in _LEGACY_JOINED_TAGS
                       for el in root.iter()):
                raise
            legacy_root, legacy_segments, _ = read_chapter(
                spine_item["path"], media_type=mtype, legacy_joined=True)
            if not legacy_segments:
                raise
            # A hint counts paragraphs and words as this reading does.
            recent_chapters[-1] = (spine_item["path"], mtype, True)
            try:
                synced = _sync_chapter(
                    spine_item["path"], mtype, legacy_root, legacy_segments,
                    start_cursor=cursor, start_carry=carry,
                    start_consumed=consumed_normalizations, legacy_joined=True)
            except (_ExportCancelledError, EpubMarkupRefusal, EpubXmlEncodingError,
                    UnsafeEpubMember, EpubResourceError):
                raise
            except ValueError as legacy_error:
                _ensure_not_cancelled(cancel_check)
                raise _get_clearer_refusal(primary_error, legacy_error) from None
            root, segments = legacy_root, legacy_segments
        mapping, cursor, carry, consumed_normalizations, existing_ids = synced
        if not mapping:
            continue
        del recent_chapters[:-1]
        heading = next((label for segment in segments
                        if _local(segment['element'].tag) in ('h1', 'h2', 'h3')
                        for label in (_get_visible_label_text(segment, mtype),) if label), None)
        # A repeated link must not copy a chapter-sized heading per label.
        if heading and len(heading) <= 512 and '\ufffd' not in heading:
            chapter_titles[spine_item['path']] = heading
        fallback_label = _get_fallback_chapter_label(
            segments, mtype, chapter_titles.get(spine_item['path']))
        # ElementTree drops the default namespace prefix on attributes
        # too. A qualified h:id would then collide with the SMIL target id.
        for el in root.iter():
            for key in list(el.attrib):
                if key.startswith(f"{{{XHTML_NS}}}"):
                    root.set("xmlns:aa2x", XHTML_NS)
                    el.set("aa2x:" + _local(key), el.attrib.pop(key))
        xml_body = _normalize_meta_charset_to_utf8(ET.tostring(root, encoding="unicode"))
        xhtml_bytes = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n' + xml_body).encode("utf-8")
        modified_xhtml[spine_item["path"]] = xhtml_bytes
        smil_name = PurePosixPath(spine_item["path"]).with_suffix('.smil').as_posix()
        # If every TOC link is dead, use a short opening excerpt for a chapter without a heading.
        smil_records.append({"smil_path": smil_name, "spine_path": spine_item["path"],
                             "mapping": mapping, "existing_ids": existing_ids,
                             "fallback_label": fallback_label})
    if not smil_records:
        raise ValueError("No spine document could be synchronized; refusing to substitute a text-only EPUB.")
    if carry is not None:
        raise ValueError("The book ends inside a script chunk that has more words than the EPUB text; failing closed."
                         f"{get_hidden_note(None, carry['group'], carry['matched_words'])}")
    if cursor != len(script_entries):
        entry = script_entries[cursor]
        raise ValueError(
            f"Script entries outside spine coverage ([0..{cursor-1}] mapped of {len(script_entries)}); "
            f"failing closed. The first uncovered entry is audio chunk {entry['index'] + 1} in book order: "
            f"{entry['prepared_text'][:80]!r}.{get_hidden_note(None, cursor, 0)}")

    repaired_navigation = {}

    def navigation_evidence(archive, member_index):
        read = partial(_read_archive_xml_bounded, archive, max_bytes=_get_retained_xml_limit(),
                       member_index=member_index)
        resolver = EpubResourceResolver(archive.namelist(), declared_paths, package_path=opf_path)
        return EpubNavigationEvidence(read, resolver, manifest, package.find(namespace + 'spine'))

    def prepare_navigation(raw, resource, *, retained_only=False):
        if resource in repaired_navigation:
            return repaired_navigation[resource]

        def replacement_title(href, warning):
            encoding_warnings.append(warning)
            parsed = split_epub_href(href)
            if parsed and parsed.path and not parsed.scheme and not parsed.netloc and href.isascii():
                path = _resolve_uri_path(parsed.path, posixpath.dirname(resource), 'navigation target')
                return chapter_titles.get(path)
            return None

        before = len(encoding_warnings)
        prepared = get_epub_navigation_export_bytes(
            raw, resource, replacement_title=replacement_title, retained_only=retained_only,
            evidence=evidence, on_warning=encoding_warnings.append)
        if len(encoding_warnings) > before:
            # Reuse the repair for publication without repeating its warnings.
            repaired_navigation[resource] = prepared
        return prepared

    base_dir = _opf_dir(opf_path)
    with zipfile.ZipFile(io.BytesIO(retained_epub_bytes)) as _src:
        evidence = navigation_evidence(_src, _get_archive_member_index(_src.infolist()))
        taken = {info.filename for info in _src.infolist()}
        nav_items = [item for item in package.findall(namespace + 'manifest/' + namespace + 'item')
                     if is_navigation_document(item.get('properties'))]
        validate_retained_nav_count(nav_items)
        points, replacement = get_readaloud_navigation_points(
            _src, manifest, opf_path, package.find(namespace + 'spine'), toc_status=meta["toc_status"],
            ncx_selected=meta["ncx_selected"], omitted=meta["omitted_navigation"],
            prepare_navigation=prepare_navigation)
    old_smil_paths = set()
    for item in package.findall(namespace + 'manifest/' + namespace + 'item'):
        if item.get('media-type') == SMIL_MEDIA_TYPE:
            href = item.get('href') or ''
            parsed = split_epub_href(href)
            if (parsed is None or parsed.scheme or parsed.netloc
                    or parsed.query or parsed.fragment):
                raise ValueError("Retained EPUB has an external/fragment SMIL reference.")
            old_smil_paths.add(_resolve_uri_path(parsed.path, base_dir, "SMIL href"))
    for record in smil_records:
        if record["smil_path"] in taken and record["smil_path"] not in old_smil_paths:
            record["smil_path"] = _stepped_path(record["smil_path"], taken)
        taken.add(record["smil_path"])
    # Audio sits beside the OPF; SMIL src is relative to each SMIL directory.
    audio_child = audio_filename if "/" in audio_filename else "audio/" + audio_filename
    audio_path_in_epub = audio_child if base_dir == '' else f"{base_dir}/{audio_child}"
    if audio_path_in_epub in taken:
        audio_path_in_epub = _stepped_path(audio_path_in_epub, taken)
    taken.add(audio_path_in_epub)
    ET.register_namespace('', SMIL_NS)
    ET.register_namespace('epub', OPS_NS)
    for record in smil_records:
        _ensure_not_cancelled(cancel_check)
        smil_dir = str(PurePosixPath(record["smil_path"]).parent)
        audio_src = (posixpath.relpath(audio_path_in_epub, smil_dir)
                     if smil_dir != "." else audio_path_in_epub)
        smil_text = build_smil_document(record["mapping"], audio_src, sample_rate,
                                        existing_ids=record["existing_ids"],
                                        spine_relpath=record["spine_path"],
                                        smil_relpath=record["smil_path"])
        output_members[record["smil_path"]] = ('<?xml version="1.0" encoding="UTF-8"?>\n' + smil_text).encode("utf-8")
    output_members[audio_path_in_epub] = audio_bytes
    output_members.update(modified_xhtml)
    # OPF updates: manifest items + spine media-overlay + metadata.
    ET.register_namespace('opf', OPF_NS)
    ET.register_namespace('dc', DC_NS)
    manifest_el = package.find(namespace + 'manifest')
    spine_el = package.find(namespace + 'spine')
    if manifest_el is None or spine_el is None:
        raise ValueError("Retained EPUB package lacks manifest or spine.")
    if omitted_ids:
        if package.find(namespace + 'guide') is not None:
            raise ValueError("Set the source media type for the untyped spine item before "
                             "exporting a package with guide references.")
        for item in manifest_el.findall(namespace + 'item'):
            if item.get('id') in omitted_ids:
                if item.get('properties') or set(item.attrib) - {'id', 'href', 'media-type', 'media-overlay'}:
                    raise ValueError("Set the source media type for the untyped manifest item with package roles.")
                manifest_el.remove(item)
        for itemref in spine_el.findall(namespace + 'itemref'):
            if itemref.get('idref') in omitted_ids:
                if set(itemref.attrib) - {'idref', 'linear'}:
                    raise ValueError("Set the source media type for the untyped item with spine metadata.")
                spine_el.remove(itemref)
    guide_el = package.find(namespace + 'guide')
    if guide_el is not None:
        package.remove(guide_el)
    ncx_id = get_ncx_id(manifest, spine_el)
    if ncx_id is not None:
        spine_el.set('toc', ncx_id)
    elif spine_el.get('toc') is not None:
        del spine_el.attrib['toc']
    metadata_el = package.find(namespace + 'metadata')
    if metadata_el is None:
        raise ValueError("Retained EPUB package lacks metadata.")
    # Strip stale overlay state so regeneration never duplicates or orphans.
    for item in list(manifest_el.findall(namespace + 'item')):
        if item.get('media-type') == SMIL_MEDIA_TYPE:
            manifest_el.remove(item)
    for item in manifest_el.findall(namespace + 'item'):
        if item.get('media-overlay') is not None:
            del item.attrib['media-overlay']
        tokens = [t for t in split_xml_tokens(item.get('properties')) if t and t != 'media-overlay']
        if tokens:
            item.set('properties', ' '.join(tokens))
        elif item.get('properties') is not None:
            del item.attrib['properties']
    for meta_el in list(metadata_el.findall(namespace + 'meta')):
        if meta_el.get('property') in ('media:duration', 'dcterms:modified') \
                or meta_el.get('name') == 'media:duration':
            metadata_el.remove(meta_el)
    existing_ids = {item.get('id') for item in manifest_el.findall(namespace + 'item')
                    if item.get('id')}
    # Preserve the existing page when filling an empty TOC from the NCX.
    if points:
        nav_path = (f"{base_dir}/nav.xhtml" if base_dir else "nav.xhtml")
        nav_path = (manifest[nav_items[0].get('id')]['path'] if nav_items
                    else _stepped_path(nav_path, taken))
        taken.add(nav_path)
        nav_dir = str(PurePosixPath(nav_path).parent)
        nav_dir = '' if nav_dir == '.' else nav_dir
        language = meta.get("language") or "en"
        title = (meta.get("title") or "Table of Contents")
        ET.register_namespace('', XHTML_NS)
        ET.register_namespace('epub', OPS_NS)
        html = ET.Element(f"{{{XHTML_NS}}}html", lang=language)
        html.set('{http://www.w3.org/XML/1998/namespace}lang', language)
        head = ET.SubElement(html, f"{{{XHTML_NS}}}head")
        ET.SubElement(head, f"{{{XHTML_NS}}}title").text = f"{title} – Table of Contents" if title else "Table of Contents"
        body = ET.SubElement(html, f"{{{XHTML_NS}}}body")
        nav = ET.SubElement(body, f"{{{XHTML_NS}}}nav",
                            {'{%s}type' % OPS_NS: 'toc'})
        ol = ET.SubElement(nav, f"{{{XHTML_NS}}}ol")

        def _add_points(parent_ol, pts):
            for pt in pts:
                li = ET.SubElement(parent_ol, f"{{{XHTML_NS}}}li")
                a = ET.SubElement(li, f"{{{XHTML_NS}}}a",
                                  href=_nav_links_href(pt["full"], pt["fragment"], nav_dir))
                a.text = pt["label"]
                if pt["children"]:
                    sub = ET.SubElement(li, f"{{{XHTML_NS}}}ol")
                    _add_points(sub, pt["children"])

        _add_points(ol, points)
    if not nav_items or replacement:
        nav_xml = ET.tostring(html, encoding="unicode")
        nav_bytes = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n' + nav_xml).encode("utf-8")
        output_members[nav_path] = nav_bytes
    if not nav_items:
        nav_id = _fresh_id(existing_ids, 'aa2-nav')
        existing_ids.add(nav_id)
        ET.SubElement(manifest_el, namespace + 'item',
                      {'id': nav_id, 'href': _relative_to_opf(nav_path, base_dir),
                       'media-type': XHTML_MEDIA_TYPE, 'properties': 'nav'})
    for record in smil_records:
        href = _relative_to_opf(record["smil_path"], base_dir)
        sid = _fresh_id(existing_ids, 'aa2-smil')
        existing_ids.add(sid)
        ET.SubElement(manifest_el, namespace + 'item',
                      {'id': sid, 'href': href, 'media-type': SMIL_MEDIA_TYPE})
        record["smil_id"] = sid
    audio_href = _relative_to_opf(audio_path_in_epub, base_dir)
    audio_id = _fresh_id(existing_ids, 'aa2-audio')
    existing_ids.add(audio_id)
    ET.SubElement(manifest_el, namespace + 'item',
                  {'id': audio_id, 'href': audio_href, 'media-type': "audio/mpeg"})
    # Metadata: one fresh modified + SMIL-clock durations.
    package.set('version', '3.0')
    modified = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    total_ms = 0
    for record in smil_records:
        overlay_ms = _overlay_duration_ms(record["mapping"], sample_rate)
        total_ms += overlay_ms
        meta_el = ET.SubElement(metadata_el, namespace + 'meta', property="media:duration")
        meta_el.set('refines', f"#{record['smil_id']}")
        meta_el.text = _format_clock_ms(overlay_ms)
    pub_meta = ET.SubElement(metadata_el, namespace + 'meta', property="media:duration")
    pub_meta.text = _format_clock_ms(total_ms)
    mod_meta = ET.SubElement(metadata_el, namespace + 'meta', property="dcterms:modified")
    mod_meta.text = modified
    manifest_by_href = {}
    for item in manifest_el.findall(namespace + 'item'):
        item_info = manifest.get(item.get('id'))
        if item_info and item_info.get('recovered'):
            item.set('href', _relative_to_opf(item_info['path'], base_dir))
        manifest_by_href[item.get('href')] = item
    for record in smil_records:
        xhtml_href = _relative_to_opf(record["spine_path"], base_dir)
        target = manifest_by_href.get(xhtml_href)
        if target is None:
            if record["spine_path"] in old_smil_paths:
                raise ValueError("Retained EPUB spine document has no manifest item.")
            for itemref in spine_el.findall(namespace + 'itemref'):
                path_item = manifest.get(itemref.get('idref'))
                if path_item and path_item["path"] == record["spine_path"]:
                    for item in manifest_el.findall(namespace + 'item'):
                        if item.get('id') == itemref.get('idref'):
                            target = item
                            break
                    break
        if target is None:
            raise ValueError("Retained EPUB spine document has no manifest item.")
        target.set('media-overlay', record["smil_id"])
        # The narrated document parsed as XHTML before an overlay was built,
        # so the output declares the one media type EPUB 3 overlays and the
        # built-XHTML validator require. This canonicalizes case/parameter
        # variants and records an XML-compatible text/html chapter as XHTML;
        # text/html that was not XML-compatible never reaches this point.
        target.set('media-type', XHTML_MEDIA_TYPE)
    for itemref in spine_el.findall(namespace + 'itemref'):
        if 'media-overlay' in itemref.attrib:
            del itemref.attrib['media-overlay']
    ET.register_namespace('opf', OPF_NS)
    ET.register_namespace('dc', DC_NS)
    new_opf = ET.tostring(package, encoding="utf-8", xml_declaration=True)
    output_members[opf_path] = new_opf
    # Container: ensure the EPUB 3 rootfile media type.
    with zipfile.ZipFile(io.BytesIO(retained_epub_bytes)) as source:
        try:
            container_raw = _read_archive_member_bounded(
                source, 'META-INF/container.xml', MAX_PUBLICATION_XML_BYTES)
        except ValueError as error:
            raise ValueError("Retained EPUB lacks META-INF/container.xml.") from error
    try:
        # size-bounded archive member.
        container = _parse_safe_epub_xml(container_raw, 'META-INF/container.xml',
                                         package=True)
    except (ET.ParseError, EpubXmlEncodingError) as error:
        raise ValueError("Retained EPUB container is malformed.") from error
    container_ns = container.tag.split('}')[0] + '}' if '}' in container.tag else ''
    if container_ns != '{%s}' % CONTAINER_NS:
        raise ValueError("Retained EPUB container is not in the OCF container namespace.")
    for rootfile in container.findall(container_ns + 'rootfiles/' + container_ns + 'rootfile'):
        rootfile.set('media-type', EPUB3_MEDIA_TYPE)
    ET.register_namespace('', CONTAINER_NS)
    output_members['META-INF/container.xml'] = ET.tostring(
        container, encoding="utf-8", xml_declaration=True)
    # Never copy skipped navigation resources.
    retained_stream = []
    with zipfile.ZipFile(io.BytesIO(retained_epub_bytes)) as source:
        infos = source.infolist()
        member_index = _get_archive_member_index(infos)
        evidence = navigation_evidence(source, member_index)
        nav_item_info = manifest.get(nav_items[0].get('id')) if nav_items else None
        retained_ncx = {item["path"] for item in manifest.values()
                        if is_ncx_document(item.get('media_type'))}
        xhtml_paths = {item["path"] for item in manifest.values()
                       if item.get('media_type') == XHTML_MEDIA_TYPE}
        for info in infos:
            if info.filename == "mimetype" or info.filename in output_members \
                    or info.filename == opf_path:
                continue
            if info.filename in meta["omitted_navigation"]:
                continue
            if info.filename in old_smil_paths or info.filename in omitted_paths:
                continue
            if info.is_dir():
                continue
            if info.filename in xhtml_paths:
                # Preserve auxiliary-XHTML acceptance under the tight
                # retained XML cap, archive budget, and entity-safety guard.
                raw = _read_archive_xml_bounded(
                    source, info.filename, _get_retained_xml_limit(), member_index=member_index)
                if nav_item_info and info.filename == nav_item_info["path"]:
                    raw = prepare_navigation(raw, info.filename)
                output_members[info.filename] = _normalize_retained_xhtml(raw, info.filename)
            elif info.filename in retained_ncx:
                # A reader may use the EPUB 2 fallback even beside a valid EPUB 3 nav.
                raw = _read_archive_xml_bounded(
                    source, info.filename, _get_retained_xml_limit(), member_index=member_index)
                output_members[info.filename] = prepare_navigation(raw, info.filename, retained_only=True)
            else:
                # Non-XML assets are streamed at write time below, so a
                # large member is never materialized in memory. No new
                # asset-size cap is invented; bytes are preserved.
                retained_stream.append(info.filename)
    if nav_item_info and nav_item_info["path"] in output_members:
        nav_resolver = EpubResourceResolver(
            (info.filename for info in infos),
            declared_paths=get_declared_manifest_paths(manifest), package_path=opf_path)
        if points and not replacement:
            # Validate links before replacing the unusable list. Keep the
            # page, landmarks, heading and list ID.
            path = nav_item_info["path"]
            try:
                root = _parse_safe_epub_xml(output_members[path], path)
            except (ET.ParseError, EpubXmlEncodingError) as error:
                raise ValueError(f"Built EPUB XHTML is malformed: {path}") from error
            toc = get_toc_navigation(root)
            if toc is None:
                body = root.find(f"{{{XHTML_NS}}}body")
                if body is not None:
                    body.append(nav)
            else:
                for link in toc.iter():
                    if _local(link.tag) == 'a' and link.get('href'):
                        try:
                            validate_readaloud_link(path, link.get('href'), member_index, resolver=nav_resolver)
                        except MissingNavTarget:
                            pass  # The NCX list replaces this link below.
                if any(len(group) for group in toc.iter() if _local(group.tag) in ('ol', 'ul')):
                    _repair_toc_list(toc, repair_leaf_spans=False, keep_empty_list=True)
                _prepare_fallback_toc_list(toc).extend(ol)
            ET.register_namespace('', XHTML_NS)
            output_members[path] = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        output_members[nav_item_info["path"]] = _repair_recovered_nav_links(
            output_members[nav_item_info["path"]], nav_item_info["path"], nav_resolver,
            retained_names=set(output_members).union(retained_stream),
            fallback_chapters=None if points else (
                (record["spine_path"], record["fallback_label"]) for record in smil_records))
    for item in manifest.values():
        if item.get('media_type') == XHTML_MEDIA_TYPE \
                and item["path"] in output_members \
                and item["path"] not in modified_xhtml:
            output_members[item["path"]] = _ensure_html5_doctype(output_members[item["path"]])
    if omitted_ids:
        _check_untyped_omissions(package, opf_path, manifest, omitted_ids, omitted_paths,
                                 output_members, retained_stream, container, audio_path_in_epub,
                                 {record["smil_path"] for record in smil_records})
    def write_archive(stored):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as out:
            out.writestr('mimetype', 'application/epub+zip', compress_type=zipfile.ZIP_STORED)
            for name, data in output_members.items():
                if name == 'mimetype':
                    continue
                out.writestr(name, data, compress_type=zipfile.ZIP_STORED if name in stored else None)
            if retained_stream:
                # Streamed copy with cancellation polls: a cancelled
                # build aborts here and the in-memory buffer is discarded
                # before any publication. No force_zip64: small entries
                # keep ordinary local headers (payload parity is the
                # guarantee; ZIP container metadata may differ from a
                # buffered writestr in data-descriptor framing only).
                with zipfile.ZipFile(io.BytesIO(retained_epub_bytes)) as source:
                    remaining_stream_budget = _get_retained_archive_limit()
                    for name in retained_stream:
                        _ensure_not_cancelled(cancel_check)
                        copied = _stream_retained_member(
                            source, out, name, cancel_check=cancel_check,
                            max_bytes=remaining_stream_budget,
                            **({'compress_type': zipfile.ZIP_STORED} if name in stored else {}))
                        remaining_stream_budget = max(0, remaining_stream_budget - copied)
        return buffer, {
            info.filename for info in out.infolist()
            if info.filename not in stored
            and _exceeds_expansion_ratio(info.file_size, info.compress_size, EPUB_MAX_EXPANSION_RATIO)
        }

    buffer, blank = write_archive(frozenset())
    if blank:
        # A blank stored picture deflates past the ratio that the validator accepts.
        _ensure_not_cancelled(cancel_check)
        buffer, _ = write_archive(blank)
    epub_bytes = buffer.getvalue()
    validation = validate_epub_readaloud(epub_bytes)
    # Retained nav counts have always required labels. NCX conversion now
    # refuses unlabelled points (#3302), matching the same label check.
    toc_entries = validation["labelled_toc_entries" if nav_items else "toc_links"]
    report = {"source_sha256": hashlib.sha256(retained_epub_bytes).hexdigest(),
              "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
              "audio_filename": audio_path_in_epub,
              "spine_documents": len(smil_records),
              "smil_files": validation["smil_files"],
              "skipped_spine_items": skipped_spine_items,
              "title": meta["title"], "author": meta["author"], "language": meta["language"],
              "toc_entries": toc_entries,
              "bytes": len(epub_bytes)}
    if encoding_warnings:
        report['encoding_warnings'] = encoding_warnings
    return epub_bytes, report


# Attribution: packaging/reference-validation ideas adapted from
# ReadAloudMaker (MIT, 2026 ReadAloudMaker contributors, pinned commit
# 5928795e9188222f75ea4776feabc6e6445d6379). Bundled-copy ideas (aeneas
# AGPLv3, syncabook) were not used; SMIL is driven by AA2 frame maps.
