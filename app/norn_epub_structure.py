"""EPUB container, spine, XHTML segmentation, and spoken-text helpers.

Extracted from :mod:`epub_readaloud` (#4261).
"""
import copy
import io
import posixpath
import re
import zipfile
import unicodedata
import xml.etree.ElementTree as ET
from contextvars import ContextVar
from pathlib import PurePosixPath
from urllib.parse import quote

from norn_epub_xml_safety import (
    MAX_EPUB_READALOUD_XML_BYTES,
    XHTML_NS,
    _get_archive_member_index,
    _get_retained_package,
    _get_retained_xml_limit,
    _get_validated_epub_language,
    _has_non_ascii_preserving_declaration,
    _parse_safe_epub_xhtml_chapter,
    _parse_safe_epub_xml,
    _read_archive_member_bounded,
    _read_archive_xml_bounded,
    _validate_raw_xml_entities,
    _validate_xml_entities,
    copy_element_tree,
)
from alexandria_alignment import (
    EpubMarkupRefusal,
    ForeignLabelSpacing,
    get_epub_word_text,
    get_foreign_tag_name,
    cut_xml_subtrees,
    decode_epub_markup,
    encode_epub_markup_as_utf8,
    HTML_PROJECTION_RE,
    HTML_SKIPPED_TAGS,
    HTML_BLOCKS,
    HTML_CONTAINERS,
    MAX_HTML_DEPTH,
    MAX_HTML_TAGS,
    check_epub_html_limits,
    get_epub_markup_refusal,
    html_hidden_handling_applies,
    is_aria_hidden,
    is_html_foreign_element,
    is_html_hidden,
    is_html_hidden_attrs,
    is_xhtml_break,
    is_xhtml_skipped_tag,
)
from epub_package import (
    EpubAmbiguousResourceError,
    EpubMissingSpineResourceError,
    EpubResourceResolver,
    EpubXmlEncodingError,
    check_epub_raw_uri,
    get_declared_manifest_paths,
    get_decoded_epub_fragment,
    get_decoded_epub_path,
    get_epub_declaration_refusal,
    get_epub_local_uri,
    get_epub_toc_entries,
    get_normalized_media_type,
    get_spine_index_by_key,
    get_spine_itemrefs,
    is_linear_spine_item,
    is_navigation_document,
    is_ncx_document,
    split_epub_href,
    split_epub_navigation_href,
)
from ruby_text import RUBY_READING_TAG, RUBY_TAG, RubyCollector

MAX_INLINE_STACK_CELLS = 1024 * 1024
MAX_SENTENCE_CLONE_BYTES = MAX_EPUB_READALOUD_XML_BYTES
MAX_SENTENCE_SOURCE_CHARS = 200000
_XML_ATTLIST_LITERAL_MIN_BYTES = 64
_HTML_OR_ENTITY_PROJECTION_RE = re.compile(
    rf'<!ENTITY|{HTML_PROJECTION_RE.pattern}', HTML_PROJECTION_RE.flags)
OPS_NS = "http://www.idpf.org/2007/ops"
SMIL_NS = "http://www.w3.org/ns/SMIL"
OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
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
_LEGACY_JOINED_TAGS = _LEGACY_JOINED_BLOCKS | _LEGACY_JOINED_CONTAINERS | {'option', 'hr', 'svg'}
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


def _is_excluded_tag(tag, excluded_tags, *, legacy_joined=False):
    if excluded_tags is not _EXCLUDE and _is_head_element(tag, excluded_tags):
        return True
    if excluded_tags is _XHTML_EXCLUDE or excluded_tags is _XHTML_BODY_EXCLUDE:
        return is_xhtml_skipped_tag(
            _local(tag), _namespace(tag), in_body=excluded_tags is _XHTML_BODY_EXCLUDE,
            include_svg_code=not legacy_joined)
    return tag in excluded_tags or _flow_name(tag, excluded_tags) in excluded_tags


# --- URI <-> archive-path boundary -------------------------------------
# ZIP member names are decoded archive paths and stay that way. URIs in
# OPF/SMIL/nav attributes are percent-encoded exactly once from those
# decoded paths (path and fragment encoded separately), and resolved
# back by exactly one strict percent-decode. Valid source hrefs are
# preserved verbatim in the output OPF/nav bytes and are never
# re-encoded here, so an already-encoded ``chap%20one.xhtml`` is not
# double-encoded to ``%2520``; a literal ``%`` in a ZIP name encodes to
# ``%25`` (``a%2Fb.xhtml`` -> ``a%252Fb.xhtml``).
# Raw non-ASCII is a valid IRI (EPUBCheck accepts ``café.xhtml`` raw)
# and is accepted on resolution. Safe relative in-archive local paths in
# source manifests and navigation may use literal spaces (#4613, #4651);
# export escapes them as ``%20``, while built exports must carry ``%20``.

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
    check_epub_raw_uri(raw_path, what)
    decoded = get_decoded_epub_path(raw_path, what)
    base = base_dir if base_dir else "."
    joined = posixpath.normpath(posixpath.join(base, decoded))
    if joined == ".." or joined.startswith(("../", "/")):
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
        path = parsed.path
        if '[' in href or ']' in href:
            # urlsplit can discard leading spaces, tabs and line endings.
            if path != href:
                raise ValueError(f"Invalid URI in manifest href: {href!r}")
            path = get_epub_local_uri(path, "manifest href")
        declared_path = _resolve_uri_path(path, str(PurePosixPath(opf_path).parent),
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
            escaped_spaces = ' ' in href and '[' in href and ']' in href
            if resolved_path is None and escaped_spaces:
                raise ValueError(f"Missing EPUB manifest resource: {declared_path!r}")
            manifest[item_id]["path"] = (
                resolved_path if resolved_path is not None else declared_path)
            # The builder writes a recovered href from the decoded member
            # name, escaping spaces and brackets exactly once.
            manifest[item_id]["recovered"] = recovered or escaped_spaces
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
                    or _is_excluded_tag(child.tag, excluded, legacy_joined=legacy_joined)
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
                            older_ruby=older_ruby, legacy_joined=legacy_joined))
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
            if at is None or char != actual:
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


def _collect_ruby_element(ruby, excluded_tags, *, skip_titles=False, in_svg=False, older_ruby=False,
                          on_reading=None, legacy_joined=False):
    """Collect spoken pairs, optionally reporting each completed pair with its rt element."""
    collector = RubyCollector(older_rule=older_ruby)

    def _walk(node, in_svg):
        tag = _flow_name(node.tag, excluded_tags)
        if (_is_skipped_title(node.tag, excluded_tags, skip_titles=skip_titles, in_svg=in_svg)
                or _is_excluded_tag(node.tag, excluded_tags, legacy_joined=legacy_joined)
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
        if on_reading is not None and tag == RUBY_READING_TAG:
            before = len(collector.pairs)
            collector.end_tag(tag)
            if len(collector.pairs) > before:
                on_reading(node, *collector.pairs[-1])
        else:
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
    clone = copy_element_tree(element)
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
                or _is_excluded_tag(child.tag, excluded_tags, legacy_joined=legacy_joined)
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
        stack.extend((child, element_hidden, in_head) for child in reversed(list(element)))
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
        if (_is_excluded_tag(el.tag, policy, legacy_joined=legacy_joined)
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
                    (_is_excluded_tag(child.tag, excluded, legacy_joined=legacy_joined)
                     or _is_hidden_element(child, excluded)))):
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
        if not apply_hidden and (raw.count(b'<') > MAX_HTML_DEPTH or b'\x00' in raw[:4]):
            try:
                decoded_html = decode_epub_markup(raw, resource=path)
            except EpubMarkupRefusal:
                raise
            except (LookupError, UnicodeError, ValueError):
                decoded_html = None
            if decoded_html is not None:
                check_epub_html_limits(decoded_html, resource=path)
        root = _parse_safe_epub_xhtml_chapter(raw, path)
    except (ET.ParseError, EpubXmlEncodingError) as error:
        # An unprocessable encoding declaration is malformed input here, not
        # an unhandled ValueError (#2370).
        raise ValueError(f"Spine document is malformed: {path}") from error
    if not apply_hidden:
        node_count = 0
        depth_stack = [(root, 1)]
        while depth_stack:
            node, depth = depth_stack.pop()
            node_count += 1
            if node_count > MAX_HTML_TAGS:
                raise EpubMarkupRefusal(f'EPUB HTML chapter exceeds tag count limit: {path!r}')
            if depth > MAX_HTML_DEPTH:
                raise EpubMarkupRefusal(f'EPUB HTML chapter exceeds nesting depth limit: {path!r}')
            depth_stack.extend((child, depth + 1) for child in node)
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
                    or _is_excluded_tag(el.tag, policy, legacy_joined=legacy_joined) and not is_head):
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


def get_spoken_words(text):
    """Normalized words of :func:`get_spoken_text` (see get_normalized_words)."""
    return get_normalized_words(get_spoken_text(text))


# Containers whose content model accepts a <div> wrapper.
_SPAN_WRAP_PARENT_TAGS = {'body', 'div', 'section', 'article', 'main', 'header', 'footer',
                          'aside', 'blockquote', 'figure', 'nav', 'fieldset',
                          'center', 'details', 'form', 'search', 'dialog'}


def get_readaloud_toc_status(tocs, decisions):
    """An unlabelled link still counts in a retained nav, even without a spoken title."""
    if tocs:
        return 'links' if any(_local(a.tag) == 'a' and a.get('href') for a in tocs[0].iter()) else 'empty'
    return decisions[0][1]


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
