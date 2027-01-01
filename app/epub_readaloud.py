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
import datetime
import hashlib
import io
import logging
import posixpath
import re
import struct
import unicodedata
import zipfile
import zlib
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import cache, partial
from itertools import chain, groupby, islice, takewhile
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote

import source_normalization
from norn_epub_xml_safety import (
    CONTAINER_NS,
    MAX_EPUB_READALOUD_XML_BYTES,
    MAX_PUBLICATION_XML_BYTES,
    UnsafeXmlEntityError,
    XHTML_NS,
    _EXPAT_AMPLIFICATION_ERROR,
    _EXTRA_CORRUPT_ZIP_ERRORS,
    _META_OR_SKIPPED_RE,
    _XML_BYTE_VIEW,
    _exceeds_expansion_ratio,
    _get_archive_member_index,
    _get_retained_archive_limit,
    _get_retained_css_limit,
    _get_retained_member_limit,
    _get_retained_svg_limit,
    _get_retained_xml_limit,
    _normalize_meta_charset_to_utf8,
    _normalize_retained_xhtml,
    _parse_safe_epub_xhtml_chapter,
    _parse_safe_epub_xml,
    _preflight_readaloud_archive,
    _read_archive_member_bounded,
    _read_archive_xml_bounded,
    _validate_raw_xml_entities,
    _validate_xml_entities,
    _validate_zip_member_entry,
    get_epub_language_from_path,
)
from alexandria_alignment import (
    EPUB_CORRUPT_ARCHIVE_ERRORS,
    EPUB_MAX_EXPANDED_BYTES,
    EPUB_MAX_EXPANSION_RATIO,
    EPUB_MAX_MEMBERS,
    EPUB_XML_DECL_MAX_BYTES,
    EpubCorruptStreamError,
    EpubMarkupRefusal,
    ForeignLabelSpacing,
    get_epub_navigation_export_bytes,
    get_epub_word_text,
    get_toc_navigation,
    is_safe_epub_member_name,
    split_xml_tokens,
)
from epub_html5 import Html5Reader
from epub_html5_helper import get_xhtml_stylesheet
from epub_package import (
    EpubAmbiguousResourceError,
    EpubResourceError,
    UnsafeEpubMember,
    EpubNavigationEvidence,
    _read_bounded_zip_member,
    _resolve_epub_href,
    preflight_retained_members as _preflight_retained_members,
    EpubResourceResolver,
    EpubXmlEncodingError,
    get_declared_manifest_paths,
    get_epub_package,
    get_ncx_id,
    get_normalized_media_type,
    is_html_document,
    is_navigation_document,
    is_ncx_document,
    parse_epub_xhtml_chapter,
    split_epub_href,
    split_epub_navigation_href,
)

from nanahoshi_epub_navigation_text import _get_inline_visibility
from ruby_text import RUBY_FALLBACK_TAG, RUBY_READING_TAG, RUBY_TAG, _is_kana_reading
from norn_epub_structure import (
    DC_NS,
    EPUB3_MEDIA_TYPE,
    MAX_SENTENCE_CLONE_BYTES,
    OPF_NS,
    OPS_NS,
    SMIL_MEDIA_TYPE,
    SMIL_NS,
    XHTML_MEDIA_TYPE,
    _EXCLUDE_METADATA,
    _FLOW_BLOCKS,
    _LEGACY_JOINED_TAGS,
    _WORDS_RE,
    _XHTML_BODY_EXCLUDE,
    _XHTML_EXCLUDE,
    _collect_ruby_element,
    _direct_pieces,
    _encode_uri_path,
    _first_visible_body,
    _flow_name,
    _get_chapter_segments,
    _get_excluded_tags,
    _get_extraction_toc_targets,
    _get_fallback_chapter_label,
    _get_flow_exclusions,
    _get_flow_segments,
    _get_inserted_title_prefixes,
    _get_loose_flow_root,
    _get_older_ruby_segments,
    _get_optional_titles,
    _get_visible_label_text,
    _has_direct_text,
    _has_mixed_flow,
    _is_excluded_tag,
    _is_hidden_element,
    _is_skipped_title,
    _is_title_element,
    _is_xhtml_break,
    _local,
    _matched_book,
    _namespace,
    _resolve_uri_path,
    _spine_document_media_type,
    _visible_pieces,
    _visible_text,
    get_head_body_chapter_decision,
    get_literal_xhtml_markup,
    get_normalized_words,
    get_open_group_carry,
    get_readaloud_toc_status,
    get_spine_documents,
    get_spoken_text,
    get_spoken_words,
    get_xhtml_segments,
    is_head_body_chapter,
)
from norn_readaloud_markup import (
    _ExportCancelledError,
    _apply_span_group_wrappers,
    _clip_bounds_ms,
    _clone_atom,
    _ensure_not_cancelled,
    _event_index,
    _format_clock_ms,
    _get_script_words,
    _inline_events,
    _is_textless_element,
    _overlay_duration_ms,
    _sentence_rows_for_segment,
    _stream_retained_member,
    _svg_has_text,
    build_smil_document,
    is_wordless_epub_row,
)
from norn_readaloud_navigation import (
    MissingNavTarget,
    _ensure_html5_doctype,
    _fresh_id,
    _get_toc_href_target,
    _get_toc_list_error,
    _nav_links_href,
    _opf_dir,
    _prepare_fallback_toc_list,
    _relative_to_opf,
    _repair_leaf_toc_spans,
    _repair_recovered_nav_links,
    _repair_toc_list,
    _stepped_path,
    get_ncx_points,
    get_new_nav_path,
    get_old_smil_paths,
    get_readaloud_navigation_points,
    get_serialized_xml,
    validate_epub_readaloud,
    validate_readaloud_link,
    validate_readaloud_manifest,
    validate_readaloud_spine,
    validate_retained_nav_count,
)
from norn_readaloud_alignment import (
    _HIDDEN_WORDS_NOTE,
    _JOINED_WORDS_NOTE,
    _SynchronizationRefusal,
    _describe_hidden_words,
    get_former_entries,
    get_word_alignment_score,
    map_spine_to_chunks,
)
from source_normalization import (
    _GutenbergBook,
    _get_gutenberg_notice_ranges,
    iter_source_paragraph_ranges,
    strip_known_front_matter,
    strip_publisher_matter,
)
from speech_policy import SCENE_BREAK_MARKER
from utils import get_unsafe_text_controls

__all__ = [
    "EPUB_MAX_EXPANDED_BYTES",
    "EPUB_MAX_EXPANSION_RATIO",
    "EPUB_MAX_MEMBERS",
    "EPUB_XML_DECL_MAX_BYTES",
    "EpubCorruptStreamError",
    "EpubResourceResolver",
    "EpubXmlEncodingError",
    "Html5Reader",
    "MAX_EPUB_READALOUD_XML_BYTES",
    "MissingNavTarget",
    "SMIL_MEDIA_TYPE",
    "SMIL_NS",
    "UnsafeXmlEntityError",
    "XHTML_MEDIA_TYPE",
    "XHTML_NS",
    "_EXCLUDE_METADATA",
    "_EXPAT_AMPLIFICATION_ERROR",
    "_META_OR_SKIPPED_RE",
    "_WORDS_RE",
    "_XHTML_EXCLUDE",
    "_XML_BYTE_VIEW",
    "_clip_bounds_ms",
    "_clone_atom",
    "_collect_ruby_element",
    "_direct_pieces",
    "_event_index",
    "_first_visible_body",
    "_get_chapter_segments",
    "_get_flow_segments",
    "_get_loose_flow_root",
    "_get_retained_member_limit",
    "_get_toc_href_target",
    "_get_toc_list_error",
    "_has_direct_text",
    "_has_mixed_flow",
    "_inline_events",
    "_is_skipped_title",
    "_is_textless_element",
    "_is_title_element",
    "_parse_safe_epub_xhtml_chapter",
    "_preflight_readaloud_archive",
    "_preflight_retained_members",
    "_repair_leaf_toc_spans",
    "_spine_document_media_type",
    "_validate_raw_xml_entities",
    "_validate_xml_entities",
    "_visible_pieces",
    "_visible_text",
    "build_epub_readaloud",
    "build_smil_document",
    "expat",
    "get_entries_to_align",
    "get_epub_language_from_path",
    "get_epub_package",
    "get_former_entries",
    "get_head_body_chapter_decision",
    "get_literal_xhtml_markup",
    "get_ncx_points",
    "get_normalized_words",
    "get_readaloud_navigation_points",
    "get_readaloud_toc_status",
    "get_spine_documents",
    "get_spoken_text",
    "get_spoken_words",
    "get_toc_navigation",
    "get_word_alignment_score",
    "get_xhtml_segments",
    "is_head_body_chapter",
    "is_wordless_epub_row",
    "map_spine_to_chunks",
    "parse_epub_xhtml_chapter",
    "validate_epub_readaloud",
    "validate_readaloud_link",
    "validate_readaloud_manifest",
    "validate_readaloud_spine",
    "validate_retained_nav_count",
]


def get_entries_to_align(*, script_entries, **inputs):
    """Return the takes with the words that match the EPUB, because an aligner needs them before the build."""
    former = get_former_entries(script_entries)
    if former != script_entries:
        try:
            _, matched = _build_matching_book(script_entries, **inputs)
            return matched
        except (ValueError, ET.ParseError):
            return former
    return script_entries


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
        written[opf_path] = (b"<?xml version='1.0' encoding='utf-8'?>\n"
                             + get_serialized_xml(package).encode('utf-8'))
        for path, data in written.items():
            if path in member_index:
                archive.filelist.remove(archive.NameToInfo.pop(path))
            archive.writestr(path, data)
    return buffer.getvalue()


def build_epub_readaloud(*, script_entries, **inputs):
    """Build a source-preserving EPUB 3 read-aloud archive (see _build_from_either_html)."""
    book, _ = _build_matching_book(script_entries, **inputs)
    return book


_REDUNDANT_COPYRIGHT_RE = re.compile(r"\bcopyright\s*©|©\s*copyright\b", re.IGNORECASE)


class _VerbalizedCopyrightTexts(dict):
    """Match chunks where group_into_chunks verbalized © next to 'copyright' (#4725)."""

    def __init__(self, reading):
        super().__init__()
        self._reading = reading

    def __contains__(self, key):
        return True

    def __getitem__(self, key):
        if not super().__contains__(key):
            from speech_policy import get_spoken_symbol, get_spoken_word_text
            from speech_text import get_speech_normalization
            value = key.replace("©", get_spoken_word_text(get_spoken_symbol("©"))) if "©" in key else key
            super().__setitem__(key, get_speech_normalization(value, self._reading)["text"])
        return super().__getitem__(key)


def _build_matching_book(script_entries, **inputs):
    """Match the whole EPUB and the takes under one reading, newest first.

    Before #4441 the voice said "35" for "3~5". Before #4343 it kept struck
    words, and before #3831 it also said "star" for "――☆――". Only retry a
    reading that can change the words.
    """
    from speech_text import SAVED_SPEECH_READINGS, SPEECH_BEFORE_4343, get_speech_normalization
    texts = {}
    inputs["get_source_texts"] = cache(partial(_get_source_texts, inputs["retained_epub_bytes"]))
    matched_book: Any = _matched_book
    today = matched_book.set((True, texts))
    try:
        return _build_from_either_html(script_entries=script_entries, **inputs), script_entries
    except _ExportCancelledError:
        raise
    except ValueError:
        has_redundant_copyright = any(_REDUNDANT_COPYRIGHT_RE.search(text) for text in texts)
        if has_redundant_copyright:
            verbalized = _VerbalizedCopyrightTexts(True)
            matched_book.set((True, verbalized))
            try:
                return _build_from_either_html(script_entries=script_entries, **inputs), script_entries
            except _ExportCancelledError:
                raise
            except ValueError:
                for text in verbalized:
                    if text not in texts:
                        texts[text] = get_speech_normalization(text, True)["text"]
        for reading in SAVED_SPEECH_READINGS:
            if reading == SPEECH_BEFORE_4343 and not any("~~" in text for text in texts):
                continue
            former = get_former_entries(script_entries, reading)
            former_texts = {text: get_speech_normalization(text, reading)["text"] for text in texts}
            if (former, former_texts) == (script_entries, texts):
                continue
            matched_book.set((reading, former_texts))
            try:
                return _build_from_either_html(script_entries=former, **inputs), former
            except _ExportCancelledError:
                raise
            except ValueError:
                if (has_redundant_copyright
                        or any(_REDUNDANT_COPYRIGHT_RE.search(text) for text in former_texts)):
                    matched_book.set((reading, _VerbalizedCopyrightTexts(reading)))
                    try:
                        return _build_from_either_html(script_entries=former, **inputs), former
                    except _ExportCancelledError:
                        raise
                    except ValueError:
                        pass
                continue
        raise
    finally:
        matched_book.reset(today)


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

    def make_inline_loader(archive_bytes):
        cached = {}

        def load(*, legacy_bodyless_root=False, older_ruby=False, precomputed=None):
            key = (legacy_bodyless_root, older_ruby)
            if key not in cached:
                cached[key] = _get_inline_segment_texts(
                    archive_bytes,
                    legacy_bodyless_root=legacy_bodyless_root,
                    older_ruby=older_ruby,
                    cancel_check=cancel_check,
                    precomputed=precomputed,
                )
            return cached[key]

        return load

    try:
        book = _get_xhtml_book(retained_epub_bytes, cancel_check, warnings.append)
        if book is not None:
            epub_bytes, report = build(
                retained_epub_bytes=book,
                get_inline_texts=make_inline_loader(book),
            )
            report['source_sha256'] = hashlib.sha256(retained_epub_bytes).hexdigest()
            return epub_bytes, report
    except _ExportCancelledError:
        raise
    except Exception as error:
        refusal = error
        if not isinstance(error, ValueError):  # a fault of the app, and not a book that does not fit
            logging.getLogger("AlexandriaUI").warning("The export reads the HTML chapters as they are.", exc_info=error)
    try:
        return build(
            retained_epub_bytes=retained_epub_bytes,
            get_inline_texts=make_inline_loader(retained_epub_bytes),
        )
    except _ExportCancelledError:
        raise
    except ValueError as error:
        if isinstance(refusal, ValueError) and book is not None:
            error = _get_clearer_refusal(refusal, error)
        if warnings:
            error.args = (f'{error} ({warnings[0]})',)
        raise error from None


def _has_visible_decomposed_reading(root, segments, media_type):
    """Only a reading in narrated flow can justify changing the whole book's ruby rule."""
    excluded = _get_excluded_tags(media_type)
    if not segments or not any(_flow_name(el.tag, excluded) == RUBY_READING_TAG for el in root.iter()):
        return False

    # Normal extraction keeps CSS-styled text. For retry evidence, display:none
    # prunes a subtree but a descendant can override inherited visibility.
    starts = {segment["element"]: segment for segment in segments}
    pending = [(root, True)]
    while pending:
        element, inherited = pending.pop()
        segment = starts.get(element)
        if segment is None:
            if _is_hidden_element(element, excluded):
                continue
            visible = _get_inline_visibility(element, inherited)
            if visible is not None:
                pending.extend((child, visible) for child in element)
            continue
        policy = _XHTML_BODY_EXCLUDE if segment.get("in_body") else excluded
        if _has_decomposed_segment_reading(segment, policy, inherited):
            return True
    return False


def _is_new_kana_reading(text):
    # #4019 made decomposed kana readable. Bouten changed in the opposite
    # direction, so a mere difference would admit them too.
    return _is_kana_reading(text) and not _is_kana_reading(text, older_rule=True)


def _has_changed_ruby_words(ruby, policy, visible_readings, *, skip_titles, in_svg):
    """Check the same rt in the real narration, which keeps CSS-styled text."""
    changed = False

    def check_pair(element, base, reading):
        nonlocal changed
        if (element in visible_readings and _is_new_kana_reading(reading)
                and get_normalized_words(base) != get_normalized_words(reading)):
            changed = True

    collect = partial(_collect_ruby_element, ruby, policy, skip_titles=skip_titles, in_svg=in_svg)
    current = collect(on_reading=check_pair)
    if not changed:
        return False
    # A nested ruby's words can themselves be replaced by an outer reading.
    older = collect(older_ruby=True)
    return get_normalized_words(current.get_spoken_text()) != get_normalized_words(older.get_spoken_text())


def _has_decomposed_segment_reading(segment, excluded, inherited):
    """Join visible text inside each rt, including tails of omitted children."""
    skip_titles = bool(segment.get("skip_titles"))
    reading: list[str] | None = None
    candidates = set()

    def check(node, policy, in_svg, in_ruby, parent_visible):
        nonlocal reading
        policy = _get_flow_exclusions(node, policy)
        tag = _flow_name(node.tag, policy)
        if ((in_ruby and tag == RUBY_FALLBACK_TAG) or _is_hidden_element(node, policy)
                or _is_excluded_tag(node.tag, policy)
                or _is_skipped_title(node.tag, policy, skip_titles=skip_titles, in_svg=in_svg)):
            return False
        visible = _get_inline_visibility(node, parent_visible)
        if visible is None:
            return False
        outer_ruby = tag == RUBY_TAG and not in_ruby
        if outer_ruby:
            candidates.clear()
        starts_reading = in_ruby and tag == RUBY_READING_TAG and reading is None
        if starts_reading:
            reading = []
        if visible and reading is not None and node.text:
            reading.append(node.text)
        for child in node:
            if check(child, policy, in_svg or tag == 'svg', in_ruby or outer_ruby, visible):
                return True
            if visible and reading is not None and child.tail:
                reading.append(child.tail)
        if starts_reading:
            if reading is not None and _is_new_kana_reading("".join(reading)):
                candidates.add(node)
            reading = None
        if outer_ruby and candidates:
            return _has_changed_ruby_words(node, policy, candidates, skip_titles=skip_titles, in_svg=in_svg)
        return False

    return check(segment["element"], excluded, bool(segment.get("in_svg")), False, inherited)


_RUBY_SCAN_ERRORS = (ValueError, ET.ParseError, OSError, EOFError, RuntimeError,
                     *EPUB_CORRUPT_ARCHIVE_ERRORS, *_EXTRA_CORRUPT_ZIP_ERRORS)


def _is_narrated_spine_item(item, manifest):
    return (item.get("linear") is not False
            and not is_navigation_document(manifest.get(item.get("idref"), {}).get("properties"))
            and is_html_document(item.get("media_type") or ""))


def _has_decomposed_chapter(archive_bytes, *, seen=(), cancel_check=None, legacy_bodyless_root=False):
    """Return whether an unread narrated chapter has a decomposed ruby reading."""
    opf_path, _package, _namespace, manifest, spine, _meta = get_spine_documents(archive_bytes)
    declared_paths = get_declared_manifest_paths(manifest)
    checked = set(seen)
    for item in spine:
        _ensure_not_cancelled(cancel_check)
        media_type = item.get("media_type") or ""
        if not _is_narrated_spine_item(item, manifest) or (item["path"], media_type) in checked:
            continue
        root, segments, _full = get_xhtml_segments(
            archive_bytes, item["path"], media_type=media_type,
            declared_paths=declared_paths, package_path=opf_path,
            legacy_bodyless_root=legacy_bodyless_root)
        if _has_visible_decomposed_reading(root, segments, media_type):
            _ensure_not_cancelled(cancel_check)
            return True
    return False


def _build_by_either_ruby_rule(**options):
    """Build with today's ruby rule, then with the rule from before #4019.

    One version of the app read the whole book, so one rule fits its whole
    script. A chapter alone cannot tell: its new reading can equal the
    navigation label that an older script speaks before the old words.
    """
    decomposed = []
    checked = []
    try:
        return _build_with_or_without_removed_text(
            on_decomposed_reading=decomposed.append,
            on_chapter_checked=checked.append,
            **options)
    except _ExportCancelledError:
        raise
    except ValueError as refusal:
        if not checked:
            raise
        cancel_check = options.get("cancel_check")
        # The first mismatch may precede the first changed reading. Treat the
        # scan and the entire rebuild as one optional attempt: only a genuine
        # synchronization refusal can improve on the original diagnostic.
        try:
            if decomposed or _has_decomposed_chapter(
                    options["retained_epub_bytes"],
                    seen=checked,
                    cancel_check=cancel_check,
                    legacy_bodyless_root=options.get("aligned_rows") is None):
                return _build_with_or_without_removed_text(older_ruby=True, **options)
        except _ExportCancelledError:
            raise
        except _SynchronizationRefusal as older:
            raise _get_further_refusal(refusal, older) from None
        except Exception as error:
            if not isinstance(error, _RUBY_SCAN_ERRORS):
                logger = logging.getLogger("AlexandriaUI")
                logger.exception("Unexpected error while trying the older ruby reading.")
        finally:
            _ensure_not_cancelled(cancel_check)
        raise


# Compare at most this many lines at a place, and at most this many places for a line.
# A contents list and the story share fewer lines in a row. The list itself can be
# longer, so the places are counted: a limit on their distance would end inside it.
_MAX_FIT_LINES = 50


def _get_source_texts(archive_bytes):
    """Return the text of this book, the text that source preparation keeps of it, and the ranges that it cuts.

    The functions that prepare the narration decide this, so the export can
    never leave out a page that they keep (#4720).
    """
    from routers.script import extract_epub_text
    text = extract_epub_text("retained.epub", archive_bytes=archive_bytes)
    front_stripped, _report = strip_known_front_matter(text)
    kept, report = strip_publisher_matter(front_stripped)
    if isinstance(front_stripped, _GutenbergBook):
        ranges = _get_gutenberg_notice_ranges(text)
    else:
        ranges = [(0, len(text) - len(front_stripped))]
    # The last range first, because a cut moves the text behind it.
    for start, end in reversed(_get_publisher_ranges(front_stripped, kept, report["back_paragraphs"])):
        ranges = _get_original_cut_ranges(len(text), ranges, start, end)
    return text, kept, ranges


def _get_publisher_ranges(text, kept, back_paragraphs):
    """Return the ranges that ``strip_publisher_matter`` cut from ``text``, or () if it did not cut like this.

    It cuts a run at each end, and #4694 adds a contents list near the front.
    """
    if kept == text:
        return ()
    starts = [start for start, _end in iter_source_paragraph_ranges(text)]
    stop = starts[-back_paragraphs] if back_paragraphs else len(text)
    get_contents = getattr(source_normalization, "_cut_contents_list", None)
    # The list goes first. Its last entry can be the title, and then a cut from
    # the start of the book to that entry leaves the same text.
    page = get_contents(text, len(text)) if get_contents else None
    for before, after in (*([page[:2]] if page else []), ("", text)):
        story = len(text) - len(after)
        head = len(kept) - len(text[story:stop])
        if head < 0 and text.endswith(kept, story, stop):
            return (0, stop - len(kept)), (stop, len(text))
        if head >= 0 and kept.endswith(text[story:stop]) and before.endswith(kept[:head]):
            return (0, len(before) - head), (len(before), story), (stop, len(text))
    return ()


def _get_original_cut_ranges(length, ranges, left, right):
    """Return ``ranges`` and the cut from ``left`` to ``right``, which count without the text in ``ranges``."""
    result, source_start, kept_start = [], 0, 0
    for cut_start, cut_end in chain(ranges, ((length, length),)):
        kept_end = kept_start + cut_start - source_start
        start, end = max(left, kept_start), min(right, kept_end)
        if start < end:
            result.append((source_start + start - kept_start, source_start + end - kept_start))
        if cut_start < cut_end:
            result.append((cut_start, cut_end))
        source_start, kept_start = cut_end, kept_end
    return result


def _get_letters(text):
    """Extraction and segments differ in spaces, and in the pause that extraction adds."""
    return "".join(text.replace(SCENE_BREAK_MARKER, "").split())


def _get_source_lines(text, kept, cut_ranges=()):
    """Return [(line, whether source preparation cut it)], or [] if ``kept`` has other lines than ``text``.

    A cut page can repeat a kept line, so only ``cut_ranges`` can tell which copy was
    cut. Any other cut is found by its lines. It can lie between two kept pieces, such
    as a contents list below the title page. The list has the chapter titles too, so a
    piece goes where most lines fit.
    """
    source, cursor = [], 0
    for start, end in cut_ranges:
        source.extend((line, False) for line in text[cursor:start].splitlines() if _get_letters(line))
        source.extend((line, True) for line in text[start:end].splitlines() if _get_letters(line))
        cursor = end
    source.extend((line, False) for line in text[cursor:].splitlines() if _get_letters(line))
    lines = [line.strip() for line, cut in source if not cut]
    kept_lines = [line.strip() for line in kept.splitlines() if _get_letters(line)]
    if lines == kept_lines:
        return source

    places = {}
    for index, line in enumerate(lines):
        places.setdefault(line, []).append(index)

    # A local match is useful only if it leaves room for the remaining lines.
    latest, stop = [], len(lines)
    for line in reversed(kept_lines):
        positions = places.get(line, ())
        at = bisect_left(positions, stop)
        if not at:
            return []
        stop = positions[at - 1]
        latest.append(stop)
    latest.reverse()

    cut_flags, row = [], 0
    while row < len(kept_lines):
        window = kept_lines[row:row + _MAX_FIT_LINES]
        positions = places[window[0]]
        first = bisect_left(positions, len(cut_flags))
        last = min(bisect_right(positions, latest[row], lo=first), first + _MAX_FIT_LINES)
        start, best_fit = positions[first], 0
        for index in range(first, last):
            position = positions[index]
            pairs = zip(lines[position:position + len(window)], window, strict=False)
            fit = sum(1 for _pair in takewhile(lambda pair: pair[0] == pair[1], pairs))
            if fit > best_fit:
                start, best_fit = position, fit
            if fit == len(window):
                break
        cut_flags.extend([True] * (start - len(cut_flags)))
        while row < len(kept_lines) and len(cut_flags) < len(lines) and lines[len(cut_flags)] == kept_lines[row]:
            cut_flags.append(False)
            row += 1
    cut_flags.extend([True] * (len(lines) - len(cut_flags)))
    flags = iter(cut_flags)
    return [(line, already_cut or next(flags)) for line, already_cut in source]


def _get_cut_ends(rows):
    """Return the lines from each end of the book up to the last cut there. The closing lines come last first."""
    story_end = next((index for index in range(len(rows), 0, -1) if not rows[index - 1][1]), 0)
    front_end = next((index for index in range(story_end, 0, -1) if rows[index - 1][1]), 0)
    return rows[:front_end], rows[story_end:][::-1]


def _get_unspoken_lines(rows, script_entries, step):
    """Return the lines of one end, with a cut undone where this script speaks the lines next to the kept text.

    An older version of the app may have cut less than today's.
    """
    words = [get_spoken_words(line)[::step] for line, _cut in rows]
    spoken = list(islice(chain.from_iterable(
        _get_script_words(entry["prepared_text"])[::step] for entry in script_entries[::step]),
        sum(map(len, words))))
    result, at = [], 0
    for cut, group in groupby(range(len(rows)), key=lambda index: rows[index][1]):
        indexes = list(group)
        start, end = indexes[0], indexes[-1] + 1
        while cut and start < end:
            said = list(chain.from_iterable(words[start:end]))
            if said and said == spoken[at:at + len(said)]:
                break
            start += 1
        at += sum(map(len, words[start:end]))
        result += [(rows[index][0], cut and index < start) for index in indexes]
    return result


def _get_end_after(text, at, start, labels):
    """Return where ``start`` ends in ``text`` from ``at``, or None. Navigation labels, on no page, may be first."""
    while not text.startswith(start, at):
        label = next((label for label in labels if text.startswith(label, at)), None)
        if label is None:
            return None
        at += len(label)
    return at + len(start)


_INLINE_INITIAL_SPACES = ' \t\r\n\u00a0\u202f\u2009'
_INLINE_INITIAL_WRAPPER_TAGS = frozenset({'span', 'big', 'font', 'strong', 'b', 'em', 'i', 'small', 'a'})
_INLINE_DIVIDER_TYPES = frozenset({'section-divider', 'backmatter', 'part', 'chapter', 'section'})
_INLINE_HIDDEN_DISPLAY_RE = re.compile(r'(?:^|;)\s*display\s*:\s*(?:block|none)\b', re.I)
_INLINE_GENERIC_ALT_RE = re.compile(r'(?:img|image|picture|illustration)(?:[ _-]*\d+)?', re.I)
_INLINE_IMAGE_EXT_RE = re.compile(r'\.(?:jpe?g|png|gif|webp|svg|bmp|tiff?|avif)$', re.I)
_INLINE_LETTER = r"\p{L}\p{M}*+"
_INLINE_WORD_BODY = rf"{_INLINE_LETTER}(?:{_INLINE_LETTER}|['’])*+"


def _has_jpeg_end_marker(data, offset):
    """Look for EOI between scan data and marker segments (mirrors #4711)."""
    while (marker_start := data.find(b'\xff', offset)) >= 0:
        offset = marker_start + 1
        while offset < len(data) and data[offset] == 0xff:
            offset += 1
        if offset == len(data):
            return False
        marker = data[offset]
        offset += 1
        if marker == 0xd9:
            return True
        if marker in (0, 1) or 0xd0 <= marker <= 0xd7:
            continue
        if marker == 0xd8 or offset + 2 > len(data):
            return False
        length = int.from_bytes(data[offset:offset + 2], 'big')
        if length < 2 or offset + length > len(data):
            return False
        offset += length
    return False


def _is_wide_inline_image(archive, member):
    """Mirror #4711 wide-image dash rule on bounded raster archive members."""
    try:
        data = _read_bounded_zip_member(archive, member, 256 * 1024)
    except ValueError:
        return False
    from PIL import Image
    source = io.BytesIO(data)
    try:
        with Image.open(source, formats=('PNG', 'JPEG', 'GIF')) as picture:
            width, height = picture.size
            if picture.format == 'JPEG' and not _has_jpeg_end_marker(data, source.tell()):
                return False
            picture.verify()
            return width > 0 and height > 0 and width >= 4.75 * height
    except (OSError, ValueError, SyntaxError, EOFError, LookupError, OverflowError,
            struct.error, zlib.error, Image.DecompressionBombError):
        return False


_INLINE_CANDIDATE_BYTES_RE = re.compile(
    rb'<(?:[A-Za-z0-9_.-]+:)?(?:img|span|big|font|strong|b|em|i|small|a)(?=[\s/>])',
    re.I,
)
_INLINE_NON_ASCII_ENCODING_RE = re.compile(
    rb'encoding\s*=\s*["\']\s*(?!(?:utf-?8|us-?ascii|ascii|iso-?8859-\d+|latin-?1|cp125\d|windows-125\d)\s*["\'])',
    re.I,
)


def _raw_bytes_may_have_inline_candidates(raw):
    """Fast conservative byte check before parsing an unread chapter for #4711/#4713."""
    if (b'\x00' in raw[:64] or b'<!ENTITY' in raw
            or raw.startswith((b'+/v8', b'+/v9', b'+/v+', b'+/v/', b'+ADw-'))
            or _INLINE_NON_ASCII_ENCODING_RE.search(raw[:256])):
        return True
    return bool(_INLINE_CANDIDATE_BYTES_RE.search(raw))


def _segment_inline_flags(element, policy):
    """Return (has_img, has_initial_wrapper) across the segment subtree."""
    has_img = has_para = has_wrapper = False
    for node in element.iter():
        tag = _flow_name(node.tag, policy)
        if tag == 'img':
            has_img = True
        if tag in ('p', 'div'):
            has_para = True
        if tag in _INLINE_INITIAL_WRAPPER_TAGS:
            has_wrapper = True
        if has_img and has_para and has_wrapper:
            break
    return has_img, has_para and has_wrapper


class _InlineImageReader:
    """Resolve #4711 inline image replacements once per archive member."""

    def __init__(self, archive_bytes, declared_paths, package_path):
        self.archive_bytes = archive_bytes
        self.declared_paths = declared_paths
        self.package_path = package_path
        self._resolver = None
        self.wide = {}

    def read_text(self, chapter, attrs):
        alt = ' '.join((attrs.get('alt') or '').split())
        if (alt and not _INLINE_GENERIC_ALT_RE.fullmatch(alt)
                and not _INLINE_IMAGE_EXT_RE.search(alt)
                and not get_unsafe_text_controls(alt)):
            return alt
        path, _ = _resolve_epub_href(chapter, attrs.get('src') or '', epub3_navigation=True)
        if not path or not is_safe_epub_member_name(path):
            return ''
        if self._resolver is None:
            with zipfile.ZipFile(io.BytesIO(self.archive_bytes)) as archive:
                self._resolver = EpubResourceResolver(
                    archive.namelist(),
                    declared_paths=self.declared_paths,
                    package_path=self.package_path,
                )
        try:
            member, _ = self._resolver.resolve(path, allow_declared=True)
        except EpubAmbiguousResourceError:
            return ''
        if member is None:
            return ''
        if member not in self.wide:
            with zipfile.ZipFile(io.BytesIO(self.archive_bytes)) as archive:
                self.wide[member] = _is_wide_inline_image(archive, member)
        return '—' if self.wide[member] else ''


def _is_uppercase_initial(text):
    return (text[:1].isalpha() and text[0].isupper()
            and all(unicodedata.category(mark).startswith('M') for mark in text[1:]))


def _get_initial_spelling(word):
    return unicodedata.normalize('NFC', word.rstrip("'’").lower().replace('’', "'"))


def _get_epub_type_tokens(element):
    tokens = set()
    for key in (f'{{{OPS_NS}}}type', 'epub:type'):
        value = element.get(key)
        if value:
            tokens.update(value.split())
    return tokens


def _is_inline_page_marker(element):
    return ('doc-pagebreak' in (element.get('role') or '').split()
            or 'pagebreak' in _get_epub_type_tokens(element))


def _is_inline_explicit_divider(element):
    return bool(_INLINE_DIVIDER_TYPES & _get_epub_type_tokens(element))


def _get_pagebreak_descendants(root):
    """Return element object ids that sit inside a pagebreak marker."""
    marked = set()
    stack = [(root, False)]
    while stack:
        node, inside = stack.pop()
        here = inside or _is_inline_page_marker(node)
        if here:
            marked.add(id(node))
        stack.extend((child, here) for child in node)
    return marked


def _extract_segment_inline_state(segment, media_type, read_image, *, older_ruby=False, in_page_marker=False):
    """Mirror #4711 inline images and #4713 drop-cap markers on one segment element."""
    element = segment["element"]
    policy = _XHTML_BODY_EXCLUDE if segment.get("in_body") else _get_excluded_tags(media_type)
    skip_titles = bool(segment.get("skip_titles"))
    start_in_svg = bool(segment.get("in_svg"))
    root_tag = _flow_name(element.tag, policy)
    has_img, has_initial_wrapper = _segment_inline_flags(element, policy)
    if not has_img and not has_initial_wrapper:
        return segment["text"], (), False

    parts = []
    pending_gaps = []
    line_has_text = False
    paragraph_start = root_tag in ('p', 'div')
    initial_tag = None
    page_depth = 1 if in_page_marker else 0
    labels = ForeignLabelSpacing(html=policy is _EXCLUDE_METADATA)

    def reset_inline():
        nonlocal line_has_text, paragraph_start, initial_tag
        pending_gaps.clear()
        line_has_text = False
        paragraph_start = False
        initial_tag = None

    def add_text(value):
        nonlocal line_has_text, paragraph_start, initial_tag
        if not value:
            return
        if labels.consume_text(value):
            parts.append(" ")
        parts.append(value)
        if value.strip():
            for gap in pending_gaps:
                gap[2] = True
            pending_gaps.clear()
            if initial_tag is not None:
                letter = value.lstrip().rstrip(_INLINE_INITIAL_SPACES)
                if letter[:1] in ('“', '‘', '"', "'"):
                    letter = letter[1:]
                if line_has_text or not _is_uppercase_initial(letter):
                    initial_tag = None
            line_has_text = True
            paragraph_start = False

    def walk(node, cur_policy, depth, in_svg):
        nonlocal paragraph_start, initial_tag, page_depth
        cur_policy = _get_flow_exclusions(node, cur_policy)
        if cur_policy is _XHTML_BODY_EXCLUDE or cur_policy is _EXCLUDE_METADATA:
            labels.start_element(depth, _namespace(node.tag), _local(node.tag))
        in_svg = in_svg or _flow_name(node.tag, cur_policy) == 'svg'
        add_text(node.text)
        for child in node:
            if (_is_skipped_title(child.tag, cur_policy, skip_titles=skip_titles, in_svg=in_svg)
                    or _is_excluded_tag(child.tag, cur_policy)
                    or _is_hidden_element(child, cur_policy)):
                add_text(child.tail)
                continue
            tag = _flow_name(child.tag, cur_policy)
            is_block = tag in _FLOW_BLOCKS
            is_break = _is_xhtml_break(child.tag, cur_policy) or tag in ('br', 'hr')
            is_option = tag == 'option'
            is_page = _is_inline_page_marker(child)
            if is_block or is_break or tag == 'body':
                reset_inline()
                paragraph_start = tag in ('p', 'div')
                parts.append(" ")
            else:
                if paragraph_start and tag in _INLINE_INITIAL_WRAPPER_TAGS:
                    initial_tag = (tag, child.get('class') or '')
                else:
                    initial_tag = None
                    paragraph_start = False
                if (tag == 'img' and line_has_text and not page_depth and not is_page
                        and not _is_inline_explicit_divider(child)):
                    style = child.get('style') or ''
                    if not _INLINE_HIDDEN_DISPLAY_RE.search(style):
                        gap = ['img', dict(child.attrib), False]
                        pending_gaps.append(gap)
                        parts.append(gap)
                if is_option:
                    parts.append(" ")
            if is_page:
                page_depth += 1
            if tag == RUBY_TAG:
                space, spoken = labels.consume_ruby(
                    _collect_ruby_element(
                        child, cur_policy, skip_titles=skip_titles, in_svg=in_svg,
                        older_ruby=older_ruby))
                if space:
                    parts.append(" ")
                if spoken:
                    add_text(spoken)
            else:
                walk(child, cur_policy, depth + 1, in_svg)
            if is_page:
                page_depth -= 1
            if is_block or is_break or tag == 'body':
                reset_inline()
                if is_block:
                    parts.append(" ")
            else:
                if is_option:
                    parts.append(" ")
                if initial_tag is not None and tag == initial_tag[0]:
                    if line_has_text:
                        gap = ['init', initial_tag[1], False]
                        pending_gaps.append(gap)
                        parts.append(gap)
                    initial_tag = None
            add_text(child.tail)
        labels.end_element(depth)

    walk(element, policy, 0, start_in_svg)

    rendered = []
    initials = []
    length = 0
    last = ''
    after_word = False
    changed_by_image = False
    for part in parts:
        if isinstance(part, str):
            if after_word and part[:1].isalnum():
                part = ' ' + part
            after_word = False
            if part:
                last = part[-1:]
            rendered.append(part)
            length += len(part)
        elif part[0] == 'init':
            if part[2]:
                initials.append((length, part[1]))
        elif part[0] == 'img':
            if not part[2]:
                continue
            replacement = read_image(part[1])
            if not replacement:
                continue
            word = sum(ch.isalnum() for ch in replacement) > 1
            if word and last.isalnum() and replacement[0].isalnum():
                replacement = ' ' + replacement
            last = replacement[-1]
            after_word = word and last.isalnum()
            changed_by_image = True
            rendered.append(replacement)
            length += len(replacement)
    return ''.join(rendered), tuple(initials), changed_by_image


def _extract_chapter_inline_snapshot(path, media_type, root, segments, image_reader, *, older_ruby=False):
    """Capture immutable per-segment #4711/#4713 state before timing mutates `root`."""
    orig_texts = [segment["text"] for segment in segments]
    seg_raws = []
    seg_initials = []
    seg_img_changed = []
    pagebreak_ids = None
    read_image = partial(image_reader.read_text, path)
    for segment in segments:
        element = segment["element"]
        policy = _XHTML_BODY_EXCLUDE if segment.get("in_body") else _get_excluded_tags(media_type)
        has_img, has_initial = _segment_inline_flags(element, policy)
        if not has_img and not has_initial:
            raw_text = segment["text"]
            if any(get_epub_word_text(piece) != piece for piece in element.itertext()):
                raw_text = "".join(_visible_pieces(
                    element, policy,
                    skip_titles=bool(segment.get("skip_titles")),
                    in_svg=bool(segment.get("in_svg")),
                    older_ruby=older_ruby,
                ))
            seg_raws.append(raw_text)
            seg_initials.append(())
            seg_img_changed.append(False)
            continue
        if has_img and pagebreak_ids is None:
            pagebreak_ids = _get_pagebreak_descendants(root)
        raw_text, initials, img_changed = _extract_segment_inline_state(
            segment, media_type, read_image, older_ruby=older_ruby,
            in_page_marker=bool(pagebreak_ids and id(element) in pagebreak_ids))
        seg_raws.append(raw_text)
        seg_initials.append(initials)
        seg_img_changed.append(img_changed)
    return orig_texts, seg_raws, seg_initials, seg_img_changed


def _get_inline_segment_texts(archive_bytes, *, legacy_bodyless_root=False, older_ruby=False,
                              cancel_check=None, precomputed=None):
    """Return {spine_path: {segment_index: corrected_text}} matching #4711 and #4713."""
    opf_path, _package, _namespace, manifest, spine, _meta = get_spine_documents(archive_bytes)
    declared_paths = get_declared_manifest_paths(manifest)
    chapters = [item for item in spine if _is_narrated_spine_item(item, manifest)]
    if not chapters:
        return {}

    captured = precomputed or {}
    unread = [item for item in chapters if item["path"] not in captured]
    any_captured_initials = any(
        initials
        for _orig, _raws, seg_initials, _img in captured.values()
        for initials in seg_initials
    )
    any_captured_images = any(
        changed
        for _orig, _raws, _seg_initials, seg_img in captured.values()
        for changed in seg_img
    )
    # If every unread chapter lacks inline image/wrapper tags and no already-read
    # chapter has drop-cap candidates needing whole-book word counts, skip parsing them.
    if unread and not any_captured_initials:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            member_index = _get_archive_member_index(archive.infolist())
            unread_need_parse = any(
                item["path"] in member_index
                and _raw_bytes_may_have_inline_candidates(
                    _read_archive_member_bounded(
                        archive, item["path"], _get_retained_xml_limit(), member_index=member_index
                    )
                )
                for item in unread
            )
        if not unread_need_parse:
            unread = []

    pages = []  # (path, orig_texts, seg_raws, seg_initials, seg_img_changed)
    any_initials = any_captured_initials
    any_images = any_captured_images
    if not unread and not any_initials and not any_images:
        return {}

    image_reader = _InlineImageReader(archive_bytes, declared_paths, opf_path)
    for item in chapters:
        path = item["path"]
        if path in captured:
            orig_texts, seg_raws, seg_initials, seg_img_changed = captured[path]
            if orig_texts:
                pages.append((path, orig_texts, seg_raws, seg_initials, seg_img_changed))
            continue
        if item not in unread:
            continue
        _ensure_not_cancelled(cancel_check)
        media_type = item.get("media_type") or ""
        root, segments, _full = get_xhtml_segments(
            archive_bytes, path, media_type=media_type, declared_paths=declared_paths,
            package_path=opf_path, legacy_bodyless_root=legacy_bodyless_root)
        if older_ruby:
            segments = _get_older_ruby_segments(segments, media_type)
        if not segments:
            continue
        orig_texts, seg_raws, seg_initials, seg_img_changed = _extract_chapter_inline_snapshot(
            path, media_type, root, segments, image_reader, older_ruby=older_ruby)
        if any(seg_initials):
            any_initials = True
        if any(seg_img_changed):
            any_images = True
        pages.append((path, orig_texts, seg_raws, seg_initials, seg_img_changed))
    # If an unread chapter newly introduced drop-cap candidates, ensure any
    # previously skipped unread chapters also contribute to whole-book word counts.
    if any_initials and len(pages) < len(chapters):
        loaded = {page[0] for page in pages}
        for item in chapters:
            path = item["path"]
            if path in loaded or path in captured:
                continue
            _ensure_not_cancelled(cancel_check)
            media_type = item.get("media_type") or ""
            root, segments, _full = get_xhtml_segments(
                archive_bytes, path, media_type=media_type, declared_paths=declared_paths,
                package_path=opf_path, legacy_bodyless_root=legacy_bodyless_root)
            if older_ruby:
                segments = _get_older_ruby_segments(segments, media_type)
            if not segments:
                continue
            orig_texts, seg_raws, seg_initials, seg_img_changed = _extract_chapter_inline_snapshot(
                path, media_type, root, segments, image_reader, older_ruby=older_ruby)
            pages.append((path, orig_texts, seg_raws, seg_initials, seg_img_changed))

    if not any_initials and not any_images:
        return {}

    joins = {}  # (page_idx, seg_idx) -> [(start, end), ...]
    if any_initials:
        import regex
        initial_rest = regex.compile(rf"[{re.escape(_INLINE_INITIAL_SPACES)}]+({_INLINE_WORD_BODY})(?!\w)")
        candidates = []
        wanted = set()
        for page_idx, (_path, _orig_texts, seg_raws, seg_initials, _seg_img_changed) in enumerate(pages):
            for seg_idx, initials in enumerate(seg_initials):
                if not initials:
                    continue
                text = seg_raws[seg_idx]
                for start, style in initials:
                    while start > 0 and text[start - 1] in _INLINE_INITIAL_SPACES:
                        start -= 1
                    if not start:
                        continue
                    letter_start = start - 1
                    while letter_start and unicodedata.category(text[letter_start]).startswith('M'):
                        letter_start -= 1
                    letter = unicodedata.normalize('NFC', text[letter_start:start])
                    if not _is_uppercase_initial(letter):
                        continue
                    match = initial_rest.match(text, start)
                    if not match:
                        continue
                    rest = match[1].rstrip("'’")
                    if rest[0].isupper() and not rest.isupper():
                        continue
                    suffix = _get_initial_spelling(rest)
                    whole = _get_initial_spelling(letter + rest)
                    if letter[0] in 'AIO' and len(suffix) > 1:
                        continue
                    candidates.append((page_idx, seg_idx, start, match.start(1), style, letter, whole, suffix))
                    wanted.update((whole, suffix))
        if candidates:
            word_pattern = regex.compile(rf"\b{_INLINE_WORD_BODY}(?!\w)")
            counts = Counter(
                word
                for _path, _orig_texts, seg_raws, _seg_initials, _seg_img_changed in pages
                for text in seg_raws
                for match in word_pattern.finditer(text)
                if (word := _get_initial_spelling(match[0])) in wanted
            )
            styles = {
                style for _, _, _, _, style, letter, whole, suffix in candidates
                if style and letter.isascii() and letter not in 'AIO' and counts[whole] > counts[suffix]
            }
            split_counts = Counter(suffix for *_, suffix in candidates)
            for page_idx, seg_idx, start, end, style, letter, whole, suffix in candidates:
                if letter in 'AIO' or not letter.isascii():
                    independent = counts[suffix] > split_counts[suffix]
                    if style not in styles or (independent and (len(suffix) > 1 or counts[whole] < 4 * counts[suffix])):
                        continue
                opener = (
                    counts[suffix] == 1 and (not counts[whole] or 'dropcap' in style.lower())
                    and whole in {'before', 'behind', 'between', 'during', 'the', 'then', 'when', 'while'}
                )
                if counts[whole] > counts[suffix] or opener:
                    joins.setdefault((page_idx, seg_idx), []).append((start, end))

    overrides = {}
    for page_idx, (path, orig_texts, seg_raws, _seg_initials, seg_img_changed) in enumerate(pages):
        for seg_idx, orig_text in enumerate(orig_texts):
            gaps = joins.get((page_idx, seg_idx))
            if not gaps and not seg_img_changed[seg_idx]:
                continue
            raw_text = seg_raws[seg_idx]
            if gaps:
                pieces = []
                previous = 0
                for start, end in sorted(gaps):
                    if start < previous:
                        continue
                    pieces.append(raw_text[previous:start])
                    previous = end
                pieces.append(raw_text[previous:])
                raw_text = ''.join(pieces)
            corrected = ' '.join(get_epub_word_text(raw_text).split())
            if corrected and corrected != orig_text:
                overrides.setdefault(path, {})[seg_idx] = corrected
    return overrides


def _get_empty_page_labels(root, toc, path, excluded):
    """Return valid TOC labels targeting an image-only or empty spine document (#4725)."""
    targets = [(entry.get("fragment"), entry["label"]) for entry in toc
               if entry.get("path") == path and entry.get("label")]
    if not targets:
        return []
    by_id = set()
    stack = [root]
    while stack:
        element = stack.pop()
        if _is_hidden_element(element, excluded):
            continue
        for key in (element.get("id"), element.get("{http://www.w3.org/XML/1998/namespace}id")):
            if key:
                by_id.add(key)
        stack.extend(element)
    labels = []
    seen = set()
    for fragment, label in targets:
        key = (fragment, label.casefold())
        if key in seen:
            continue
        seen.add(key)
        if fragment is not None and fragment not in by_id:
            continue
        if get_spoken_words(label):
            labels.append(label)
    return labels


def _get_removed_segments(archive_bytes, ends, *, legacy_bodyless_root=False, older_ruby=False,
                          cancel_check=None, inline_texts=None):
    """Return {path: {segment index: text}} of the segments that hold cut lines only.

    Each end of the book is read toward the story, and stops at the first segment
    that does not fit its lines. When ``older_ruby`` is True, cut segments are
    keyed by their index and text under the pre-#4019 ruby rule (#4725).
    """
    opf_path, _package, _namespace, manifest, spine, meta = get_spine_documents(archive_bytes)
    declared_paths = get_declared_manifest_paths(manifest)
    chapters = [item for item in spine if _is_narrated_spine_item(item, manifest)]
    removed = {}
    for rows, step in zip(ends, (1, -1), strict=True):
        text = "".join(_get_letters(line)[::step] for line, _cut in rows)
        # One mark for each letter: "x" for a cut one.
        marks = "".join(("x" if cut else "-") * len(_get_letters(line)) for line, cut in rows)
        labels = sorted(filter(None, (_get_letters(entry["label"])[::step] for entry in meta["toc"])),
                        key=len, reverse=True)
        at = 0
        for item in chapters[::step]:
            if at is None or at >= len(text):
                break
            _ensure_not_cancelled(cancel_check)
            _root, segments, _full = get_xhtml_segments(
                archive_bytes, item["path"], media_type=item["media_type"], declared_paths=declared_paths,
                package_path=opf_path, legacy_bodyless_root=legacy_bodyless_root)
            older_by_element = None
            if older_ruby and segments:
                older_segments = _get_older_ruby_segments(segments, item["media_type"])
                older_by_element = {
                    id(seg["element"]): (older_index, seg["text"])
                    for older_index, seg in enumerate(older_segments)
                }
            page_inline = (inline_texts or {}).get(item["path"], {})
            for index, segment in list(enumerate(segments))[::step]:
                match_text = page_inline.get(index, segment["text"])
                letters = _get_letters(match_text)[::step]
                at = _get_end_after(text, at, letters, labels) if at < len(text) else None
                if at is None:
                    break
                # A segment without letters goes with the text around it.
                around = marks[at - len(letters):at] if letters else marks[max(at - 1, 0):at + 1]
                if "-" not in around:
                    if older_by_element is not None:
                        mapped = older_by_element.get(id(segment["element"]))
                        if mapped is not None:
                            removed.setdefault(item["path"], {})[mapped[0]] = mapped[1]
                    else:
                        removed.setdefault(item["path"], {})[index] = segment["text"]
    return removed


def _build_with_or_without_removed_text(*, get_source_texts, get_inline_texts=None, **options):
    """Build from all of the book, then with #4711/#4713 inline edits and without removed pages (#4720)."""
    captured_inline = {}
    try:
        return _build_epub_readaloud(on_chapter_inline=captured_inline.__setitem__, **options)
    except _SynchronizationRefusal as error:
        refusal = error
    cancel_check = options.get("cancel_check")
    legacy_bodyless_root = options.get("aligned_rows") is None
    older_ruby = bool(options.get("older_ruby", False))
    inline_texts = {}
    if get_inline_texts is not None:
        try:
            inline_texts = get_inline_texts(
                legacy_bodyless_root=legacy_bodyless_root,
                older_ruby=older_ruby,
                precomputed=captured_inline,
            )
            _ensure_not_cancelled(cancel_check)
        except _ExportCancelledError:
            raise
        except Exception as error:
            if not isinstance(error, _RUBY_SCAN_ERRORS):
                logging.getLogger("AlexandriaUI").exception(
                    "Unexpected error while reading inline images and initials.")
    if inline_texts:
        try:
            return _build_epub_readaloud(inline_texts=inline_texts, **options)
        except _SynchronizationRefusal as other:
            refusal = _get_further_refusal(refusal, other)
    tried = [{}]
    get_removed = partial(
        _get_removed_segments, options["retained_epub_bytes"],
        legacy_bodyless_root=legacy_bodyless_root, older_ruby=older_ruby,
        cancel_check=cancel_check, inline_texts=inline_texts or None)
    try:
        source_texts = get_source_texts()
        _ensure_not_cancelled(cancel_check)
        ends = _get_cut_ends(_get_source_lines(*source_texts))
        spoken_ends = [_get_unspoken_lines(rows, options["script_entries"], step)
                       for rows, step in zip(ends, (1, -1), strict=True)]
        for lines in (ends, spoken_ends):
            unspoken = get_removed(lines) if any(ends) else {}
            if unspoken not in tried:
                tried.append(unspoken)
    except _ExportCancelledError:
        raise
    except Exception as error:
        if not isinstance(error, _RUBY_SCAN_ERRORS):
            logging.getLogger("AlexandriaUI").exception("Unexpected error while reading the source text again.")
    for unspoken in tried[1:]:
        for inline in ((None, inline_texts) if inline_texts else (None,)):
            try:
                return _build_epub_readaloud(unspoken=unspoken, inline_texts=inline, **options)
            except _SynchronizationRefusal as other:
                # Name the place in the story, unless more of the script fitted before.
                fitted, other_fitted = (getattr(error, "fitted", None) for error in (refusal, other))
                if fitted is not None and (other_fitted is None or other_fitted >= fitted):
                    refusal = other
    raise refusal


def _build_epub_readaloud(*, retained_epub_bytes, audio_bytes, audio_filename, script_entries,
                          cancel_check=None, aligned_rows=None, source_normalizations=None,
                          older_ruby=False, on_decomposed_reading=None, on_chapter_checked=None,
                          on_chapter_inline=None, unspoken=None, inline_texts=None):
    """Build the archive from the chapters as they are.

    audio_bytes: exported MP3 bytes bound to the sidecar timeline.
    script_entries: [{index, prepared_text, start_frame, end_frame}]
    aligned_rows: optional (Qwen mode) list parallel to script_entries;
        each entry is {"tokens": [{text, start_time, end_time}]} with
        row-relative seconds. Spoken rows require tokens. Wordless rows
        use their recorded frame bounds. None keeps chunk timing.
    older_ruby: read every chapter by the ruby rule from before #4019.
    on_decomposed_reading: called with the path of each chapter that this rule reads differently.
    on_chapter_checked: called with (path, media_type) after each narrated chapter is read.
    unspoken: {path: {segment index: text}} that source preparation removed and the script leaves out.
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
    pending_labels = []  # TOC labels from preceding empty or fully-cut pages (#4725)
    consumed_normalizations = set()
    def read_chapter(path, *, media_type, legacy_joined=False):
        try:
            root, segments, full = get_xhtml_segments(
                retained_epub_bytes, path, media_type=media_type, declared_paths=declared_paths,
                package_path=opf_path, legacy_bodyless_root=aligned_rows is None, legacy_joined=legacy_joined)
            if older_ruby:
                segments = _get_older_ruby_segments(segments, media_type, legacy_joined=legacy_joined)
            return root, segments, full
        finally:
            _ensure_not_cancelled(cancel_check)

    recent_chapters = []  # the last synchronized one and those read after it

    def get_hidden_note(segment_index, chunk, matched_words):
        return _describe_hidden_words(read_chapter, recent_chapters, segment_index,
                                      script_entries, chunk, matched_words, older_ruby=older_ruby)

    def _sync_chapter(spine_path, mtype, ch_root, ch_segments, *,
                      start_cursor, start_carry, start_consumed, legacy_joined):
        removed = (unspoken or {}).get(spine_path, {})
        inline = (inline_texts or {}).get(spine_path, {}) if not legacy_joined else {}
        sync_segments = [
            {**segment, "text": ""} if removed.get(index) == segment["text"]
            else ({**segment, "text": inline[index]} if index in inline else segment)
            for index, segment in enumerate(ch_segments)
        ]
        ch_optional = _get_optional_titles(ch_root, ch_segments, meta.get("toc") or [],
                                           spine_path, _get_excluded_tags(mtype))
        if pending_labels:
            ch_optional = dict(ch_optional)
            ch_optional[0] = [*pending_labels, *ch_optional.get(0, ())]

        def _get_chapter_inserted_titles():
            inserted = (_get_inserted_title_prefixes(
                retained_epub_bytes, spine_path, mtype, ch_root, ch_segments, get_targets,
                legacy_joined=legacy_joined, older_ruby=older_ruby)
                if meta["toc"] else {})
            if pending_labels:
                inserted = dict(inserted)
                inserted[0] = [*pending_labels, *inserted.get(0, ())]
            return inserted

        ch_mapping, ch_cursor, ch_consumed = map_spine_to_chunks(
            sync_segments,
            script_entries, start=start_cursor, allow_span=True,
            optional_titles=ch_optional,
            carry=start_carry, allow_open_end=True,
            source_normalizations=source_normalizations,
            initial_consumed_normalizations=start_consumed,
            allow_joined_title=aligned_rows is None,
            get_inserted_titles=(_get_chapter_inserted_titles if (meta["toc"] or pending_labels) else None),
            get_hidden_note=get_hidden_note)
        if not ch_mapping:
            return ch_mapping, ch_cursor, start_carry, ch_consumed, set()
        ch_carry = get_open_group_carry(ch_mapping)
        if aligned_rows is None and any(row.get("crosses_document") for row in ch_mapping):
            raise _SynchronizationRefusal(
                f"A script chunk continues from one EPUB file into the next (a chapter split "
                f"across files, at {spine_path!r}). Chunk-timed mode has no timing "
                f"inside a chunk to split its audio between the files; build in Qwen mode, "
                f"which times each file from aligned words."
                f"{get_hidden_note(None, ch_carry['group'], ch_carry['matched_words'])}")
        # Timing works on mapped text in memory. Its refusals describe a
        # real match, unlike failures reading a chapter or its resources.
        try:
            timed, ids = _apply_chapter_timing(ch_root, sync_segments, ch_mapping, mtype, legacy_joined)
        except _ExportCancelledError:
            raise
        except ValueError as error:
            raise _SynchronizationRefusal(str(error)) from error
        return timed, ch_cursor, ch_carry, ch_consumed, ids

    def _apply_chapter_timing(ch_root, ch_segments, ch_mapping, mtype, legacy_joined):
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
        return ch_mapping, ch_existing_ids

    ET.register_namespace('', XHTML_NS)
    ET.register_namespace('epub', OPS_NS)
    capture_reader = (
        _InlineImageReader(retained_epub_bytes, declared_paths, opf_path)
        if on_chapter_inline is not None else None
    )
    captured_paths = set()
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
            # closed. The primary read tolerates malformed XML and missing
            # members. An SVG spine item is never narrated
            # (this probe only asks whether it has <text>), so a member the
            # shared decode refuses is skipped like a malformed one and
            # named in the report, instead of failing the whole export of a
            # book origin/main exported (review gate 2b MEDIUM-1; the same
            # rule as navigation, r9). The shared decode still refuses the
            # bytes, so no U+0000 reaches narration.
            with zipfile.ZipFile(io.BytesIO(retained_epub_bytes)) as _src:
                try:
                    _info = _src.getinfo(spine_item["path"])
                    if _info.is_dir() or (_info.flag_bits & 0x1):
                        continue
                    _validate_zip_member_entry(_info, allow_directory=False)
                    _svg_limit = _get_retained_svg_limit()
                    if _info.file_size > _svg_limit:
                        raise ValueError(
                            f"SVG spine document exceeds {_svg_limit}-byte limit: {spine_item['path']}")
                    with _src.open(_info) as _stream:
                        if _svg_has_text(_stream, cancel_check=cancel_check,
                                         resource=spine_item["path"],
                                         max_bytes=_svg_limit,
                                         compress_size=_info.compress_size,
                                         member=_info):
                            raise ValueError(
                                "SVG spine documents with text are unsupported; failing closed.")
                except (KeyError, ET.ParseError, EpubXmlEncodingError, EpubMarkupRefusal) as error:
                    if older_ruby:
                        raise
                    if isinstance(error, EpubMarkupRefusal):
                        skipped_spine_items.append({
                            "resource": spine_item["path"],
                            "reason": "refused_svg_markup",
                            "message": str(error)})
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
        if on_chapter_checked is not None:
            on_chapter_checked((spine_item["path"], mtype))
        if on_chapter_inline is not None and spine_item["path"] not in captured_paths:
            captured_paths.add(spine_item["path"])
            on_chapter_inline(
                spine_item["path"],
                _extract_chapter_inline_snapshot(
                    spine_item["path"], mtype, root, segments, capture_reader,
                    older_ruby=older_ruby)
                if segments else ([], [], [], []),
            )
        if on_decomposed_reading is not None and _has_visible_decomposed_reading(root, segments, mtype):
            on_decomposed_reading(spine_item["path"])
        if not segments:
            # Image-only / empty XHTML (cover, imprint, title page): carry any
            # spoken navigation labels so narration aligns cleanly (#4725).
            pending_labels.extend(
                _get_empty_page_labels(root, meta["toc"], spine_item["path"], _get_excluded_tags(mtype)))
            continue
        removed = (unspoken or {}).get(spine_item["path"])
        if removed:
            whole = len(removed) == len(segments)
            skipped_spine_items.append({
                "resource": spine_item["path"],
                "reason": "removed_from_source" if whole else "partly_removed_from_source",
                "message": ("Source preparation removed this page, so it is not narrated." if whole else
                            "Source preparation removed part of this page. "
                            "That part is not narrated and has no highlight.")})
            if whole:
                # A cut page (front or closing) can leave its navigation label in the narration, without a highlight.
                labels = _get_optional_titles(root, segments, meta["toc"], spine_item["path"],
                                              _get_excluded_tags(mtype))
                pending_labels.extend(
                    label for label in chain.from_iterable(labels.values())
                    if get_spoken_words(label))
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
        pending_labels.clear()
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
        xml_body = _normalize_meta_charset_to_utf8(get_serialized_xml(root))
        xhtml_bytes = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n' + xml_body).encode("utf-8")
        modified_xhtml[spine_item["path"]] = xhtml_bytes
        smil_name = PurePosixPath(spine_item["path"]).with_suffix('.smil').as_posix()
        # If every TOC link is dead, use a short opening excerpt for a chapter without a heading.
        smil_records.append({"smil_path": smil_name, "spine_path": spine_item["path"],
                             "mapping": mapping, "existing_ids": existing_ids,
                             "fallback_label": fallback_label})
    if not smil_records:
        raise _SynchronizationRefusal(
            "No spine document could be synchronized; refusing to substitute a text-only EPUB.")
    if carry is None and pending_labels:
        for label in pending_labels:
            if cursor < len(script_entries) and (
                    _get_script_words(script_entries[cursor]["prepared_text"]) == get_spoken_words(label)):
                cursor += 1
    if carry is not None:
        raise _SynchronizationRefusal(
            "The book ends inside a script chunk that has more words than the EPUB text; failing closed."
            f"{get_hidden_note(None, carry['group'], carry['matched_words'])}")
    if cursor != len(script_entries):
        entry = script_entries[cursor]
        raise _SynchronizationRefusal(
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
            parsed = split_epub_navigation_href(href, allow_query=True) if href.isascii() else None
            if parsed and parsed.path:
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
    old_smil_paths = get_old_smil_paths(
        package, namespace, base_dir, {item_id: item['path'] for item_id, item in manifest.items()})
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
        nav_path = (manifest[nav_items[0].get('id')]['path'] if nav_items
                    else _stepped_path(get_new_nav_path(base_dir), taken))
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

        pending_points = [(ol, points)]
        while pending_points:
            parent_ol, pts = pending_points.pop()
            for pt in pts:
                li = ET.SubElement(parent_ol, f"{{{XHTML_NS}}}li")
                a = ET.SubElement(li, f"{{{XHTML_NS}}}a",
                                  href=_nav_links_href(pt["full"], pt["fragment"], nav_dir))
                a.text = pt["label"]
                if pt["children"]:
                    sub = ET.SubElement(li, f"{{{XHTML_NS}}}ol")
                    pending_points.append((sub, pt["children"]))
    if not nav_items or replacement:
        nav_xml = get_serialized_xml(html)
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
    new_opf = (b"<?xml version='1.0' encoding='utf-8'?>\n"
               + get_serialized_xml(package).encode("utf-8"))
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
    output_members['META-INF/container.xml'] = (
        b"<?xml version='1.0' encoding='utf-8'?>\n"
        + get_serialized_xml(container).encode("utf-8"))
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
                            validate_readaloud_link(path, link.get('href'), member_index,
                                                    resolver=nav_resolver, source=True)
                        except MissingNavTarget:
                            pass  # The NCX list replaces this link below.
                if any(len(group) for group in toc.iter() if _local(group.tag) in ('ol', 'ul')):
                    _repair_toc_list(toc, repair_leaf_spans=False, keep_empty_list=True)
                _prepare_fallback_toc_list(toc).extend(ol)
            ET.register_namespace('', XHTML_NS)
            output_members[path] = (b"<?xml version='1.0' encoding='utf-8'?>\n"
                                    + get_serialized_xml(root).encode("utf-8"))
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
