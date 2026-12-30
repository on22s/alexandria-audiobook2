#!/usr/bin/env python3
"""
Alexandria alignment primitives — shared by alexandria_compare.py (post-hoc
review/correction) and alexandria_preparer_rocm_compatible.py (source-guided
chunk preparation).

This module and the five nanahoshi_* modules it imports own:
  • source loaders (EPUB / TXT) plus OCR/diacritic cleanups applied at load
  • the per-book proper-noun lexicon used to relax boundary thresholds for
    character names and recurring story-specific terms
  • the fuzzy alignment stack: trim_span_to_alignment, find_best_match,
    find_anchor_position, auto_anchor, realign, estimate_alignment_quality
  • the alignment threshold tiers (_FUZZY_KEEP_THRESHOLD,
    _FUZZY_KEEP_THRESHOLD_LONG, _FUZZY_KEEP_THRESHOLD_PROPER_NOUN) and the
    _step_threshold helper that picks among them per boundary step

What stays in alexandria_compare.py: the review UI, merge logic
(parse_annotated_tokens, merge_annotations_with_source), checkpoint/log
handling, CLI plumbing. The preparer does not need any of those.

Callers build a per-book proper-noun lexicon and pass it to alignment helpers.
The default empty lexicon preserves library callers' baseline behavior.
"""

import codecs
import io
import sys
import os
import posixpath
import re
import stat
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO
from urllib.parse import unquote

import nanahoshi_epub_text_decode
from nanahoshi_alignment_text_match import (
    EPUB_AVAILABLE,
    ParserError,
    XMLSyntaxError,
    _DIACRITIC_REJOIN,
    _DIACRITIC_REJOIN_TAIL,
    _OCR_DIGIT_GLITCH,
    _build_proper_nouns,
    _ratio,
    auto_anchor,
    clean_source_text,
    ebooklib,
    epub,
    estimate_alignment_quality,
    find_anchor_position,
    find_best_match,
    find_text_in_source,
    get_alignment_match,
    get_alignment_quality_prescan,
    get_annotation_word_tokens,
    get_source_word_lists,
    is_same_number,
    is_spelled_number,
    merge_annotations_with_source,
    normalize,
    parse_string,
    realign,
    split_compounds,
    to_words,
    trim_span_to_alignment,
)
from nanahoshi_epub_html_flow import (
    ForeignLabelSpacing,
    HTML_BLOCKS,
    HTML_CONTAINERS,
    HTML_HEADINGS,
    HTML_RCDATA_TAGS,
    HTML_SKIPPED_TAGS,
    HTML_SKIP_OPEN_RE,
    HTML_VOID_TAGS,
    Html5CommentMixin,
    HtmlFlowParser,
    MAX_HTML_DEPTH,
    MAX_HTML_TAGS,
    XHTML_HEAD_OPEN_RE,
    _HTML_CUT_ENTITY_RE,
    _HTML_HEADING_END_RE,
    _HTML_INTEGRATION_POINTS,
    _SVG_NS,
    _XHTML_MEDIA_TYPE,
    check_epub_html_limits,
    get_epub_word_text,
    get_foreign_tag_name,
    get_tolerant_xhtml_markup,
    is_aria_hidden,
    is_extraction_doctype_hazard,
    is_html_foreign_element,
    is_html_hidden,
    is_xhtml_break,
    is_xhtml_skipped_tag,
    needs_xhtml_projection,
    unescape_html_bounded,
)
from nanahoshi_epub_text_decode import (
    EPUB_XML_DECL_MAX_BYTES,
    EpubMarkupRefusal,
    EpubNamespaceGuard,
    _decode_epub_markup_text,
    _decode_head_encoding,
    _get_epub_item_text,
    check_epub_element_namespaces,
    check_epub_metadata_names,
    check_epub_package_namespaces,
    encode_epub_markup_as_utf8,
    get_epub_declared_encoding,
    get_epub_mixed_encoding_count,
    get_epub_utf8_recovery,
    get_epub_xml_parser_encoding,
    has_long_epub_element_name,
    is_epub_declaration_usable,
    is_unusable_epub_codec,
    parse_epub_tree,
)
from nanahoshi_epub_markup_cleanup import (
    EPUB_HEADING_TAGS,
    EPUB_MAX_ARCHIVE_BYTES,
    EPUB_MAX_EXPANDED_BYTES,
    EPUB_MAX_EXPANSION_RATIO,
    EPUB_MAX_MEMBERS,
    HTML_PROJECTION_RE,
    _decode_epub_markup_checked,
    _is_html_document,
    _normalized_media_type,
    _utf8_markup,
    cut_xml_subtrees,
    decode_epub_markup,
    get_epub_markup_refusal,
    get_xhtml_text_cut,
    html_hidden_handling_applies,
    is_hidden_xml_element,
    is_html_hidden_attrs,
    is_well_formed_xml,
    strip_hidden_xml,
)
from nanahoshi_epub_navigation_text import (
    get_chinese_navigation_encoding,
    get_epub_mixed_navigation_labels,
    get_epub_navigation_export_bytes,
    get_epub_navigation_import_bytes,
    get_ncx_point_target,
    get_toc_navigation,
    is_epub_navigation_text_bounded,
    is_toc_navigation,
    split_xml_tokens,
)

__all__ = [
    "EPUB_CORRUPT_ARCHIVE_ERRORS",
    "EPUB_HEADING_TAGS",
    "EPUB_XML_DECL_MAX_BYTES",
    "EpubCorruptStreamError",
    "EpubNamespaceGuard",
    "EpubPackageXmlError",
    "ForeignLabelSpacing",
    "HTML_BLOCKS",
    "HTML_CONTAINERS",
    "HTML_HEADINGS",
    "HTML_PROJECTION_RE",
    "HTML_RCDATA_TAGS",
    "HTML_SKIPPED_TAGS",
    "HTML_SKIP_OPEN_RE",
    "HTML_VOID_TAGS",
    "Html5CommentMixin",
    "MAX_HTML_DEPTH",
    "MAX_HTML_TAGS",
    "SOURCE_EXTENSIONS",
    "SourceFileRefusal",
    "XHTML_HEAD_OPEN_RE",
    "auto_anchor",
    "check_epub_html_limits",
    "clean_source_text",
    "cut_xml_subtrees",
    "decode_epub_markup",
    "encode_epub_markup_as_utf8",
    "estimate_alignment_quality",
    "find_anchor_position",
    "find_best_match",
    "find_text_in_source",
    "get_alignment_match",
    "get_alignment_quality_prescan",
    "get_annotation_word_tokens",
    "get_chinese_navigation_encoding",
    "get_epub_declared_encoding",
    "get_epub_markup_refusal",
    "get_epub_mixed_encoding_count",
    "get_epub_mixed_navigation_labels",
    "get_epub_navigation_export_bytes",
    "get_epub_navigation_import_bytes",
    "get_epub_utf8_recovery",
    "get_epub_word_text",
    "get_epub_xml_parser_encoding",
    "get_foreign_tag_name",
    "get_ncx_point_target",
    "get_source_extension",
    "get_source_word_lists",
    "get_toc_navigation",
    "get_xhtml_text_cut",
    "is_aria_hidden",
    "is_epub_declaration_usable",
    "is_epub_navigation_text_bounded",
    "is_extraction_doctype_hazard",
    "is_hidden_xml_element",
    "is_html_foreign_element",
    "is_html_hidden",
    "is_html_hidden_attrs",
    "is_linear_spine_value",
    "is_safe_epub_member_name",
    "is_same_number",
    "is_spelled_number",
    "is_toc_navigation",
    "is_unusable_epub_codec",
    "is_well_formed_xml",
    "is_xhtml_break",
    "is_xhtml_skipped_tag",
    "load_epub",
    "load_source",
    "load_text_source",
    "merge_annotations_with_source",
    "needs_xhtml_projection",
    "normalize",
    "parse_epub_tree",
    "read_epub_book",
    "read_epub_member_chunk",
    "realign",
    "repair_sigil_opf_identifier",
    "split_compounds",
    "to_words",
    "trim_span_to_alignment",
    "unescape_html_bounded",
    "validate_epub_archive",
    "validate_epub_manifest_ids",
]


class EpubCorruptStreamError(zipfile.BadZipFile):
    """A ZIP member whose compressed data is corrupt."""


# Every error that means the archive itself is damaged: the ZIP structure
# (EpubCorruptStreamError is a BadZipFile) or a DEFLATE, LZMA or Zstandard
# member stream. zipfile imports each codec optionally, and Zstandard only
# since Python 3.14 (#3918). Storage errors stay OSError.
EPUB_CORRUPT_ARCHIVE_ERRORS = (zipfile.BadZipFile,) + tuple(
    codec_error for codec_error in (getattr(zipfile.zlib, 'error', None),
                                    getattr(zipfile.lzma, 'LZMAError', None),
                                    # AFTER-PY310: use getattr(zipfile.zstd, 'ZstdError', None) (3.14)
                                    getattr(getattr(zipfile, 'zstd', None), 'ZstdError', None))
    if codec_error is not None)


def read_epub_member_chunk(source, member, size):
    """Translate bz2's data error at the read, preserving storage errors."""
    try:
        return source.read(size)
    except OSError as error:
        if (getattr(member, 'compress_type', None) == zipfile.ZIP_BZIP2
                and error.args == ('Invalid data stream',)):
            raise EpubCorruptStreamError('Corrupt EPUB BZIP2 stream') from error
        raise


def _get_open_file_size(source):
    """Return the size of an open file, also without a descriptor (#4215)."""
    try:
        return os.fstat(source.fileno()).st_size
    except (AttributeError, io.UnsupportedOperation):
        pos = source.tell()
        try:
            source.seek(0, os.SEEK_END)
            return source.tell()
        finally:
            source.seek(pos)


def validate_epub_archive(path: str | BinaryIO, *, archive_bytes: bytes | None = None,
                          allow_links: bool = False) -> None:
    """Reject EPUBs that would exhaust memory before either parser sees them.

    ``allow_links`` is for the book import. It refuses a chapter that is a
    symbolic link, and warns about a link that it does not read.
    """
    if archive_bytes is not None and not isinstance(archive_bytes, bytes):
        raise ValueError("captured EPUB archive must be bytes")
    if archive_bytes is not None:
        size = len(archive_bytes)
    elif not isinstance(path, (str, os.PathLike, bytes)):
        size = _get_open_file_size(path)
    else:
        size = os.path.getsize(path)
    if size > EPUB_MAX_ARCHIVE_BYTES:
        raise ValueError("EPUB archive exceeds the 512 MB input limit")
    source = io.BytesIO(archive_bytes) if archive_bytes is not None else path
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        # zipfile.ZipInfo.is_dir() indexes filename[-1], so a zero-length name
        # raises IndexError inside the preflight instead of a refusal. An EPUB
        # has no such entry; reject the archive rather than skipping it. Read
        # the name defensively: the preflight's member contract is the size
        # attributes and is_dir(), and a duck-typed test member has no name.
        if any(getattr(member, 'filename', None) == '' for member in members):
            raise ValueError("EPUB archive has an entry with an empty filename")
        if len(members) > EPUB_MAX_MEMBERS:
            raise ValueError("EPUB archive has too many entries")
        if sum(member.file_size for member in members) > EPUB_MAX_EXPANDED_BYTES:
            raise ValueError("EPUB archive expands beyond 256 MB")
        expanded = 0
        for member in members:
            # Read defensively here too, for the same duck-typed test member.
            name = getattr(member, 'filename', None)
            if not allow_links and stat.S_ISLNK(getattr(member, 'external_attr', 0) >> 16):
                raise ValueError(f"EPUB archive entry is a symbolic link: {name!r}")
            if member.is_dir():
                continue
            if getattr(member, 'flag_bits', 0) & 0x41:
                raise ValueError(f"EPUB archive entry is encrypted: {name!r}")
            ratio = member.file_size / max(1, member.compress_size)
            if ratio > EPUB_MAX_EXPANSION_RATIO:
                raise ValueError("EPUB archive has an excessive expansion ratio")
            member_expanded = 0
            try:
                content = archive.open(member)
            except RuntimeError as error:  # Includes NotImplementedError.
                raise ValueError(
                    f"EPUB archive entry has an unsupported compression method: {name!r} ({error})"
                ) from error
            with content:
                while chunk := read_epub_member_chunk(content, member, 64 * 1024):
                    member_expanded += len(chunk)
                    expanded += len(chunk)
                    if expanded > EPUB_MAX_EXPANDED_BYTES:
                        raise ValueError("EPUB archive expands beyond 256 MB")
                    if member_expanded / max(1, member.compress_size) > EPUB_MAX_EXPANSION_RATIO:
                        raise ValueError("EPUB archive has an excessive expansion ratio")


def is_safe_epub_member_name(name, *, strict=True, allow_directory=False):
    """Reject archive root and parent aliases even for tolerant readers.

    Publication also requires canonical, confined paths. Only the archive
    inventory may contain an explicit directory entry.
    """
    path = PurePosixPath(name)
    if not path.parts or path.as_posix() in ('..', '/', '//'):
        return False
    if not strict:
        return True
    if ('\\' in name or '\0' in name or path.is_absolute()
            or PureWindowsPath(name).drive or '..' in path.parts):
        return False
    return name == path.as_posix() or (allow_directory and name == path.as_posix() + '/')


def is_linear_spine_value(value):
    """Only the exact OPF value no excludes a chapter from narration."""
    return value != 'no'


def _get_epub_package_reader():
    # The CLI starts with only the root on sys.path, and epub_package imports this module.
    try:
        import epub_package
    except ModuleNotFoundError as error:
        if error.name != 'epub_package':
            raise
        from app import epub_package
    return epub_package


# Allow large manifests and thousands of chapter durations, but bound the
# quadratic cost of EbookLib copying one element's attributes (#4444).
_MAX_OPF_ATTRIBUTES_PER_ELEMENT = 2048
_MAX_OPF_ATTRIBUTES = 65_536
_OPF_DOCTYPE_TOKEN_RE = re.compile(r'<!--|<\?|["\'\[\]>]')
_OPF_TAG_TOKEN_RE = re.compile(r'''[<>]|=[ \t\r\n]*(["'])?''')


def _check_opf_attribute_budget(count, total, path):
    if count > _MAX_OPF_ATTRIBUTES_PER_ELEMENT or total > _MAX_OPF_ATTRIBUTES:
        raise EpubMarkupRefusal(f'EPUB package has too many attributes or namespace names: {path!r}')


def _skip_opf_until(text, pos, delimiter):
    end = text.find(delimiter, pos)
    return len(text) if end < 0 else end + len(delimiter)


def _skip_opf_doctype(text, pos):
    """Return the index past a ``<!...>`` declaration, including ``[...]``."""
    in_subset = False
    while match := _OPF_DOCTYPE_TOKEN_RE.search(text, pos):
        token = match.group(0)
        pos = match.end()
        if token == '<!--':
            pos = _skip_opf_until(text, pos, '-->')
        elif token == '<?':
            pos = _skip_opf_until(text, pos, '?>')
        elif token in ('"', "'"):
            pos = _skip_opf_until(text, pos, token)
        elif token == '[':
            in_subset = True
        elif token == ']':
            in_subset = False
        elif token == '>' and not in_subset:
            return pos
    return len(text)


def _count_opf_markup_attributes(text, count_attributes):
    """Count start-tag attributes in recovered OPF text without backtracking."""
    pos = 0
    while (pos := text.find('<', pos)) >= 0:
        if text.startswith('<!--', pos):
            pos = _skip_opf_until(text, pos + 4, '-->')
        elif text.startswith('<![CDATA[', pos):
            pos = _skip_opf_until(text, pos + 9, ']]>')
        elif text.startswith('<?', pos):
            pos = _skip_opf_until(text, pos + 2, '?>')
        elif text.startswith('<!', pos):
            pos = _skip_opf_doctype(text, pos + 2)
        elif text.startswith('</', pos):
            pos = _skip_opf_until(text, pos + 2, '>')
        else:
            # Only a quote following '=' opens a value. A stray quote (as
            # in a damaged Sigil refines attribute) must not hide later tags.
            count = 0
            pos += 1
            while match := _OPF_TAG_TOKEN_RE.search(text, pos):
                token = text[match.start()]
                pos = match.end()
                if token == '>':
                    break
                if token == '<':
                    pos = match.start()
                    break
                count += 1
                if match[1]:
                    pos = _skip_opf_until(text, pos, match[1])
            count_attributes(count)


def _check_opf_tree_attributes(root, path):
    """Enforce the OPF attribute limits on the parsed lxml tree after recovery."""
    if root is None:
        return
    from lxml import etree

    total = 0
    declarations = 0
    # Recovery can resume inside markup that the lexical scan skipped. Count
    # declarations at their own start tag, without copying inherited nsmap
    # entries for every descendant or constructing expanded attribute names.
    walker = etree.iterwalk(root, events=('start-ns', 'start'))
    for event, element in walker:
        if event == 'start-ns':
            declarations += 1
            # Stop at the limit. The walker queues every declaration of a tag
            # and moves the rest of the queue for each one.
            _check_opf_attribute_budget(declarations, total + declarations, path)
            continue
        if isinstance(element, etree._Entity):
            # Unlike iter(), the walker follows an unresolved reference into the
            # DTD, and would read all of its nodes again for each reference.
            walker.skip_subtree()
            continue
        count = declarations + len(element.attrib)
        declarations = 0
        total += count
        _check_opf_attribute_budget(count, total, path)


def _check_opf_names(raw, path):
    """Check attributes and namespaces before either lxml parse of the OPF."""
    total = 0

    def count_attributes(count):
        nonlocal total
        total += count
        _check_opf_attribute_budget(count, total, path)

    # Count ordered name/value pairs, including namespace declarations, in
    # the same pass that checks namespace expansion. Never expand a DTD here.
    guard = nanahoshi_epub_text_decode.EpubNamespaceGuard(
        path, get_epub_xml_parser_encoding(raw), lambda _, attrs: count_attributes(len(attrs) // 2))
    guard.parser.StartDoctypeDeclHandler = nanahoshi_epub_text_decode._skip_internal_subset
    try:
        guard.parser.Parse(raw, True)
        return
    except EpubMarkupRefusal:
        raise
    except (expat.ExpatError, LookupError, ValueError):
        # lxml can read past an error, an internal subset or a legacy encoding
        # that stops Expat. Bound the whole input, including the unread suffix.
        pass
    finally:
        guard.close()

    # Scan start tags while skipping quoted attribute values (which may contain
    # '<' or '=' under lxml recovery) and non-tag regions (comments, CDATA, PIs).
    total = 0
    text = raw.decode(_decode_head_encoding(raw)[0], errors='replace')
    _count_opf_markup_attributes(text, count_attributes)


def _read_epub_package_xml(archive, path):
    package = _get_epub_package_reader()
    return package._read_bounded_zip_member(
        archive, path, package.MAX_PACKAGE_XML_BYTES,
        size_error='EPUB package XML exceeds the size limit',
        changed_error='EPUB package XML exceeds the size limit or changed')


def _read_epub_container(archive):
    path = 'META-INF/container.xml'
    raw = _read_epub_package_xml(archive, path)
    check_epub_package_namespaces(raw, path)
    return raw


_SIGIL_IDENTIFIER_ATTRIBUTE = b' refines">"#pub-i"'
_SIGIL_IDENTIFIER_TAG = re.compile(rb'<[^<>!?][^<>]*' + re.escape(_SIGIL_IDENTIFIER_ATTRIBUTE))


class EpubPackageXmlError(ET.ParseError, EpubMarkupRefusal):
    """A package document that the Sigil repair leaves malformed.

    It is still a parser error. Callers that show a refusal to the user can
    name it instead of ending with a traceback (#4618).
    """


def _is_sigil_damage(raw):
    """Say whether the Sigil attribute is damage here, or only text that names it.

    Expat stops at the first fault. The attribute is that fault, or it is in a
    tag after it. The caller has checked the size and the DTD of the document.
    """
    parser = expat.ParserCreate(get_epub_xml_parser_encoding(raw))
    try:
        parser.Parse(raw, True)
    except (expat.ExpatError, LookupError, ValueError):
        pass  # the caller got the same error, and here only its place counts
    fault = parser.ErrorByteIndex
    if raw.startswith(_SIGIL_IDENTIFIER_ATTRIBUTE, max(fault - len(b' refines'), 0)):
        return True
    return _SIGIL_IDENTIFIER_TAG.search(raw, max(raw.rfind(b'<', 0, fault), 0)) is not None


def _read_epub_opf(archive, path):
    raw = _read_epub_package_xml(archive, path)
    _check_opf_names(raw, path)
    # Leave EbookLib's other recovery paths alone. Even the Sigil marker
    # can be ordinary text in a well-formed package.
    if _SIGIL_IDENTIFIER_ATTRIBUTE in raw:
        package = _get_epub_package_reader()
        try:
            package.parse_epub_xml(raw, path, package=True)
        except (ET.ParseError, package.EpubXmlEncodingError):
            if not _is_sigil_damage(raw):
                return raw
            repaired = package.repair_sigil_opf_identifier(raw)
            _check_opf_names(repaired, path)
            try:
                package.parse_epub_xml(repaired, path, package=True)
            except ET.ParseError as error:
                raise EpubPackageXmlError(
                    f'Invalid EPUB: package document is not well-formed XML: {path!r}: {error}') from error
            return repaired
    return raw


if EPUB_AVAILABLE:
    class _MissingToc(Exception):
        pass


    class _NavigationReader(epub.EpubReader):
        recovered_ordered_list = False
        allow_missing_toc = False
        validate_recovered_naming = False

        def read_file(self, name):
            # Use the actual ZIP path, including for EbookLib's manifest reads.
            if name == getattr(self, 'opf_file', None):
                return _read_epub_opf(self.zf, _get_epub_package_path(self.zf, name))
            path = posixpath.normpath(name)
            if not is_safe_epub_member_name(path):
                raise ValueError(f"Unsafe EPUB archive member: {name}")
            if hasattr(self, 'resolver'):
                resolved, _ = self.resolver.resolve(path)
                if resolved is not None:
                    path = resolved
            if path == 'META-INF/container.xml':
                return _read_epub_container(self.zf)
            return super().read_file(path)

        def _load_container(self):
            # EbookLib searches this document without a check for a root.
            if parse_string(self.read_file('META-INF/container.xml')).getroot() is None:
                raise EpubMarkupRefusal('Invalid EPUB: META-INF/container.xml has no root element')
            super()._load_container()

        def _require_package_element(self, parent, name):
            opf = f"{{{epub.NAMESPACES['OPF']}}}"
            root = parent.getroot() if hasattr(parent, 'getroot') else parent
            element = root.find(opf + name) if root is not None else None
            if element is None:
                raise EpubMarkupRefusal(
                    f'Invalid EPUB: package document is missing {name}: {self.opf_file!r}')
            return element

        def _load_metadata(self):
            _check_opf_tree_attributes(self.container.getroot(), self.opf_file)
            metadata = self._require_package_element(self.container, 'metadata')
            # EbookLib also adds the default namespace of this element to a name for each child.
            check_epub_element_namespaces(metadata, self.opf_file)
            check_epub_metadata_names(metadata, self.opf_file)
            # EbookLib calls rfind on each tag. Instructions and unresolved
            # entities have callable tags and carry no metadata fields (#4478).
            for child in list(metadata):
                if not isinstance(child.tag, str):
                    metadata.remove(child)
            super()._load_metadata()

        def _load_manifest(self):
            epub_package = _get_epub_package_reader()
            self.package_reader = epub_package
            self.namespace = f"{{{epub.NAMESPACES['OPF']}}}"
            manifest = self._require_package_element(self.container, 'manifest')
            # EbookLib asks for the name of every child, also of an unknown one.
            check_epub_element_namespaces(manifest, self.opf_file)
            # Filtering by ID must never hide a second declaration or a
            # dangling reference, even for callers that read only metadata.
            root = self.container.getroot()
            refs = epub_package.get_spine_itemrefs(root, self.namespace)
            spine_ids = dict.fromkeys(ref.get('idref') for ref in refs)
            items = manifest.findall(self.namespace + 'item')
            validate_epub_manifest_ids((item.get('id') for item in items), spine_ids=spine_ids)
            for item in items:
                if not item.get('href'):
                    raise EpubMarkupRefusal(
                        f'Invalid EPUB: manifest item is missing href: {self.opf_file!r}')
            self.manifest, _ = epub_package.get_epub_manifest(self.opf_file, items)
            self.resolver = epub_package.EpubResourceResolver(
                self.zf.namelist(), epub_package.get_declared_manifest_paths(self.manifest),
                package_path=self.opf_file)
            # EbookLib opens every manifest item, even unused assets.
            missing = set()
            omitted = epub_package.get_epub_navigation_omissions(
                self.zf, root, self.namespace, self.manifest, self.resolver,
                on_missing=missing.add)
            for item in items:
                key = item.get('id')
                if not key or key in spine_ids or key in omitted or key in missing:
                    continue
                if key not in self.manifest:
                    if epub_package.is_remote_epub_resource(item.get('href'), item.get('media-type')):
                        missing.add(key)
                    continue
                # Resolve against the OPF directory first. A parent step can
                # stay inside the archive. EbookLib and the URI parser must
                # agree on the member before we treat it as missing.
                href = unquote(item.get('href'))
                path = posixpath.normpath(posixpath.join(self.opf_dir, href))
                if not is_safe_epub_member_name(path) or path != self.manifest[key]['path']:
                    continue
                # Joining can hide a drive prefix or a reference to a directory.
                if (PureWindowsPath(posixpath.normpath(href)).drive
                        or posixpath.basename(href) in ('', '.', '..')):
                    continue
                if self.resolver.resolve(path)[0] is None:
                    missing.add(key)
            if omitted or missing:
                # Hide missing files only from EbookLib. Keep their declarations
                # for title selection so a second NCX cannot take over.
                root = epub_package.get_package_without_nav(root, self.namespace, missing.union(omitted))
                self.container = root.getroottree()
                for nav_id in omitted:
                    del self.manifest[nav_id]
            super()._load_manifest()

        def _parse_ncx(self, data):
            # _load_spine selects the NCX together with the EPUB 3 navigation.
            pass

        def _load_spine(self):
            package = self.container.getroot()
            spine = self._require_package_element(package, 'spine')
            ncx_id = None
            if spine.get('toc'):
                # EbookLib dereferences this ID before it calls _parse_ncx.
                ncx_id = self.package_reader.get_ncx_id(self.manifest, spine)
                if ncx_id is None or self.book.get_item_with_id(ncx_id) is None:
                    del spine.attrib['toc']
                else:
                    spine.set('toc', ncx_id)
            super()._load_spine()
            if ncx_id is not None:
                # Restore the original selection for the shared title reader.
                spine.set('toc', ncx_id)
            refs = self.package_reader.get_spine_itemrefs(package, self.namespace)
            self.book.spine = [(ref.get('idref'), ref.get('linear', 'yes')) for ref in refs]
            found_toc = False

            def note_toc(nav):
                nonlocal found_toc
                found_toc = True
                if not any(child.tag.rsplit('}', 1)[-1] == 'ol' for child in nav):
                    self.recovered_ordered_list = True

            entries, _ = self.package_reader.get_epub_toc_entries(
                self.zf, package, self.namespace, self.manifest, resolver=self.resolver, on_toc=note_toc)
            if (not self.allow_missing_toc and not found_toc
                    and any(isinstance(item, epub.EpubNav) for item in self.book.items)):
                raise _MissingToc
            self.book.toc = [
                epub.Link(posixpath.relpath(path, self.opf_dir or '.') +
                          ('#' + fragment if fragment else ''), label)
                for path, fragment, label in entries]

        def _check_naming_page_list(self, page):
            # Preserve the spine check for missing or nested lists (#2556).
            # A typed nav takes priority over the legacy attribute match.
            legacy = None
            for nav in page.iter('{*}nav'):
                if 'page-list' in split_xml_tokens(nav.get('{http://www.idpf.org/2007/ops}type')):
                    break
                if legacy is None and 'page-list' in nav.attrib.values():
                    legacy = nav
            else:
                if legacy is None:
                    return
                nav = legacy
            listing = nav.find('{*}ol')
            if listing is None or listing.find('{*}li/{*}ol') is not None:
                self.recovered_ordered_list = True

        def _parse_nav(self, data, base_path, navtype="toc"):
            # The text loader only needs the spine. Keep pages for callers
            # that request a book, including the diagnostic readers (#4458).
            if navtype == "toc" or self.options.get("skip_page_list"):
                return
            from lxml import etree

            if isinstance(data, str):
                data = encode_epub_markup_as_utf8(data)
            try:
                # EbookLib 0.21 reads a well-formed page with this parser, and builds the
                # name of every element in a page list several times (#4430).
                page = etree.fromstring(data, etree.XMLParser(resolve_entities=False, no_network=True))
            except XMLSyntaxError:
                if self.validate_recovered_naming:
                    self.recovered_ordered_list = True
                    return
            else:
                if has_long_epub_element_name(page):
                    self.book.pages = []
                    return
                if self.validate_recovered_naming:
                    self._check_naming_page_list(page)
                    return
            try:
                super()._parse_nav(data, base_path, navtype=navtype)
            except ParserError:
                # Empty pages have no page list. Keep the shared TOC result.
                return
            except (AttributeError, IndexError):
                # A page list is optional and the app never reads it. EbookLib
                # fails on one without a direct ``<ol>`` or with a nested list.
                # Let EbookLib pick the nav: a second copy of its rule missed
                # ``epub:type="page-list other"`` once 0.21 matched tokens.
                self.recovered_ordered_list = True
                self.book.pages = []

        def recover_manifest_properties(self):
            # EbookLib 0.20 adds one book item for each direct OPF manifest
            # item, in order. Pair those sequences to recover properties for
            # generic HTML items. Metadata and foreign elements are outside
            # this manifest and must not supply navigation flags.
            opf = f"{{{epub.NAMESPACES['OPF']}}}"
            manifest = self._require_package_element(self.container, 'manifest')
            for element, item in zip(manifest.iterfind(f"{opf}item"),
                                     self.book.get_items(), strict=True):
                declared_media_type = element.get('media-type')
                if declared_media_type is None or not declared_media_type.strip():
                    # EbookLib's EpubBook.add_item guesses a type from the href
                    # when the declaration is missing or empty, so an omitted or
                    # ``media-type=""`` becomes text/html. Restore the blank
                    # declaration: the shared rule is that a blank media type
                    # is not an HTML declaration, and extraction skips the same
                    # item (#2528). Non-empty declared HTML and XHTML keep the
                    # media type EbookLib assigned.
                    item.media_type = declared_media_type or ''
                    continue
                if not hasattr(item, 'properties') and _is_html_document(item.media_type):
                    properties = element.get('properties')
                    item.properties = properties.split(' ') if properties else []


    class _TolerantEpubReader(_NavigationReader):
        allow_missing_toc = True

        def _load_manifest(self):
            super()._load_manifest()
            self.recover_manifest_properties()


def _load_tolerant_epub(path: str | BinaryIO, options=None, *, validate_recovered_naming=False):
    """Read ``path`` through :class:`_TolerantEpubReader` and return its book."""
    reader = _TolerantEpubReader(path, options=options)
    reader.validate_recovered_naming = validate_recovered_naming
    book = reader.load()
    reader.process()
    if validate_recovered_naming and reader.recovered_ordered_list:
        load_epub(path)
    return book


def read_epub_book(path: str, options=None, *, recover_manifest_properties=False,
                   validate_recovered_naming=False):
    """Recover malformed navigation while leaving reader callback failures visible.

    Metadata naming checks the shape of the page list for spine validation
    but skips EbookLib's recursive construction of unused page links (#4509).
    """
    if validate_recovered_naming:
        # Reuse the descriptor across EbookLib and package/spine validation.
        # A concurrent rename can replace the path as soon as EbookLib closes its ZIP.
        with open(path, 'rb') as source:
            return _read_epub_book(source, options, recover_manifest_properties, True)
    return _read_epub_book(path, options, recover_manifest_properties, False)


def _read_epub_book(path, options, recover_manifest_properties, validate_recovered_naming):
    reader = _NavigationReader(path, options=options)
    reader.validate_recovered_naming = validate_recovered_naming
    try:
        book = reader.load()
    except _MissingToc:
        return _load_tolerant_epub(path, options=options,
                                   validate_recovered_naming=validate_recovered_naming)
    if recover_manifest_properties and _needs_manifest_properties(book):
        reader.recover_manifest_properties()
    reader.process()
    if validate_recovered_naming and reader.recovered_ordered_list:
        load_epub(path)
    return book


def _needs_manifest_properties(book) -> bool:
    """Return whether a readable spine item lost its manifest ``properties``.

    A generic ``EpubItem`` is ebooklib's answer for HTML media types that are
    not the exact ``application/xhtml+xml`` spelling. Only those books need
    their properties restored from the loaded manifest.
    """
    for item_id, linear in book.spine:
        if not is_linear_spine_value(linear):
            continue
        item = book.get_item_with_id(item_id)
        if item is None or not _is_html_document(getattr(item, 'media_type', '')):
            continue
        if not hasattr(item, 'properties'):
            return True
    return False


def repair_sigil_opf_identifier(raw: bytes) -> bytes:
    """Remove the known malformed Sigil identifier-refinement attribute."""
    return raw.replace(_SIGIL_IDENTIFIER_ATTRIBUTE, b'')


def validate_epub_manifest_ids(item_ids, *, spine_ids=()) -> None:
    """Require unique nonempty OPF manifest IDs and resolve any supplied spine IDs.

    Apply this to all manifest items, including off-spine items and items
    without an href. Read-aloud checks uniqueness among items with an href.
    Missing or empty ids cannot satisfy a spine reference.
    """
    seen = set()
    for item_id in item_ids:
        if not item_id:
            continue
        if item_id in seen:
            # EbookLib resolves the first match. A manifest dictionary
            # retains the last, so choosing either can change narration.
            raise EpubMarkupRefusal(f'Invalid EPUB: duplicate manifest id {item_id!r}')
        seen.add(item_id)
    for item_id in spine_ids:
        if item_id not in seen:
            raise ValueError(f"EPUB spine references missing document: {item_id}")


def _get_epub_package_path(archive, name):
    # EbookLib accepts ./book.opf for a canonical book.opf. Never open an
    # unsafe member under its literal name or substitute a competing file.
    path = posixpath.normpath(name)
    if not is_safe_epub_member_name(path) or (path != name and name in archive.namelist()):
        raise ValueError(f"Unsafe EPUB package member: {name}")
    return path


def _validate_epub_package_manifest_ids(path: str | BinaryIO) -> None:
    """Check ids in the same recovered OPF that EbookLib will load."""
    try:
        with zipfile.ZipFile(path) as archive:
            raw = _read_epub_container(archive)
            container = parse_string(raw)
            if container.getroot() is None:
                return
            container_ns = epub.NAMESPACES['CONTAINERNS']
            rootfiles = container.findall(
                f'.//{{{container_ns}}}rootfile'
                "[@media-type='application/oebps-package+xml']")
            opf_path = rootfiles[-1].get('full-path') if rootfiles else None
            if opf_path is None:
                return
            raw = _read_epub_opf(archive, _get_epub_package_path(archive, opf_path))
    except (XMLSyntaxError, LookupError, OSError, RuntimeError, zipfile.BadZipFile):
        # The book reader owns errors that prevent package discovery.
        return

    try:
        package = parse_string(raw)
    except (XMLSyntaxError, LookupError, ValueError):
        return
    root = package.getroot()
    _check_opf_tree_attributes(root, opf_path)
    opf = f"{{{epub.NAMESPACES['OPF']}}}"
    manifest = root.find(f'{opf}manifest') if root is not None else None
    if manifest is not None:
        validate_epub_manifest_ids(item.get('id')
                                   for item in manifest.iterfind(f'{opf}item'))


_PREFIXED_SVG_CODE_RE = re.compile(
    r'<[^\s<>/:!?="\']+:(?:style|script)(?=[\t\n\r\f />])',
    re.IGNORECASE | re.ASCII,
)


def load_epub(path: str | BinaryIO) -> str:
    from epub_html5 import Html5Reader  # it imports this module

    with Html5Reader() as html5_reader:
        return _load_epub(path, html5_reader)


def _load_epub(path, html5_reader):
    if not EPUB_AVAILABLE:
        sys.exit(
            "EPUB support requires:\n"
            "  uv pip install ebooklib beautifulsoup4\n"
            "or:\n"
            "  pip install ebooklib beautifulsoup4"
        )
    validate_epub_archive(path)
    _validate_epub_package_manifest_ids(path)
    book = _read_epub_book(path, options={'skip_page_list': True}, recover_manifest_properties=True,
                           validate_recovered_naming=False)
    parts = []
    considered_documents = 0
    every_document_entirely_hidden = True
    for item_id, linear in book.spine:
        item = book.get_item_with_id(item_id)
        if item is None:
            raise ValueError(f"EPUB spine references missing document: {item_id}")
        if not is_linear_spine_value(linear):
            continue
        if (item.get_type() != ebooklib.ITEM_DOCUMENT
                and not _is_html_document(getattr(item, 'media_type', ''))):
            continue
        if isinstance(item, epub.EpubNav) or any(
            'nav' in split_xml_tokens(prop) for prop in (getattr(item, 'properties', None) or ())
        ):
            continue
        media_type = getattr(item, 'media_type', '')
        content = getattr(item, 'content', None) or b''
        if (_is_html_document(media_type)
                and _normalized_media_type(media_type) != _XHTML_MEDIA_TYPE
                and (content.count(b'<') > MAX_HTML_DEPTH or b'\x00' in content[:4])):
            decoded_check, _, _ = _decode_epub_markup_checked(content, item.get_name())
            check_epub_html_limits(decoded_check, resource=item.get_name())
        chapter = html5_reader.get_chapter(content, media_type, item.get_name())
        if chapter is not None:
            content, media_type = chapter.xhtml, _XHTML_MEDIA_TYPE
        # ``ebooklib``/lxml decodes a BOM-less UTF-16 chapter as UTF-8, which
        # loses its text (``origin/main`` narrated whitespace here). The
        # shared decode reads that shape as UTF-16 and reports it on the one
        # member read, so narrate the same text the extraction and read-along
        # readers see (review 5 B1). The hidden scan also uses that UTF-16
        # text, and every other codec is narrated the same way (#2707).
        # Propagate the shared refusal when neither the declaration nor
        # strict UTF-8 can read the chapter. EbookLib would guess and narrate
        # replacements, including text that escaped the hidden-element scan.
        decoded_text, declared_usable, _bomless_utf16 = _decode_epub_markup_checked(
            content, item.get_name())
        considered_documents += 1
        # One predicate (Rule 15) decides hidden handling for every path:
        # application/xhtml+xml AND well-formed XML. The well-formedness answer
        # comes from the same XML walk that finds hidden regions, using the
        # extraction pass's own Expat configuration. Tolerant input still
        # honors aria-hidden, and text/html has its own hidden rule (#3304).
        hidden_scan = None
        if _normalized_media_type(media_type) == _XHTML_MEDIA_TYPE:
            # Decide hidden regions from the raw XML, never from ebooklib's
            # HTML reserialization: that parser lowercases attribute names and
            # applies HTML implied-end rules, which would leak hidden text and
            # hide visible text (review gate 1, findings 1-2). The checked read
            # supplies both a usable declaration's text and the strict-UTF-8
            # fallback for an unusable declaration (#2514): extraction removes
            # hidden markup from that same fallback text, so alignment must
            # too. A malformed fallback still returns no cut and keeps the
            # documented malformed-XHTML behavior.
            hidden_scan = strip_hidden_xml(decoded_text)
        hidden_applies = html_hidden_handling_applies(
            media_type, xml_well_formed=hidden_scan is not None)
        item_hidden = False
        hidden_text_removed = False
        visible_text_remains = False
        if not hidden_applies:
            # Give the HTML tokenizer's reading of a text/html chapter to
            # EbookLib. Malformed XHTML keeps its own CDATA and hidden rules,
            # and drops a complete DOCTYPE internal subset before lxml's HTML
            # parser turns its closing ``]>`` into leading body text (#3036).
            html = _normalized_media_type(media_type) != _XHTML_MEDIA_TYPE
            if not html:
                decoded_text = get_tolerant_xhtml_markup(decoded_text)
                if not HtmlFlowParser.needs_aria_projection(decoded_text):
                    # The importer ends the line at every heading end tag, also
                    # at one that closes no heading. A break does the same and
                    # leaves the rest of the chapter as it is (#3952).
                    decoded_text = _HTML_HEADING_END_RE.sub(r'\g<0><br/>', decoded_text)
            folded = decoded_text.lower()
            projected = (HtmlFlowParser.needs_aria_projection(decoded_text) or '<svg' in folded
                         or html and '<![CDATA[' in decoded_text)
            if projected or html and (
                    'hidden' in folded or '<ruby' in folded or '</h' in folded or '<template' in folded
                    or _HTML_CUT_ENTITY_RE.search(decoded_text)):
                chapter = HtmlFlowParser.read_chapter(decoded_text, omit_hidden=html)
                # A chapter that only mentions the word keeps EbookLib's own
                # reading. EbookLib's parser would nest the next part of a ruby
                # in the one before it, and drop it with a reading, and would
                # leave a mismatched heading open (#3707).
                if (projected or chapter.has_hidden or chapter.ruby_part_ended
                        or chapter.heading_mismatched or chapter.has_template
                        or _HTML_CUT_ENTITY_RE.search(decoded_text)):
                    decoded_text = ''.join(chapter.parts)
                item_hidden = hidden_text_removed = chapter.hidden_text_removed
        item.content = _utf8_markup(decoded_text)
        if hidden_applies and hidden_scan.omitted:
            item_hidden = hidden_scan.saw_hidden
            hidden_text_removed = hidden_scan.hidden_text_removed
            visible_text_remains = hidden_scan.visible_text_remains
            # A hidden body (or any hidden element) is just a subtree: the
            # walk already cut it, so parse the substituted document and keep
            # whatever visible text remains. A browser renders those visible
            # siblings, and origin/main narrated them.
            if hidden_scan.saw_visible_element:
                visible_xml = hidden_scan.visible
                if (item_hidden and declared_usable and '\ufffd' in decoded_text
                        and codecs.lookup(_decode_head_encoding(content)[0]).name == 'ascii'):
                    # The ASCII decode preserves markup syntax. Retry the
                    # hidden cut for visible UTF-8 text, and keep the checked
                    # cut if the literal document is invalid XML (#2409). An
                    # unusable declaration already decoded as strict UTF-8, so
                    # it needs no retry (#2514). A replacement in narrated text
                    # is refused above (#2449); one in text no reader
                    # narrates still reaches this retry.
                    try:
                        literal_text = content.decode('utf-8-sig')
                    except UnicodeDecodeError:
                        pass
                    else:
                        literal_scan = strip_hidden_xml(literal_text)
                        if literal_scan is not None and literal_scan.saw_hidden:
                            visible_xml = literal_scan.visible
                            # The accepted literal cut sees the text narration
                            # keeps, so its answers decide whether any visible
                            # text remains. The checked ASCII cut saw U+FFFD
                            # for every non-ASCII byte; a literal NBSP is
                            # non-whitespace there but whitespace here, and a
                            # UTF-8-declared chapter with the same text
                            # refuses (#2520). Invalid literal XML keeps the
                            # checked cut and its answers (#2409).
                            hidden_text_removed = (
                                literal_scan.hidden_text_removed)
                            visible_text_remains = (
                                literal_scan.visible_text_remains)
                # Feed ebooklib's own pipeline the hidden-free document so it
                # sees exactly what a browser's XML tree shows. The
                # declaration is normalized to UTF-8 because the substituted
                # value is a decoded string re-encoded as UTF-8.
                if _SVG_NS in decoded_text and _PREFIXED_SVG_CODE_RE.search(visible_xml):
                    visible_xml = get_xhtml_text_cut(
                        visible_xml, omit_hidden=False, omit_head=False).visible
                original_content = item.content
                try:
                    item.content = _utf8_markup(visible_xml)
                    text = _get_epub_item_text(item, html5_reader)
                finally:
                    item.content = original_content
            else:
                # The walker found no start tag outside the hidden subtrees (a
                # hidden root, or a document that was empty apart from them).
                # Its own answer, not a text search of the substituted string
                # (a prolog comment or PI can contain markup-like text), says
                # there is nothing left; parsing the empty remainder would only
                # make lxml log a decode warning.
                text = ''
        else:
            if hidden_applies and _SVG_NS in decoded_text and _PREFIXED_SVG_CODE_RE.search(decoded_text):
                original_content = item.content
                try:
                    item.content = _utf8_markup(get_xhtml_text_cut(
                        decoded_text, omit_hidden=False, omit_head=False).visible)
                    text = _get_epub_item_text(item, html5_reader)
                finally:
                    item.content = original_content
            else:
                text = _get_epub_item_text(item, html5_reader)
            visible_text_remains = bool(text.strip())
        if not (item_hidden and hidden_text_removed
                and not visible_text_remains):
            # A document is entirely hidden only when hidden omission actually
            # removed non-whitespace text and no visible text remains after the
            # cut. "Visible" is the shared walker's answer on the substituted
            # XML, not ebooklib's body-only text: flow content outside <body>
            # is visible (load_epub keeps post-body content too, #3952) and a
            # head <title> is not. An empty visible chapter, a hidden body
            # beside visible siblings, or a document with only hidden void
            # elements (<br hidden/>, <img hidden/>) keeps origin/main's
            # behavior below instead of the hidden-specific refusal.
            every_document_entirely_hidden = False
        parts.append(text)
    if not considered_documents:
        raise ValueError('EPUB has no readable spine documents')
    if every_document_entirely_hidden:
        # Every spine document was hidden entirely (its root, or all of its
        # text, carried the hidden attribute), so no visible text exists.
        raise ValueError('EPUB has no readable text after omitting HTML hidden elements')
    return '\n'.join(parts)


SOURCE_EXTENSIONS = ('.epub', '.txt', '.md')


class SourceFileRefusal(EpubMarkupRefusal):
    """A source file that is no readable book text. Both command-line tools report the base class and stop."""


def get_source_extension(path: str) -> str:
    """Return the extension of a supported source file. Refuse every other format (#4652)."""
    extension = Path(path).suffix.lower()
    if extension not in SOURCE_EXTENSIONS:
        raise SourceFileRefusal('Supported source text formats are EPUB (.epub), TXT (.txt) and Markdown (.md).')
    return extension


def load_text_source(path: str) -> str:
    """Decode a text file as script generation does. Refuse it if characters would be lost (#4653)."""
    # The command-line tools can start with only the root on sys.path, and the decoder imports other app modules.
    app_dir = str(Path(__file__).resolve().parent / 'app')
    if app_dir not in sys.path:
        sys.path.append(app_dir)
    from source_encoding import get_decoded_source_text, get_normalized_source_newlines, is_lossy_source_encoding

    text, encoding = get_decoded_source_text(Path(path).read_bytes())
    # Unsigned UTF-16 in most languages other than English can pass as Windows-1252, with NULs between the letters.
    if is_lossy_source_encoding(encoding) or '\0' in text:
        raise SourceFileRefusal('The source text could not be decoded. Save it as UTF-8 text and try again.')
    return get_normalized_source_newlines(text)


def load_source(path: str) -> str:
    return load_epub(path) if get_source_extension(path) == '.epub' else load_text_source(path)
