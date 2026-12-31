"""EPUB 3 navigation parsing, NCX conversion, repair, and output validation.

Extracted from :mod:`epub_readaloud` (#4261).
"""
import io
import posixpath
import zipfile
import xml.etree.ElementTree as ET
from functools import partial
from itertools import pairwise
from pathlib import PurePosixPath

from norn_epub_xml_safety import (
    MAX_PUBLICATION_XML_BYTES,
    XHTML_NS,
    _ASCII_WHITESPACE,
    _get_archive_member_index,
    _get_retained_xml_limit,
    _normalize_meta_charset_to_utf8,
    _normalize_retained_xhtml,
    _parse_safe_epub_xhtml_chapter,
    _parse_safe_epub_xml,
    _preflight_readaloud_archive,
    _read_archive_member_bounded,
    _read_archive_xml_bounded,
    _validate_archive_package_entities,
    get_serialized_xml,
)
from alexandria_alignment import (
    EpubMarkupRefusal,
    get_epub_navigation_export_bytes,
    get_epub_xml_parser_encoding,
    get_toc_navigation,
    is_toc_navigation,
    split_xml_tokens,
)
from epub_package import (
    EpubAmbiguousResourceError,
    EpubNavigationEvidence,
    validate_retained_member_name as _validate_retained_member_name,
    EpubResourceResolver,
    EpubXmlEncodingError,
    get_declared_manifest_paths,
    get_epub_package,
    get_ncx_id,
    get_ncx_point_target,
    get_spine_itemrefs,
    is_navigation_document,
    split_epub_href,
    split_epub_navigation_href,
)

from norn_epub_structure import (
    OPF_NS,
    OPS_NS,
    SMIL_MEDIA_TYPE,
    SMIL_NS,
    XHTML_MEDIA_TYPE,
    _MODIFIED_RE,
    _decode_nav_href_fragment,
    _decode_uri_fragment,
    _encode_uri_fragment,
    _encode_uri_path,
    _local,
    _namespace,
    _read_manifest_items,
    _remove_keeping_tail,
    _resolve_uri_path,
    get_readaloud_toc_status,
)
from norn_readaloud_markup import _parse_clock_ms


def validate_retained_nav_count(nav_items):
    if len(nav_items) > 1:
        raise ValueError("Retained EPUB must declare exactly one nav item.")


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


def get_old_smil_paths(package, namespace, base_dir, paths):
    """Return the source's own overlay files, which export removes. ``paths`` maps item id to file."""
    old = set()
    for item in package.findall(namespace + 'manifest/' + namespace + 'item'):
        if item.get('media-type') != SMIL_MEDIA_TYPE:
            continue
        if item.get('id') in paths:
            old.add(paths[item.get('id')])
            continue
        parsed = split_epub_href(item.get('href') or '')
        if (parsed is None or parsed.scheme or parsed.netloc
                or parsed.query or parsed.fragment):
            raise ValueError("Retained EPUB has an external/fragment SMIL reference.")
        old.add(_resolve_uri_path(parsed.path, base_dir, "SMIL href"))
    return old


def get_new_nav_path(base_dir):
    """Return the path of the contents page that export adds to a book without one."""
    return posixpath.join(base_dir, 'nav.xhtml')


def validate_readaloud_manifest(opf_path, package, namespace, resolver):
    """Refuse the source manifest links that export would refuse (#4651)."""
    items = _read_manifest_items(opf_path, package, namespace)
    base_dir = _opf_dir(opf_path)
    has_nav = any(is_navigation_document(properties) for *_, properties, _ in items)
    paths = {}
    for item_id, _, path, *_ in items:
        try:
            paths[item_id], _ = resolver.resolve(path)
        except EpubAmbiguousResourceError:
            paths[item_id] = None
    old = get_old_smil_paths(package, namespace, base_dir, paths)
    for item in package.findall(namespace + 'manifest/' + namespace + 'item'):
        if item.get('media-type') != SMIL_MEDIA_TYPE and not (item.get('id') and item.get('href')):
            raise ValueError("Built EPUB manifest item is missing id or href.")
    for item_id, _, path, media_type, *_ in items:
        if not has_nav and path == get_new_nav_path(base_dir):
            continue
        if media_type != SMIL_MEDIA_TYPE and (paths[item_id] is None or paths[item_id] in old):
            raise ValueError(f"Built EPUB manifest references a missing file: {path}")


class MissingNavTarget(ValueError):
    """A local link has no target. Invalid or ambiguous URIs remain errors."""


def validate_readaloud_link(nav_path, href, names, *, resolver=None, source=False):
    """Check a navigation link before or after publication."""
    parsed = split_epub_navigation_href(href, allow_source_spaces=source)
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
            archive, max_xml_bytes=MAX_PUBLICATION_XML_BYTES, require_unique=True,
            allow_source_faults=False)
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
                raise ValueError(f"Built EPUB manifest references a missing file: {path}")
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
        parsed_href = split_epub_navigation_href(href, what="NCX href")
        if parsed_href is None:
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
    if resolved is None or not recovered:
        # Keep the exact source spelling apart from the spaces escaped
        # by split_epub_navigation_href, including any encoded fragment.
        return parsed.geturl() if ' ' in href else None
    repaired = _nav_links_href(resolved, fragment, nav_dir)
    if fragment is None:
        # Repair only the chapter path. The original fragment has no UTF-8 spelling.
        repaired += '#' + parsed.fragment
    return repaired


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
    nav_xml = get_serialized_xml(root)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE html>\n' + nav_xml).encode("utf-8")
