"""SMIL generation, inline sentence wrapping, and bounded archive streaming.

Extracted from :mod:`epub_readaloud` (#4261).
"""
import codecs
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat
from pathlib import PurePosixPath

from norn_epub_xml_safety import (
    UnsafeXmlEntityError,
    XHTML_NS,
    _DtdAttlistRefScanner,
    _EXPAT_AMPLIFICATION_ERROR,
    _EXTRA_CORRUPT_ZIP_ERRORS,
    _MAX_XML_ATTRIBUTE_DECLARATIONS,
    _MAX_XML_ENTITY_EXPANSION_BYTES,
    _UTF16_32_CODECS,
    _XML_ATTLIST_FREE_NAME_BYTES,
    _XML_GENERAL_ENTITY_REF_RE,
    _XML_GROWTH_PER_BYTE,
    _check_xml_entity_decl,
    _exceeds_expansion_ratio,
    _get_attribute_limit,
    _get_retained_archive_limit,
    _get_retained_svg_limit,
    _get_xml_growth_limit,
    _read_member_chunk,
    _tighten_expat_amplification,
    _validate_max_ratio,
    _validate_raw_xml_entities,
    _validate_zip_member_entry,
    copy_element_tree,
    get_serialized_xml,
)
from alexandria_alignment import (
    EPUB_MAX_EXPANSION_RATIO,
    EPUB_XML_DECL_MAX_BYTES,
    EpubCorruptStreamError,
    EpubNamespaceGuard,
    ForeignLabelSpacing,
    get_epub_word_text,
    get_epub_declared_encoding,
    get_epub_markup_refusal,
    get_epub_xml_parser_encoding,
    is_safe_epub_member_name,
    is_unusable_epub_codec,
)
from epub_package import get_epub_declaration_refusal, get_epub_encoding_refusal
from ruby_text import RUBY_TAG
from silent_word_characters import remove_silent_word_characters
from qwen_align import (
    get_normalized_stream,
    get_stream_chars,
    get_token_key,
    get_validated_aligner_tokens,
    require_exact_coverage,
    split_sentences,
    cover_ranges,
)

from norn_epub_structure import (
    MAX_INLINE_STACK_CELLS,
    MAX_SENTENCE_CLONE_BYTES,
    MAX_SENTENCE_SOURCE_CHARS,
    OPS_NS,
    SMIL_NS,
    _EXCLUDE_METADATA,
    _FLOW_BLOCKS,
    _LEGACY_FLOW_BLOCKS,
    _SPAN_WRAP_PARENT_TAGS,
    _XHTML_BODY_EXCLUDE,
    _XHTML_EXCLUDE,
    _XML_ATTLIST_LITERAL_MIN_BYTES,
    _collect_ruby_element,
    _encode_uri_fragment,
    _encode_uri_path,
    _flow_name,
    _is_excluded_tag,
    _is_hidden_element,
    _is_skipped_title,
    _is_title_element,
    _is_xhtml_break,
    _local,
    _namespace,
    get_normalized_words,
    get_spoken_text,
    get_spoken_words,
)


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


_TABLE_PARTS = {'table', 'thead', 'tbody', 'tfoot', 'tr', 'td', 'th', 'caption'}
_LIST_PARTS = {'ul', 'ol', 'dl', 'li', 'dt', 'dd'}
_GROUP_CONTAINER_TAGS = _TABLE_PARTS | _LIST_PARTS | {'details', 'fieldset'}


def _get_structure_hint(elements):
    # Even a case mismatch in XML should tell the reader what to split.
    tags = {_local(el.tag).lower() for el in elements if _namespace(el.tag) == XHTML_NS}
    hints = []
    if tags & _TABLE_PARTS:
        hints.append("Split the chunk between table cells.")
    if tags & _LIST_PARTS:
        hints.append("Split the chunk between list items.")
    return " " + " ".join(hints) if hints else ""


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
    pending = list(node)
    while pending:
        child = pending.pop()
        if child.tail or child.text:
            return False
        pending.extend(child)
    return True


def _clone_atom(source, emitted_ids):
    clone = copy_element_tree(source)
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


_XML_WHITESPACE_TABLE = str.maketrans("", "", " \t\r\n")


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
        _validate_raw_xml_entities(chunk, resource, partial=total_read == first_limit)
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
    # Expat reads any codec but UTF-8 and UTF-16 as one byte for each character.
    # Encoding with that codec would not measure it: utf-8-sig adds a BOM each time.
    source_codec = scan_codec.removesuffix('-sig') if scan_codec.startswith('utf-') else 'latin-1'
    dtd_bracket_width = 2 if scan_codec in ('utf-16-le', 'utf-16-be') else 1
    dtd_scanner = None
    dtd_decoder = None

    found = False
    text_depth = 0
    entities = {}
    entity_state = {"decls": 0, "value_bytes": 0, "str_entities": {}}
    seen_attlist_attrs = set()
    attlist_defaults = {}
    entity_growth = 0
    burst_growth = 0
    default_growth = 0
    attlist_total_growth = 0
    attlist_decls = attributes = emitted_chars = 0
    entity_tail = ""
    current_chunk_text = ""
    current_window_tail = ""
    max_entity_token = 0
    chunk_start_offset = 0

    def check_growth():
        if (entity_growth > growth_limit
                or burst_growth + default_growth > _MAX_XML_ENTITY_EXPANSION_BYTES):
            raise UnsafeXmlEntityError(f"XML entity expansion exceeds the safety limit{label}.")

    def consume_source(text):
        # Limit concentrated expansion even after a large prefix. Only
        # nonblank source bytes between references reduce the running excess.
        nonlocal burst_growth
        if burst_growth:
            size = len(text.translate(_XML_WHITESPACE_TABLE).encode(source_codec, "replace"))
            burst_growth = max(0, burst_growth - _XML_GROWTH_PER_BYTE * size)

    def _scan_entity_growth():
        nonlocal entity_growth, entity_tail, burst_growth
        if not any(entities.values()):
            return
        window = current_window_tail
        start = len(window) - len(current_chunk_text)
        cursor = start
        str_entities = entity_state["str_entities"]
        for match in _XML_GENERAL_ENTITY_REF_RE.finditer(window):
            if match.end() <= start:
                continue
            add = str_entities.get(match.group(1), 0)
            if add:
                consume_source(window[cursor:match.end()])
                cursor = match.end()
                entity_growth += add
                burst_growth += add
                check_growth()
        consume_source(window[cursor:])
        entity_tail = window[-max_entity_token:] if max_entity_token else ""

    def start_doctype(_name, _system_id, _public_id, has_internal_subset):
        nonlocal dtd_scanner, dtd_decoder
        if not has_internal_subset:
            return
        rel = guard.parser.CurrentByteIndex - chunk_start_offset
        after_bracket = max(0, rel + dtd_bracket_width)
        dtd_scanner = _DtdAttlistRefScanner()
        dtd_decoder = codecs.getincrementaldecoder(scan_codec)('replace')
        dtd_scanner.feed(dtd_decoder.decode(chunk[after_bracket:], False))

    def end_doctype():
        # The declarations below preflight references as soon as each name
        # becomes known. Now scan this read once in source order, before the
        # first element, including any reference split across two reads.
        nonlocal entity_growth, burst_growth, dtd_scanner, dtd_decoder
        dtd_scanner = None
        dtd_decoder = None
        entity_growth, burst_growth = previous_growth
        _scan_entity_growth()

    def check_element(name, attrs):
        # The guard has each DTD default too, so stop its growth there.
        nonlocal entity_growth, default_growth, attlist_total_growth, attributes
        attributes += len(attrs) // 2
        if attributes > _get_attribute_limit(total_read):
            raise UnsafeXmlEntityError(
                f"XML ATTLIST default expansion exceeds the safety limit{label}.")
        add = attlist_defaults.get(name.rsplit(":", 1)[-1], 0)
        if add:
            attlist_total_growth += add
            if any(entities.values()) or add >= _XML_ATTLIST_LITERAL_MIN_BYTES:
                entity_growth += add
                default_growth += add
                check_growth()
            if attlist_total_growth > max(_MAX_XML_ENTITY_EXPANSION_BYTES, total_read * 2):
                raise UnsafeXmlEntityError(
                    f"XML ATTLIST default expansion exceeds the safety limit{label}.")

    def start_element(tag, _attrs):
        nonlocal text_depth
        if tag.rsplit("}", 1)[-1] == "text":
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
        if dtd_scanner is not None and add > 0 and name in dtd_scanner.refs:
            raise UnsafeXmlEntityError(
                f"XML ATTLIST default entity expansion is disallowed{label}.")
        if is_new and add > 0:
            refs = current_chunk_text.count(f"&{name};")
            if refs:
                entity_growth += refs * add
                check_growth()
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

    encoding = get_epub_xml_parser_encoding(chunk)
    parser = expat.ParserCreate(encoding=encoding, namespace_separator="}")
    # The guard reads each chunk first, so it also enforces the DTD limits.
    guard = EpubNamespaceGuard(resource, encoding, check_element)
    for reader in (guard.parser, parser):
        _tighten_expat_amplification(reader)
        # Expat 2.6 delays a long token. The entity handler could then run megabytes
        # after its declaration, and the references in between would go uncounted.
        if hasattr(reader, "SetReparseDeferralEnabled"):
            reader.SetReparseDeferralEnabled(False)
    guard.parser.StartDoctypeDeclHandler = start_doctype
    guard.parser.EntityDeclHandler = entity_decl
    guard.parser.EndDoctypeDeclHandler = end_doctype
    guard.parser.AttlistDeclHandler = attlist_decl
    parser.StartElementHandler = start_element
    parser.EndElementHandler = end_element
    parser.CharacterDataHandler = char_data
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
            growth_limit = _get_xml_growth_limit(total_read)
            current_chunk_text = scan_decoder.decode(scan_slice, False)
            current_window_tail = entity_tail + current_chunk_text
            previous_growth = entity_growth, burst_growth
            _scan_entity_growth()
            if dtd_scanner is not None and dtd_decoder is not None and not dtd_scanner.done:
                # Expat has passed the earlier reads, and a reference expands only
                # after its declaration, so the names found there are settled.
                dtd_scanner.refs.clear()
                dtd_scanner.feed(dtd_decoder.decode(chunk, False))
                if any(add > 0 and name in dtd_scanner.refs
                       for name, add in entity_state["str_entities"].items()):
                    raise UnsafeXmlEntityError(
                        f"XML ATTLIST default entity expansion is disallowed{label}.")
            guard.feed(chunk)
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
        guard.feed(b"", final=True)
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
    finally:
        guard.parser.StartDoctypeDeclHandler = None
        guard.parser.EndDoctypeDeclHandler = None
        guard.close()
        # A raised error that a local still names keeps this frame, and its parsers, alive.
        parse_error = refusal = None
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
            charge(len(get_serialized_xml(value).encode("utf-8")) + 128)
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


class _ExportCancelledError(ValueError):
    """Cancellation signal that fallback ValueError handlers must never catch."""


def _ensure_not_cancelled(cancel_check):
    if cancel_check is not None and cancel_check():
        raise _ExportCancelledError("EPUB read-aloud cancelled.")
