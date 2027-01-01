import re
import codecs
import sys
import xml.parsers.expat as expat
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from collections import Counter
from typing import NamedTuple

from nanahoshi_alignment_text_match import EPUB_AVAILABLE, epub
from nanahoshi_epub_html_flow import (
    ForeignLabelSpacing,
    HTML_FOREIGN_ROOTS,
    HTML_RCDATA_TAGS,
    HTML_SKIPPED_TAGS,
    HTML_SKIP_OPEN_RE,
    Html5CommentMixin,
    _DECODE_DAMAGE_ERRORS,
    _DECODE_DAMAGE_MARK,
    _ENTITY_REF_RE,
    _EntityAnalysisLimitError,
    _ExtractionDamageScan,
    _INVALID_UTF8_BYTE_MARK,
    _MAX_ENTITY_DEPTH,
    _MAX_ENTITY_WORK,
    _NS_ABSENT,
    _RUBY_FALLBACK_TAG,
    _RUBY_READING_TAG,
    _RUBY_TAG,
    _SVG_NS,
    _XHTML_MEDIA_TYPE,
    _XHTML_NS,
    _count_decode_marks,
    _get_ruby_collector,
    _is_xhtml_extraction_cut,
    _needs_xhtml_text_projection,
    _parse_html_soup,
    _strip_entity_unspoken,
    get_tolerant_xhtml_markup,
    is_aria_hidden,
    is_extraction_doctype_hazard,
    is_xhtml_break,
    is_xhtml_skipped_tag,
    needs_xhtml_projection,
)
from nanahoshi_epub_text_decode import (
    EPUB_XML_DECL_MAX_BYTES,
    EpubDtdRefusal,
    EpubMarkupRefusal,
    _DECODE_DAMAGE_MARK_REFERENCE_RE,
    _DECODE_DAMAGE_MARK_UTF8,
    _INVALID_UTF8_BYTE_RE,
    _UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE,
    _UTF8_SEQUENCE_RE,
    _XML_DECL_ENCODING_RE,
    _check_retained_epub_xml_declaration,
    _decode_epub_markup_text,
    _decode_head_encoding,
    _extract_bs4_visible_text,
    _find_epub_xml_declaration_span,
    _get_embedded_nul_refusal,
    _get_encoding_contradiction,
    _get_epub_item_content,
    _get_epub_legacy_encoding,
    _get_epub_markup_structure_refusal,
    _get_forbidden_character_refusal,
    _get_undecodable_refusal,
    _get_utf16_control_refusal,
    _get_utf16_decode_refusal,
    _get_utf8_contradiction_threshold,
    _is_xml_character,
    _normalize_xml_declaration_to_utf8,
    _read_utf16_markup_for_decision,
    check_epub_xml_dtd,
    encode_epub_markup_as_utf8,
    get_epub_declared_encoding,
    get_epub_utf8_recovery,
)


def is_html_hidden_attrs(attrs, *, element_namespace) -> bool:
    """Return whether narration skips this element and its descendants.

    An unqualified aria-hidden="true" silences any vocabulary. A child
    cannot override a hidden ancestor. HTML ``hidden`` is more restricted.

    The HTML attribute hides an element only when **both** hold:

    * the element itself is in the XHTML namespace
      (``http://www.w3.org/1999/xhtml``), and
    * it carries an attribute whose name is exactly lowercase ``hidden`` in
      **no namespace**.

    XML attribute names are case-sensitive, so ``HIDDEN``/``Hidden`` are
    ordinary attributes. A namespaced attribute such as ``h:hidden`` (even when
    ``h`` is bound to the XHTML URI) is not the null-namespace HTML attribute.
    An element in the null namespace (``xmlns=""``, or a document with no
    ``xmlns`` at all) is not an HTML element. SVG/MathML elements with an
    explicit ``xmlns`` are not hidden either; a bare ``<svg>``/``<math>``
    without its own ``xmlns`` inherits the XHTML namespace in XML and is.
    Attribute *values* do not matter: ``hidden=""``, ``hidden="hidden"``,
    ``hidden="false"`` and ``hidden="until-found"`` all hide. ``until-found``
    is treated as hidden because find-in-page reveal does not occur during
    linear audiobook narration. ``data-hidden`` and CSS
    ``display:none`` are out of scope.

    One predicate for script extraction, XML subtree omission, EPUB read-aloud
    segmentation, and alignment EPUB loading (Rule 15). Callers pass the
    element's resolved namespace: Expat/ElementTree paths pass the URI or ``''``
    for the null namespace, never ``None``.
    """
    if is_aria_hidden(attrs):
        return True
    if not attrs or element_namespace != _XHTML_NS:
        return False
    names = attrs.keys() if hasattr(attrs, 'keys') else (name for name, _value in attrs)
    return any(isinstance(name, str) and name == 'hidden' for name in names)


def is_hidden_xml_element(name: str, attrs, ns_map: dict) -> bool:
    """Return whether an Expat element is hidden, using the one predicate.

    ``ns_map`` is the in-scope prefix map (``''`` for the default namespace)
    maintained from ``xmlns``/``xmlns:*`` attributes by the XML walkers. An
    unprefixed element uses the default namespace; a prefixed element uses its
    binding. A missing binding is the null namespace, as Expat reports it.
    """
    prefix = name.partition(':')[0] if ':' in name else ''
    return is_html_hidden_attrs(attrs, element_namespace=ns_map.get(prefix, ''))


def _normalized_media_type(media_type) -> str:
    """Return the media type without parameters, lowercased (RFC 6838 §4.2)."""
    return (media_type or '').split(';', 1)[0].strip().lower()


def _is_html_document(media_type) -> bool:
    """Return whether a manifest media type names an (X)HTML document.

    Mirrors ``app/epub_package.is_html_document`` for this root module, which
    ``alexandria_compare.py`` imports without ``app/`` on ``sys.path``.
    ``epub_package`` imports this module, so importing it here would also
    create a cycle. RFC 6838 §4.2 makes type/subtype case-insensitive and
    excludes parameters, so ``text/html``, ``APPLICATION/XHTML+XML`` and
    ``application/xhtml+xml; charset=utf-8`` all match (#2369).
    """
    return 'html' in _normalized_media_type(media_type)


def is_well_formed_xml(content) -> bool:
    """Return whether ``content`` (bytes, or decoded text) parses as XML.

    Uses exactly the configuration of the extraction XML pass
    (``_omit_xml_ignored_subtrees`` in ``routers/script.py``): stdlib Expat
    with a ``DefaultHandler`` and no external entity/DTD handler, so
    extraction and ``load_epub`` agree on "well-formed". ``DefaultHandler``
    (not ``DefaultHandlerExpand``) reports internal entity references instead
    of expanding them, so a small DTD bomb cannot amplify here. Anything the
    parser rejects - malformed nesting, bare HTML boolean attributes such as
    ``<p hidden>``, undefined entities such as ``&nbsp;`` - returns False,
    exactly as the extraction pass rejects it.

    Decoded text is encoded as UTF-8 and parsed with an explicit UTF-8
    encoding: the extraction pass works on the same decoded string and
    overrides any XML declaration the same way.
    """
    try:
        check_epub_xml_dtd(content, attributes_only=True)
    except (LookupError, ValueError):
        return False
    if isinstance(content, str):
        try:
            content = content.encode('utf-8')
        except UnicodeEncodeError:
            return False
        encoding = 'utf-8'
    else:
        encoding = None
    parser = expat.ParserCreate(encoding=encoding)
    # Match the extraction pass: no entity expansion, no external fetches.
    parser.DefaultHandler = lambda _data: None
    try:
        parser.Parse(content, True)
    except (expat.ExpatError, ValueError, TypeError, LookupError):
        return False
    finally:
        # Break the parser->handler cycle so completed buffers release.
        parser.DefaultHandler = None
    return True


def html_hidden_handling_applies(media_type, *, xml_well_formed: bool) -> bool:
    """One predicate (Rule 15): does this document get ``hidden`` handling?

    True only for an ``application/xhtml+xml`` resource that is well-formed
    XML, where the browser itself parses the document as XML and XML
    containment *is* the rendering. Malformed XHTML gets no hidden handling:
    hidden content is narrated exactly as ``origin/main`` narrated it (a
    documented leak, never a visible drop). Every other HTML media type
    follows :func:`is_html_hidden` instead, through :class:`HtmlFlowParser`.
    :func:`extract_epub_text` and :func:`load_epub` both call this.
    Extraction also omits the XHTML ``head`` exactly when this holds (#2561):
    the same XML rendering never shows it, so read-aloud never maps it.
    """
    return (_normalized_media_type(media_type) == _XHTML_MEDIA_TYPE
            and bool(xml_well_formed))


def _has_narrated_decode_damage(data, encoding, text, *, partial=False):
    """Return whether a replacement the decode made reaches narrated text.

    "Narrated" is the union over the readers and both manifest media types,
    decided by each reader's own parser run over the decode with every
    replacement marked (#2449):

    * the HTML readers' tokenizers: extraction's stdlib ``HTMLParser`` in its
      XHTML mode and its ``text/html`` mode (``html_rcdata``), and
      ``load_epub``'s own reading (:func:`_get_epub_item_text`) as a generic
      item and as an ebooklib ``EpubHtml`` chapter, whose lxml re-parse
      tokenizes as HTML5 does. A mark in text they emit outside
      ``script``, ``style``, ``title``, ``rp`` and a ruby's ``rt`` reading
      counts. These parsers end a processing instruction or ``DOCTYPE`` at
      its first ``>``, end a raw-text or RCDATA element at the first
      ``</name``, and open a tag only on a letter, so text an XML parser calls
      markup can be narrated. When a whole chapter may hold something its XML
      cut removes (:func:`_is_xhtml_extraction_cut`), XHTML extraction runs
      the same tokenizer over the document left after that cut
      (``cut_xml_subtrees``: PIs, hidden subtrees, skipped elements and the
      XHTML head removed) instead of the document itself, where a close
      tag the cut removed no longer ends a raw-text element, so that text is
      scanned, and so is the text ``load_epub``'s hidden cut
      (:func:`strip_hidden_xml`) leaves. The decision cannot see the media
      type, so damage only a ``text/html`` reader narrates also refuses an
      XHTML chapter.
    * read-aloud's XML structure, walked with Expat. No reader narrates
      markup (tags, attributes, comments, PIs, declarations), an entity value
      that narrated character data never references, a ``script`` or
      ``style`` (by local name, in any namespace) with everything inside it,
      a ``title`` (by local name) inside an unprefixed ``head`` that is in the
      XHTML namespace or in a document whose root is not, unless a ``body``
      inside that head holds it: read-aloud refuses a non-XHTML root,
      excludes only the XHTML head, and narrates a body inside it for older
      books. Nor is the text directly inside an ``rp`` or an ``rt`` reading
      whose parent is a ``ruby`` narrated. A ``title`` elsewhere counts: a
      graphic's is narrated, and this walk does not tell a body's apart
      (#3300). A prefixed ``h:head`` and another namespace's head under an
      XHTML root (bodyless pages) are narrated by read-aloud. Other character
      data or CDATA counts, and so do a reference from it to a damaged entity
      and a referenced damaged parameter entity.

    The walk must be over the readers' own ``text``: when the marked decode,
    its marks put back, is not that text (a literal mark in the document) or
    the structure cannot be resolved (malformed XML), the damage counts as
    narrated, so every reader refuses the member.
    """
    marked = codecs.getincrementaldecoder(encoding)(
        _DECODE_DAMAGE_ERRORS).decode(data, final=not partial)
    restored = marked.replace(_DECODE_DAMAGE_MARK, '\ufffd')
    if restored != (text[:len(restored)] if partial else text):
        return True
    # A literal U+FDD1 in the source is never a vote against decode damage.
    return _is_marked_damage_narrated(
        marked.replace(_INVALID_UTF8_BYTE_MARK, '\ufdd2'), partial=partial)


def _is_marked_damage_narrated(marked, *, partial=False,
                               unresolved_is_narrated=True, at_least=1):
    """Return whether one reader narrates at least ``at_least`` marks.

    ``marked`` is a member's text with each piece of damage replaced by
    :data:`_DECODE_DAMAGE_MARK`; :func:`_has_narrated_decode_damage` describes
    the readers and what each narrates. Each reader's marks are counted
    separately, so the answer is the largest count over the readers, not
    their sum: a mark in a head ``<title>`` and the same text in an ``<h1>``
    count once. Text the decision cannot resolve (an unresolved entity value,
    a literal mark, a page extraction cannot cut) counts as reaching any
    ``at_least``. With ``unresolved_is_narrated`` False, the HTML readers
    decide when Expat rejects the page. Hitting our entity limits always
    counts as damage because XML readers may still expand the references.
    """
    # A numeric reference to the mark is the document's own text, not damage:
    # point it at another noncharacter so no reader's output confuses the two.
    marked = _DECODE_DAMAGE_MARK_REFERENCE_RE.sub('&#xFDD2;', marked)
    # A whole XHTML chapter that may hold something extraction's XML cut
    # removes is tokenized only after that cut (step 5 below), never as is.
    xhtml_cut = not partial and _is_xhtml_extraction_cut(marked)
    for raw_text in ((), tuple(sorted(HTML_RCDATA_TAGS))):
        if xhtml_cut and not raw_text:
            continue
        scan = _ExtractionDamageScan(raw_text)
        scan.feed(marked)
        scan.close()
        if scan.narrated >= at_least:
            return True
    try:
        encoded = marked.encode('utf-8')
    except UnicodeEncodeError:
        return True  # the walk below cannot read it either
    # A mark can change an XML name. Check exactly what this parser will see.
    check_epub_xml_dtd(marked, attributes_only=True)
    # Check the same XML projection that load_epub hands to ebooklib.
    hidden = (strip_hidden_xml(marked) if EPUB_AVAILABLE and (
        'hidden' in marked or needs_xhtml_projection(marked) or HTML_SKIP_OPEN_RE.search(marked)) else None)
    if hidden is not None and not hidden.omitted:
        hidden = None
    if EPUB_AVAILABLE and _is_decode_damage_narrated_by_load_epub(
            marked, None if hidden is not None else _utf8_markup(marked),
            at_least):
        return True
    parser = expat.ParserCreate(encoding='utf-8')
    stack = [('spoken', None, '')]  # (state, default namespace, local name)
    root_is_xhtml, entities, narrated = [], {}, [0]
    parsed_entities = {}
    entity_damage_memo = {}
    entity_work_steps = [0]
    # read-aloud's ruby collector: an ``rt`` start inside a ruby opens the
    # reading and any ``rt`` end closes it (ruby_text).
    ruby, reading = [], [False]

    def get_parsed_entity(key):
        parsed = parsed_entities.get(key)
        if parsed is not None:
            return parsed
        value = entities.get(key)
        if value is None:
            return None
        # A comment or PI in the replacement text is markup when the
        # entity is referenced; text in a CDATA section stays narrated.
        cleaned = _strip_entity_unspoken(value)
        own_marks = _count_decode_marks(cleaned)
        refs = _ENTITY_REF_RE.findall(cleaned)
        child_counts = (
            tuple(('&' + name, count) for name, count in Counter(refs).items())
            if refs else ())
        parsed = (own_marks, child_counts)
        parsed_entities[key] = parsed
        return parsed

    def count_damage(root_key):
        # The marks a reference to ``root_key`` narrates, through nested entities.
        cached = entity_damage_memo.get(root_key)
        if cached is not None:
            return cached
        parsed = get_parsed_entity(root_key)
        if parsed is None:
            return 0
        own_marks, child_counts = parsed
        if not child_counts:
            entity_damage_memo[root_key] = own_marks
            return own_marks
        # Frame: [key, child_counts, next_index, pending_mult, total, hit_cycle]
        frames = [[root_key, child_counts, 0, 1, own_marks, False]]
        active = {root_key}
        entity_work_steps[0] += 1
        if entity_work_steps[0] > _MAX_ENTITY_WORK:
            raise _EntityAnalysisLimitError()
        while True:
            frame = frames[-1]
            key, children, idx, pending_mult, total, hit_cycle = frame
            if idx < len(children):
                child_key, mult = children[idx]
                frame[2] = idx + 1
                entity_work_steps[0] += 1
                if entity_work_steps[0] > _MAX_ENTITY_WORK:
                    raise _EntityAnalysisLimitError()
                if child_key in active:
                    frame[5] = True
                    continue
                if child_key not in entities or entities[child_key] is None:
                    continue
                if len(frames) >= _MAX_ENTITY_DEPTH:
                    raise _EntityAnalysisLimitError()
                child_cached = entity_damage_memo.get(child_key)
                if child_cached is not None:
                    frame[4] += child_cached * mult
                    continue
                child_parsed = get_parsed_entity(child_key)
                if child_parsed is None:
                    continue
                child_own, grand_children = child_parsed
                if not grand_children:
                    entity_damage_memo[child_key] = child_own
                    frame[4] += child_own * mult
                    continue
                active.add(child_key)
                frames.append([child_key, grand_children, 0, mult, child_own, False])
            else:
                frames.pop()
                active.remove(key)
                if not hit_cycle:
                    entity_damage_memo[key] = total
                if not frames:
                    return total
                parent = frames[-1]
                parent[4] += total * pending_mult
                if hit_cycle:
                    parent[5] = True

    def start_element(name, attrs):
        state, namespace, _parent = stack[-1]
        namespace = attrs.get('xmlns', namespace)
        prefix, _colon, local = name.rpartition(':')
        if not root_is_xhtml:
            root_is_xhtml.append(_XHTML_NS == (
                attrs.get('xmlns:' + prefix) if prefix else namespace))
        if state != 'unspoken':
            if local in _NONSPOKEN_TAGS:
                state = 'unspoken'
            elif name == 'head' and (namespace == _XHTML_NS
                                     or not root_is_xhtml[0]):
                state = 'head'
            elif state == 'head' and local == 'title':
                state = 'unspoken'
            elif state == 'head' and local == 'body':
                state = 'spoken'
            if local == _RUBY_TAG and not ruby:
                ruby.append(len(stack))
            elif local == _RUBY_READING_TAG and ruby:
                reading[0] = True
        stack.append((state, namespace, local))

    def end_element(name):
        stack.pop()
        if ruby and name.rpartition(':')[2] == _RUBY_READING_TAG:
            reading[0] = False
        if ruby and ruby[0] == len(stack):
            ruby.pop()
            reading[0] = False

    def note(damage):
        state, _namespace, local = stack[-1]
        if not damage or state == 'unspoken':
            return
        # Only text directly inside a ruby's own ``rp`` or ``rt`` child: a
        # block between them is a segment read-aloud narrates plainly.
        if ruby and stack[-2][2] == _RUBY_TAG and (
                local == _RUBY_FALLBACK_TAG
                or local == _RUBY_READING_TAG and reading[0]):
            return
        narrated[0] += damage

    def declare_entity(name, parameter, value, *_rest):
        key = ('%' if parameter else '&') + name
        entities[key] = value
        if entity_damage_memo:
            entity_damage_memo.clear()

    parser.StartElementHandler = start_element
    parser.EndElementHandler = end_element
    parser.CharacterDataHandler = lambda value: note(_count_decode_marks(value))
    # No entity is expanded: a reference arrives here, and counts when it is
    # in narrated text (or is a parameter entity) and its value is damaged.
    parser.DefaultHandler = lambda value: note(
        count_damage(value[:-1]) if value[:1] in '&%' and value[-1:] == ';'
        else 0)
    parser.EntityDeclHandler = declare_entity
    try:
        parser.Parse(encoded, not partial)
    except _EntityAnalysisLimitError:
        # Expat may still read the text we could not count.
        return True
    except expat.ExpatError:
        if unresolved_is_narrated or narrated[0] >= at_least:
            return True
        if xhtml_cut and not HTML_SKIP_OPEN_RE.search(marked):
            # Extraction tokenizes a malformed XHTML chapter without the cut
            # only when no skipped element may open; with one, its strict XML
            # pass refuses the page as malformed instead. Scanning that page
            # anyway let 3.10.11's tokenizer, which ends a ``title`` at
            # ``</style>``, refuse it there alone (#2707 review 4 L2).
            scan = _ExtractionDamageScan(())
            scan.feed(get_tolerant_xhtml_markup(marked))
            scan.close()
            if scan.narrated >= at_least:
                return True
        # The check above skipped load_epub's EpubHtml re-parse when a hidden
        # cut was expected; this page may not get one.
        return bool(hidden is not None and EPUB_AVAILABLE
                    and _is_decode_damage_narrated_by_load_epub(
                        marked, _utf8_markup(marked), at_least))
    if partial or narrated[0] >= at_least:
        # Below ``at_least`` a whole member's other readers still count.
        return narrated[0] >= at_least
    # XHTML extraction's own input when it cuts: the text its XML cut leaves
    # (``_omit_xml_ignored_subtrees``), with the prolog dropped when
    # extraction's DOCTYPE hint says so, and a body inside the head that it
    # may extract alone, which it decides from text the decision cannot see,
    # so that variant is scanned too (#2449).
    try:
        cuts = [get_xhtml_text_cut(marked)] if xhtml_cut else []
        if cuts and cuts[0].head_body_start is not None:
            cuts.append(get_xhtml_text_cut(marked, keep_subtree_at=cuts[0].head_body_start))
    except ValueError:
        return True  # extraction refuses what it cannot cut
    for kept in cuts:
        # Feed only, as extraction does: it never flushes a raw-text
        # element left open at the end.
        scan = _ExtractionDamageScan(())
        scan.feed(kept.visible)
        if scan.narrated >= at_least:
            return True
    # load_epub re-parses the projected XHTML, including escaped CDATA.
    return bool(hidden is not None and hidden.saw_visible_element
                and _is_decode_damage_narrated_by_load_epub(
                    hidden.visible, _utf8_markup(hidden.visible), at_least))


def _is_decode_damage_narrated_by_load_epub(markup, data, at_least=1):
    """Return whether ``load_epub`` narrates ``at_least`` marks in ``markup``.

    ``load_epub`` reads a chapter as the item ebooklib makes for it
    (:func:`_get_epub_item_text`), from the UTF-8 bytes :func:`_utf8_markup`
    makes. A generic item (``text/html``) hands those bytes to
    ``html.parser``. An ``EpubHtml`` chapter first re-parses its bytes, here
    ``data``, with lxml, whose HTML5 tokenizer ends a comment at ``<!-->``
    where ``html.parser`` and Expat read on, and rebuilds the body. The
    decision cannot see which item it is, so both count (#2449). ``data`` is
    ``None`` when ``load_epub`` would re-parse its hidden cut instead. Each
    item's marks are counted separately.
    """
    if _count_decode_marks(_extract_bs4_visible_text(
            _parse_html_soup(_utf8_markup(markup)))) >= at_least:
        return True
    if data is None:
        return False
    chapter = epub.EpubHtml(content=data)
    chapter.book = epub.EpubBook()
    content = _get_epub_item_content(chapter)
    if _DECODE_DAMAGE_MARK_UTF8 not in content and b'&#' not in content:
        # html.parser makes the mark only from itself or a numeric reference.
        return False
    return _count_decode_marks(_extract_bs4_visible_text(
        _parse_html_soup(content))) >= at_least


def _is_repeated_windows_punctuation(data, text):
    """Recognize ß before an ellipsis or dash and accented letters before NBSP + » (#2956).

    Only discount an entire mixed reading made of these coincidences.
    Require independent evidence of legacy letters in spoken words. A
    comment, stray punctuation or repeated genuine UTF-8 cannot suffice.
    """
    pairs = sum(1 for _ in re.finditer(
        rb'(?<=[A-Za-z])(?:\xdf[\x85\x96\x97]|[\xe0-\xec\xee-\xef]\xa0\xbb)(?![A-Za-z])', data))
    if pairs < 2 or pairs != sum(1 for _ in _UTF8_SEQUENCE_RE.finditer(text)):
        return False
    for match in _INVALID_UTF8_BYTE_RE.finditer(text):
        i = match.start()
        if (ord(match[0]) < 0xdcc0 or not chr(ord(match[0]) - 0xdc00).isalpha()
                or not re.search('[A-Za-z]', text[max(0, i - 1):i + 2])):
            return False
    return _is_marked_damage_narrated(
        _INVALID_UTF8_BYTE_RE.sub(_DECODE_DAMAGE_MARK, text),
        unresolved_is_narrated=False)


def _get_contradicted_declaration_refusal(data, resource=None, *, partial=False):
    """Return the refusal for a declaration that UTF-8 bytes contradict, or None.

    After complete Latin pages take the UTF-8 recovery, a remaining
    chapter that declares a legacy codec (``ISO-8859-1``, ``windows-1252``,
    ``Shift_JIS``, ``EUC-JP``) over bytes that are strict UTF-8 decodes without
    an error, so every reader would narrate the misreading (``CafÃ©``). Main's
    ``load_epub`` narrated the UTF-8 text while the other readers narrated the
    mojibake (#2707 review 2 L1). The chapter is refused in every reader
    instead when one reader narrates at least
    :func:`_get_utf8_contradiction_threshold` multi-byte UTF-8 sequences
    (:func:`_is_marked_damage_narrated`, with each sequence marked): 1 for a
    single-byte codec, 8 for a multi-byte one. Only narrated sequences count,
    so a heading repeated in the head ``<title>`` and an ``<h1>`` counts once
    (review 4 M1). Shorter CJK text, such as a GBK ``唯唯诺诺`` heading or an
    EUC-JP ``八`` page, is too often strict UTF-8 by chance, so it reads with
    its declared codec as on main (review 3 L2). UTF-8 confined to a title,
    an attribute or a comment reads as before, and so does UTF-8 in a page
    whose structure only the HTML readers resolve when they do not narrate
    it. One stray byte or a cut-off character at the end of the member does
    not hide the rest of the evidence (review 3 N2). For a single-byte
    declaration, also refuse mixed input when narrated UTF-8 sequences
    outnumber invalid bytes in the same reading. Ties keep the declaration. Do
    not apply that estimate to CJK codecs, where valid pairs are common.
    Repeated Windows-1252 word endings with independent legacy evidence
    keep their declared reading and receive an import warning.
    """
    name = _get_epub_legacy_encoding(data)
    if not name or data.isascii():
        return None
    threshold = _get_utf8_contradiction_threshold(name)
    mixed = False
    decoder = codecs.getincrementaldecoder('utf-8')
    try:
        text = decoder().decode(data, final=not partial)
    except UnicodeDecodeError as error:
        if error.end == len(data):
            text = data[:error.start].decode('utf-8')
        elif threshold == _UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE:
            # surrogateescape keeps one surrogate for each invalid byte.
            text = decoder('surrogateescape').decode(data, final=not partial)
            mixed = True
        else:
            return None
    if not _UTF8_SEQUENCE_RE.search(text):
        return None
    marked = _UTF8_SEQUENCE_RE.sub(_DECODE_DAMAGE_MARK, text)
    if mixed:
        marked = _INVALID_UTF8_BYTE_RE.sub(_INVALID_UTF8_BYTE_MARK, marked)
    # The HTML readers decide when Expat rejects a whole page. A
    # bounded slice is the streaming SVG probe's, whose XML parse refuses a
    # malformed document anyway, so its malformed structure stays narrated.
    if not _is_marked_damage_narrated(marked, partial=partial,
                                      unresolved_is_narrated=partial,
                                      at_least=threshold):
        return None
    if (mixed and not partial and name == 'cp1252'
            and _is_repeated_windows_punctuation(data, text)):
        return None
    # Name the label as written in the file (``windows-1252``), not Python's
    # codec name (``cp1252``), so the user can find it (#2707 review 5 N2).
    # The declaration is present here: a member without one reads as UTF-8.
    label = get_epub_declared_encoding(data)[0] or name
    return _get_encoding_contradiction(label, resource, mixed=mixed)


EPUB_HEADING_TAGS = frozenset(('h1', 'h2', 'h3', 'h4', 'h5', 'h6'))


# Each enclosing label reads the same descendants again. Bound those repeated
# reads without limiting the depth of ordinary navigation markup (#4162).
_NAVIGATION_LABEL_TAGS = EPUB_HEADING_TAGS | {'a', 'docTitle', 'docAuthor', 'text'}
_MAX_NAVIGATION_LABEL_NESTING = 8


def _decode_epub_markup_checked(raw, resource=None, *, partial=False,
                                errors='replace', package=False):
    """Return ``(text, declared_usable, bomless_utf16)`` or raise the refusal.

    The one member read: the structural refusals are decided on the bytes and
    the decoded U+0000 on the shared decode, so a caller that needs the
    decoded text (``load_epub`` narrates it through ebooklib and hands the
    same text to its hidden scan) does not sniff the same member twice
    (reviews 5 N3 and 6 LOW-1). A whole BOM-less UTF-16 member whose final
    code unit is incomplete raises the malformed-UTF-16 refusal; ``partial``
    marks the streaming SVG probe's bounded slice, the only caller that may
    end in the middle of a code unit (review 6 NIT-2). ``package`` marks a
    member no reader narrates: the container and package document, which hold
    metadata, the NCX at export, and the retained auxiliary XHTML (a
    navigation document, an image-only cover, a non-spine page). These
    bypass the narration refusal. Export first recovers contradicted UTF-8
    navigation labels with :func:`get_epub_navigation_export_bytes`.
    An unusable declaration propagates :func:`_decode_epub_markup_text`'s
    ``ValueError``.
    """
    data = bytes(raw)
    reading = _read_utf16_markup_for_decision(data)
    refusal = _get_epub_markup_structure_refusal(
        data, resource, reading=reading)
    if refusal is not None:
        raise refusal
    if not package and not partial:
        data = get_epub_utf8_recovery(data) or data
    refusal = (None if package else
               _get_contradicted_declaration_refusal(data, resource, partial=partial))
    if refusal is not None:
        raise refusal
    if errors == 'strict':
        _check_retained_epub_xml_declaration(data)
    text, declared_usable, bomless_utf16 = _decode_epub_markup_text(
        data, resource=resource, partial=partial, reading=reading, errors=errors)
    if '\x00' in text:
        control = _get_utf16_control_refusal(reading, resource)
        if control is not None:
            raise control
        raise _get_embedded_nul_refusal(resource)
    if declared_usable and not bomless_utf16 and '\ufffd' in text:
        # The tolerant decode replaced bytes its codec cannot decode, or the
        # document holds a literal U+FFFD. Only a replacement that reaches
        # narrated text is refused (#2449); one confined to text no reader
        # narrates (:func:`_has_narrated_decode_damage`) reads as before. A
        # bounded slice may end inside a character, so its tail is not decided
        # here.
        encoding = _decode_head_encoding(data)[0]
        try:
            codecs.getincrementaldecoder(encoding)().decode(
                data, final=not partial)
        except UnicodeDecodeError as error:
            if _has_narrated_decode_damage(data, encoding, text,
                                           partial=partial):
                refusal = (_get_utf16_decode_refusal(data, encoding, resource)
                           or _get_undecodable_refusal(encoding, resource, data))
                raise refusal from error
    if errors == 'strict':
        # Retained export and the nav readers' fallback: the XML parse after
        # this decode refuses every character outside XML 1.0's ``Char``
        # anyway, so name it and the member here instead of "Built EPUB XHTML
        # is malformed." (#2654, #2662). Extraction's tolerant decode is
        # unchanged.
        codepoint = next((ord(character) for character in text
                          if not _is_xml_character(character)), None)
        if codepoint is not None:
            raise _get_forbidden_character_refusal(codepoint, resource)
    return text, declared_usable, bomless_utf16


def get_epub_markup_refusal(raw, resource=None, *, partial=False, package=False):
    """Return the named refusal for EPUB markup this pipeline will not read.

    One decision for extraction, ``load_epub``, every Expat reader, the
    streaming SVG probe and the profiler (Rule 15), over the one member read
    of :func:`_decode_epub_markup_checked`. The member is decoded exactly as
    extraction will decode it, and a decoded U+0000 is the embedded-NUL
    refusal, never UTF-32: a UTF-16 BOM, a declared codec, a plain UTF-8
    member and a BOM-less UTF-16 member that does not open a UTF-16 document
    all reach the same check. A whole BOM-less UTF-16 member that only decodes
    after the slice tolerance trims its tail is the malformed-UTF-16 refusal;
    ``partial`` is True only for the streaming probe's bounded slice, which
    may legitimately end mid code unit (review 6 NIT-2). All four refusals are
    illegal XML, and none may reach narration (#2448, review 4 L2). Bytes a
    usable or absent declaration's codec cannot decode are refused by name too
    when a replacement would reach narrated text, instead of being narrated as
    U+FFFD (#2449). ``package`` is True for the container and the package
    document, and for NCX and retained XHTML during export
    (:func:`_decode_epub_markup_checked`).
    """
    try:
        _decode_epub_markup_checked(raw, resource, partial=partial, package=package)
    except EpubMarkupRefusal as refusal:
        return refusal
    except (LookupError, ValueError, UnicodeError):
        # An unusable declaration is extraction's separate #2368 refusal; the
        # shared decision names only what the decoded text decides.
        return None
    return None


def _read_epub_markup(raw: bytes, *, resource=None, errors='replace',
                      package=False) -> tuple[str, bool]:
    """Return ``(text, declared_usable)`` for an item's one encoding sniff.

    The structural refusals of :func:`get_epub_markup_refusal` are decided on
    the bytes first: EPUB 3.3 permits only UTF-8 and UTF-16, and UTF-32LE's
    BOM would otherwise be read as UTF-16, narrating NULs between every
    character (#2448). The shared decoding rule lives in
    :func:`_decode_epub_markup_text`; its final text is checked for U+0000, so
    a NUL is refused whatever the encoding path, including a BOM-less UTF-16
    member that does not open a UTF-16 document and is therefore read as UTF-8
    (review 4 L2).
    """
    text, declared_usable, _bomless_utf16 = _decode_epub_markup_checked(
        raw, resource, errors=errors, package=package)
    return text, declared_usable


def decode_epub_markup(raw, *, resource=None, errors='replace', package=False):
    """Decode an item's bytes for extraction, read-aloud and ``load_epub``.

    A ``str`` item is returned unchanged. Retained export requests
    ``errors='strict'`` to reject malformed declarations and undecodable bytes.
    Extraction and narrated chapters use the default ``errors='replace'``,
    but a replacement the decode made in narrated text is refused by name
    (#2449); one confined to text no reader narrates is returned, and a
    literal U+FFFD in the document is kept. When the declaration
    names an
    unusable codec the bytes are read as strict UTF-8 and the declaration is
    rewritten to match, so extraction never aborts on a broken declaration
    (#2368) and never narrates a fallback replacement character. EPUB 3.3
    requires XML resources to be UTF-8 or UTF-16, so UTF-8 is the
    spec-recommended recovery when the declaration cannot be used. Extraction
    and ``load_epub`` both remove hidden markup from that recovered text
    (#2514); malformed recovered markup still declines hidden handling exactly
    as before. ``package`` marks a member no reader narrates
    (:func:`_decode_epub_markup_checked`).
    """
    if isinstance(raw, str):
        return raw
    return _read_epub_markup(raw, resource=resource, errors=errors,
                             package=package)[0]


# The version info that opens an XML declaration, which an encoding
# declaration must follow.
_XML_DECL_VERSION_RE = re.compile(
    r'^(\s*<\?xml(?=\s)(?:\s+version\s*=\s*(?:"[^"]*"|\'[^\']*\'))?)', re.ASCII)


def _utf8_markup(visible: str) -> bytes:
    """Encode substituted markup as UTF-8 with a matching XML declaration.

    ``ebooklib`` rejects a ``str`` that carries an encoding declaration, so
    ``load_epub`` passes bytes; :func:`encode_epub_markup_as_utf8` owns that
    encoding so read-aloud's chapter parser shares the same declaration rule.

    The bytes always declare UTF-8. ebooklib hands a ``text/html`` item's
    bytes to ``html.parser`` unchanged, and BeautifulSoup reads a BOM, then an
    XML declaration's encoding, then a ``<meta>`` charset. The decode already
    consumed the BOM, so a chapter whose codec came only from its BOM would
    otherwise be read under its ``<meta>`` charset and narrated as mojibake
    (#2707 review 1 M1). A declaration without an encoding gets one after its
    version; a document without a declaration gets a whole one.
    """
    text = _normalize_xml_declaration_to_utf8(visible)
    end, _unterminated = _find_epub_xml_declaration_span(
        text[:EPUB_XML_DECL_MAX_BYTES])
    if end is None:
        text = '<?xml version="1.0" encoding="utf-8"?>' + text
    elif not _XML_DECL_ENCODING_RE.match(text):
        text = _XML_DECL_VERSION_RE.sub(r'\1 encoding="utf-8"', text, count=1)
    return encode_epub_markup_as_utf8(text)


def _xml_start_tag_end(data: bytes, start: int) -> tuple[int, bool]:
    """Return ``(index_after_gt, is_self_closing)`` for the XML tag at ``start``."""
    quote = 0
    index = start + 1
    limit = len(data)
    while index < limit:
        byte = data[index]
        if quote:
            if byte == quote:
                quote = 0
        elif byte in (34, 39):  # '"' or "'"
            quote = byte
        elif byte == 62:  # '>'
            return index + 1, index > start + 1 and data[index - 1] == 47  # '/'
        index += 1
    raise ValueError('invalid XML: start tag terminator unavailable')


class XmlSubtreeCut(NamedTuple):
    visible: str
    omitted: bool
    saw_hidden: bool
    hidden_text_removed: bool
    visible_text_remains: bool
    saw_visible_element: bool
    # With ``omit_xhtml_head``: byte offset of the first visible ``body``
    # start tag when it sits inside an omitted XHTML ``head``, else ``None``.
    head_body_start: int | None = None
    # With ``omit_xhtml_head``: line of the first non-whitespace text the head
    # rule dropped (see ``cut_xml_subtrees``), else ``None``.
    dropped_text_line: int | None = None


_NONSPOKEN_TAGS = frozenset({'script', 'style', 'template'})
_HTML_CDATA_KEPT = HTML_FOREIGN_ROOTS | HTML_SKIPPED_TAGS | HTML_RCDATA_TAGS
_FOREIGN_NAMESPACES = (_SVG_NS, 'http://www.w3.org/1998/Math/MathML')
# Read-aloud has a rule of its own for each of these names.
_HTML_RULED_NAMES = (HTML_FOREIGN_ROOTS | HTML_SKIPPED_TAGS
                     | {_RUBY_TAG, _RUBY_READING_TAG, _RUBY_FALLBACK_TAG})
# What an XML parser reads differently from a text/html one: a CDATA section,
# and such a name with a prefix. No two matches overlap.
HTML_PROJECTION_RE = re.compile(
    r'<!\[CDATA\[|<[^\s<>/:!?="\']+:(?:%s)[\s/>]' % '|'.join(sorted(_HTML_RULED_NAMES)), re.I)


_CDATA_TAIL_RAWTEXT_ELEMENTS = ('textarea', 'xmp', 'iframe', 'noembed', 'noframes')


def _get_extra_cdata_rawtext_elements(parser_cls=HTMLParser):
    """Return rawtext/RCDATA tags missing from ``parser_cls`` on older Python 3.10 releases (#4643)."""
    known = set(getattr(parser_cls, 'CDATA_CONTENT_ELEMENTS', ()))
    known.update(getattr(parser_cls, 'RCDATA_CONTENT_ELEMENTS', ()))
    return tuple(tag for tag in _CDATA_TAIL_RAWTEXT_ELEMENTS if tag not in known)


class _HtmlCdataTailProbe(Html5CommentMixin, HTMLParser):
    """Check that the exposed end of a CDATA section cannot hide later prose."""

    # AFTER-PY310: drop the raw-text fallback once all runtimes list rawtext elements (3.14).
    _extra_rawtext = _get_extra_cdata_rawtext_elements(HTMLParser)
    if _extra_rawtext:
        CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + _extra_rawtext

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.hazardous = False
        self.ruby_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in HTML_SKIPPED_TAGS or tag == 'plaintext':
            self.hazardous = True
        elif tag == _RUBY_TAG:
            self.ruby_depth += 1

    def handle_endtag(self, tag):
        if tag == _RUBY_TAG and self.ruby_depth:
            self.ruby_depth -= 1


def _is_hazardous_html_cdata_tail(tail: str) -> bool:
    """Probe exactly the bytes the extractor reads, including the closing ]]>."""
    if '<' not in tail:
        return False
    probe = _HtmlCdataTailProbe()
    # Like extraction, feed without close(). Flushing at this artificial
    # boundary could disguise a comment or attribute waiting for more input.
    probe.feed(tail + ']]>')
    return bool(
        probe.hazardous
        or probe.cdata_elem is not None
        or probe.ruby_depth
        or probe.rawdata
        or getattr(probe, '_pending', None)
    )


def cut_xml_subtrees(content, *, skip_tags=(), omit_hidden=True,
                     omit_processing_instructions=False, empty_cdata=False, plain_prefixes=False,
                     literal_entities=False, project_foreign=False,
                     doctype_hazard=None, on_element=None, omit_xhtml_head=False,
                     keep_subtree_at=None, relocate_element=None, limit_navigation_labels=False,
                     omit_excess_headings=False, html_cdata_comments=False):
    """Cut ignored and hidden subtrees out of a well-formed XML document.

    This is the one XML walk behind both callers (Rule 15): script
    extraction's ``_omit_xml_ignored_subtrees`` and ``load_epub``'s hidden
    scan (:func:`strip_hidden_xml`). It owns the ``xmlns`` stack, the
    self-closing start-tag detection and the subtree cut; each caller keeps
    only its own extra work::

    * ``project_foreign`` - prepare for EbookLib alignment. Keep leading body
      text and neutralize foreign names even on the hidden-only walk.
    * ``skip_tags`` - extraction applies :func:`is_xhtml_skipped_tag`.
      It reads CDATA as literal text.
    * ``literal_entities`` - keep internal entity references literal in
      the retained XML too. Predefined XML references keep their meaning.
    * ``omit_hidden`` - omit subtrees whose element matches
      :func:`is_hidden_xml_element`.
    * ``limit_navigation_labels`` - refuse excessive label nesting in the
      visible navigation document. Ordinary chapter markup has no such limit.
    * ``omit_excess_headings`` - if headings are optional, cut a heading that
      would exceed the navigation label limit before building the tree.
    * ``omit_processing_instructions`` - extraction drops non-spoken PIs.
    * ``empty_cdata`` - read CDATA as text/html does (#3299). It is text in a
      graphic or formula, and raw text in :data:`_HTML_CDATA_KEPT`'s other
      elements. Anywhere else it is a comment, so omit it.
    * ``html_cdata_comments`` - when projecting from XML to the tolerant HTML
      reader, a prose CDATA opener starts a bogus comment that ends at the
      first ``>``. Keep what the HTML reader sees after that comment.
    * ``plain_prefixes`` - text/html has no namespaces, so ``h:title`` is an
      unknown element there, and its text is prose. Rename it when its local
      name is one of :data:`_HTML_RULED_NAMES`. An SVG or MathML prefix stays:
      the published chapter is XML and shows that graphic.
    * ``doctype_hazard(name, system_id, public_id, has_internal_subset)`` -
      when it returns True, extraction discards the whole non-spoken prolog
      at the root element, because Expat does not report the DOCTYPE's
      lexical start and any of it could carry literal skip markup.
    * ``on_element(name, attrs, line, inside_ignored, in_hidden,
      hidden_start)`` - called for every element inside a hidden subtree and
      for the outermost hidden element itself. ``inside_ignored`` is True
      once a skipped or hidden subtree is open, ``in_hidden`` is True anywhere
      inside a hidden subtree, and ``hidden_start`` is True only for the
      outermost hidden element. Extraction uses this to record anchors and
      hidden-content diagnostics; nothing else does. A hidden subtree inside
      an omitted XHTML head is reported the same way, so hidden content keeps
      one report wherever it sits.
    * ``omit_xhtml_head`` - omit every ``head`` element in the XHTML
      namespace (resolved through the ``xmlns`` stack; the local name is
      exact, because XML names are case-sensitive), wherever it sits. This is
      read-aloud's metadata rule (``epub_readaloud._EXCLUDE_METADATA``), so
      extraction narrates exactly what read-aloud maps (#2561). A ``head`` in
      another namespace, or ``HEAD``, is an ordinary element.
      ``head_body_start`` then reports the first visible ``body`` start tag
      (outside skipped and hidden subtrees) when it lies inside an omitted
      head, for read-aloud's older-book fallback. ``dropped_text_line`` is
      the line of the first non-whitespace text this rule dropped: text in an
      omitted head outside its ``title``, ``script``, ``style`` and hidden
      subtrees, and with ``keep_subtree_at`` any such text outside the kept
      subtree. Hidden text keeps its own report.
    * ``keep_subtree_at`` - the byte offset of one element's start tag (a
      ``head_body_start``). Only that element's subtree is returned, with the
      other options applied inside it. Everything outside it is dropped the
      way an omitted head is.
    * ``relocate_element(name, attrs)`` - called for each visible element
      that an omitted head or ``keep_subtree_at`` drops (not one inside a
      skipped or hidden subtree). A returned string is kept in place of the
      dropped region: at a head's cut point, before the kept subtree, or
      after it. Extraction keeps TOC anchors this way, so a target inside a
      dropped head resolves where the head was, as it did before #2561.

    XML containment is the browser's rendering, so a hidden subtree is exactly
    its start tag through its matching end tag; the bytes outside it are kept
    verbatim. ``hidden_text_removed`` is True only when omission suppressed
    non-whitespace character data outside ``script``/``style`` (which
    extraction never narrated) and outside a head ``<title>`` (which no path
    narrates), so a hidden void element removes no text and a hidden root whose
    only child text is its head title removes none either.
    ``visible_text_remains`` is True when non-whitespace character data
    survives outside every ignored subtree, ``script``/``style`` and the
    document ``<head>``. ``load_epub`` uses it to decide "entirely hidden"
    from the substituted XML - including flow content outside ``<body>`` that
    ``ebooklib``'s body-only parse cannot see - rather than from that parse.
    ``saw_visible_element`` is True when at least one start tag survives
    outside every ignored subtree. ``load_epub`` uses the walker's own answer,
    not a text search of the substituted string (a prolog comment or PI can
    contain markup-like text), to decide whether there is anything left to
    parse.

    Expat runs with ``DefaultHandler`` (no entity expansion, no external
    fetch). Raises ``ValueError`` for malformed XML; the message names the
    pending ignored element when one is open. Raises ``UnicodeEncodeError`` for
    text that cannot be UTF-8 encoded.
    """
    check_epub_xml_dtd(content, attributes_only=True)
    data = content.encode('utf-8')
    skip_set = frozenset(skip_tags)
    parser = expat.ParserCreate(encoding='utf-8')
    # DefaultHandler inhibits entity expansion and reporting in character
    # content; attribute values still undergo Expat's standard normalization
    # inside its amplification bound. No external entity/DTD handler is
    # registered, so nothing is fetched.
    parser.DefaultHandler = lambda _data: None
    candidate = bytearray()
    view = memoryview(data)
    cursor = 0
    ignored_depth = 0
    ignored_self_closing = False
    in_hidden = False
    head_depth = 0
    head_title_depth = 0
    omitted = False
    saw_hidden = False
    hidden_text_removed = False
    visible_text_remains = False
    saw_visible_element = False
    current_ns = {}
    ns_undo_stack = [None]
    navigation_label_depths = []
    renamed_ends = {}
    labels = ForeignLabelSpacing()
    ruby = None
    ruby_offset = 0
    body_depth = 0
    html_cdata_depth = 0
    cdata_start = 0
    cdata_kept_tags = _HTML_CDATA_KEPT if empty_cdata else frozenset()
    if html_cdata_comments:
        cdata_kept_tags = HTML_RCDATA_TAGS
    body_lead = None
    non_spoken = set()
    seen_root = False
    xhtml_root = False
    doctype_hazard_found = False
    pending_ignored = None
    # The outermost ignored subtree is an omitted XHTML head, and the depth
    # of a skipped or hidden subtree nested inside it.
    ignored_head = False
    head_invisible_depth = 0
    head_hidden = False
    saw_body = False
    head_body_start = None
    keep_depth = 0
    keep_self_closing = False
    kept_output = None
    relocated = []
    dropped_text_line = None

    def relocate(name, attrs):
        if relocate_element is not None:
            markup = relocate_element(name, attrs)
            if markup:
                relocated.append(markup)

    def is_dropping_outside_keep():
        # With keep_subtree_at, everything before and after the kept subtree
        # is dropped like an omitted head.
        return keep_subtree_at is not None and not keep_depth

    def start_doctype(name, system_id, public_id, has_internal_subset):
        nonlocal doctype_hazard_found
        if doctype_hazard is not None and doctype_hazard(
                name, system_id, public_id, has_internal_subset):
            doctype_hazard_found = True

    def processing_instruction(_target, _data):
        nonlocal cursor, omitted
        if ignored_depth or not omit_processing_instructions:
            return
        start = parser.CurrentByteIndex
        if start < 0:
            raise ValueError(
                'invalid XML: processing instruction position unavailable')
        end = data.find(b'?>', start)
        if end < 0:
            raise ValueError(
                'invalid XML: processing instruction terminator unavailable')
        candidate.extend(view[cursor:start])
        cursor = end + 2
        omitted = True

    internal_entities = set()

    def declare_entity(name, parameter, value, *_):
        if not parameter and value is not None:
            internal_entities.add(name)

    def keep_reference(name, parameter):
        nonlocal cursor, omitted
        if not parameter and not ignored_depth and seen_root and name in internal_entities:
            start = parser.CurrentByteIndex
            # The literal reference itself survives as visible text.
            character_data(name)
            candidate.extend(view[cursor:start])
            candidate.extend(b'&amp;')
            cursor = start + 1
            omitted = True

    def start_cdata():
        nonlocal cursor, cdata_start
        cdata_start = parser.CurrentByteIndex + len(b'<![CDATA[')
        if skip_set and not ignored_depth:
            candidate.extend(view[cursor:parser.CurrentByteIndex])
            cursor = cdata_start
        elif not ignored_depth and not html_cdata_depth:
            # Keep the delimiters: joining the surrounding character data
            # could manufacture a forbidden literal "]]>" in valid XML.
            candidate.extend(view[cursor:cdata_start])
            parser.CharacterDataHandler = None

    def end_cdata():
        nonlocal cursor, omitted
        end = parser.CurrentByteIndex
        close = -1
        if html_cdata_comments and not html_cdata_depth:
            # A raw-text close in a script can expose a second skipped
            # element. A textarea instead keeps its entire literal text.
            close = data.find(b'>', cdata_start, end)
            if close != -1:
                tail = data[close + 1:end].decode('utf-8')
                if HTML_SKIP_OPEN_RE.search(tail):
                    raise ValueError('invalid XML: skipped markup in CDATA with an undefined entity')
                if not ignored_depth and _is_hazardous_html_cdata_tail(tail):
                    raise ValueError('invalid XML: unclosed HTML markup in CDATA with an undefined entity')
        if skip_set and not ignored_depth:
            after = end + len(b']]>')
            if not html_cdata_comments:
                candidate.extend(escape(data[cursor:end].decode('utf-8'), quote=False).encode('utf-8'))
            elif html_cdata_depth:
                literal = data[cdata_start - len(b'<![CDATA['):after].decode('utf-8')
                candidate.extend(escape(literal, quote=False).encode('utf-8'))
            elif close != -1:
                candidate.extend(view[close + 1:after])
            cursor = after
            omitted = True
        elif not ignored_depth and not html_cdata_depth:
            cursor = end
            parser.CharacterDataHandler = character_data
            omitted = True

    def start_element(name, attrs):
        nonlocal cursor, ignored_depth, ignored_self_closing, in_hidden
        nonlocal head_depth, head_title_depth, body_depth, html_cdata_depth
        nonlocal omitted, saw_hidden, seen_root, xhtml_root, pending_ignored
        nonlocal saw_visible_element, ignored_head, head_invisible_depth
        nonlocal saw_body, head_body_start, keep_depth, head_hidden
        nonlocal keep_self_closing, ruby, ruby_offset, body_lead
        start = parser.CurrentByteIndex
        if start < 0:
            raise ValueError('invalid XML: element position unavailable')
        undo = None
        for key, value in attrs.items():
            if key == 'xmlns':
                ns_prefix = ''
            elif key.startswith('xmlns:'):
                ns_prefix = key[6:]
            else:
                continue
            if undo is None:
                undo = []
            undo.append((ns_prefix, current_ns.get(ns_prefix, _NS_ABSENT)))
            current_ns[ns_prefix] = value
        ns_undo_stack.append(undo)
        prefix, _, exact_local = name.rpartition(':')
        namespace = current_ns.get(prefix, '')
        if not seen_root:
            seen_root = True
            xhtml_root = namespace == _XHTML_NS
            if doctype_hazard_found:
                # Omit the whole non-spoken prolog (declaration, DOCTYPE,
                # comments, PIs, whitespace): Expat does not report the
                # DOCTYPE's lexical start, and any of it could carry the
                # literal markup. Discard anything accumulated so far.
                candidate.clear()
                cursor = start
                omitted = True
        # XML names are case-sensitive. Fold only the names that every reader
        # skips in any case, never a head, a ruby or a block (#3298).
        local = exact_local.lower()
        if exact_local == 'head':
            head_depth += 1
        elif local == 'title' and head_depth:
            head_title_depth += 1
        if cdata_kept_tags and name.lower() in cdata_kept_tags:
            html_cdata_depth += 1
        if exact_local == 'body':
            body_depth += 1
        skipped_name = is_xhtml_skipped_tag(
            name, namespace, xhtml_root=xhtml_root, in_body=bool(body_depth))
        if local in _NONSPOKEN_TAGS and skipped_name:
            non_spoken.add(len(ns_undo_stack))
        # In alignment's foreign-projection pass, prefixed skipped names outside
        # <body> (e.g. <f:template> after </body> under an XHTML root) must be
        # cut here because BeautifulSoup's HTML_SKIPPED_TAGS only matches
        # unprefixed local names (#3952).
        is_skip = (
            local in skip_set and (skipped_name or local not in HTML_SKIPPED_TAGS)
            or project_foreign and not body_depth and bool(prefix) and skipped_name
        )
        if keep_depth:
            keep_depth += 1
        elif keep_subtree_at is not None and start == keep_subtree_at:
            # Only this subtree is kept: drop everything read before it, keep
            # what was relocated out of it, and walk the inside as if no
            # ancestor were ignored. After its end tag every element and text
            # is outside the kept subtree, so it is dropped the same way.
            ignored_depth = 0
            ignored_self_closing = in_hidden = ignored_head = head_hidden = False
            pending_ignored = None
            head_invisible_depth = 0
            candidate.clear()
            candidate.extend(''.join(relocated).encode('utf-8'))
            relocated.clear()
            omitted = True
            _, keep_self_closing = _xml_start_tag_end(data, start)
            cursor = start
            keep_depth = 1
        if ignored_depth:
            ignored_depth += 1
            if ignored_head:
                if head_invisible_depth:
                    head_invisible_depth += 1
                    if on_element is not None and head_hidden:
                        on_element(name, attrs, parser.CurrentLineNumber, True, True, False)
                elif is_skip:
                    head_invisible_depth = 1
                    head_hidden = False
                elif omit_hidden and is_hidden_xml_element(name, attrs, current_ns):
                    head_invisible_depth = 1
                    head_hidden = True
                    if on_element is not None:
                        on_element(name, attrs, parser.CurrentLineNumber, False, True, True)
                else:
                    if exact_local == 'body' and not saw_body:
                        saw_body = True
                        head_body_start = start
                    relocate(name, attrs)
            if on_element is not None and in_hidden:
                on_element(name, attrs, parser.CurrentLineNumber, True, True, False)
            return
        is_hidden = (omit_hidden and not is_skip
                     and is_hidden_xml_element(name, attrs, current_ns))
        is_head = (omit_xhtml_head and not (is_skip or is_hidden)
                   and exact_local == 'head'
                   and current_ns.get(prefix, '') == _XHTML_NS)
        if on_element is not None and is_hidden:
            on_element(name, attrs, parser.CurrentLineNumber, False, True, True)
        if (limit_navigation_labels and not (is_skip or is_hidden or is_head)
                and exact_local in _NAVIGATION_LABEL_TAGS):
            if len(navigation_label_depths) < _MAX_NAVIGATION_LABEL_NESTING:
                navigation_label_depths.append(len(ns_undo_stack))
            elif omit_excess_headings and exact_local in EPUB_HEADING_TAGS:
                is_skip = True
            else:
                raise ValueError('EPUB navigation nests its labels too deeply')
        if not (is_skip or is_hidden or is_head):
            if (skip_set or project_foreign) and xhtml_root and body_depth:
                if ruby is not None:
                    ruby.start_tag(exact_local)
                elif exact_local == _RUBY_TAG:
                    ruby = _get_ruby_collector()
                    # Remember the projected offset before any prefix
                    # rewrite or hidden cut changes the length of the tag.
                    candidate.extend(view[cursor:start])
                    cursor = start
                    ruby_offset = len(candidate)
                else:
                    labels.start_element(len(ns_undo_stack), namespace, exact_local)
            # HTMLParser has no namespace stack. Give XHTML blocks their
            # local names so adjacent prefixed paragraphs stay separate.
            replacement = None
            if ((skip_set or project_foreign) and xhtml_root and exact_local != local
                    and not skipped_name and not is_xhtml_break(name, namespace)):
                # HTMLParser would fold <RUBY> into a ruby element.
                replacement = b'aa2-foreign'
            elif prefix and namespace == _XHTML_NS and (skip_set or project_foreign):
                replacement = exact_local.encode('utf-8')
            elif ((skip_set or project_foreign) and xhtml_root
                  and local in HTML_SKIPPED_TAGS and not skipped_name):
                # A bare foreign script/style would switch HTMLParser to raw
                # text. Keep the attributes and give both tokenizers a neutral name.
                replacement = b'aa2-foreign'
            elif (plain_prefixes and prefix and local in _HTML_RULED_NAMES
                    and namespace and namespace not in _FOREIGN_NAMESPACES):
                # The HTML standard's way to write a colon in an XML name.
                replacement = name.replace(':', 'U00003A').encode('utf-8')
            if replacement is not None:
                if not _xml_start_tag_end(data, start)[1]:
                    renamed_ends[len(ns_undo_stack)] = replacement
                candidate.extend(view[cursor:start + 1])
                candidate.extend(replacement)
                cursor = start + 1 + len(name.encode('utf-8'))
                omitted = True
            body_lead = None
            if project_foreign and exact_local == 'body' and namespace in ('', _XHTML_NS):
                end, empty = _xml_start_tag_end(data, start)
                if not empty:
                    candidate.extend(view[cursor:end])
                    cursor = end
                    body_lead = len(candidate)
            saw_visible_element = True
            if exact_local == 'body':
                saw_body = True
            if is_dropping_outside_keep():
                relocate(name, attrs)
            return
        if is_head:
            relocate(name, attrs)
        candidate.extend(view[cursor:start])
        cursor = start
        omitted = True
        pending_ignored = name.lower()
        _, ignored_self_closing = _xml_start_tag_end(data, start)
        ignored_depth = 1
        ignored_head = is_head
        if is_hidden:
            in_hidden = True
            saw_hidden = True

    def end_element(name):
        nonlocal cursor, ignored_depth, ignored_self_closing, in_hidden
        nonlocal head_depth, head_title_depth, body_depth, html_cdata_depth
        nonlocal pending_ignored, ignored_head, head_invisible_depth, keep_depth
        nonlocal kept_output, ruby, omitted, body_lead
        exact_local = name.rpartition(':')[2]
        if ruby is not None and not ignored_depth:
            if ruby.end_tag(exact_local):
                space, _ = labels.consume_ruby(ruby)
                if space:
                    candidate[ruby_offset:ruby_offset] = b' '
                    omitted = True
                ruby = None
        else:
            labels.end_element(len(ns_undo_stack))
        if len(ns_undo_stack) in renamed_ends:
            end = parser.CurrentByteIndex
            candidate.extend(view[cursor:end + 2])
            candidate.extend(renamed_ends.pop(len(ns_undo_stack)))
            cursor = end + 2 + len(name.encode('utf-8'))
        if len(ns_undo_stack) in non_spoken:
            non_spoken.remove(len(ns_undo_stack))
        if cdata_kept_tags and name.lower() in cdata_kept_tags:
            html_cdata_depth -= 1
        if exact_local == 'body':
            body_depth -= 1
            body_lead = None
        if navigation_label_depths and navigation_label_depths[-1] == len(ns_undo_stack):
            navigation_label_depths.pop()
        if len(ns_undo_stack) > 1:
            undo = ns_undo_stack.pop()
            if undo is not None:
                for ns_prefix, previous in reversed(undo):
                    if previous is _NS_ABSENT:
                        current_ns.pop(ns_prefix, None)
                    else:
                        current_ns[ns_prefix] = previous
        if exact_local.lower() == 'title' and head_title_depth:
            head_title_depth -= 1
        elif exact_local == 'head' and head_depth:
            head_depth -= 1
        if head_invisible_depth:
            head_invisible_depth -= 1
        if keep_depth:
            keep_depth -= 1
            if not keep_depth:
                # The kept subtree's own end tag. The walk goes on so that
                # anything relocated after the subtree is still collected.
                end = parser.CurrentByteIndex
                if end < 0:
                    raise ValueError('invalid XML: kept element end unavailable')
                if not keep_self_closing:
                    close_end = data.find(b'>', end)
                    if close_end < 0:
                        raise ValueError('invalid XML: kept element end unavailable')
                    end = close_end + 1
                candidate.extend(view[cursor:end])
                kept_output = bytes(candidate)
                cursor = end
                return
        if ignored_depth == 0:
            return
        ignored_depth -= 1
        if ignored_depth:
            return
        was_self_closing = ignored_self_closing
        was_head = ignored_head
        ignored_self_closing = False
        in_hidden = False
        ignored_head = False
        pending_ignored = None
        end = parser.CurrentByteIndex
        if end < 0:
            raise ValueError('invalid XML: end element position unavailable')
        if not was_self_closing:
            # Paired start tag: consume its matching closing tag starting at
            # ``end``. A self-closing element has CurrentByteIndex just past
            # ``/>`` and must not consume a following parent end tag even when
            # the parent shares the tag name.
            close_end = data.find(b'>', end)
            if close_end < 0:
                raise ValueError('invalid XML: end tag terminator unavailable')
            end = close_end + 1
        cursor = end
        if was_head and relocated and not is_dropping_outside_keep():
            # The head's cut point: what was relocated out of it stays here.
            candidate.extend(''.join(relocated).encode('utf-8'))
            relocated.clear()

    def character_data(text):
        nonlocal hidden_text_removed, visible_text_remains, dropped_text_line, body_lead
        nonlocal cursor, omitted
        if not ignored_depth and ruby is not None:
            ruby.add(text)
        elif not ignored_depth and labels.consume_text(text):
            start = parser.CurrentByteIndex
            candidate.extend(view[cursor:start])
            candidate.extend(b' ')
            cursor = start
            omitted = True
        if not text.strip():
            return
        if body_lead is not None and not ignored_depth:
            # EbookLib copies body children and tails but discards body.text.
            # Give leading prose an inline predecessor in the alignment copy.
            candidate[body_lead:body_lead] = b'<span></span>'
            body_lead = None
            omitted = True
        dropped = False
        if ignored_depth:
            if in_hidden and not non_spoken and not head_title_depth:
                hidden_text_removed = True
            elif (ignored_head and not head_invisible_depth and not non_spoken
                  and not head_title_depth):
                dropped = True
        else:
            if not non_spoken and not head_depth:
                visible_text_remains = True
            dropped = is_dropping_outside_keep() and not non_spoken
        if dropped and dropped_text_line is None:
            dropped_text_line = parser.CurrentLineNumber

    parser.StartElementHandler = start_element
    parser.EndElementHandler = end_element
    parser.CharacterDataHandler = character_data
    if (literal_entities or skip_set) and '<!ENTITY' in content:
        parser.EntityDeclHandler = declare_entity
        parser.SkippedEntityHandler = keep_reference
    if empty_cdata or skip_set:
        parser.StartCdataSectionHandler = start_cdata
        parser.EndCdataSectionHandler = end_cdata
    parser.StartDoctypeDeclHandler = start_doctype
    parser.ProcessingInstructionHandler = processing_instruction
    try:
        try:
            parser.Parse(data, True)
        except expat.ExpatError as error:
            reason = expat.ErrorString(error.code) or 'parse error'
            location = (f'(line {parser.ErrorLineNumber}, '
                        f'column {parser.ErrorColumnNumber})')
            if pending_ignored is not None:
                raise ValueError(
                    f'invalid XML while <{pending_ignored}> element is '
                    f'open: {reason} {location}') from error
            raise ValueError(
                f'invalid XML: {reason} {location}') from error
    finally:
        # Break the parser->handler->closure->parser cycle so completed
        # chapter buffers release deterministically, success or failure.
        parser.StartElementHandler = None
        parser.EndElementHandler = None
        parser.CharacterDataHandler = None
        parser.StartDoctypeDeclHandler = None
        parser.StartCdataSectionHandler = None
        parser.EndCdataSectionHandler = None
        parser.EntityDeclHandler = None
        parser.SkippedEntityHandler = None
        parser.ProcessingInstructionHandler = None
        parser.DefaultHandler = None
    if keep_subtree_at is not None:
        if kept_output is None:
            raise ValueError('invalid XML: kept element not found')
        visible = (kept_output + ''.join(relocated).encode('utf-8')).decode('utf-8')
        return XmlSubtreeCut(visible, True, saw_hidden, hidden_text_removed,
                             visible_text_remains, saw_visible_element,
                             head_body_start, dropped_text_line)
    if not omitted:
        return XmlSubtreeCut(content, False, False, False,
                             visible_text_remains, saw_visible_element,
                             head_body_start, dropped_text_line)
    candidate.extend(view[cursor:])
    visible = candidate.decode('utf-8')
    return XmlSubtreeCut(visible, True, saw_hidden, hidden_text_removed,
                         visible_text_remains, saw_visible_element,
                         head_body_start, dropped_text_line)


def get_xhtml_text_cut(content, *, omit_hidden=True, omit_head=True,
                       keep_subtree_at=None, on_element=None, relocate_element=None,
                       project_foreign=False, html_cdata_comments=False):
    """Project a whole chapter or its head body for the HTML tokenizers."""
    return cut_xml_subtrees(content, skip_tags=HTML_SKIPPED_TAGS, project_foreign=project_foreign,
                            omit_processing_instructions=True,
                            doctype_hazard=is_extraction_doctype_hazard,
                            omit_hidden=omit_hidden, omit_xhtml_head=omit_head,
                            keep_subtree_at=keep_subtree_at, on_element=on_element,
                            relocate_element=relocate_element,
                            html_cdata_comments=html_cdata_comments)


def _ensure_head_body_decision(content, outside):
    # The standalone CLI needs app/ for the overlay reader and its lazy
    # speech imports. Keep that path only for the older layout decision.
    app_dir = str(Path(__file__).resolve().parent / 'app')
    original_path = sys.path if app_dir not in sys.path else None
    if original_path is not None:
        sys.path = [*original_path, app_dir]
    try:
        from epub_readaloud import get_head_body_chapter_decision
        return get_head_body_chapter_decision(
            content, get_fallback_text=lambda: _extract_bs4_visible_text(_parse_html_soup(outside)))
    finally:
        if original_path is not None:
            sys.path = original_path


def strip_hidden_xml(content):
    """Return the walker's :class:`XmlSubtreeCut` for ``content``, or ``None``.

    The cut carries the substituted document text and the hidden/skip answers
    (``saw_hidden``, ``hidden_text_removed``, ``visible_text_remains``,
    ``saw_visible_element``). Return ``None`` for an unusable declaration,
    an EPUB decode refusal (including bytes a usable codec cannot decode in
    narrated text, #2449), or an XML walk refusal. A usable codec may still
    insert U+FFFD in text no reader narrates, and those substitutions
    can appear in a successful cut. For a chapter with CDATA or a
    DOCTYPE, project XML text before the HTML parser reads it.
    """
    if not isinstance(content, str):
        try:
            content, declared_usable = _read_epub_markup(content)
        except EpubDtdRefusal:
            raise
        except (LookupError, ValueError, UnicodeError):
            # The declaration is unusable and the bytes are not UTF-8 either.
            # origin/main narrated such a document through ebooklib; hidden
            # handling must decline for the same byte-identical output.
            return None
        if not declared_usable:
            # The declaration names a codec that cannot decode the document.
            # Hidden handling must decline and let origin/main's ebooklib path
            # narrate unchanged.
            return None
    try:
        if _needs_xhtml_text_projection(content):
            # Project literal text before ebooklib's HTML tokenizer can
            # discard CDATA or expose part of the internal subset.
            cut = get_xhtml_text_cut(content, project_foreign=True)
            if cut.head_body_start is not None:
                # Decoration outside the head need not carry any spoken words.
                if _ensure_head_body_decision(content, cut.visible):
                    return get_xhtml_text_cut(content, keep_subtree_at=cut.head_body_start, project_foreign=True)
            return cut
        cut = cut_xml_subtrees(content, project_foreign=True, omit_xhtml_head=True)
        if cut.head_body_start is not None:
            if _ensure_head_body_decision(content, cut.visible):
                return cut_xml_subtrees(
                    content, project_foreign=True, omit_xhtml_head=True,
                    keep_subtree_at=cut.head_body_start,
                )
        return cut
    except EpubDtdRefusal:
        # Falling back to HTML would read the page that failed the safety check.
        raise
    except (UnicodeEncodeError, UnicodeDecodeError, ValueError, TypeError,
            LookupError):
        return None


# ── Source loaders ─────────────────────────────────────────────────────────────
EPUB_MAX_ARCHIVE_BYTES = 512 * 1024**2
EPUB_MAX_MEMBERS = 10_000
EPUB_MAX_EXPANDED_BYTES = 256 * 1024**2
EPUB_MAX_EXPANSION_RATIO = 1_000
