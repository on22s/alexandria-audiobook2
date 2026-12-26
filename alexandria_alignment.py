#!/usr/bin/env python3
"""
Alexandria alignment primitives — shared by alexandria_compare.py (post-hoc
review/correction) and alexandria_preparer_rocm_compatible.py (source-guided
chunk preparation).

This module owns:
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

import re
import codecs
import copy
import io
import difflib
import functools
import sys
import os
import posixpath
import zipfile
import unicodedata
import xml.parsers.expat as expat
import xml.etree.ElementTree as ET
from html import escape
from itertools import pairwise
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath, PureWindowsPath
from collections import Counter
from typing import BinaryIO, NamedTuple

# ── Optional EPUB support ─────────────────────────────────────────────────────
try:
    import ebooklib
    from ebooklib import epub
    from ebooklib.utils import parse_string
    from bs4 import BeautifulSoup, CData, NavigableString
    from bs4.element import RubyParenthesisString, RubyTextString
    from bs4.builder import HTMLParserTreeBuilder
    from bs4.builder._htmlparser import BeautifulSoupHTMLParser
    from lxml.etree import ParserError, XMLSyntaxError
    EPUB_AVAILABLE = True
except ImportError:
    EPUB_AVAILABLE = False


# ── Annotation patterns (added by the TTS LLM) ───────────────────────────────
_EMPHASIS = re.compile(r'\*([^*]+)\*')   # *word* → word
_PAUSES   = re.compile(r'\.{3,}')        # ... and ....

# Smart quotes → ASCII. EPUBs use U+2019 ('right single quotation mark') as
# the apostrophe in contractions like "I'm" / "you're". Without this mapping,
# the punctuation strip in normalize() treats those characters as separators
# and splits the word: "I'm" → "i m". That breaks word-level alignment between
# the chunk (ASR usually emits ASCII apostrophes) and the source.
_SMART_QUOTES = str.maketrans({
    '‘': "'", '’': "'", '‚': "'", '‛': "'",
    '“': '"', '”': '"', '„': '"', '‟': '"',
})

# Common honorifics: audiobook narrators read these aloud ("mister", "doctor")
# but EPUBs typically abbreviate them. Without expansion the chunk's spelled
# form fuzzy-matches the source's abbreviation at only ~0.5, which is below
# the 0.55 threshold the trim uses — so the trailing/leading word gets
# dropped (e.g. chunk "MISTER TLVAN'S" vs source "Mr. Talvan's").
# We expand whole tokens only so we don't break unrelated words containing
# the abbreviation as a substring (e.g. "mrsmith" stays "mrsmith"; "jr."
# becomes "junior"). `st.` is intentionally NOT here — too many "Street"s.
_HONORIFICS = {
    'mr':   'mister',
    'mrs':  'missus',
    'ms':   'miss',
    'dr':   'doctor',
    'jr':   'junior',
    'sr':   'senior',
}
# Match the abbreviation as a standalone token (optionally followed by a period),
# bounded so we don't catch mid-word substrings ("mrsmith" stays "mrsmith") or
# unusual no-space forms ("Mr.Smith" stays alone — likely an extract artifact).
_HONORIFIC_RE = re.compile(
    r'(?<![\w.])(' + '|'.join(_HONORIFICS) + r')\.?(?=\s|$|[^\w.])',
    re.IGNORECASE,
)
def _expand_honorifics(text: str) -> str:
    return _HONORIFIC_RE.sub(lambda m: _HONORIFICS[m.group(1).lower()], text)

def strip_annotations(text: str) -> str:
    """Remove TTS markers so we compare actual words, not punctuation noise.
    Pauses (...) are replaced with a space — some LLM outputs have no
    whitespace around them (FACTS...WERE...THEY), so empty substitution
    would mash the surrounding words together into one non-word."""
    text = _EMPHASIS.sub(r'\1', text)
    text = _PAUSES.sub(' ', text)
    return text

def get_annotation_word_tokens(text: str) -> list[str]:
    """Compare spoken words while permitting annotation punctuation and emphasis."""
    text = unicodedata.normalize('NFC', strip_annotations(text).translate(_SMART_QUOTES))
    return re.findall(r"\w+(?:'\w+)*", text.casefold())


def normalize(text: str) -> str:
    """Lowercase + strip punctuation + collapse whitespace for fuzzy matching."""
    text = strip_annotations(text)
    text = text.translate(_SMART_QUOTES)    # I'm → I'm so the apostrophe survives
    # '&' is universally read aloud as "and" in prose. Without this expansion
    # the next regex strips it to whitespace, so a source like "Carrigdon &
    # Rudge" loses the token entirely and the chunk's audible "and" has
    # nothing to align against.
    text = text.replace('&', ' and ')
    # Honorific abbreviations: Mr./Mrs./Ms./Dr./Jr./Sr. → spelled forms so
    # the chunk's "MISTER TLVAN'S" can align with source "Mr. Talvan's".
    text = _expand_honorifics(text)
    text = text.lower()
    text = re.sub(r"[^\w\s']", ' ', text)   # keep apostrophes for contractions
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def to_words(text: str) -> list:
    return [w for w in normalize(text).split() if w]

# Hyphenated compounds split into separate tokens so "twenty-minute" doesn't
# become a single un-alignable word. U+2500 (BOX DRAWINGS LIGHT HORIZONTAL)
# shows up in some EPUB→text conversions where an em-dash should be - treat
# it as a dash for split purposes too.
_COMPOUND_SPLIT = re.compile(r'[-‐‑‒–—―─━]')

def split_compounds(text: str) -> list:
    """Split text on dash-like characters, returning the resulting tokens
    (still raw - callers normalize() each one themselves before comparing)."""
    return _COMPOUND_SPLIT.sub(' ', text).split()


def get_source_word_lists(text: str) -> tuple:
    """Keep each normalized matching word paired with its source spelling."""
    try:
        from silent_word_characters import SILENT_WORD_CHARACTERS, remove_silent_word_characters
    except ModuleNotFoundError:
        from app.silent_word_characters import SILENT_WORD_CHARACTERS, remove_silent_word_characters
    display, matching = [], []
    for token in split_compounds(text):
        words = to_words(remove_silent_word_characters(token))
        if not words:
            continue
        if len(words) == 1:
            pieces = [token]
        else:
            # Removing emphasis can join letters across '*' boundaries. Keep
            # original offsets while finding the same lexical runs normalize uses.
            markers = {position for match in _EMPHASIS.finditer(token)
                       for position in (match.start(), match.end() - 1)}
            offsets = [i for i, char in enumerate(token)
                       if i not in markers and char not in SILENT_WORD_CHARACTERS]
            plain = ''.join(token[i] for i in offsets).translate(_SMART_QUOTES)
            spans = list(re.finditer(r"[\w']+|&", plain))
            if len(spans) != len(words):
                raise ValueError('Source token cannot be mapped to normalized words')
            boundaries = [0] + [offsets[span.start()] for span in spans[1:]] + [len(token)]
            pieces = [token[start:end] for start, end in pairwise(boundaries)]
        display.extend(pieces)
        matching.extend(words)
    return display, matching


# ── HTML hidden attribute predicate (shared across all EPUB/XHTML paths) ──────
_XHTML_NS = 'http://www.w3.org/1999/xhtml'


def is_aria_hidden(attrs, *, html_names=False) -> bool:
    """ARIA applies to spoken labels and prose in every vocabulary."""
    items = attrs.items() if hasattr(attrs, 'items') else attrs or ()
    return any((name.lower() if html_names else name) == 'aria-hidden'
               and (value or '').strip().lower() == 'true'
               for name, value in items)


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


# HTML5 reads these elements and their contents as SVG or MathML. HTML content
# resumes inside an integration point.
HTML_FOREIGN_ROOTS = frozenset({'svg', 'math'})
_HTML_INTEGRATION_POINTS = frozenset({
    'foreignobject', 'desc', 'title', 'annotation-xml', 'mi', 'mo', 'mn', 'ms', 'mtext'})


def is_html_foreign_element(name, parent, *, parent_is_foreign):
    """Return whether a text/html parser reads this element as SVG or MathML.

    Both names are lowercase. HTML has no namespaces, so the ancestors decide.
    """
    return name in HTML_FOREIGN_ROOTS or (
        parent_is_foreign and parent not in _HTML_INTEGRATION_POINTS)


def is_html_hidden(tag, attrs, *, foreign=False) -> bool:
    """Return whether a text/html chapter hides this element and its contents (#3304).

    ``tag`` is lowercase, and HTML folds attribute names too. As in XHTML, any
    value of ``hidden`` hides, ``until-found`` included. SVG and MathML elements
    have no such attribute. HTML5 moves everything a page shows out of a
    ``head``, so ``hidden`` there hides nothing.
    """
    return is_aria_hidden(attrs, html_names=True) or (
        not foreign and tag != 'head' and any(name.lower() == 'hidden' for name in dict(attrs)))


_XHTML_MEDIA_TYPE = 'application/xhtml+xml'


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


# Python codecs that transform text or bytes instead of naming a character set.
# An XML declaration can never legitimately select one (#2368): ``unicode_escape``
# and ``raw_unicode_escape`` decode 8-bit document bytes to plausible mojibake
# without raising, and ``idna``/``punycode`` are text transforms, not charsets.
_PYTHON_ONLY_CODECS = frozenset({
    'unicode-escape', 'raw-unicode-escape', 'idna', 'punycode', 'undefined',
})
_UTF16_32_CODECS = frozenset({
    'utf-16', 'utf-16-le', 'utf-16-be',
    'utf-32', 'utf-32-le', 'utf-32-be',
})

# WHATWG Encoding labels for the Japanese codecs that Python does not know.
# Browsers and libxml2 read them, so a chapter declaring one was refused or
# narrated as U+FFFD mojibake (#2707 review 1). ``windows-31j`` is the IANA
# name of cp932. The Shift_JIS labels resolve to ``shift_jis``, which
# :func:`_decode_head_encoding` reads as cp932 when the bytes need it.
_WHATWG_JAPANESE_CODEC_LABELS = {
    'windows_31j': 'cp932',
    'x_sjis': 'shift_jis',
    'x_euc_jp': 'euc_jp',
    'cseucpkdfmtjapanese': 'euc_jp',
}

# What every cp932 read of EPUB markup decodes with, whatever the label
# (``cp932``, ``MS932``, ``windows-31j``, or a Shift_JIS label promoted by
# :func:`_is_cp932_only`). Python's cp932 maps the user-defined pairs 0xF040 to
# 0xF9FC to private-use U+E000 to U+E757, and the single bytes 0xA0 and 0xFD to
# 0xFF to private-use U+F8F0 to U+F8F3. A private-use character is unspeakable
# (``speech_policy`` drops category ``Co``), so a gaiji in a name would vanish
# from the audio without a word (#2707 review 2 M1). This codec reads those
# bytes as decode damage instead, which every reader refuses when it reaches
# narrated text, as main refused them under ``shift_jis``. Byte 0x80, which
# cp932 reads as the C1 control U+0080, is damage too. No other Japanese codec
# Python ships yields any of these characters.
_CP932_TEXT_CODEC = 'alexandria_cp932_text'
_CP932_DAMAGE_RE = re.compile('[\x80\ue000-\uf8ff\U000f0000-\U0010ffff]')


def _decode_cp932_text(data, errors='strict', final=True):
    """Decode ``data`` as cp932, with :data:`_CP932_DAMAGE_RE` output as errors.

    Return ``(text, consumed)``. ``errors`` handles both cp932's own decode
    errors and every byte sequence that would decode to a refused character,
    so the tolerant reader replaces it and the damage scan marks it like any
    other undecodable byte. Bytes left at the end of a non-final call are
    not consumed.
    """
    data = bytes(data)
    decoder = codecs.getincrementaldecoder('cp932')(errors)
    text = decoder.decode(data, final)
    if _CP932_DAMAGE_RE.search(text) is None:
        return text, len(data) - len(decoder.getstate()[0])
    # Walk cp932's own units: a single byte at or below 0x80, 0xA0-0xDF and
    # 0xFD-0xFF; otherwise a lead byte with its trail when the pair maps, or
    # a one-byte error when it does not, as CPython's decoder steps.
    handler = codecs.lookup_error(errors)
    parts, start, pos, size = [], 0, 0, len(data)
    while pos < size:
        byte = data[pos]
        if byte <= 0x80 or 0xA0 <= byte <= 0xDF or byte >= 0xFD:
            width = 1
        elif pos + 1 >= size:
            break  # an incomplete trailing pair: the tail decode below decides
        else:
            try:
                data[pos:pos + 2].decode('cp932')
            except UnicodeDecodeError:
                pos += 1  # cp932's own error: the segment decode reports it
                continue
            width = 2
        unit = data[pos:pos + width]
        if _CP932_DAMAGE_RE.search(unit.decode('cp932')) is None:
            pos += width
            continue
        parts.append(data[start:pos].decode('cp932', errors))
        replacement, pos = handler(UnicodeDecodeError(
            'cp932', data, pos, pos + width, 'private-use or C1 character'))
        if pos < 0:
            pos += size
        parts.append(replacement)
        start = pos
    decoder = codecs.getincrementaldecoder('cp932')(errors)
    parts.append(decoder.decode(data[start:], final))
    return ''.join(parts), size - len(decoder.getstate()[0])


class _Cp932TextIncrementalDecoder(codecs.BufferedIncrementalDecoder):
    @staticmethod
    def _buffer_decode(data, errors, final):
        return _decode_cp932_text(data, errors, final)


def _get_cp932_text_codec():
    cp932 = codecs.lookup('cp932')
    return codecs.CodecInfo(
        name='cp932', encode=cp932.encode,
        decode=lambda data, errors='strict': _decode_cp932_text(data, errors),
        incrementalencoder=cp932.incrementalencoder,
        incrementaldecoder=_Cp932TextIncrementalDecoder,
        streamwriter=cp932.streamwriter)


def _find_alexandria_codec(name):
    """Return the codec for a WHATWG Japanese label Python lacks, or None.

    Registered as a codec search function, so ``codecs.lookup`` and every
    declaration check here share one answer (Rule 15). Expat never decodes
    with these codecs: it refuses every multi-byte codec, and
    ``parse_epub_xhtml_chapter`` retries that refusal through the shared
    decode. It also answers :data:`_CP932_TEXT_CODEC`.
    """
    if name == _CP932_TEXT_CODEC:
        return _get_cp932_text_codec()
    target = _WHATWG_JAPANESE_CODEC_LABELS.get(name.replace('-', '_'))
    return codecs.lookup(target) if target else None


def _ensure_codec_search_registered():
    """Register :func:`_find_alexandria_codec` unless a load already did.

    The search functions live for the process, so a second load of this
    module (under another name) must not add a second one.
    """
    try:
        codecs.lookup(_CP932_TEXT_CODEC)
    except LookupError:
        codecs.register(_find_alexandria_codec)


_ensure_codec_search_registered()

# XML allows any amount of whitespace (or any other character) inside the
# declaration, and Expat reads the whole declaration before it acts on
# ``encoding=``. Reading only the first 256/512 bytes made the shared codec
# decision disagree with Expat: ``encoding="idna"`` after ~230 bytes of padding
# was invisible here and Expat handed it to Python, which raised a raw
# ``UnicodeError`` (#2368/#2370/#2375). The declaration is therefore read up to
# its closing ``?>``, with a generous byte cap so a hostile member cannot make
# the classifier scan the whole file. A declaration still unterminated at the
# cap is malformed; both consumers treat that as the documented refusal.
EPUB_XML_DECL_MAX_BYTES = 64 * 1024


def is_unusable_epub_codec(name):
    """Return whether ``name`` is a declaration this pipeline cannot use.

    One decision for markup decoding and for Expat (Rule 15):
    :func:`_decode_head_encoding` asks it about a chapter's declaration and
    ``epub_package.parse_epub_xml`` asks it about the same declaration before
    parsing a nav, NCX, OPF or container document. True for a name that is not
    a codec, for the binary transforms (``base64``, ``uu``, ``zlib``, ...), and
    for the Python-only text transforms (``unicode_escape``,
    ``raw_unicode_escape``, ``idna``, ``punycode``, ``undefined``): the last
    three are the declarations Expat hands to Python and that then raise a raw
    ``UnicodeError`` instead of an Expat refusal (#2368, #2370, #2375).
    """
    try:
        codec = codecs.lookup(name)
    except (LookupError, ValueError, TypeError):
        return True
    # ``_is_text_encoding`` is the flag CPython's own TextIOWrapper consults;
    # the binary transforms (uu, base64, hex, zlib, ...) are not charsets.
    return (not getattr(codec, '_is_text_encoding', True)
            or codec.name in _PYTHON_ONLY_CODECS)


def _find_epub_xml_declaration_span(prolog):
    """Return ``(end, unterminated)`` for a leading XML declaration.

    ``end`` is the index just past the declaration's closing ``?>`` in
    ``prolog``, or None when the document does not start with one.
    ``unterminated`` is True when a declaration starts but its ``?>`` is not
    inside ``prolog``; callers pass a prolog already bounded by
    :data:`EPUB_XML_DECL_MAX_BYTES`.

    Only ``<?xml`` followed by whitespace is the declaration: a processing
    instruction whose target merely begins with the same letters
    (``<?xml-stylesheet ...?>``) is not one, even when it carries an
    ``encoding`` pseudo-attribute (review 3 N3). One extent serves both
    consumers (Rule 15) - the codec decision and the strict fallback's
    declaration strip must agree on where the declaration ends.
    """
    start = re.match(r'\s*<\?xml(?=\s)', prolog)
    if start is None:
        return None, False
    end = prolog.find('?>', start.end())
    if end < 0:
        return None, True
    return end + 2, False


def _read_epub_xml_declaration(raw):
    """Read the bounded declaration and the encoding signaled by its bytes."""
    transport = None
    if raw.startswith(codecs.BOM_UTF8):
        transport = 'utf-8'
        head = raw[3:3 + EPUB_XML_DECL_MAX_BYTES].decode('latin-1')
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        transport = 'utf-16-le' if raw.startswith(codecs.BOM_UTF16_LE) else 'utf-16-be'
        head = raw[:EPUB_XML_DECL_MAX_BYTES].decode('utf-16', errors='replace')
    elif raw.startswith(b'<\x00'):
        transport = 'utf-16-le'
        head = raw[:EPUB_XML_DECL_MAX_BYTES].decode(transport, errors='replace')
    elif raw.startswith(b'\x00<'):
        transport = 'utf-16-be'
        head = raw[:EPUB_XML_DECL_MAX_BYTES].decode(transport, errors='replace')
    else:
        head = raw[:EPUB_XML_DECL_MAX_BYTES].decode('latin-1')
    end, unterminated = _find_epub_xml_declaration_span(head)
    return (head[:end] if end is not None else None), unterminated, transport


def get_epub_declared_encoding(raw):
    """Return ``(name, present, unterminated)`` for an XML declaration's encoding.

    ``present`` is True when the document carries an encoding declaration.
    ``name`` is then the declared encoding, or None for a non-ASCII name.
    ``unterminated`` means the closing ``?>`` was not found within
    :data:`EPUB_XML_DECL_MAX_BYTES`. The bounded reader honours a BOM or
    UTF-16 byte signature and includes padding before the encoding attribute.
    """
    if not isinstance(raw, (bytes, bytearray)):
        return None, False, False
    declaration, unterminated, _transport = _read_epub_xml_declaration(bytes(raw))
    if unterminated:
        # A declaration that needs more than the cap is malformed. Do not fall
        # through to Expat: it would read the unbounded declaration and hand an
        # unclassifiable codec to Python.
        return None, True, True
    if declaration is None:
        return None, False, False
    match = re.search(r'\bencoding\s*=\s*[\'"]([^\'"]+)[\'"]', declaration)
    if match is None:
        return None, False, False
    name = match.group(1)
    if not name.isascii():
        # A non-ASCII name is not a valid EncName; Expat reports it as malformed
        # XML, which every reader already handles. It is still a declaration.
        return None, True, False
    return name, True, False


def _check_retained_epub_xml_declaration(raw):
    """Check the original declaration before normalizing its encoding."""
    # Decoding consumes the first BOM. Refuse a second one before the
    # normalizer can remove it and expose an unchecked declaration.
    if raw.startswith((codecs.BOM_UTF8 * 2, codecs.BOM_UTF16_LE * 2,
                       codecs.BOM_UTF16_BE * 2)):
        raise ValueError('Duplicate XML byte order mark')
    declaration, unterminated, transport = _read_epub_xml_declaration(raw)
    if unterminated:
        raise ValueError('XML declaration does not end within the read limit')
    if declaration is None:
        return
    # A forced parser encoding checks the grammar even for legacy codecs
    # Expat cannot stream. Independently check the parsed name against the
    # original bytes, since the forced encoding suppresses that check.
    names = []
    parser = expat.ParserCreate('utf-8')
    parser.XmlDeclHandler = lambda _version, name, _standalone: names.append(name)
    try:
        parser.Parse(declaration + '<root/>', True)
    except expat.ExpatError as error:
        raise ValueError('Malformed XML declaration') from error
    name, = names
    if name is None or is_unusable_epub_codec(name):
        return
    codec = codecs.lookup(name).name
    if transport is None:
        compatible = codec not in _UTF16_32_CODECS
    elif transport == 'utf-8':
        # A UTF-8 BOM wins even over a conflicting declaration. Its
        # grammar and the actual UTF-8 bytes still have to be valid.
        return
    else:
        compatible = codec in ('utf-16', transport)
    if not compatible:
        raise ValueError('XML declaration conflicts with the original byte encoding')


def _declared_multibyte_encoding_fits(raw: bytes, encoding: str) -> bool:
    """Return whether a declared UTF-16/UTF-32 codec legitimately reads ``raw``.

    A BOM or a real UTF-16 byte signature is detected before the declaration is
    read, so the declaration only decides for a document *without* its matching
    BOM. A valid BOM-less UTF-16 document still begins with markup; a wrong
    declaration over 8-bit bytes decodes to CJK mojibake (``utf-16``) or
    replacement characters (``utf-32``). Treating that as unusable sends the
    bytes to the strict UTF-8 fallback instead of narrating the wrong text
    (Rule 21).
    """
    try:
        decoded = raw.decode(encoding, errors='replace')
    except (LookupError, ValueError, UnicodeError):
        return False
    return '\ufffd' not in decoded and decoded.lstrip().startswith('<')


def get_epub_xml_parser_encoding(raw):
    """Override Expat's declaration only for a UTF-8 byte order mark."""
    return 'utf-8' if raw.startswith(codecs.BOM_UTF8) else None


def _decode_head_encoding(raw: bytes) -> tuple[str, bool]:
    """Return ``(codec, declared_usable)`` for an EPUB markup item.

    ``declared_usable`` is False when the XML declaration names something that
    is not an ASCII codec name this build can look up: a non-ASCII name, a name
    containing NUL, or no such codec. It is also False for a Python-only
    transform codec, and for a UTF-16/UTF-32 declaration that does not fit the
    bytes (see :func:`_declared_multibyte_encoding_fits`). The returned
    codec is then the fallback, UTF-8 with BOM handling. A codec that passes this
    classification can still refuse the document's bytes; that is decided on
    the real bytes in :func:`_read_epub_markup`.
    """
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return 'utf-16', True
    if raw.startswith(b'<\0'):
        return 'utf-16-le', True
    if raw.startswith(b'\0<'):
        return 'utf-16-be', True
    if get_epub_xml_parser_encoding(raw):
        return 'utf-8-sig', True
    encoding, declared, unterminated = get_epub_declared_encoding(raw)
    if not declared:
        return 'utf-8-sig', True
    # A NUL name, an unknown or binary-transform name (base64, hex), a
    # Python-only transform, and a declaration too long to read to its closing
    # ``?>`` are all the same unusable declaration
    # (:func:`is_unusable_epub_codec`, shared with ``parse_epub_xml``).
    if unterminated or encoding is None or is_unusable_epub_codec(encoding):
        return 'utf-8-sig', False
    codec = codecs.lookup(encoding)
    if (codec.name in _UTF16_32_CODECS
            and not _declared_multibyte_encoding_fits(raw, encoding)):
        return 'utf-8-sig', False
    if codec.name == 'cp932' or (codec.name == 'shift_jis' and _is_cp932_only(raw)):
        return _CP932_TEXT_CODEC, True
    return encoding, True


def is_epub_declaration_usable(raw):
    """Return whether the shared decode honours a member's declaration.

    False means the declaration names something this pipeline cannot use, so
    the decode reads the member as strict UTF-8 instead (#2368). A member
    without a declaration is read by its BOM or as UTF-8, which is usable.
    """
    return _decode_head_encoding(bytes(raw))[1]


def _is_cp932_only(raw):
    """Return whether ``raw`` is cp932 that Python's ``shift_jis`` refuses.

    Browsers and libxml2 read every Shift_JIS label as Windows-31J (cp932),
    whose NEC and IBM extensions (``①``, ``髙``) are common in Japanese
    EPUBs. Python's ``shift_jis`` refuses them, so such a chapter was refused
    as damage (#2707 review 1). Bytes that ``shift_jis`` reads keep it, so its
    mappings (``\x81\x60`` is U+301C) do not change. A bounded slice may
    end inside a character, so neither decode is final.

    The cp932 read is :data:`_CP932_TEXT_CODEC`, so bytes that only decode to
    a private-use or C1 character keep ``shift_jis``, and its refusal, as on
    main.
    """
    for codec in ('shift_jis', _CP932_TEXT_CODEC):
        try:
            codecs.getincrementaldecoder(codec)().decode(raw, final=False)
        except UnicodeDecodeError:
            continue
        return codec == _CP932_TEXT_CODEC
    return False


class EpubMarkupRefusal(ValueError):
    """Markup this pipeline refuses to read or narrate.

    Shared by every EPUB reader (Rule 15) so a UTF-32 member is named the same
    way by extraction, ``load_epub`` and the Expat readers (#2448), and so a
    document that starts with U+0000, or a BOM-first UTF-16 document that
    contains one, is named for what it is rather than for UTF-32.
    """


_UTF32_SIGNATURES = (
    codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE,
    b'\x00\x00\xff\xfe', b'\xfe\xff\x00\x00',
)

# A BOM-less UTF-32 document opens with four-byte code units whose most
# significant byte is zero. Two complete units (8 bytes) are enough and at most
# four are inspected: the zero bytes alone are ambiguous with UTF-16, which puts
# them in the same positions for whitespace-heavy text. The shared UTF-16
# reading removes that ambiguity.
_UTF32_STRIDE_UNITS = 4

# A slice handed to the guard can end in the middle of a UTF-16 code unit or of
# a surrogate pair. Three bytes is the most that can be cut: one byte of a code
# unit, one code unit of a surrogate pair, or both.
_UTF16_PARTIAL_TRAILING_BYTES = 3

# The only C0 controls that can appear in UTF-16 text that is not UTF-32 noise:
# tab, LF, form feed (HTML whitespace) and CR.
_UTF16_TEXT_C0_CHARACTERS = frozenset((0x09, 0x0A, 0x0C, 0x0D))

# "The caller did not pass this reading", distinct from a computed ``None``
# ("the bytes have no UTF-16 reading"). One member read is shared through the
# decision so a large BOM-less UTF-16 member is decoded once (review 7 NIT-E).
_UNSET = object()


def _is_utf16_text_character(character):
    """Return whether ``character`` is compatible with UTF-16 text.

    A ``True`` answer also means the character does not indicate a UTF-32
    reading of the bytes: UTF-32 decoded as UTF-16 yields U+0000 for every BMP
    code point and a U+0001..U+0010 control for every supplementary one, so
    those are the characters that separate UTF-16 text from UTF-32 noise.
    U+0000 is never legal XML. Of the other C0 controls, only tab, LF, form
    feed and CR are tolerated: form feed (U+000C) is HTML whitespace and
    ``text/html`` members with it were narrated by ``origin/main``; the rest,
    including U+000B, keep the refusal that removes the NUL-interleaved
    misreading (#2448). A leading form feed is still refused as UTF-32, because
    the document-opening check strips only XML ``S`` before ``<``; tolerating
    it there would reintroduce NUL narration (review 4 N3). An unpaired
    surrogate, which only a ``surrogatepass`` reading holds, is never text
    (#2654).
    """
    codepoint = ord(character)
    if codepoint == 0x00:
        return False
    if codepoint < 0x20 and codepoint not in _UTF16_TEXT_C0_CHARACTERS:
        return False
    return not 0xD800 <= codepoint <= 0xDFFF


def _get_forbidden_codepoint(text):
    """Return the first character :func:`_is_utf16_text_character` rejects."""
    return next((ord(character) for character in text
                 if not _is_utf16_text_character(character)), None)


def _decode_utf16_text(raw, encoding, errors='strict'):
    """Decode ``raw`` as UTF-16 text, tolerating a partial trailing unit.

    The streaming SVG probe hands the markup decision a fixed-size slice, so
    the slice's last code unit can be cut in half, or a surrogate pair can be
    cut after its first unit. Such a tail is not part of the decision: drop up
    to :data:`_UTF16_PARTIAL_TRAILING_BYTES` trailing bytes and decode again.
    Return ``(text, trimmed_bytes)``, or ``None`` when the bytes are not
    UTF-16 text in ``encoding``. The whole-member caller
    (:func:`_decode_bomless_utf16_markup_text`) refuses a non-zero
    ``trimmed_bytes`` (review 6 NIT-2); only the streaming slice may use it.
    ``errors='surrogatepass'`` keeps a lone surrogate as its code point.
    """
    for trim in range(_UTF16_PARTIAL_TRAILING_BYTES + 1):
        candidate = raw[:len(raw) - trim] if trim else raw
        if len(candidate) % 2:
            continue
        try:
            return candidate.decode(encoding, errors), trim
        except UnicodeDecodeError:
            continue
    return None


def _read_utf16_markup(raw):
    """Return the UTF-16 reading of ``raw`` that opens a document, or ``None``.

    Markup opens with optional XML whitespace (and an optional BOM), then
    ``<``. UTF-16 places one NUL in every pair of ASCII characters, which is
    exactly the zero-byte stride UTF-32 detection looks for, so one reading
    serves both decisions (review 7 NIT-E): the caller decodes the member once
    and reuses the text instead of decoding it again for the evidence check and
    again for the decode.

    The result is ``(encoding, text, trimmed_bytes, forbidden_codepoint)``;
    ``text`` has a leading BOM removed, ``forbidden_codepoint`` is the first
    character :func:`_is_utf16_text_character` rejects (``None`` when the text
    is compatible), and only one byte order can open a document, so the first
    match is the whole answer. A member with a lone surrogate before its end
    is still read, keeping the surrogate, so it is named for that surrogate
    rather than for the U+0000 of a UTF-8 misreading or for UTF-32 (#2654,
    #2655); a strict reading, tail trim included, always wins.
    """
    for encoding in ('utf-16-le', 'utf-16-be'):
        decoded = (_decode_utf16_text(raw, encoding)
                   or _decode_utf16_text(raw, encoding, 'surrogatepass'))
        if decoded is None:
            continue
        text, trimmed = decoded
        if text.startswith('\ufeff'):
            text = text[1:]
        if not text.lstrip(' \t\r\n').startswith('<'):
            continue
        return encoding, text, trimmed, _get_forbidden_codepoint(text)
    return None


def _decode_bomless_utf16_markup_text(raw, *, resource=None, partial=False,
                                      reading=_UNSET):
    """Return the text of a BOM-less, undeclared UTF-16 member, or ``None``.

    One decision for both the shared decode and ``load_epub``'s narration
    (Rule 15): XML 1.0 reads a BOM-less entity as UTF-8, so only bytes that
    :func:`_read_utf16_markup` accepts as UTF-16 markup take this
    branch, and no legal UTF-8 document can (see
    :func:`_decode_epub_markup_text`). A BOM, a ``<\\0``/``\\0<`` signature or
    a declaration Expat can read is handled by :func:`_decode_head_encoding`
    exactly as before, so this helper only serves the shape whose NULs would
    otherwise be refused (review 5 B1).

    ``reading`` is the shared member read
    (:func:`_read_utf16_markup`) when the caller already has it, so the member
    is decoded once for the whole decision (review 7 NIT-E); ``_UNSET`` computes
    it here. ``partial`` is True only for a bounded stream slice, whose final
    code unit may be cut (the streaming SVG probe). A whole member that needed
    the tolerant tail trim (an odd length, or a trailing lone surrogate) is
    malformed UTF-16, so it raises :func:`_get_truncated_utf16_refusal`
    instead of being silently trimmed (review 6 NIT-2).
    """
    data = bytes(raw)
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE,
                        b'\xef\xbb\xbf', b'<\x00', b'\x00<')):
        return None
    if b'\x00' not in data[:4] or get_epub_declared_encoding(data)[1]:
        return None
    if reading is _UNSET:
        reading = _read_utf16_markup(data)
    if reading is None:
        return None
    _encoding, text, trimmed, forbidden = reading
    if forbidden is not None:
        return None
    if trimmed and not partial:
        raise _get_truncated_utf16_refusal(resource)
    return text


def _has_utf32_code_unit_stride(raw):
    """Return whether ``raw`` opens with UTF-32 code units in one byte order."""
    if len(raw) < 2 * 4:
        return False
    units = min(len(raw) // 4, _UTF32_STRIDE_UNITS)
    for little_endian in (True, False):
        for index in range(units):
            unit = raw[index * 4:(index + 1) * 4]
            if little_endian:
                high_byte = unit[3]
                codepoint = unit[0] | unit[1] << 8 | unit[2] << 16
            else:
                high_byte = unit[0]
                codepoint = unit[1] << 16 | unit[2] << 8 | unit[3]
            if high_byte or codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
                break
        else:
            return True
    return False


def _is_utf32_markup(raw, *, reading):
    """Return whether ``raw`` is UTF-32 markup, which EPUB 3.3 does not allow.

    The four signatures are the four byte orders of a UTF-32 BOM (``FF FE 00
    00``, ``00 00 FE FF``, ``00 00 FF FE`` and ``FE FF 00 00``). A BOM-first
    document is then decided by its BOM: ``FF FE`` not followed by ``00 00`` is
    UTF-16LE, and ``FE FF`` is UTF-16BE unless the four bytes are the ``FE FF 00
    00`` UTF-32 BOM refused above. That matters for a sliced buffer (the
    streaming SVG probe), whose odd length would otherwise defeat the UTF-16
    exclusion below.

    A BOM-less UTF-32 document instead opens with consecutive four-byte code
    units whose most significant byte is zero; the first unit may begin with
    any character (``<``, whitespace or a non-ASCII letter), which the older
    three-NUL rule missed (#2448). XML 1.0 appendix F's unusual-octet-order
    detection prefixes are not entries here; a document that opens with one is
    still refused by the leading-U+0000 decision or this code-unit stride. The
    patterns are checked before UTF-16 because UTF-32LE's BOM (``FF FE 00 00``)
    begins with UTF-16LE's, and the caller's shared UTF-16 reading
    (:func:`_read_utf16_markup`) excludes the UTF-16 text whose zero bytes look
    the same.

    ``reading`` is the caller's shared member read
    (:func:`_read_utf16_markup`), so the ambiguity check does not decode the
    member a second time (review 7 NIT-E). ``_UNSET`` means the caller had no
    UTF-16 reading, so there is no UTF-16 evidence and the stride decides.

    A reading with a forbidden character is called UTF-32 only if that
    character lies in the bytes the stride read
    (:func:`_has_utf32_noise_in_stride`). A BOM-less member whose reading is
    text there is UTF-16 with a forbidden character of its own, which the
    caller names (#2655). It is refused either way. A ``<\\0``/``\\0<``
    signature member is decoded by its signature, so for it this answer
    decides whether it is read at all; it keeps the rule that any forbidden
    character means UTF-32, and only the refusal's name follows the stride
    (#2662).
    """
    data = bytes(raw)
    if data[:4] in _UTF32_SIGNATURES:
        return True
    if data[:2] in (b'\xff\xfe', b'\xfe\xff'):
        # A UTF-16 BOM. Both UTF-32 BOM orders with these prefixes were
        # refused above, so no byte-order guess is needed here.
        return False
    if not _has_utf32_code_unit_stride(data):
        return False
    # _UNSET is no UTF-16 evidence, so the stride alone decides (review 9 NIT-4).
    if reading is None or reading is _UNSET:
        return True
    if reading[3] is None or data.startswith((b'<\x00', b'\x00<')):
        return reading[3] is not None
    return _has_utf32_noise_in_stride(reading)


def _has_utf32_noise_in_stride(reading):
    """Return whether a UTF-16 reading's forbidden character lies in the stride.

    Real UTF-32 markup read as UTF-16 shows U+0000 at index 1 (its first
    character is ``<``, whitespace or a BOM), or has no UTF-16 reading at all.
    The name is still decided over the eight characters the stride read: a
    forbidden character at index 2-7 is the UTF-16 page's own, not UTF-32
    evidence, but it keeps the UTF-32 name, which only affects the message
    (#2655 pins that window; #2662). Past the stride the character is named
    for itself.
    """
    return _get_forbidden_codepoint(
        reading[1][:2 * _UTF32_STRIDE_UNITS]) is not None


def _get_utf32_refusal(resource=None):
    """Return the named refusal for a UTF-32 EPUB markup resource."""
    message = 'EPUB resource is UTF-32 encoded, which EPUB 3.3 does not allow'
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_leading_nul_refusal(resource=None):
    """Return the named refusal for markup whose first character is U+0000."""
    message = ('EPUB resource is not well-formed: it starts with U+0000, which '
               'XML 1.0 does not allow')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_embedded_nul_refusal(resource=None):
    """Return the named refusal for markup that contains U+0000.

    U+0000 is never a legal XML (or HTML) character, so a decoded U+0000 is
    refused as malformed instead of being narrated, whatever the encoding path
    that produced it: a UTF-16 BOM, a BOM-less UTF-16 member that does not
    open a UTF-16 document (read as UTF-8), a UTF-8 member or a declared codec
    (#2448, review 3 L1, review 4 L2).
    """
    message = ('EPUB resource is not well-formed: it contains U+0000, which '
               'XML 1.0 does not allow')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_truncated_utf16_refusal(resource=None):
    """Name an odd byte count or an unpaired final UTF-16 surrogate.

    :func:`_decode_utf16_text` tolerates a partial trailing code unit because
    the streaming SVG probe hands the decision a fixed-size slice. A whole
    member that only decodes after that trim (an odd length, or a trailing
    lone surrogate) is genuinely malformed, not sliced, so it is named instead
    of silently losing its last byte (review 6 NIT-2). ``origin/main``
    narrated NULs from such a chapter at extraction and refused the read-along
    as malformed, so no clean reading is lost. The strict retained-export
    decode gives a BOM-first or signature-first member the same name
    (:func:`_get_utf16_decode_refusal`, #2471).
    """
    message = ('EPUB resource is malformed UTF-16 (odd length or unpaired '
               'surrogate at the end)')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_unpaired_surrogate_refusal(resource=None):
    """Return the named refusal for UTF-16 markup with an unpaired surrogate.

    A lone surrogate before the end of a UTF-16 member is not truncation and
    is no character at all, so it is named for itself, not for the U+0000 of
    a UTF-8 misreading or for UTF-32 (#2654, #2655).
    """
    message = ('EPUB resource is not well-formed: it contains an unpaired '
               'UTF-16 surrogate, which XML 1.0 does not allow')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_utf16_decode_refusal(raw, encoding, resource=None):
    """Name why a whole member's strict UTF-16 decode failed, or ``None``.

    The strict retained-export decode of a member read as UTF-16 by its BOM or
    ``<\\0``/``\\0<`` signature fails on an odd final byte or a trailing lone
    surrogate. The BOM-less branch refuses both shapes as malformed
    UTF-16, so this gets the same name instead of being
    copied raw and refused later for the NULs of a UTF-8 reading (#2471). Any
    other strict UTF-16 failure is a lone surrogate before the end, so it is
    the unpaired-surrogate refusal (#2654). ``None`` for a codec that is not
    UTF-16. The tolerant decode used by extraction is unchanged.
    """
    if codecs.lookup(encoding).name not in ('utf-16', 'utf-16-le', 'utf-16-be'):
        return None
    decoded = _decode_utf16_text(raw, encoding)
    if decoded is not None and decoded[1] > 0:
        return _get_truncated_utf16_refusal(resource)
    return _get_unpaired_surrogate_refusal(resource)


def _get_control_character_refusal(codepoint, resource=None):
    """Return the named refusal for markup containing a character XML forbids.

    Serves every decode that names a forbidden code point: a BOM-less UTF-16
    member whose own text holds U+000B (or another C0 control besides U+0000),
    which would otherwise be named for the NULs of its UTF-8 misreading
    (review 7 NIT-D), and every strict decode (UTF-8, UTF-16, Shift_JIS,
    UTF-7, ...), where it also names U+000C, U+FFFE and U+FFFF (#2662).
    U+0000 and an unpaired surrogate keep their own names; callers reach this
    through :func:`_get_forbidden_character_refusal`.
    """
    message = (f'EPUB resource is not well-formed: it contains '
               f'U+{codepoint:04X}, which XML 1.0 does not allow')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _get_forbidden_character_refusal(codepoint, resource=None):
    """Name one forbidden code point: U+0000, a lone surrogate, or another."""
    if codepoint == 0x00:
        return _get_embedded_nul_refusal(resource)
    if 0xD800 <= codepoint <= 0xDFFF:
        return _get_unpaired_surrogate_refusal(resource)
    return _get_control_character_refusal(codepoint, resource)


# An HTML ``<meta>`` charset in the window the HTML prescan reads.
_META_CHARSET_RE = re.compile(
    rb'<meta\s[^>]*?charset\s*=\s*["\']?\s*([A-Za-z0-9._:-]+)', re.IGNORECASE)


def _get_undecodable_refusal(encoding, resource=None, data=b''):
    """Return the named refusal for bytes the member's codec cannot decode.

    A usable or absent declaration is honoured, so a member whose bytes do
    not decode under it would be read with U+FFFD in place of every bad byte.
    When one reaches narrated text (:func:`_has_narrated_decode_damage`,
    #2449) the member is refused instead, like the strict UTF-8
    fallback for an unusable declaration (#2368). The message names the codec
    and the member, never the text. A member with neither a BOM nor an XML
    declaration is read as UTF-8, because XML ignores an HTML ``<meta>``
    charset; the message names that charset too (#2707).
    """
    name = codecs.lookup(encoding).name
    hint = ''
    if name == 'utf-8-sig':
        name = 'utf-8'
        meta = (None if data.startswith(codecs.BOM_UTF8)
                else _META_CHARSET_RE.search(data[:1024]))
        charset = meta[1].decode('ascii') if meta else None
        try:
            if charset and codecs.lookup(charset).name == 'utf-8':
                charset = None
        except LookupError:
            pass
        if charset:
            hint = (f' (its <meta> charset {charset!r} applies only to HTML:'
                    ' name it in an XML declaration)')
    if name == 'cp932':
        # The cp932 text codec also refuses a unit Python's cp932 reads as a
        # private-use character or U+0080 (#2707 review 3 N3).
        hint = (' or reads as a private-use or control character no reader'
                ' can narrate')
    message = (f'EPUB resource is not valid {name}: it contains bytes {name} '
               f'cannot decode{hint}')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _is_xml_character(character):
    """Return whether ``character`` matches XML 1.0's ``Char`` production."""
    codepoint = ord(character)
    return (codepoint in (0x09, 0x0A, 0x0D) or 0x20 <= codepoint <= 0xD7FF
            or 0xE000 <= codepoint <= 0xFFFD or codepoint >= 0x10000)


# Stands in for each replacement a tolerant decode makes, so the decision can
# tell it from a literal U+FFFD and see where it sits (#2449). U+FDD0 is a
# noncharacter; a member that holds it literally is decided as narrated.
_DECODE_DAMAGE_MARK = '\ufdd0'
_INVALID_UTF8_BYTE_MARK = '\ufdd1'
_DECODE_DAMAGE_MARK_UTF8 = _DECODE_DAMAGE_MARK.encode('utf-8')
_DECODE_DAMAGE_ERRORS = 'alexandria-epub-decode-damage'
# A character reference to the mark, which every reader turns into the mark.
# Without its ``;`` it is not XML, and the Expat walk refuses the page anyway.
_DECODE_DAMAGE_MARK_REFERENCE_RE = re.compile(r'&#(?:x0*fdd[01]|0*6497[67]);',
                                              re.IGNORECASE)
_ENTITY_REF_RE = re.compile(r'&([^\s&#;]+);')
_MAX_ENTITY_DEPTH = 64
_MAX_ENTITY_WORK = 10_000
_NS_ABSENT = object()


class _EntityAnalysisLimitError(Exception):
    """Raised when DTD entity damage analysis exceeds depth or work bounds."""


def _strip_entity_unspoken(value):
    """Strip XML comments and PIs from an entity value in linear time, keeping CDATA.

    Comments and processing instructions in an entity's replacement text are
    unspoken markup when the entity is referenced; text inside a CDATA section
    stays narrated. Tracks missing terminators per delimiter so repeated
    unclosed openers never rescan the tail quadratically (#4162).
    """
    pos = value.find('<')
    if pos < 0:
        return value
    parts = []
    cursor = 0
    has_cdata_end = has_comment_end = has_pi_end = True
    while pos >= 0:
        if value.startswith('<![CDATA[', pos):
            if has_cdata_end:
                end = value.find(']]>', pos + 9)
                if end >= 0:
                    pos = value.find('<', end + 3)
                    continue
                has_cdata_end = False
            pos = value.find('<', pos + 9)
        elif value.startswith('<!--', pos):
            if has_comment_end:
                end = value.find('-->', pos + 4)
                if end >= 0:
                    parts.append(value[cursor:pos])
                    cursor = end + 3
                    pos = value.find('<', cursor)
                    continue
                has_comment_end = False
            pos = value.find('<', pos + 4)
        elif value.startswith('<?', pos):
            if has_pi_end:
                end = value.find('?>', pos + 2)
                if end >= 0:
                    parts.append(value[cursor:pos])
                    cursor = end + 2
                    pos = value.find('<', cursor)
                    continue
                has_pi_end = False
            pos = value.find('<', pos + 2)
        else:
            pos = value.find('<', pos + 1)
    if not parts:
        return value
    parts.append(value[cursor:])
    return ''.join(parts)


def _mark_decode_damage(error):
    if not isinstance(error, UnicodeDecodeError):
        raise error
    return _DECODE_DAMAGE_MARK, error.end


codecs.register_error(_DECODE_DAMAGE_ERRORS, _mark_decode_damage)


# What the HTML readers skip with everything inside it: extraction's
# ``_HTMLTextExtractor.SKIP_TAGS`` and ``load_epub``'s
# :func:`_extract_bs4_visible_text`. The tags extraction's ``text/html`` mode
# adds to the tokenizer's raw-text elements (``_HTMLTextExtractor.RCDATA_TAGS``,
# ``html_rcdata=True``). The extractor in the router imports both from here,
# so the decision and the readers share one copy (#2449, Rule 15).
HTML_SKIPPED_TAGS = frozenset({'script', 'style', 'title', 'template'})
HTML_RCDATA_TAGS = frozenset({'title', 'textarea'})
# XHTML extraction's cut hint and DOCTYPE hint, which the router imports
# (#2711, Rule 15): an internal subset, or an identifier that could open a
# skipped element, makes its cut drop the whole prolog.
HTML_SKIP_OPEN_RE = re.compile(
    r'<(?:' + '|'.join(sorted(HTML_SKIPPED_TAGS)) + r')(?=[\t\n\r\f />]|$)',
    re.IGNORECASE | re.ASCII)


def is_extraction_doctype_hazard(name, system_id, public_id,
                                 has_internal_subset):
    return has_internal_subset or any(
        HTML_SKIP_OPEN_RE.search(value or '')
        for value in (name, system_id, public_id))


# XHTML extraction's ``head`` hint, which the router imports too (#2561).
XHTML_HEAD_OPEN_RE = re.compile(r'<(?:[^\s<>/:!?="\']+:)?head(?=[\t\n\r />])')


_PREFIXED_TAG = re.compile(r'<[^\s<>/:!?="\']+:')


def is_xhtml_skipped_tag(name, namespace='', *, xhtml_root=True, in_body=False,
                         skip_set=HTML_SKIPPED_TAGS):
    """Foreign vocabularies can use script, style and title as body prose.

    Keep XHTML and unqualified HTML names silent. Outside an XHTML root,
    preserve import's historical treatment of foreign prefixed prose.
    """
    local = name.rpartition(':')[2].lower()
    if local not in skip_set:
        return False
    if xhtml_root:
        return not in_body or namespace in ('', _XHTML_NS)
    return ':' not in name or namespace in ('', _XHTML_NS, 'http://www.w3.org/2000/svg')


def is_xhtml_break(name, namespace):
    """Every XHTML reader folds the case of this one element (#3104)."""
    return name.rpartition(':')[2].lower() == 'br' and namespace in ('', _XHTML_NS)


# A start tag whose name is not plain lowercase ASCII. No two matches overlap.
_CASED_TAG = re.compile(r'<[a-z0-9:._-]*[A-Z\x80-\U0010ffff]')


def _needs_xhtml_text_projection(text):
    return '<!DOCTYPE' in text or '<![CDATA[' in text


def needs_xhtml_projection(text):
    """Only a well-formed chapter can use the extra XML rules (#2660)."""
    # A second default namespace can introduce unprefixed foreign children.
    # The HTML tokenizers would fold the case of an XML name (#3298).
    return (_needs_xhtml_text_projection(text) or bool(_PREFIXED_TAG.search(text))
            or text.count('xmlns') > 1 or bool(_CASED_TAG.search(text)))


def is_foreign_namespace(namespace):
    return namespace not in ('', _XHTML_NS)


def is_foreign_label_boundary(parent_namespace, child_namespace):
    """Only a foreign child of a foreign parent separates labels.

    The label text itself can be XHTML, as in SVG foreignObject or MathML mtext.
    """
    return is_foreign_namespace(parent_namespace) and is_foreign_namespace(child_namespace)


_EPUB_INVISIBLE = str.maketrans('', '', '\u200b\u200c\u200d\ufeff')


def get_epub_word_text(text):
    """Apply the EPUB importer's zero-width policy without moving saved break hints."""
    return text.translate(_EPUB_INVISIBLE)


def _get_ruby_collector():
    # The standalone alignment CLI starts with only the root on sys.path.
    try:
        from ruby_text import RubyCollector
    except ModuleNotFoundError:
        from app.ruby_text import RubyCollector
    return RubyCollector()


_SVG_NS = 'http://www.w3.org/2000/svg'


def get_foreign_tag_name(name, *, html):
    """Match HTMLParser's lowercased names on the case-preserving export tree."""
    return name.lower() if html else name


class ForeignLabelSpacing:
    """Delay a label boundary until the next text run in this graphic.

    Track foreign elements by depth so embedded XHTML can supply label
    text without its inline tags becoming label boundaries themselves.
    """

    def __init__(self, *, html=False):
        self._html = html
        self._foreign = {}
        self._outer = []
        self._has_text = False
        self._pending = False
        self._inline = set()
        self._after_label = False

    def start_element(self, depth, namespace, name):
        name = get_foreign_tag_name(name, html=self._html)
        if self._html:
            # HTML enters SVG at the element even without an xmlns attribute.
            if name == 'svg' or self._foreign.get(depth - 1) == _SVG_NS:
                namespace = _SVG_NS
            else:
                namespace = ''
        if is_foreign_namespace(namespace):
            self._foreign[depth] = namespace
            if is_foreign_label_boundary(self._foreign.get(depth - 1, ''), namespace):
                if namespace == _SVG_NS and name in ('tspan', 'textPath', 'textpath', 'a'):
                    self._inline.add(depth)
                else:
                    self._pending = self._pending or bool(self._has_text)
            else:
                # A graphic inside XHTML starts its own labels. Its first
                # run can still supply the next label of the outer graphic.
                label = name in HTML_SKIPPED_TAGS or name in ('svg', 'math')
                self._outer.append((self._has_text, self._pending, label))
                if label and self._after_label:
                    self._pending = True
                self._has_text = None

    def end_element(self, depth):
        if depth in self._foreign:
            namespace = self._foreign.pop(depth)
            if depth in self._inline:
                self._inline.remove(depth)
                return
            if is_foreign_label_boundary(self._foreign.get(depth - 1, ''), namespace):
                self._pending = self._pending or bool(self._has_text)
            else:
                outer_text, outer_pending, label = self._outer.pop()
                if label and self._has_text:
                    self._after_label = True
                # Only an empty root restores both flags. After a run,
                # keep its last character but discard any inner gap.
                if self._has_text is None or not self._foreign:
                    self._has_text, self._pending = outer_text, outer_pending
                else:
                    self._pending = False

    def consume_ruby(self, collector):
        """Consume one spoken run, even when a reading replaces the base."""
        spoken = collector.get_spoken_text()
        return self.consume_text(spoken), spoken

    def consume_text(self, text):
        """Return whether this visible run needs a leading soft space."""
        if text:
            self._after_label = False
        if not self._foreign or not text:
            return False
        space = self._pending and not text[0].isspace()
        self._has_text = not text[-1].isspace()
        self._pending = False
        return space


def get_tolerant_xhtml_markup(text):
    """Keep malformed chapter text after a complete internal subset (#3036).

    HTMLParser ends a DOCTYPE at the first ">", even in a declaration.
    Trust only Expat's end offset. A broken prolog gets no guessed cut.
    """
    if '<!DOCTYPE' not in text:
        return text
    try:
        data = text.encode('utf-8')
    except UnicodeEncodeError:
        return text
    parser = expat.ParserCreate(encoding='utf-8')
    parser.DefaultHandler = lambda _data: None
    end = None

    def start_doctype(_name, _system, _public, subset):
        if subset:
            parser.EndDoctypeDeclHandler = end_doctype

    def end_doctype():
        nonlocal end
        end = parser.CurrentByteIndex + 1

    parser.StartDoctypeDeclHandler = start_doctype
    try:
        parser.Parse(data, True)
    except expat.ExpatError:
        if end is not None:
            return data[end:].decode('utf-8')
    finally:
        parser.StartDoctypeDeclHandler = parser.EndDoctypeDeclHandler = None
    return text


def _is_xhtml_extraction_cut(text):
    """Return whether XHTML extraction cuts a well-formed chapter first.

    The damage scan must feed its tokenizer the same XML projection
    as the importer, including headless chapters with internal subsets.
    """
    return bool(HTML_SKIP_OPEN_RE.search(text) or 'hidden' in text
                or XHTML_HEAD_OPEN_RE.search(text) or needs_xhtml_projection(text))
# ``ruby_text``'s tag names, which both extraction and read-aloud use (pinned
# by the same test). A reading that holds a decode mark is not kana, so
# ``ruby_text`` never narrates it, and ``rp`` text is never narrated.
_RUBY_TAG, _RUBY_READING_TAG, _RUBY_FALLBACK_TAG = 'ruby', 'rt', 'rp'


# HTML5's comment ends, which html.parser follows in CPython 3.10.20 and
# 3.10.22 but not in 3.10.11 (#2707 review 1). A comment ends at the first
# ``-->`` or ``--!>`` after its opening ``<!--``; failing that, ``<!-->`` and
# ``<!--->`` are empty comments.
_HTML5_COMMENT_END_RE = re.compile(r'--!?>')
_HTML5_COMMENT_ABRUPT_END_RE = re.compile(r'-?>')
_HTML_HEADING_END_RE = re.compile(r'</h[1-6]\s*>', re.IGNORECASE)
# An entity that the end of the file cuts. lxml reads it differently (#3759).
_HTML_CUT_ENTITY_RE = re.compile(r'&[^\s;<&]{0,33}\Z')


class Html5CommentMixin:
    """Make an ``HTMLParser`` end comments as HTML5 does on any 3.10 release.

    The tokenizer that the readers share changed inside the 3.10 series.
    3.10.11 (the Windows runner) ends a comment at ``--`` + whitespace + ``>``
    and not at ``--!>``, narrates ``<!-->`` when no ``-->`` follows, and at
    ``close()`` narrates a comment left open at the end of the document.
    3.10.20 and 3.10.22 end it at ``--!>`` and drop an open one. So
    ``<!-- a --!> b -->`` narrated ``b -->`` on Linux and nothing on Windows.
    Extraction, the #2449 decision and ``load_epub``'s
    BeautifulSoup parse put this before ``HTMLParser`` so every interpreter
    reads the newer rule (Rule 15). A parser that never calls ``close()`` (text
    extraction) still leaves an open comment unread at the end.
    """

    _html5_at_end = False

    def parse_comment(self, i, report=True):
        rawdata = self.rawdata
        match = (_HTML5_COMMENT_END_RE.search(rawdata, i + 4)
                 or _HTML5_COMMENT_ABRUPT_END_RE.match(rawdata, i + 4))
        if match:
            end, after = match.start(), match.end()
        elif self._html5_at_end:
            end = after = len(rawdata)
            for suffix in ('--!', '--', '-'):
                if rawdata.endswith(suffix, i + 4):
                    end -= len(suffix)
                    break
        else:
            return -1
        if report:
            self.handle_comment(rawdata[i + 4:end])
        return after

    def close(self):
        self._html5_at_end = True
        super().close()


HTML_HEADINGS = frozenset({'h1', 'h2', 'h3', 'h4', 'h5', 'h6'})
HTML_BLOCKS = HTML_HEADINGS | {
    'p', 'li', 'blockquote', 'dt', 'dd', 'figcaption', 'pre', 'td', 'th', 'address',
    'summary', 'legend', 'listing', 'xmp',
}
HTML_CONTAINERS = frozenset({
    'div', 'section', 'article', 'main', 'header', 'footer', 'aside', 'figure',
    'ul', 'ol', 'dl', 'table', 'thead', 'tbody', 'tfoot', 'tr', 'fieldset', 'nav', 'hgroup',
    'center', 'details', 'dir', 'form', 'menu', 'search', 'dialog', 'optgroup',
})
HTML_VOID_TAGS = frozenset({
    'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
    'link', 'meta', 'param', 'source', 'track', 'wbr',
})


class HtmlFlowParser(Html5CommentMixin, HTMLParser):
    """Balance optional ends before applying inherited hiding in text/html.

    Track open positions by tag. A nested list or table shields the outer
    item, and an unmatched end never needs a scan of the whole stack.

    aria-hidden always applies. ``omit_hidden`` adds the HTML attribute, and
    defaults to the document mode: malformed XHTML keeps reading that text.

    ``hidden`` on an element that lacks its end tag hides nothing. A browser
    hides everything up to the end of the parent, so one forgotten ``</div>``
    would silence the rest of a chapter. An extra sentence is better than a
    lost one, so this differs from a browser on purpose (#3304).
    """
    _CELLS = {'td', 'th', 'caption', 'colgroup'}
    _ROWS = _CELLS | {'tr'}
    _TABLE = _ROWS | {'thead', 'tbody', 'tfoot'}
    RUBY_PARTS = frozenset({'rb', 'rt', 'rp', 'rtc'})
    _RULES = {
        'li': ({'li'}, {'ol', 'ul', 'menu'}),
        'dt': ({'dt', 'dd'}, {'dl'}),
        'dd': ({'dt', 'dd'}, {'dl'}),
        'td': (_CELLS, {'table', 'tr'}),
        'th': (_CELLS, {'table', 'tr'}),
        'tr': (_ROWS, {'table'}),
        'option': ({'option'}, {'optgroup', 'select', 'datalist'}),
        'optgroup': ({'option', 'optgroup'}, {'select'}),
        'rt': ({'rt', 'rp'}, {'ruby'}),
        'rp': ({'rt', 'rp'}, {'ruby'}),
    }
    # Any part of a ruby ends the part before it, or its reading would take in
    # the next base. Malformed XHTML keeps the two rows above.
    _HTML_RULES = {
        **_RULES,
        'rb': (RUBY_PARTS, {'ruby'}),
        'rtc': (RUBY_PARTS, {'ruby'}),
        'rt': (RUBY_PARTS - {'rtc'}, {'ruby'}),
        'rp': (RUBY_PARTS - {'rtc'}, {'ruby'}),
    }
    # HTML lets an author leave out the end tags of these.
    _OPTIONAL_ENDS = _TABLE | set(_HTML_RULES) | {'html', 'head', 'body', 'p'}
    _P_END = HTML_BLOCKS | HTML_CONTAINERS | {'hr'}
    # A start tag that ends a paragraph, or a list item, leaves one outside
    # these elements open. '#html' is an HTML part of a graphic or a formula.
    # A wrong end can lose text only where something is hidden. So malformed
    # XHTML and aria-hidden content keep the first pair, and other chapters
    # get only the graphic.
    _BASE_SCOPES = {'button', 'table', 'td', 'th', 'template'}, set()
    _SCOPES = _BASE_SCOPES[0] | {'#html'}, {'#html'}
    _HIDDEN_SCOPES = ({'#html', 'applet', 'button', 'marquee', 'object',
                       'select', 'table', 'template'},) * 2
    # HTML5 ends an open element of the second name at each of these start tags,
    # or at the matching end tag. _P_END and _RULES close the other pairs. The
    # standard's tree construction rules fix this table. Only older versions
    # end a select at a textarea.
    _ENDS_HIDDEN = {
        **{tag: 'p' for tag in ('dialog', 'plaintext', 'xmp')},
        **{tag: 'select' for tag in ('input', 'select', 'textarea')},
        **{tag: tag for tag in ('a', 'button', 'form', 'nobr')},
        'hr': 'optgroup',
    }
    # Directly inside these, HTML5 moves everything else out of the table.
    _TABLE_PARTS = {'table', 'thead', 'tbody', 'tfoot', 'tr', 'colgroup'}
    _TABLE_CONTENT = _TABLE | {'col', 'script', 'style', 'template'}
    # HTML5 closes these obsolete elements at once, or drops the tag.
    _EMPTY = {'basefont', 'bgsound', 'frame', 'frameset', 'image', 'keygen'}

    def __init__(self, *, html_rcdata, omit_hidden=None):
        super().__init__()
        self._xhtml = not html_rcdata
        self._omit_hidden = html_rcdata if omit_hidden is None else omit_hidden
        if html_rcdata:
            self.CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + tuple(HTML_RCDATA_TAGS)
        self.parts = []
        self._open = []
        self._foreign = []
        self._lacks_end = []
        self._positions = {}
        self._missing_ends = {}
        self._rules, self._scopes = (
            (self._HTML_RULES, self._SCOPES) if self._omit_hidden else (self._RULES, self._BASE_SCOPES))
        self._hidden_depth = None
        self._hidden_by_aria = False
        # Whether a tag has the ``hidden`` attribute, whether that took words
        # from the chapter, whether a start tag ended a part of a ruby, and
        # whether a mismatched heading end tag closed an open heading.
        self.has_hidden = self.hidden_text_removed = self.ruby_part_ended = False
        self.heading_mismatched = False
        # For the import report: the outermost hidden elements.
        self.hidden_elements, self.first_hidden_location = 0, None
        self._labels = ForeignLabelSpacing(html=True)
        # HTML5 parses the content of a template apart from the chapter. So a
        # tag in it ends no element outside it, and the other way round.
        self._template_depth = 0
        self.has_template = False

    def _get_flow_tag(self, tag):
        # Only a template that may lack its end tag gets here. It hides
        # nothing, like ``hidden`` on such an element (#3304).
        if tag == 'template':
            return 'aa2-foreign'
        if tag == 'title' and self._positions.get('svg') and not self._positions.get('head'):
            return 'aa2-foreign'
        return tag

    def _close_from(self, depth):
        while len(self._open) > depth:
            tag = self._open.pop()
            self._foreign.pop()
            self._lacks_end.pop()
            self._positions[tag].pop()
            html_parts = self._positions.get('#html')
            if html_parts and html_parts[-1] == len(self._open):
                html_parts.pop()
            if self._hidden_depth is None:
                self._labels.end_element(len(self._open) + 1)
                self.on_end(self._get_flow_tag(tag))
            elif self._hidden_depth == len(self._open):
                self._hidden_depth = None

    def _get_open_depth(self, tags):
        return max((self._positions[t][-1] for t in tags if self._positions.get(t)), default=-1)

    def _close_implied(self, targets, scopes):
        boundary = self._get_open_depth(scopes)
        # A new row closes both the cell and the row. Close the outermost
        # applicable tag, without crossing a nested table.
        depth = min((self._positions[t][-1] for t in targets if self._positions.get(t)
                     and self._positions[t][-1] > boundary), default=len(self._open))
        self._close_from(depth)

    def _is_in_table(self):
        """Return whether the innermost table has no open cell, caption or template."""
        return (self._get_open_depth({'table'})
                > self._get_open_depth({'caption', 'td', 'th', 'template'}))

    def _close_misnested_hidden(self, tag=None):
        """Stop hiding where HTML5 puts a start tag, or text, outside the element.

        A page shows those words. Losing them is worse than reading a hidden
        one, so the rest of the element is read. aria-hidden keeps plain nesting.
        """
        if self._hidden_depth is None or self._hidden_by_aria:
            return
        ended = self._get_open_depth({self._ENDS_HIDDEN.get(tag)})
        table = self._get_open_depth({'table'})
        in_table = self._is_in_table()
        if tag == 'table' and in_table:
            # A table directly inside another one ends it.
            self._close_from(table)
        # HTML5 moves other content out of a table. The next part of that
        # table then ends whatever it moved.
        elif (0 <= ended <= self._hidden_depth
                or in_table and table < self._hidden_depth and tag in self._TABLE
                and self._open[self._hidden_depth] not in self._TABLE):
            self._close_from(self._hidden_depth)
        elif (0 <= table <= self._hidden_depth and self._open[-1] in self._TABLE_PARTS
                and tag not in self._TABLE_CONTENT):
            # The table itself stays open, so report the start of each open part.
            shown, self._hidden_depth = self._open[self._hidden_depth:], None
            for part in shown:
                self.on_start(part, [])

    def _is_left_empty(self, tag):
        """Return whether HTML5 puts nothing inside this start tag's element.

        It drops a table part outside a table, and a form or select inside
        another one. It closes a form in a table at once, unless a cell holds
        it. Their ``hidden`` hides nothing.
        """
        return (tag in self._EMPTY
                or tag in self._TABLE and not self._positions.get('table')
                or tag in ('form', 'select') and bool(self._positions.get(tag))
                or tag == 'form' and self._is_in_table())

    @staticmethod
    def _get_end_name(tag):
        # In HTML5 any heading's end tag ends the open heading.
        return 'h1' if tag in HTML_HEADINGS else tag

    def _may_lack_end(self, tag):
        """Return whether the element that starts here may lack its end tag.

        A paragraph or a list item needs none. It ends with its parent at the
        latest, so it counts only when the parent may lack its own.
        """
        first = self._missing_ends.get(self._get_end_name(tag))
        if first is None or self.getpos() < first:
            return False
        return tag not in self._OPTIONAL_ENDS or bool(self._lacks_end) and self._lacks_end[-1]

    def feed(self, data):
        # Callers feed a whole chapter at once. So the scan finds each start
        # tag at the position where this parser finds it.
        folded = data.lower()
        if self._omit_hidden and 'hidden' in folded or '<template' in folded:
            scan = _MissingEndScan()
            scan.feed_tags(data)
            missing = scan.get_missing_ends()
            if self._omit_hidden and scan.has_hidden:
                self.has_hidden = True
                self._missing_ends = missing
                self._scopes = self._HIDDEN_SCOPES
            elif 'template' in missing:
                self._missing_ends = {'template': missing['template']}
        super().feed(data)

    def set_cdata_mode(self, elem, **options):
        # Only an HTML title is raw text. HTML5 parses a graphic's title (#3300).
        if self._get_flow_tag(elem) == elem:
            super().set_cdata_mode(elem, **options)

    def handle_starttag(self, tag, attrs):
        if self._xhtml:
            self.on_start(tag, attrs)
            return
        self.has_template = self.has_template or tag == 'template'
        if self._template_depth or tag == 'template' and not self._may_lack_end(tag):
            self._template_depth += tag == 'template'
            return
        self._close_misnested_hidden(tag)
        in_aria = self._hidden_depth is not None and self._hidden_by_aria
        p_scopes, item_scopes = self._BASE_SCOPES if in_aria else self._scopes
        if self._positions.get('p') and tag in self._P_END:
            self._close_implied({'p'}, p_scopes)
        if tag in HTML_HEADINGS and self._open and self._open[-1] in HTML_HEADINGS:
            self._close_from(len(self._open) - 1)
        if tag in self._rules:
            ended, scopes = self._rules[tag]
            depth = len(self._open)
            self._close_implied(ended, scopes | item_scopes if tag in ('li', 'dt', 'dd') else scopes)
            if tag in self.RUBY_PARTS and len(self._open) < depth:
                self.ruby_part_ended = True
        elif tag in self._TABLE:
            self._close_implied(self._TABLE, {'table'})
        parent = self._open[-1] if self._open else ''
        foreign = is_html_foreign_element(
            tag, parent, parent_is_foreign=bool(self._foreign) and self._foreign[-1])
        lacks_end = self._may_lack_end(tag)
        hidden = (is_html_hidden(tag, attrs, foreign=foreign or lacks_end or self._is_left_empty(tag))
                  if self._omit_hidden else is_aria_hidden(attrs))
        if tag not in HTML_VOID_TAGS:
            if hidden and self._hidden_depth is None:
                self._hidden_depth = len(self._open)
                self._hidden_by_aria = is_aria_hidden(attrs)
                self.hidden_elements += 1
                self.first_hidden_location = self.first_hidden_location or f'line {self.getpos()[0]}, <{tag}>'
            self._positions.setdefault(tag, []).append(len(self._open))
            if foreign and tag in _HTML_INTEGRATION_POINTS and (
                    tag != 'annotation-xml' or (dict(attrs).get('encoding') or '').lower()
                    in ('text/html', _XHTML_MEDIA_TYPE)):
                self._positions.setdefault('#html', []).append(len(self._open))
            self._open.append(tag)
            self._foreign.append(foreign)
            self._lacks_end.append(lacks_end)
        if self._hidden_depth is None and not hidden:
            if self._positions.get('svg') and tag not in HTML_VOID_TAGS and not self._positions.get('ruby'):
                self._labels.start_element(len(self._open), '', tag)
            self.on_start(self._get_flow_tag(tag), attrs)
        else:
            self.on_hidden_start(tag, attrs)

    def handle_endtag(self, tag):
        if self._xhtml:
            self.on_end(tag)
            return
        if self._template_depth:
            self._template_depth -= tag == 'template'
            return
        # In HTML5 any heading's end tag ends the innermost open heading (#3707),
        # but not one outside the table cell or caption that holds the tag.
        depth = self._get_open_depth({tag})
        if tag in HTML_HEADINGS:
            heading = self._get_open_depth(HTML_HEADINGS)
            if heading > self._get_open_depth({'table', 'td', 'th', 'caption'}):
                depth = heading
        if depth >= 0:
            if tag in HTML_HEADINGS and self._open[depth] != tag:
                self.heading_mismatched = True
            self._close_from(depth)

    def unknown_decl(self, data):
        # HTMLParser reports CDATA as a declaration. In an HTML graphic or
        # formula its payload is literal text, with the usual visibility and
        # spacing. Anywhere else it is a comment.
        if data.startswith('CDATA[') and any(
                self._positions.get(root) for root in HTML_FOREIGN_ROOTS):
            self.handle_data(data[6:])

    def handle_data(self, data):
        if self._template_depth:
            return
        if data.strip():
            self._close_misnested_hidden()
        if self._hidden_depth is None:
            if (not self._xhtml and self.cdata_elem not in ('script', 'style')
                    and not self._positions.get('ruby') and self._labels.consume_text(data)):
                self.on_text(' ')
            self.on_text(data)
        elif data.strip() and not self._hidden_by_aria and self.cdata_elem not in HTML_SKIPPED_TAGS:
            self.hidden_text_removed = True

    # Alignment feeds the surviving markup to its usual BeautifulSoup reader.
    # The importer consumes the same events directly, retaining anchor offsets.
    def on_start(self, tag, attrs):
        self.parts.append('<aa2-foreign>' if tag == 'aa2-foreign' else self.get_starttag_text())

    def on_hidden_start(self, tag, attrs):
        """Ignore a start tag in a hidden element. The importer reports its anchors."""

    def on_end(self, tag):
        self.parts.append(f'</{tag}>')

    def on_text(self, data):
        self.parts.append(data if self.cdata_elem and self.cdata_elem != 'title'
                          else escape(data, quote=False))

    @staticmethod
    def needs_aria_projection(text):
        """HTMLParser folds attribute names, even on the malformed XHTML fallback."""
        return 'aria-hidden' in text.lower()

    @classmethod
    def read_chapter(cls, markup, *, omit_hidden):
        """Return a parser that holds what is visible of a whole chapter."""
        parser = cls(html_rcdata=True, omit_hidden=omit_hidden)
        parser.feed(markup)
        if omit_hidden:
            # The tokenizer still holds the text of an open text area, or the
            # text around an entity that the end of the file cuts. Python
            # 3.10.11 drops the first at close().
            if parser.cdata_elem == 'textarea':
                parser.feed('</textarea>')
            parser.close()
        return parser

    @classmethod
    def get_visible_markup(cls, markup):
        """Return malformed XHTML without its aria-hidden content."""
        return ''.join(cls.read_chapter(markup, omit_hidden=False).parts)


class _MissingEndScan(HtmlFlowParser):
    """Find the start tags of a text/html chapter that may lack their end tag.

    An end tag goes with the last open start tag of its name. If one is
    missing, any start tag of that name may be the one it is missing from,
    beginning with the first that stays open. The tags do not say which.
    """

    def __init__(self):
        super().__init__(html_rcdata=True, omit_hidden=False)
        self._rules, self._scopes = self._HTML_RULES, self._HIDDEN_SCOPES
        self._starts_stack = [{}]

    def feed_tags(self, data):
        """Read the tags of a whole chapter, without a scan of its own."""
        HTMLParser.feed(self, data)

    def get_missing_ends(self):
        """Return the position of the first such start tag of each name."""
        missing = {}
        for frame in self._starts_stack:
            for name, starts in frame.items():
                if starts and name not in missing:
                    missing[name] = starts[0]
        return missing

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        self.has_hidden = self.has_hidden or any(name == 'hidden' for name, _value in attrs)
        if tag not in HTML_VOID_TAGS:
            self._starts_stack[-1].setdefault(self._get_end_name(tag), []).append(self.getpos())
            if tag == 'template':
                self._starts_stack.append({})

    def handle_endtag(self, tag):
        super().handle_endtag(tag)
        if tag == 'template' and len(self._starts_stack) > 1:
            self._starts_stack.pop()
        starts = self._starts_stack[-1].get(self._get_end_name(tag))
        if starts:
            starts.pop()

    def handle_data(self, data):
        """Text ends no element here."""

    def on_start(self, tag, attrs):
        """Keep no markup."""

    def on_end(self, tag):
        """Keep no markup."""


def _count_decode_marks(text):
    """Count evidence in the text one reader actually narrates.

    Only the mixed UTF-8 check inserts negative marks. Each invalid byte
    cancels one valid sequence in the same reading, including in entities.
    """
    return text.count(_DECODE_DAMAGE_MARK) - text.count(_INVALID_UTF8_BYTE_MARK)


class _ExtractionDamageScan(Html5CommentMixin, HTMLParser):
    """Count the decode marks that reach text extraction narrates.

    Extraction's tokenizer (the stdlib ``HTMLParser`` that
    ``_HTMLTextExtractor`` subclasses, with ``raw_text`` added as
    ``html_rcdata`` adds it) decides what is text; this class only applies
    extraction's skip and its ruby collector's states, counted open and
    closed as the extractor counts them: data inside a skipped element, an
    ``rp`` or an ``rt`` reading of an open ``ruby`` is not narrated (#2449).
    """

    def __init__(self, raw_text):
        super().__init__()
        self.CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + raw_text
        self.html = bool(raw_text)
        self.skipped = self.fallback = 0
        self.ruby = self.reading = False
        self.narrated = 0  # decode marks in narrated text

    def handle_starttag(self, tag, attrs):
        if self.html and tag in HtmlFlowParser.RUBY_PARTS:
            # In text/html each part of a ruby ends the part before it.
            self.reading, self.fallback = False, 0
        if tag == _RUBY_TAG and not self.ruby and not self.skipped:
            self.ruby = True
        elif tag == _RUBY_READING_TAG and self.ruby:
            self.reading = True
        elif tag == _RUBY_FALLBACK_TAG and self.ruby:
            self.fallback += 1
        self.skipped += tag in HTML_SKIPPED_TAGS

    def handle_endtag(self, tag):
        if tag in HTML_SKIPPED_TAGS and self.skipped:
            self.skipped -= 1
        if not self.ruby:
            return
        if tag == _RUBY_READING_TAG:
            self.reading = False
        elif tag == _RUBY_FALLBACK_TAG and self.fallback:
            self.fallback -= 1
        elif tag == _RUBY_TAG:
            self.ruby = self.reading = False
            self.fallback = 0

    def handle_data(self, data):
        if not (self.skipped or self.fallback or self.reading):
            self.narrated += _count_decode_marks(data)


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


if EPUB_AVAILABLE:
    class _Html5CommentSoupParser(Html5CommentMixin, BeautifulSoupHTMLParser):
        """BeautifulSoup's ``html.parser`` tokenizer with HTML5 comment ends."""

    class _Html5CommentTreeBuilder(HTMLParserTreeBuilder):
        """BeautifulSoup's ``html.parser`` builder on that tokenizer.

        ``_parser_class`` is the builder's own hook for a parser subclass, in
        the pinned 4.14.3 and 4.15.0.
        """

        def feed(self, markup):
            super().feed(markup, _parser_class=_Html5CommentSoupParser)


def _parse_html_soup(markup):
    """Return ``load_epub``'s BeautifulSoup tree of ``markup`` (Rule 15)."""
    return BeautifulSoup(markup, builder=_Html5CommentTreeBuilder())


# An XML comment whose text starts with ``>`` or ``->``. lxml's HTML5
# tokenizer ends such a comment at once and reads the rest of it as text.
_HTML5_SHORT_COMMENT_RE = re.compile(rb'<!--(-?)>')


def _element_has_visible_text(element) -> bool:
    """Return whether an lxml subtree holds non-whitespace text outside skipped tags."""
    stack = [element]
    while stack:
        node = stack.pop()
        if not isinstance(node.tag, str) or node.tag.lower() in HTML_SKIPPED_TAGS:
            continue
        if node.text and node.text.strip():
            return True
        for child in node:
            if child.tail and child.tail.strip():
                return True
            stack.append(child)
    return False


def _has_visible_after_body(body, siblings) -> bool:
    """Return whether ``body.tail`` or any post-body sibling carries visible text."""
    if body.tail and body.tail.strip():
        return True
    for sibling in siblings:
        if sibling.tail and sibling.tail.strip():
            return True
        if _element_has_visible_text(sibling):
            return True
    return False


def _get_epub_item_content(item):
    """Return what ``load_epub`` hands ``html.parser`` for one spine item.

    An ``EpubHtml`` chapter is re-parsed by lxml first. Its HTML5 tokenizer
    ends a comment that opens ``<!-->`` or ``<!--->``, where Expat and
    ``html.parser`` read on to ``-->``, so ``load_epub`` narrated the rest of
    the comment (#2707). A space after ``<!--`` keeps such a comment whole;
    elsewhere (CDATA, a PI or a DOCTYPE) lxml still ends the construct at
    the same ``>`` and reads the same text after it.
    Serialize ``body`` directly with ``pretty_print=False`` instead of calling
    ``EpubHtml.get_content()``: EbookLib's method drops ``body.text`` (#3704)
    and inserts pretty-print newlines between adjacent inline tags (#3705).
    Keep ``body.tail`` and post-``body`` siblings when they hold visible text
    (#3952), while omitting whitespace-only or non-visible trailers so
    well-formed chapters stay byte-identical.
    """
    if isinstance(item, epub.EpubHtml) and isinstance(item.content, bytes):
        from ebooklib.utils import parse_html_string
        from lxml import etree
        raw = _HTML5_SHORT_COMMENT_RE.sub(rb'<!-- \1>', item.content)
        try:
            html_tree = parse_html_string(raw)
        except (etree.LxmlError, ValueError, TypeError):
            return b''
        body = html_tree.find('body')
        if body is None:
            return b''
        # lxml puts what follows </html> in a second root element.
        siblings = [*body.itersiblings(), *html_tree.itersiblings()]
        if not _has_visible_after_body(body, siblings):
            return etree.tostring(
                body, pretty_print=False, encoding='utf-8',
                xml_declaration=True, with_tail=False,
            )
        parts = [etree.tostring(
            body, pretty_print=False, encoding='utf-8',
            xml_declaration=True, with_tail=True,
        )]
        parts.extend(
            etree.tostring(
                sibling, pretty_print=False, encoding='utf-8',
                xml_declaration=False, with_tail=True,
            )
            for sibling in siblings
        )
        return b''.join(parts)
    return item.get_content()


def _get_epub_item_text(item):
    """Return the text ``load_epub`` narrates for one spine item."""
    return _extract_bs4_visible_text(
        _parse_html_soup(_get_epub_item_content(item)))


def _get_epub_markup_structure_refusal(raw, resource=None, *, reading):
    """Return the refusal decided from the bytes alone, or ``None``.

    UTF-32 markup is refused by :func:`_is_utf32_markup`; a document that
    starts with U+0000 is refused separately, because a UTF-16 document can
    begin with it while also tripping the old three-NUL byte test. Every
    three-NUL prefix that does not begin with U+0000 is a single valid
    UTF-32LE code unit, so UTF-32 is named only for bytes that fit it.
    ``reading`` is the caller's shared member read (review 7 NIT-E), which the
    one caller always has (review 8 NIT-5).
    """
    data = bytes(raw)
    if _is_utf32_markup(data, reading=reading):
        # A signature member refused only for a forbidden character past the
        # stride is named for that character (#2662).
        if (reading is not None and reading is not _UNSET
                and not _has_utf32_noise_in_stride(reading)):
            return _get_utf16_control_refusal(reading, resource)
        return _get_utf32_refusal(resource)
    prefix = data[:4]
    if prefix.count(0) >= 3:
        if prefix[:1] == b'\x00':
            return _get_leading_nul_refusal(resource)
        return _get_utf32_refusal(resource)
    return None


def _read_utf16_markup_for_decision(data):
    """Return the UTF-16 reading the shared decision may reuse, or ``_UNSET``.

    The reading is only needed for a member whose bytes could be BOM-less
    UTF-16: a NUL in the first four bytes, no BOM, no usable declaration.
    Computing it once here and passing it down keeps a large BOM-less UTF-16
    member to one decode per decision (review 7 NIT-E). Ordinary UTF-8
    members never pay for the UTF-16 attempt.

    The result is ``None`` when the member was eligible but has no UTF-16
    markup reading, so the caller does not decode it again; ``_UNSET`` means
    this member could not take the BOM-less branch at all.
    """
    if b'\x00' not in data[:4]:
        return _UNSET
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE,
                        b'\xef\xbb\xbf')):
        return _UNSET
    if get_epub_declared_encoding(data)[1]:
        return _UNSET
    return _read_utf16_markup(data)


def _get_utf16_control_refusal(reading, resource=None):
    """Name an illegal C0 control found in a BOM-less UTF-16 reading, or None.

    The UTF-8 fallback's U+0000 name describes the misreading, not the
    document: a BOM-less UTF-16 member whose real text contains U+000B has no
    U+000B in the decoded UTF-8 text at all (the NULs of the wrong reading are
    what the caller sees). When the member did decode as UTF-16 markup except
    for a forbidden control, name that control instead (review 7 NIT-D). A
    real U+0000 keeps the embedded-NUL name, a lone surrogate is the
    unpaired-surrogate refusal (#2654), and ``_UNSET``/``None`` mean there is
    no reading to name.
    """
    if reading is _UNSET or reading is None:
        return None
    codepoint = reading[3]
    if codepoint is None:
        return None
    return _get_forbidden_character_refusal(codepoint, resource)


def _decode_epub_markup_text(raw: bytes, *, resource=None, partial=False,
                             reading=_UNSET, errors='replace'):
    """Return ``(text, declared_usable, bomless_utf16)`` for one encoding sniff.

    A BOM-less UTF-16 member that opens a document but has no BOM, no
    ``<\\0``/``\\0<`` signature and no readable declaration is decoded with
    the code unit order :func:`_read_utf16_markup` found, exactly as
    ``origin/main``'s Expat readers read it (review 5 B1). ``bomless_utf16``
    is True only on that branch, so a caller that narrates the text itself
    (``load_epub``) can hand it to its own HTML parser without a second sniff
    (reviews 5 N3 and 6 LOW-1). A whole member that only decodes after the
    slice tolerance trims its tail raises the malformed-UTF-16 refusal;
    ``partial`` marks the streaming probe's bounded slice, the only caller
    allowed to trim (review 6 NIT-2). ``reading`` is the shared member read
    when the caller already has it (review 7 NIT-E). Every other item uses the
    declared codec or the BOM/declaration default. Extraction uses
    ``errors='replace'``, and :func:`_decode_epub_markup_checked` then refuses
    a replacement the decode made in narrated text (#2449). Strict retained export refuses
    undecodable bytes under a usable codec. A codec can pass the name
    lookup and still refuse the bytes (``punycode``); that is the same
    unusable declaration as an unknown name. In both cases the fallback reads
    the document as **strict** UTF-8 and rewrites the declaration to match
    (#2368): a replacement character from the fallback would be narrated, so
    a real non-UTF-8 document with a broken declaration is refused by name
    instead. The tolerant reader can discard invalid declaration bytes before
    the strict body decode. Retained export verifies the original declaration
    and requires the entire UTF-8 fallback to decode.
    """
    encoding, declared_usable = _decode_head_encoding(raw)
    # A BOM-less UTF-16 member that opens with XML whitespace has no BOM, no
    # ``<\0``/``\0<`` byte signature and no declaration this sniffer can see
    # (the NUL between every character hides it), so the draft fell through to
    # UTF-8 and refused the decoded NULs. ``origin/main``'s read-aloud reader
    # (Expat) read those chapters as UTF-16 and exported the book end to end,
    # so the one decode now uses the code unit order
    # :func:`_read_utf16_markup` found instead of losing the read-along
    # path (review 5 B1). No legal UTF-8 document can take this branch: the
    # first code unit of UTF-16 markup is XML whitespace or ``<``, both ASCII,
    # so the second (LE) or first (BE) byte is U+0000, which legal UTF-8 never
    # contains. A declaration that is visible here (any 8-bit or UTF-8
    # document) keeps the existing decision, and any decoded U+0000 is still
    # refused by the callers.
    bomless_utf16 = _decode_bomless_utf16_markup_text(
        raw, resource=resource, partial=partial, reading=reading)
    if bomless_utf16 is not None:
        return bomless_utf16, True, True
    if declared_usable:
        try:
            return raw.decode(encoding, errors=errors), True, False
        except UnicodeDecodeError as error:
            if errors == 'strict':
                # A UTF-16 member is named for its tail or its surrogate. A
                # BOM-less UTF-16 member read here as UTF-8 is named for the
                # character its UTF-16 reading forbids (#2654, #2655).
                refusal = _get_utf16_decode_refusal(raw, encoding, resource)
                if refusal is None:
                    refusal = _get_utf16_control_refusal(reading, resource)
                if refusal is not None:
                    raise refusal from error
                raise
        except (LookupError, ValueError, UnicodeError):
            pass
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError as error:
        if errors == 'strict':
            raise
        # The unusable declaration is metadata, not narration: discard it and
        # decode the document body strictly, so a non-ASCII name byte does not
        # by itself refuse an otherwise valid UTF-8 resource. The strip uses
        # the shared declaration extent (Rule 15), so a padded declaration
        # recovers exactly like the unpadded form and like origin/main.
        prolog = raw[:EPUB_XML_DECL_MAX_BYTES].decode('latin-1')
        end, _unterminated = _find_epub_xml_declaration_span(prolog)
        if end is not None:
            try:
                body = raw[end:].decode('utf-8-sig')
            except UnicodeDecodeError:
                body = None
            if body is not None:
                return ('<?xml version="1.0" encoding="utf-8"?>' + body, False, False)
        label = f' {resource!r}' if resource else ''
        raise ValueError(
            'EPUB resource declares an unreadable encoding and is not valid '
            f'UTF-8:{label}') from error
    return _normalize_xml_declaration_to_utf8(text), False, False


# Codecs whose declaration UTF-8 bytes cannot contradict: the UTF family
# itself, and ASCII, whose non-ASCII bytes are already decode damage.
_UTF8_COMPATIBLE_DECLARATIONS = frozenset({'utf-8', 'utf-8-sig', 'utf-7', 'ascii'})

# The fewest multi-byte UTF-8 sequences in narrated text that outweigh a
# member's legacy declaration (#2707 reviews 3 L2 and 4 H1). Garbled narration
# in a finished audiobook costs more than a refusal the user can fix, so each
# threshold is the smallest one whose chance of refusing real legacy text stays
# small. These are model results, not a corpus: no legacy-codec corpus is on
# this machine, and Rule 27 rules out a copyrighted one.
#
# A single-byte codec (ISO-8859-*, windows-125x, KOI8-*, Mac and DOS code
# pages): 1. Its letters cannot form UTF-8 on their own; a lead byte needs a
# continuation byte (80-BF) right after it, which in real text is rare: with
# published letter frequencies and ebook typography, the chance that a short
# page is strict UTF-8 with one sequence is at most 3.3e-4 (German
# windows-1252, an ``ß`` or capital umlaut directly before a curly quote, dash
# or ellipsis) and 9.6e-7 for English. At 8, every short French or German
# page of a mislabelled UTF-8 book was narrated as mojibake. Russian under
# ISO-8859-5 is the weakest case: with letters drawn independently, a 2 to 4
# character page is refused at up to 1.1e-2 (30 of 66 letters can lead a pair
# before a capital from А to П, as in ``еА``), and a page of 8 or more
# characters at 9.1e-6 at most. Real text seldom puts a capital mid-word, so these
# overstate the rate (review 5 N4).
_UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE = 1
# A multi-byte codec (GBK, GB18030, Big5, Shift_JIS, cp932, EUC-JP, EUC-KR):
# 8. Short CJK text is strict UTF-8 by chance far more often: 8.8% of single
# GBK characters are (``目录`` is C4 BF C2 BC), and so are 7.1% of EUC-JP, 6.6%
# of Big5 and 5.3% of EUC-KR characters. For text of words drawn independently
# with jieba's word frequencies, the chance that GBK text is strict UTF-8 with
# at least 8 sequences is 8.4e-7, and 2.8e-5 at 6; for GB2312 level 1 hanzi
# drawn uniformly it is 1.2e-6 at 8. GB18030 matches GBK, and Big5, EUC-JP,
# Shift_JIS and EUC-KR, with every character drawn uniformly, are lower. Every
# sampled mislabelled CJK page of 32 or more characters reached 8, and a
# shorter one is often refused by the decode-error check instead, because
# UTF-8 bytes are seldom valid GBK, Big5 or EUC.
_UTF8_CONTRADICTION_MIN_SEQUENCES = 8
# One multi-byte UTF-8 sequence: a non-ASCII character of the UTF-8 reading.
_UTF8_SEQUENCE_RE = re.compile(r'[^\x00-\x7f\udc80-\udcff]')
_INVALID_UTF8_BYTE_RE = re.compile(r'[\udc80-\udcff]')
# Match in the declared alphabet so Ё, ё and other Cyrillic letters
# outside the contiguous А-я range count at word boundaries too.
_CP1251_WORD_START = r'(?<![^\s(\[{«„“‘‚"\'—–-])'
_CP1251_PUNCTUATION_COLLISION_RE = re.compile(
    r'(?<=[\u0400-\u04ff])(?:[РС][…”–—›»](?![\u0400-\u04ff])|Р\xa0)'
    rf'|{_CP1251_WORD_START}В\xa0(?=[0-9\u0400-\u04ff№])'
)
_CP1251_NUMERO_COLLISION_RE = re.compile(rf'{_CP1251_WORD_START}В\xa0(?=№)')
# C2 A0 before opening punctuation can be either Windows-1251 В + NBSP
# or a UTF-8 NBSP. Preserve the prose when it explains the pairs, and warn.
_CP1251_AMBIGUOUS_NBSP_RE = re.compile(
    rf'{_CP1251_WORD_START}В\xa0(?=[«‹„“‘(\[{{"])'
)
_CP1251_QUOTED_END_RE = re.compile(r'[\u0400-\u04ff][РС]’')
# UTF-8 В (D0 92) and ђ (D1 92) coincide with Windows-1251 Р’ and С’.
_CP1251_QUOTE_LOOKALIKE_RE = re.compile(r'[\u0412\u0452]')
_XML_TEXT_ENTITY_RE = re.compile(r'&(?:#(?:x([0-9A-Fa-f]+)|([0-9]+))|([\w.:-]+));')
_XML_NUMERIC_CHAR_REF_RE = re.compile(rb'&#(?:x([0-9A-Fa-f]+)|([0-9]+));')
_XML_QUOTED_LITERAL_RE = re.compile(rb'"([^"]*)"|\'([^\']*)\'')
_XML_NAMED_ENTITIES = {'apos': "'", 'quot': '"', 'lt': '<', 'gt': '>', 'amp': '&'}
_XML_INLINE_PHRASING_TAGS = frozenset({
    'a', 'abbr', 'acronym', 'b', 'bdi', 'bdo', 'big', 'cite', 'code', 'data',
    'del', 'dfn', 'em', 'font', 'i', 'ins', 'kbd', 'mark', 'q', 'rb', 'rp',
    'rt', 'rtc', 'ruby', 's', 'samp', 'small', 'span', 'strike', 'strong',
    'sub', 'sup', 'time', 'tt', 'u', 'var', 'wbr',
})
_XML_GAP_COMMENT_OR_PI_RE = re.compile(rb'<!--.*?-->|<\?.*?\?>', re.S)
_XML_GAP_TAG_RE = re.compile(
    rb'</?([A-Za-z_][^\s<>/:!?="\']*:)?([A-Za-z_][^\s<>/]*)(?:"[^"]*"|\'[^\']*\'|[^>"\'])*>',
    re.S,
)


def _is_inline_markup_gap(gap):
    """Return True when markup between two runs adds no visible break or space."""
    cleaned = _XML_GAP_COMMENT_OR_PI_RE.sub(b'', gap)
    pos = 0
    for match in _XML_GAP_TAG_RE.finditer(cleaned):
        if match.start() != pos:
            return False
        if match[2].decode('ascii', 'ignore').lower() not in _XML_INLINE_PHRASING_TAGS:
            return False
        pos = match.end()
    return pos == len(cleaned)


def _decode_xml_visible_chars(legacy, entities):
    """Map decoded XML text characters back to their source spans in ``legacy``."""
    chars = []
    spans = []
    pos = 0
    for match in _XML_TEXT_ENTITY_RE.finditer(legacy):
        start, end = match.span()
        for i in range(pos, start):
            chars.append(legacy[i])
            spans.append((i, i + 1))
        hex_digits, dec_digits, named = match.groups()
        ch = entities.get(named) if named else None
        if ch is None and (hex_digits or dec_digits):
            codepoint = int(hex_digits, 16) if hex_digits else int(dec_digits)
            if 0 <= codepoint <= 0x10FFFF and not (0xD800 <= codepoint <= 0xDFFF):
                ch = chr(codepoint)
        if ch is not None:
            chars.append(ch)
            spans.append((start, end))
        else:
            for i in range(start, end):
                chars.append(legacy[i])
                spans.append((i, i + 1))
        pos = end
    for i in range(pos, len(legacy)):
        chars.append(legacy[i])
        spans.append((i, i + 1))
    return ''.join(chars), spans


def _decode_xml_runs_visible_chars(raw, runs, name, entities):
    """Decode XML runs into visible text with spans into ``b' '.join(...)``."""
    chars = []
    spans = []
    offset = 0
    for index, (left, right) in enumerate(runs):
        if index:
            if not _is_inline_markup_gap(raw[runs[index - 1][1]:left]):
                chars.append(' ')
                spans.append(None)
            offset += 1  # Skip the b' ' separator in body.
        part_legacy = raw[left:right].decode(name, 'surrogateescape')
        part_visible, part_spans = _decode_xml_visible_chars(part_legacy, entities)
        chars.append(part_visible)
        spans.extend((offset + start, offset + end) for start, end in part_spans)
        offset += len(part_legacy)
    return ''.join(chars), spans


def _is_cp1251_midword_apostrophe(visible, index, quote):
    """Return True when an apostrophe sits between two letters."""
    if quote not in "’'" or index == 0 or not visible[index + 1:index + 2].isalpha():
        return False
    prev = index - 1
    while prev > 0 and unicodedata.category(visible[prev]) == 'Mn':
        prev -= 1
    return visible[prev].isalpha()


def _get_cp1251_quoted_ends(visible):
    """Find literal Р’ or С’ candidates inside strictly balanced single quotes."""
    stack = []
    candidates = []
    for match in re.finditer(r"[‘‚’']", visible):
        i = match.start()
        quote = match[0]
        before = visible[i - 1] if i else ''
        after = visible[i + 1:i + 2]
        if _is_cp1251_midword_apostrophe(visible, i, quote):
            continue  # Mid-word apostrophe.
        if quote in '‘‚':
            stack.append('curly')
        elif (quote == "'"
              and (before.isspace() or before in '([{«„“‘‚—–-:')
              and (after.isalnum() or after in '([{«„“‘‚')):
            stack.append('straight')
        elif stack and stack[-1] == ('straight' if quote == "'" else 'curly'):
            stack.pop()
            if _CP1251_QUOTED_END_RE.fullmatch(visible, i - 2, i + 1):
                candidates.append((i - 1, i + 1))
        else:
            # Any unmatched trailing apostrophe or closer makes a competing
            # mixed UTF-8 reading possible, so fail closed.
            return
    if not stack:
        yield from candidates


def _mask_cp1251_visible_spans(legacy, spans, matches):
    """Blank contiguous literal character collisions matched in decoded XML text."""
    chars = list(legacy)
    changed = False
    for start, end in matches:
        if end <= start:
            continue
        group = spans[start:end]
        if any(span is None or span[1] - span[0] != 1 for span in group):
            continue
        if any(group[k][0] != group[k - 1][1] for k in range(1, len(group))):
            continue
        for span in group:
            chars[span[0]] = ' '
        changed = True
    return ''.join(chars) if changed else legacy


@functools.lru_cache(maxsize=None)
def _get_utf8_contradiction_threshold(name):
    """Return how many narrated UTF-8 sequences refuse a ``name`` declaration.

    The one answer for every reader (Rule 15). A codec is single-byte when it
    decodes each of the 256 byte values to one character.
    """
    single_byte = len(bytes(range(256)).decode(name, 'replace')) == 256
    return (_UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE if single_byte
            else _UTF8_CONTRADICTION_MIN_SEQUENCES)


def _get_epub_legacy_encoding(data):
    """Return the usable legacy codec whose bytes may contradict UTF-8."""
    encoding, usable = _decode_head_encoding(data)
    if not usable:
        return None
    name = codecs.lookup(encoding).name
    if name in _UTF8_COMPATIBLE_DECLARATIONS or name in _UTF16_32_CODECS:
        return None
    return name


# Python codec names after alias resolution. The single-byte threshold also
# covers Cyrillic and other scripts whose bytes can form UTF-8 by chance.
_LATIN_EPUB_CODECS = frozenset({
    'iso8859-1', 'iso8859-2', 'iso8859-3', 'iso8859-4', 'iso8859-9',
    'iso8859-10', 'iso8859-13', 'iso8859-14', 'iso8859-15', 'iso8859-16',
    'cp1250', 'cp1252', 'cp1254', 'cp1257', 'cp1258', 'cp850', 'cp852',
    'cp858', 'mac-roman', 'mac-latin2',
})


def _is_epub_utf8_reading_plausible(text, name):
    """Allow the declared Latin alphabet and Unicode General Punctuation.

    A legacy pair such as Windows-1252 ß… can also spell a UTF-8 character
    from an unrelated script. Treat Latin-1 as Windows-1252 for this test.
    """
    try:
        re.sub(r'[\u2000-\u206f]', '', text).encode('cp1252' if name == 'iso8859-1' else name)
    except UnicodeEncodeError:
        return False
    return True


def get_epub_utf8_recovery(raw, *, navigation_refusal=None):
    """Return a complete Latin-declared page as UTF-8, or None to keep its codec.

    A plausible strict UTF-8 reading wins even for one sequence. The
    declaration must still be well formed. Never apply this to a stream
    prefix. Propagate a navigation refusal if the export fallback would
    otherwise read an implausible Latin page as UTF-8.
    """
    if raw.isascii():
        return None
    name = _get_epub_legacy_encoding(raw)
    if name not in _LATIN_EPUB_CODECS:
        return None
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        return None
    try:
        _check_retained_epub_xml_declaration(raw)
    except ValueError:
        return None
    if not _is_epub_utf8_reading_plausible(text, name):
        if navigation_refusal is not None:
            raise navigation_refusal
        return None
    return encode_epub_markup_as_utf8(text, preserve_declaration_limit=True)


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


def get_epub_mixed_encoding_count(data, visible):
    """Count possible UTF-8 sequences among accepted legacy body text."""
    if visible.isascii():
        return 0
    name = _get_epub_legacy_encoding(data)
    if (not name or _get_utf8_contradiction_threshold(name)
            != _UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE):
        return 0
    # Only the extracted words count. Entities outside the codec break
    # byte runs instead of joining the letters on either side.
    reading = visible.encode(name, 'replace').decode('utf-8', 'surrogateescape')
    if not _INVALID_UTF8_BYTE_RE.search(reading):
        return 0
    return sum(1 for _ in _UTF8_SEQUENCE_RE.finditer(reading))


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


def _get_encoding_contradiction(label, resource, *, mixed, legacy_run=False):
    if legacy_run:
        message = (f'EPUB resource declares {label} but contains a UTF-8 run. '
                   'Repair the mixed encoding and save as UTF-8')
    elif mixed:
        message = (f'EPUB resource looks mostly UTF-8 but declares {label}. '
                   'Repair the mixed encoding and save as UTF-8')
    else:
        message = (f'EPUB resource declares {label} but its narrated text is valid '
                   f'UTF-8; if the text is UTF-8, declare UTF-8, and if it really '
                   f'is {label}, convert the file to UTF-8')
    if resource:
        return EpubMarkupRefusal(f'{message}: {resource!r}')
    return EpubMarkupRefusal(f'{message}.')


def _has_mixed_navigation_bytes(raw):
    """Return whether a single-byte page also holds UTF-8, so a title may need repair."""
    name = _get_epub_legacy_encoding(raw)
    if (not name or _get_utf8_contradiction_threshold(name)
            != _UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE):
        return False
    reading = raw.decode('utf-8', 'surrogateescape')
    return bool(_INVALID_UTF8_BYTE_RE.search(reading) and _UTF8_SEQUENCE_RE.search(reading))


def get_epub_mixed_navigation_labels(raw, resource, *, include_titles=False, exporting=False,
                                     include_ambiguous=False, on_ambiguous=None):
    """Locate mixed labels without decoding them as text for narration (#2959).

    Expat's Latin-1 view preserves byte offsets even for undefined Windows
    bytes. Title repairs never count as labels. Export also checks prose.
    The real reader still checks the declaration, links and remaining bytes.
    """
    if not _has_mixed_navigation_bytes(raw):
        return []
    name = _get_epub_legacy_encoding(raw)
    # A legacy sibling can hide the majority in one label. Conversely, a
    # stray byte outside a UTF-8 label can make the whole document mixed.
    refused = _get_contradicted_declaration_refusal(raw, resource) is not None
    parser = expat.ParserCreate('iso-8859-1')
    stack = []
    points = []
    labels = []
    position = 0
    active = None
    region = None
    declared = (get_epub_declared_encoding(raw)[0] or name).encode('ascii')
    text_start = None
    mixed_prose = False
    ambiguous_prose = False
    scan_prose = exporting or on_ambiguous is not None
    entities = _XML_NAMED_ENTITIES.copy()

    def record_letter(key, parameter, value, *_):
        # Only literal single letters or single numeric character references,
        # never nested references or markup. Inspect raw declaration bytes so
        # Expat's iso-8859-1 pass cannot turn a cp1251 byte (0xFF = Я) into ÿ.
        if parameter or not value:
            return
        match = _XML_QUOTED_LITERAL_RE.match(raw, parser.CurrentByteIndex)
        if not match:
            return
        literal = match[1] if match[1] is not None else match[2]
        numeric = _XML_NUMERIC_CHAR_REF_RE.fullmatch(literal)
        if numeric:
            codepoint = int(numeric[1], 16) if numeric[1] else int(numeric[2])
            if 0 <= codepoint <= 0x10FFFF and not (0xD800 <= codepoint <= 0xDFFF):
                ch = chr(codepoint)
                if ch.isalpha():
                    entities[key] = ch
        elif len(literal) == 1:
            ch = literal.decode(name, 'surrogateescape')
            if ch.isalpha():
                entities[key] = ch

    def get_mixed_refusal(body):
        page = b'<?xml version="1.0" encoding="' + declared + b'"?><p>' + body + b'</p>'
        return _get_contradicted_declaration_refusal(page, resource)

    def has_two_plausible(candidate):
        plausible = (m for m in _UTF8_SEQUENCE_RE.finditer(candidate)
                     if _is_epub_utf8_reading_plausible(m[0], name))
        return next(plausible, None) is not None and next(plausible, None) is not None

    def record(runs, target, *, prose=False):
        nonlocal mixed_prose, ambiguous_prose
        # Preserve markup boundaries so two legacy bytes across a tag
        # cannot form a UTF-8 sequence that was never in the file.
        body = b' '.join(raw[left:right] for left, right in runs)
        text = body.decode('utf-8', 'surrogateescape')
        if not _UTF8_SEQUENCE_RE.search(text):
            return
        begin, finish = runs[0]
        # One accidental pair (С… in cp1251 or Å followed by NBSP in
        # cp1252) can spell a plausible character. Require two before
        # overruling legacy evidence. Unrelated scripts like ß… never vote.
        # In cp1251, word-ending Р or С before closing punctuation/NBSP and
        # standalone В before NBSP can spell accidental UTF-8 pairs repeatedly.
        # Match beside independent legacy letters or the numero sign so
        # isolated UTF-8 letters such as А Б remain detected as evidence, and
        # warn when C2 A0 before opening punctuation explains the collision.
        ambiguous_nbsp = False
        unmasked_quote_lookalike = False
        unambiguous_body = body
        if name == 'cp1251' and target is None:
            has_legacy_cyrillic = bool(re.search(r'[\udcc0-\udcff]', text))
            legacy = body.decode(name, 'surrogateescape')
            visible, spans = _decode_xml_runs_visible_chars(raw, runs, name, entities)
            unambiguous = []
            if has_legacy_cyrillic:
                unambiguous.extend(_get_cp1251_quoted_ends(visible))
                unambiguous.extend(m.span() for m in _CP1251_PUNCTUATION_COLLISION_RE.finditer(visible))
            else:
                unambiguous.extend(m.span() for m in _CP1251_NUMERO_COLLISION_RE.finditer(visible))
            if unambiguous:
                filtered = _mask_cp1251_visible_spans(legacy, spans, unambiguous)
                unambiguous_body = filtered.encode(name, 'surrogateescape')
                text = unambiguous_body.decode('utf-8', 'surrogateescape')
            else:
                filtered = legacy
            if has_legacy_cyrillic and has_two_plausible(text):
                nbsp_spans = [m.span() for m in _CP1251_AMBIGUOUS_NBSP_RE.finditer(visible)]
                if nbsp_spans:
                    relaxed = _mask_cp1251_visible_spans(filtered, spans, nbsp_spans)
                    text = relaxed.encode(name, 'surrogateescape').decode('utf-8', 'surrogateescape')
                    ambiguous_nbsp = True
            unmasked_quote_lookalike = bool(_CP1251_QUOTE_LOOKALIKE_RE.search(text))
        suspect = target is None and (has_two_plausible(text) or unmasked_quote_lookalike)
        if suspect and prose:
            mixed_prose = True
            return
        if not suspect and (not refused or prose):
            if not _INVALID_UTF8_BYTE_RE.search(text):
                if include_ambiguous and target is not None:
                    # Both readings are possible. Keep the declared label.
                    labels.append((begin, finish, target, {
                        'resource': resource, 'reason': 'ambiguous_mixed_encoding',
                        'label_position': position}))
                return
            problem = get_mixed_refusal(unambiguous_body)
            # A long legacy sibling must not hide a run that was already
            # mixed on its own. The repair still covers the whole element.
            if problem is None and len(runs) > 1:
                offset = 0
                for left, right in runs:
                    size = right - left
                    part = unambiguous_body[offset:offset + size]
                    offset += size + 1
                    reading = part.decode('utf-8', 'surrogateescape')
                    if _INVALID_UTF8_BYTE_RE.search(reading) and _UTF8_SEQUENCE_RE.search(reading):
                        problem = get_mixed_refusal(part)
                        if problem is not None:
                            break
            if problem is None:
                if ambiguous_nbsp:
                    ambiguous_prose = True
                return
            if prose:
                mixed_prose = True
                return
        if target is None:
            warning = {'resource': resource, 'reason': 'mixed_navigation_title', 'label_position': None}
        else:
            warning = {'resource': resource, 'reason': 'mixed_navigation_label',
                       'label_position': position}
        labels.append((begin, finish, target if target is not None else {}, warning))
        # One placeholder and one warning per title. Clear its other runs
        # without consuming the intervening links, tags or comments.
        labels.extend((left, right, {}, None) for left, right in runs[1:])

    def characters(data):
        nonlocal text_start
        if text_start is None and active is None and stack:
            text_start = parser.CurrentByteIndex

    def finish_text(*_):
        nonlocal text_start
        if text_start is not None:
            run = (text_start, parser.CurrentByteIndex)
            if region is not None:
                # Keep NCX indentation outside the text element.
                if raw[text_start:parser.CurrentByteIndex].strip():
                    region[2].append(run)
            elif scan_prose:
                record([run], None, prose=True)
            text_start = None

    def comment(data):
        finish_text()
        begin = parser.CurrentByteIndex + 4  # after <!--
        record([(begin, raw.index(b'-->', begin))], None)

    def instruction(target, data):
        finish_text()
        if scan_prose:
            begin = parser.CurrentByteIndex + 2  # after <?
            record([(begin, raw.index(b'?>', begin))], None, prose=True)

    def start(tag, attrs):
        nonlocal position, active, region
        finish_text()
        local = tag.rpartition(':')[2]
        parent = stack[-1] if stack else None
        if local in ('navPoint', 'pageTarget', 'navTarget'):
            points.append({})
        elif local == 'content' and points:
            points[-1]['href'] = attrs.get('src', '')
        if include_titles and attrs:
            # Consume whole quoted values so text resembling another
            # attribute cannot move the cut into an href.
            first = parser.CurrentByteIndex
            last, _ = _xml_start_tag_end(raw, first)
            for match in re.finditer(
                    rb"""(\s(title|aria-label|alt|content)\s*=\s*)?(?:"([^"]*)"|'([^']*)')""", raw[first:last]):
                title = match[1] and (match[2] != b'content' or local == 'meta')
                if title or scan_prose:
                    left, right = match.span(3 if match[3] is not None else 4)
                    # Other attributes may be identifiers or links. Refuse
                    # mixed bytes rather than replacing their values.
                    record([(first + left, first + right)], None, prose=not title)
        if active is None and (local == 'a' or (
                local == 'span' and parent == 'li') or (
                local == 'text' and parent == 'navLabel')):
            position += 1
            begin, empty = _xml_start_tag_end(raw, parser.CurrentByteIndex)
            if not empty:
                target = points[-1] if local == 'text' and points else attrs
                active = (len(stack), begin, target)
        elif include_titles and region is None and active is None:
            if local in ('title', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'docTitle', 'docAuthor'):
                region = (len(stack), False, [])
            elif scan_prose and local in ('p', 'navInfo'):
                region = (len(stack), True, [])
        stack.append(local)

    def end(tag):
        nonlocal active, region
        finish_text()
        if region is not None and region[0] == len(stack) - 1:
            _, prose, runs = region
            record(runs, None, prose=prose)
            region = None
        if stack.pop() in ('navPoint', 'pageTarget', 'navTarget'):
            points.pop()
        if active is None or len(stack) != active[0]:
            return
        _, begin, target = active
        active = None
        record([(begin, parser.CurrentByteIndex)], target)

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    if include_titles:
        parser.EntityDeclHandler = record_letter
        parser.CharacterDataHandler = characters
        parser.CommentHandler = comment
        parser.ProcessingInstructionHandler = instruction
        parser.StartCdataSectionHandler = finish_text
        parser.EndCdataSectionHandler = finish_text
    parser.DefaultHandler = lambda data: None  # Do not expand internal entities into markup.
    try:
        parser.Parse(raw, True)
    except expat.ExpatError:
        return []  # Leave malformed documents to the existing XML refusal.
    # A whole-member refusal already protects unchanged prose. A repair
    # can change that vote, and a legacy majority can mask a single node.
    if exporting and mixed_prose and (not refused or labels):
        raise _get_encoding_contradiction(declared.decode('ascii'), resource, mixed=True, legacy_run=not refused)
    if ambiguous_prose and not mixed_prose and on_ambiguous is not None:
        on_ambiguous({'resource': resource, 'reason': 'ambiguous_navigation_encoding'})
    return labels


def get_ncx_point_target(point):
    """Only a navPoint's own navLabel and content describe its target."""
    text = point.find('{*}navLabel/{*}text')
    content = point.find('{*}content')
    label = ' '.join(''.join(text.itertext()).split()) if text is not None else ''
    return label, content.get('src') if content is not None else None


def get_chinese_navigation_encoding(utf8, declared):
    """Compare all differing labels together. Only a CJK tie admits a package vote."""
    def profile(text):
        common = total = 0
        foreign = foreign_letter = False
        for char in text:
            if char.isascii() or re.fullmatch(
                    r'[·°¨™□\u2010-\u2027\u2160-\u217f\u3000-\u303f\uff01-\uff65]', char):
                continue
            if not ('\u3400' <= char <= '\u4dbf' or '\u4e00' <= char <= '\u9fff'):
                foreign = True
                foreign_letter = foreign_letter or char.isalpha()
                continue
            total += 1
            # GB2312 rows 16 through 55 contain the Level 1 ideographs.
            if 0xb0 <= char.encode('gb2312', 'replace')[0] <= 0xd7:
                common += 1
        if foreign:
            return None, bool(total and foreign_letter), total
        return (common / total if total else 0), False, total

    u, mixed, utf8_ideographs = profile(utf8)
    g, _, _ = profile(declared)
    if u is None or g is None:
        # A mixed UTF-8 title such as 爱α恨 is plausible. Keep the
        # declaration with a warning, unlike the non-CJK reading of 目录.
        if mixed or (u is None and g is None):
            return None
        return 'declared' if u is None else 'utf-8'
    # Shared ASCII (such as a chapter number) is neutral. A GBK trail
    # byte that turns into a new ASCII letter is not an all-Chinese tie.
    if utf8.encode('ascii', 'ignore') != declared.encode('ascii', 'ignore'):
        return None
    # A partial Level 1 share can favor the wrong reading in either
    # direction. Keep the winner but warn unless every ideograph is common.
    if u >= 0.5 and u - g >= 0.25:
        return 'utf-8' if u == 1 else 'utf-8_by_tier'
    if g >= 0.5 and g - u >= 0.25:
        # UTF-8 punctuation alone has no share to compare. A middle dot
        # between ASCII words would otherwise silently become GBK 路.
        return 'declared' if g == 1 and utf8_ideographs else 'declared_by_tier'
    return 'tie'


_NAVIGATION_SKIP_TAGS = ('script', 'style', 'template')
_CSS_ASCII_LOWER = str.maketrans('ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz')
_CSS_WHITESPACE = ' \t\n\r\f'
_CSS_DISPLAY_SINGLE = frozenset({
    'none', 'contents', 'block', 'inline', 'inline-block', 'flow', 'flow-root',
    'table', 'inline-table', 'flex', 'inline-flex', 'grid', 'inline-grid',
    'ruby', 'ruby-text', 'list-item', 'table-row-group', 'table-header-group',
    'table-footer-group', 'table-row', 'table-cell', 'table-column-group',
    'table-column', 'table-caption', 'math', 'initial', 'inherit', 'unset',
    'revert', 'revert-layer', '-webkit-box', '-webkit-inline-box',
    '-webkit-flex', '-webkit-inline-flex',
})
_CSS_DISPLAY_OUTSIDE = frozenset({'block', 'inline'})
_CSS_DISPLAY_INSIDE = frozenset({'flow', 'flow-root', 'table', 'flex', 'grid', 'ruby'})


def _is_valid_css_display_value(keywords):
    """Validate CSS Display Level 3 single- and multi-keyword display values."""
    if len(keywords) == 1:
        return keywords[0] in _CSS_DISPLAY_SINGLE
    outside = inside = None
    list_item = False
    for kw in keywords:
        if kw in _CSS_DISPLAY_OUTSIDE and outside is None:
            outside = kw
        elif kw in _CSS_DISPLAY_INSIDE and inside is None:
            inside = kw
        elif kw == 'list-item' and not list_item:
            list_item = True
        else:
            return False
    return not (list_item and inside not in (None, 'flow', 'flow-root'))


def _read_css_escape(style, i):
    """Decode a CSS backslash escape starting after ``\\`` at index ``i``."""
    n = len(style)
    hex_end = i
    while hex_end < n and hex_end - i < 6 and style[hex_end] in '0123456789abcdefABCDEF':
        hex_end += 1
    if hex_end > i:
        codepoint = int(style[i:hex_end], 16)
        if hex_end < n and style[hex_end] in _CSS_WHITESPACE:
            hex_end += 2 if style[hex_end:hex_end + 2] == '\r\n' else 1
        if codepoint == 0 or codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
            return '\ufffd', hex_end
        return chr(codepoint), hex_end
    return style[i], i + 1


def _skip_css_string(style, i):
    """Advance past a CSS quoted string starting at quote index ``i``."""
    quote = style[i]
    i += 1
    n = len(style)
    while i < n:
        ch = style[i]
        if ch == '\\':
            i += 3 if style[i + 1:i + 3] == '\r\n' else 2
            continue
        if ch == quote:
            return i + 1
        if ch in '\n\r\f':
            return i
        i += 1
    return n


def _is_css_ident_start(style, i):
    n = len(style)
    ch = style[i]
    if ch == '\\':
        return i + 1 < n and style[i + 1] not in '\n\r\f'
    if ch == '-':
        nxt = style[i + 1:i + 2]
        if nxt == '\\':
            return i + 2 < n and style[i + 2] not in '\n\r\f'
        return bool(nxt) and (nxt in '-_' or (nxt.isascii() and nxt.isalpha()) or ord(nxt) >= 0x80)
    return ch == '_' or (ch.isascii() and ch.isalpha()) or ord(ch) >= 0x80


def _read_css_ident(style, i):
    n = len(style)
    out = []
    while i < n:
        ch = style[i]
        if ch == '\\' and i + 1 < n and style[i + 1] not in '\n\r\f':
            decoded, i = _read_css_escape(style, i + 1)
            out.append(decoded)
        elif ch in '_-' or (ch.isascii() and ch.isalnum()) or ord(ch) >= 0x80:
            out.append(ch)
            i += 1
        else:
            break
    return ''.join(out).translate(_CSS_ASCII_LOWER), i


def _skip_css_unquoted_url(style, i):
    """Advance past an unquoted CSS ``url(...)`` payload starting after ``(``."""
    n = len(style)
    while i < n:
        if style[i] == ')':
            return i + 1
        i += 2 if style[i] == '\\' else 1
    return n


def _iter_css_inline_declarations(style):
    """Yield top-level inline CSS declarations as ``(kind, value)`` token lists."""
    n = len(style)
    i = 0
    stack = []
    tokens = []
    closers = {'(': ')', '[': ']', '{': '}'}
    while i < n:
        ch = style[i]
        if ch in _CSS_WHITESPACE:
            i += 1
        elif ch == '/' and style[i + 1:i + 2] == '*':
            end = style.find('*/', i + 2)
            i = n if end == -1 else end + 2
        elif ch in ('"', "'"):
            i = _skip_css_string(style, i)
            if not stack:
                tokens.append(('other', ch))
        elif ch == '@' and i + 1 < n and _is_css_ident_start(style, i + 1):
            _, i = _read_css_ident(style, i + 1)
            if not stack:
                tokens.append(('other', '@'))
        elif ch == '#' and i + 1 < n and _is_css_ident_start(style, i + 1):
            _, i = _read_css_ident(style, i + 1)
            if not stack:
                tokens.append(('other', '#'))
        elif '0' <= ch <= '9':
            while i < n and '0' <= style[i] <= '9':
                i += 1
            if i < n and _is_css_ident_start(style, i):
                _, i = _read_css_ident(style, i)
            if not stack:
                tokens.append(('other', '0'))
        elif _is_css_ident_start(style, i):
            ident, i = _read_css_ident(style, i)
            if i < n and style[i] == '(':
                if ident == 'url':
                    j = i + 1
                    while j < n and style[j] in _CSS_WHITESPACE:
                        j += 1
                    if j >= n or style[j] not in ('"', "'"):
                        i = _skip_css_unquoted_url(style, j)
                        if not stack:
                            tokens.append(('other', 'url'))
                        continue
                if not stack:
                    tokens.append(('other', '('))
                stack.append(')')
                i += 1
            elif not stack:
                tokens.append(('ident', ident))
        elif ch in closers:
            if not stack:
                tokens.append(('other', ch))
            stack.append(closers[ch])
            i += 1
        elif stack and ch == stack[-1]:
            stack.pop()
            i += 1
            if not stack and ch == '}' and tokens and tokens[0] == ('other', '@'):
                tokens = []
        elif stack:
            i += 1
        elif ch == ';':
            if tokens:
                yield tokens
                tokens = []
            i += 1
        elif ch == ':':
            tokens.append(('colon', ':'))
            i += 1
        elif ch == '!':
            tokens.append(('bang', '!'))
            i += 1
        else:
            tokens.append(('other', ch))
            i += 1
    if tokens:
        yield tokens


def _is_navigation_display_none(node):
    """Resolve inline CSS ``display`` using CSS Syntax Level 3 tokenization."""
    style = node.get('style', '')
    if not style:
        return False
    normal = None
    important_val = None
    for tokens in _iter_css_inline_declarations(style):
        if len(tokens) < 3 or tokens[0] != ('ident', 'display') or tokens[1][0] != 'colon':
            continue
        value_tokens = tokens[2:]
        important = (len(value_tokens) >= 2 and value_tokens[-2][0] == 'bang'
                     and value_tokens[-1] == ('ident', 'important'))
        if important:
            value_tokens = value_tokens[:-2]
        if not value_tokens:
            continue
        keywords = tuple(val for _, val in value_tokens)
        if not _is_valid_css_display_value(keywords):
            continue
        if important:
            important_val = keywords[0]
        else:
            normal = keywords[0]
    winner = important_val if important_val is not None else normal
    return winner == 'none'


def _iter_visible_navigation_elements(node):
    """Yield elements in document order, skipping inline ``display: none`` subtrees."""
    stack = [node]
    while stack:
        current = stack.pop()
        if _is_navigation_display_none(current):
            continue
        yield current
        stack.extend(reversed(list(current)))


def _get_visible_navigation_text(node):
    """Return text under ``node``, skipping inline ``display: none`` subtrees."""
    parts = []
    # Stack items: (element, include_tail) or (None, tail_text).
    stack = [(node, False)]
    while stack:
        current, include_tail = stack.pop()
        if current is None:
            parts.append(include_tail)
            continue
        if include_tail and current.tail:
            stack.append((None, current.tail))
        if _is_navigation_display_none(current):
            continue
        if current.text:
            parts.append(current.text)
        for child in reversed(list(current)):
            stack.append((child, True))
    return ''.join(parts)


EPUB_HEADING_TAGS = frozenset(('h1', 'h2', 'h3', 'h4', 'h5', 'h6'))
_MAX_NAVIGATION_DEPTH = 64
# NCX fill serializes the retained page recursively, including landmark layout.
_MAX_LANDMARK_LAYOUT_DEPTH = 256
_EPUB_OPS_NS = 'http://www.idpf.org/2007/ops'
_EPUB_TYPE = f'{{{_EPUB_OPS_NS}}}type'
_MAX_NAVIGATION_TEXT_WORK = 8 * 1024**2


# Each enclosing label reads the same descendants again. Bound those repeated
# reads without limiting the depth of ordinary navigation markup (#4162).
_NAVIGATION_LABEL_TAGS = EPUB_HEADING_TAGS | {'a', 'docTitle', 'docAuthor', 'text'}
_MAX_NAVIGATION_LABEL_NESTING = 8


class _NavigationLabelLimit(EpubMarkupRefusal):
    """Refuse repeated text collection without changing the original encoding."""


def is_epub_navigation_text_bounded(root, *, label_scope=None, limit_depth=True):
    try:
        _check_navigation_text_limits(root, label_scope=label_scope, limit_depth=limit_depth)
    except EpubMarkupRefusal:
        return False
    return True


def _check_navigation_text_limits(root, *, label_scope=None, limit_depth=True, allow_landmarks=False):
    """Bound text collection for a TOC or for specified evidence subtrees.

    With a label_scope, element depth and text work start at the matching
    evidence element. The archive reader bounds the surrounding layout.
    A child's tail belongs to its parent. Pass limit_depth=False if the caller
    reads text without recursion and only repeated text can cost time.
    """
    stack = [(iter((root,)), 0, 0)]
    work = 0
    while stack:
        children, enclosing, parent_depth = stack[-1]
        node = next(children, None)
        if node is None:
            stack.pop()
            continue
        tag = node.tag.rpartition('}')[2]
        if label_scope is None:
            label = tag in _NAVIGATION_LABEL_TAGS
        else:
            label = label_scope(node, tag)
        labels = enclosing + label
        depth = parent_depth + 1 if label_scope is None or labels else 0
        if labels > _MAX_NAVIGATION_LABEL_NESTING:
            raise _NavigationLabelLimit('EPUB navigation exceeds its text collection limits.')
        # A page awaiting NCX fill can already contain landmarks. Count all
        # work there, but start depth at each label or nested untyped list.
        if allow_landmarks and not labels:
            if tag == 'nav' and 'landmarks' in split_xml_tokens(node.get(_EPUB_TYPE)):
                depth = 0
            elif node is not root and not parent_depth and tag != 'nav':
                depth = 0
        if depth or allow_landmarks:
            work += max(1, labels) * (1 + len(node.text or ''))
        if node is not root and (parent_depth or allow_landmarks):
            work += max(1, enclosing) * len(node.tail or '')
        if ((limit_depth and depth > _MAX_NAVIGATION_DEPTH) or work > _MAX_NAVIGATION_TEXT_WORK
                or (allow_landmarks and len(stack) > _MAX_LANDMARK_LAYOUT_DEPTH)):
            raise EpubMarkupRefusal('EPUB navigation exceeds its text collection limits.')
        if len(node):
            stack.append((iter(node), labels, depth))


def _get_bounded_toc_navigation(root, *alternate_readings):
    """Bound the selected contents, or the whole page if no reading has a TOC.

    A GBK trail byte can swallow a CDATA terminator and hide a UTF-8 TOC
    even when both readings decode strictly. Check every list that could
    supply labels. An NCX always supplies its own labels, even with a nav.
    """
    readings = (root, *alternate_readings)
    contents = []
    for page in readings:
        selected = page if page.tag.rpartition('}')[2] == 'ncx' else get_toc_navigation(page)
        if selected is not None:
            contents.append(selected)
    for scope in contents or readings:
        _check_navigation_text_limits(scope, allow_landmarks=not contents)
    return contents[0] if contents and is_toc_navigation(contents[0]) else None


def _is_legacy_navigation_structure_readable(raw):
    """Require a bounded XML reading before attempting legacy label recovery."""
    encoding, usable = _decode_head_encoding(raw)
    if usable and _get_epub_legacy_encoding(raw) is None:
        return True
    # Replacement decoding is only for counting markup around damaged bytes.
    # Never let a lossy reading override a strictly decodable XML document.
    readings = (encoding, 'utf-8-sig') if usable and not raw.isascii() else (encoding,)
    for errors in ('strict', 'replace'):
        roots = []
        undecodable = []
        for codec in readings:
            try:
                # The archive member is bounded. Expat cannot stream every legacy codec.
                roots.append(ET.fromstring(raw.decode(codec, errors)))  # nosec B314
            except UnicodeDecodeError:
                undecodable.append(codec)
            except ET.ParseError:
                continue
        if roots:
            _get_bounded_toc_navigation(*roots)
            return True
        readings = undecodable
    try:
        _check_retained_epub_xml_declaration(raw)
    except ValueError:
        # Let existing readers handle malformed declarations as before.
        return True
    return False


def _get_visible_navigation_root(text, *, omit_xhtml_head=False, omit_excess_headings=False):
    """Check label nesting during the cut, before building the tree for either reading."""
    visible = cut_xml_subtrees(text, skip_tags=_NAVIGATION_SKIP_TAGS, omit_xhtml_head=omit_xhtml_head,
                               limit_navigation_labels=True, omit_excess_headings=omit_excess_headings).visible
    # The caller bounds the member. Parse Unicode so Expat need not stream GBK.
    return ET.fromstring(visible)  # nosec B314


def _get_navigation_headings_and_labels(text, *, optional_headings=False):
    """Return visible headings and label/target pairs in document order."""
    root = _get_visible_navigation_root(text, omit_xhtml_head=True, omit_excess_headings=optional_headings)
    nav = _get_bounded_toc_navigation(root)
    if nav is not None:
        headings = []
        if is_epub_navigation_text_bounded(root, limit_depth=False, label_scope=lambda _, tag: tag in EPUB_HEADING_TAGS):
            headings = [_get_visible_navigation_text(node) for node in _iter_visible_navigation_elements(root)
                        if node.tag.rsplit('}', 1)[-1] in EPUB_HEADING_TAGS]
        labels = [(''.join(link.itertext()), link.get('href'), True)
                  for link in nav.findall('.//{*}a') if link.get('href')]
        return headings, labels
    headings = [''.join(node.itertext()) for tag in ('docTitle', 'docAuthor')
                for node in root.findall(f'.//{{*}}{tag}')]
    labels = [(*get_ncx_point_target(point), False) for point in root.findall('.//{*}navPoint')]
    return headings, labels


def _get_japanese_common_profile(text):
    """Return ``(common_share, common_count)`` over non-ASCII Japanese characters."""
    common = total = 0
    for char in text:
        if char.isascii() or '\u3000' <= char <= '\u303f':
            continue
        total += 1
        if '\u3040' <= char <= '\u30ff':
            common += 1
        elif '\u4e00' <= char <= '\u9fff':
            encoded = char.encode('cp932', 'ignore')
            if len(encoded) == 2 and 0x889F <= ((encoded[0] << 8) | encoded[1]) <= 0x9872:
                common += 1
    return (common / total if total else 0.0), common


def _is_short_cp1251_cyrillic_tie(utf8, declared):
    """Preserve short cp1251 Cyrillic ties (С…, Её) without hiding Latin UTF-8 (À la porte)."""
    if re.search(r'[^\x00-\x7f]{2}', utf8):
        return False
    try:
        u_root = _get_visible_navigation_root(utf8)
        _get_bounded_toc_navigation(u_root)
        d_root = _get_visible_navigation_root(declared)
        _get_bounded_toc_navigation(d_root)
    except (ValueError, ET.ParseError, expat.ExpatError):
        return False
    tags = frozenset({'a', 'text', 'p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'title', 'navInfo'})

    def non_ascii_blocks(root):
        blocks = []
        for node in root.iter():
            if node.tag.rsplit('}', 1)[-1] not in tags:
                continue
            if any(child is not node and child.tag.rsplit('}', 1)[-1] in tags for child in node.iter()):
                continue
            block = ''.join(node.itertext())
            if not block.isascii():
                blocks.append(block)
        return blocks

    u_blocks = non_ascii_blocks(u_root)
    d_blocks = non_ascii_blocks(d_root)
    if not u_blocks or len(u_blocks) != len(d_blocks):
        return False
    total_non_ascii = sum(1 for c in ''.join(d_root.itertext()) if not c.isascii())
    if sum(1 for block in d_blocks for c in block if not c.isascii()) != total_non_ascii:
        return False
    if all(re.fullmatch(r'[\x00-\x7f]*[\u0400-\u04ff][\x00-\x7f]*', u) for u in u_blocks):
        return len(set(_UTF8_SEQUENCE_RE.findall(utf8))) == 1
    return all(
        re.fullmatch(r'[\x00-\x7f]*[^\x00-\x7f][\x00-\x7f]*', u)
        and not re.search(r'[\u0400-\u04ff]', u)
        # A separated prefix such as "Part 1: " is shared by both
        # readings. Adjacent Latin letters or a continuation like
        # " la porte" give the UTF-8 reading independent support.
        and re.fullmatch(r'[\x00-\x7f]*(?<![A-Za-z])[\u0400-\u04ff]{2}[\x00-\x7f]*', d)
        and not re.search(r'[^\x00-\x7f].*[A-Za-z]', d, re.DOTALL)
        for u, d in zip(u_blocks, d_blocks, strict=True)
    )


def _get_navigation_reading(raw, resource, evidence, *, exporting, retained_only=False):
    """Choose one reading for narration, generated links and retained copies."""
    name = _get_epub_legacy_encoding(raw)
    bom = get_epub_xml_parser_encoding(raw)
    if bom:
        # Expat already honours the BOM at import. Normalize only the copy
        # used to generate links, never an unchanged retained NCX.
        if not exporting or retained_only or not get_epub_declared_encoding(raw)[0]:
            return raw, []
    elif not name:
        # Recover a genuinely unknown EncName, never known Python transforms,
        # mismatched UTF-16/32 or a declaration superseded by a BOM.
        label = get_epub_declared_encoding(raw)[0]
        if not label or not raw.startswith(b'<?xml'):
            return raw, []
        try:
            codec = codecs.lookup(label)
        except LookupError:
            pass
        except ValueError:
            return raw, []
        else:
            # An ASCII XML prefix rules out both byte orders of UTF-16.
            if codec.name.startswith('utf-16'):
                if exporting:
                    raise EpubMarkupRefusal(
                        f'EPUB resource declares {label} but lacks UTF-16 markup bytes. '
                        f'Correct the XML encoding declaration: {resource!r}')
                return None, []
            return raw, []
    try:
        _check_retained_epub_xml_declaration(raw)
    except ValueError:
        return raw, []
    refusal = _get_contradicted_declaration_refusal(raw, resource)
    if name in _LATIN_EPUB_CODECS:
        recovered = get_epub_utf8_recovery(raw, navigation_refusal=refusal if exporting else None)
        if recovered is not None:
            return recovered, []
    multibyte = name and _get_utf8_contradiction_threshold(name) == _UTF8_CONTRADICTION_MIN_SEQUENCES
    declared = None
    if multibyte:
        try:
            # Use the guarded cp932 codec selected by the shared decoder.
            declared = raw.decode(_decode_head_encoding(raw)[0])
        except UnicodeDecodeError:
            if retained_only:
                return raw, []
    try:
        utf8 = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        if exporting and refusal is not None:
            raise refusal from None
        if declared is None:
            return raw, []
        utf8 = None

    # Check distinct visible Japanese label evidence consistently across
    # the document cutoff so repeating a small set of ambiguous labels
    # cannot silently replace valid declared titles.
    if declared is not None and (utf8 is None or refusal is None or name in ('shift_jis', 'cp932')):
        if utf8 is not None and name in ('gbk', 'gb18030', 'shift_jis', 'cp932'):
            short = _get_short_navigation_reading(
                raw, resource, evidence, utf8, declared, name, exporting=exporting,
                above_threshold=refusal is not None)
            if short is not None:
                return short
        elif utf8 is None or refusal is None:
            # Expat cannot stream a multibyte NCX. Only its parser copy changes.
            if exporting:
                return raw, []
            return encode_epub_markup_as_utf8(declared, preserve_declaration_limit=True), []
    if name and not multibyte:
        if refusal is None or retained_only:
            return raw, []
        # A single sequence may be a Cyrillic capital and punctuation (С…)
        # or pure two-letter Cyrillic labels (Её, even repeated). Keep
        # Я… vs U+07C5 and mixed Cyrillic+Latin labels like À la porte refused.
        if name == 'cp1251':
            try:
                declared = raw.decode(name)
            except UnicodeDecodeError:
                pass  # Only UTF-8 decodes, for example И (D0 98).
            else:
                if _is_short_cp1251_cyrillic_tie(utf8, declared):
                    warnings = [{'resource': resource, 'reason': 'ambiguous_navigation_encoding'}]
                    if exporting:
                        return raw, warnings
                    return encode_epub_markup_as_utf8(declared, preserve_declaration_limit=True), warnings
        # A single cross-script pair can still be a coincidence. Require
        # independent Latin letters across distinct visible heading/label words
        # before accepting a Latin UTF-8 title.
        latin = False
        if name == 'cp1251' and _is_epub_utf8_reading_plausible(utf8, 'cp1252'):
            try:
                headings, links = _get_navigation_headings_and_labels(utf8)
                texts = headings + [link[0] for link in links]
            except (ValueError, ET.ParseError, expat.ExpatError):
                texts = []
            words = {word.casefold() for text in texts for word in re.findall(r'[^\W\d_]+', text)
                     if any(not c.isascii() and c.isalpha() for c in word)}
            latin = sum(1 for word in words for c in word if not c.isascii() and c.isalpha()) >= 2
        if not latin and not _is_epub_utf8_reading_plausible(utf8, name):
            if exporting:
                raise refusal
            return raw, []
    warnings = [] if exporting or raw.isascii() else [{'resource': resource, 'reason': 'recovered_utf8'}]
    return encode_epub_markup_as_utf8(utf8, preserve_declaration_limit=True), warnings


def _get_short_navigation_reading(raw, resource, evidence, utf8, declared, name, *, exporting,
                                  above_threshold=False):
    """Resolve short navigation labels when both readings are strict."""
    try:
        # Chinese readings use link labels and chapter evidence. A deeply
        # nested page heading beside the TOC must not hide the links.
        optional = name in ('gbk', 'gb18030')
        headings, links = _get_navigation_headings_and_labels(utf8, optional_headings=optional)
        declared_headings, declared_links = _get_navigation_headings_and_labels(declared, optional_headings=optional)
        pairs = [(u, g) for u, g in zip(links, declared_links, strict=True) if u[0] != g[0]]
        differing_headings = [u for u, g in zip(headings, declared_headings, strict=True) if u != g]
    except (ValueError, ET.ParseError, expat.ExpatError):
        return None if above_threshold else (raw, [])
    if not pairs:
        if above_threshold:
            return None
        if exporting:
            return raw, []
        return encode_epub_markup_as_utf8(declared, preserve_declaration_limit=True), []
    if name in ('shift_jis', 'cp932'):
        # Different targets or chapter numbers do not make the same
        # byte collision independent evidence for UTF-8.
        readings = {(''.join(_UTF8_SEQUENCE_RE.findall(u[0])), ''.join(_UTF8_SEQUENCE_RE.findall(g[0])))
                    for u, g in pairs}
        # Refuse clear UTF-8 Japanese labels (common kana or JIS Level 1
        # kanji outscoring the declared reading) unless at least eight
        # distinct non-ASCII characters justify recovery. Preserve
        # ambiguous dual-decoding ties such as Shift_JIS 讀･ vs UTF-8 椥
        # with a warning across all TOC lengths.
        u_text = ''.join(u for u, _ in readings)
        u_share, u_common = _get_japanese_common_profile(u_text)
        d_share, _ = _get_japanese_common_profile(''.join(g for _, g in readings))
        if u_common >= 2 and u_share >= 0.5 and u_share - d_share >= 0.25:
            # Only a heading that differs between readings can corroborate
            # the labels. Repeated characters and chapter numbers add nothing.
            distinct = set(u_text)
            for heading in differing_headings:
                distinct.update(re.findall(r'[\u3040-\u30ff\u4e00-\u9fff]', heading))
            if len(distinct) >= _UTF8_CONTRADICTION_MIN_SEQUENCES:
                return None
            if exporting:
                raise _get_encoding_contradiction(get_epub_declared_encoding(raw)[0], resource, mixed=False)
            return None, []
        choice = None
    else:
        choice = evidence.get_heading_choice(resource, pairs) if evidence else None
        if choice is None:
            labels = ''.join(u[0] for u, _ in pairs)
            choice = get_chinese_navigation_encoding(labels, ''.join(g[0] for _, g in pairs))
        if choice == 'tie':
            choice = evidence.package_choice if evidence else None
    warnings = []
    if choice in (None, 'declared_by_tier', 'utf-8_by_tier'):
        warnings.append({'resource': resource, 'reason': 'ambiguous_navigation_encoding'})
        choice = 'utf-8' if choice == 'utf-8_by_tier' else 'declared'
    # Expat cannot stream GBK on NCX import. Keep original legacy bytes in
    # the published NCX, even when import needs a UTF-8 copy for the parser.
    if choice != 'utf-8' and exporting:
        return raw, warnings
    text = utf8 if choice == 'utf-8' else declared
    return encode_epub_markup_as_utf8(text, preserve_declaration_limit=True), warnings


def _is_damaged_navigation_bounded(raw):
    """Count markup a link repair would erase, even with an unbound prefix.

    Use the mixed-label reader's byte-preserving Expat view for limits only.
    Neither names nor text from this tree are used to recover a title.
    """
    tree = ET.TreeBuilder()
    parser = expat.ParserCreate('iso-8859-1')
    current_ns = {}
    ns_undo_stack = []

    def start(name, attrs):
        undo = None
        for key, value in attrs.items():
            if key.startswith('xmlns:'):
                if undo is None:
                    undo = []
                prefix = key[6:]
                undo.append((prefix, current_ns.get(prefix, _NS_ABSENT)))
                current_ns[prefix] = value
        ns_undo_stack.append(undo)
        local = name.rpartition(':')[2]
        keep = {}
        if local == 'nav':
            for key, value in attrs.items():
                prefix, sep, attr_local = key.rpartition(':')
                if sep and attr_local == 'type' and current_ns.get(prefix) == _EPUB_OPS_NS:
                    keep[_EPUB_TYPE] = value
                    break
        tree.start(local, keep)

    def end(name):
        undo = ns_undo_stack.pop()
        if undo is not None:
            for prefix, previous in reversed(undo):
                if previous is _NS_ABSENT:
                    current_ns.pop(prefix, None)
                else:
                    current_ns[prefix] = previous
        tree.end(name.rpartition(':')[2])

    parser.DefaultHandler = lambda data: None  # Never expand internal entities into markup.
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = tree.data
    try:
        parser.Parse(raw, True)
    except expat.ExpatError:
        return False
    try:
        _get_bounded_toc_navigation(tree.close())
    except EpubMarkupRefusal:
        return False
    return True


def _get_checked_navigation_labels(raw, resource, *, exporting, on_ambiguous, retained_only=False):
    """Return safe label repairs, or None if the contents remain unreadable."""
    # Retained NCX files need no label collection for unmixed single-byte
    # text. Still check the declaration and any UTF-8 recovery for publication.
    if retained_only:
        name = _get_epub_legacy_encoding(raw)
        if (name and _get_utf8_contradiction_threshold(name) == _UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE
                and not _has_mixed_navigation_bytes(raw)):
            return []
    readable = _is_legacy_navigation_structure_readable(raw)
    if not readable and not (_has_mixed_navigation_bytes(raw) and _is_damaged_navigation_bounded(raw)):
        return None
    labels = get_epub_mixed_navigation_labels(
        raw, resource, include_titles=True, exporting=exporting,
        include_ambiguous=not exporting, on_ambiguous=on_ambiguous)
    if not readable:
        # A damaged title can hold the only XML fault. Check the structure
        # again with just the actual repairs. Ambiguous labels stay intact.
        repairs = [row for row in labels
                   if row[3] is None or row[3]['reason'] != 'ambiguous_mixed_encoding']
        if not repairs or not _is_legacy_navigation_structure_readable(_replace_navigation_text(raw, repairs, None)):
            return None
    return labels


def get_epub_navigation_import_bytes(raw, resource, *, evidence=None):
    """Keep links around mixed titles, but never narrate a mixed label."""
    ambiguous = []
    try:
        labels = _get_checked_navigation_labels(raw, resource, exporting=False, on_ambiguous=ambiguous.append)
        if labels is None:
            return None, []
    except _NavigationLabelLimit:
        # Keep the declared reading without collecting overlapping labels.
        # The package reader checks the TOC before it can use any of them.
        return raw, []
    except EpubMarkupRefusal:
        return None, []
    warnings = [warning for *_, warning in labels if warning is not None]
    if any(warning['reason'] == 'mixed_navigation_label' for warning in warnings):
        return None, warnings
    titles = [row for row in labels if row[3] is None or row[3]['label_position'] is None]
    # As on export, decide the encoding after replacing damaged headings.
    # The removed title may have held the last non-UTF-8 byte.
    repaired = _replace_navigation_text(raw, titles, None)
    reading, notices = _get_navigation_reading(repaired, resource, evidence, exporting=False)
    if notices:
        warnings = [w for w in warnings if w['reason'] != 'ambiguous_mixed_encoding']
    elif reading is not None and ambiguous:
        notices = ambiguous
    return reading, warnings + notices


def _replace_navigation_text(raw, labels, replacement_title):
    if labels:
        pieces = []
        cursor = 0
        for begin, end, target, warning in sorted(labels, key=lambda row: row[0]):
            if begin < cursor:
                continue  # The containing label already replaced this title.
            if warning is None:
                pieces.append(raw[cursor:begin])
                cursor = end
                continue
            title = replacement_title(target.get('href', ''), warning) if replacement_title else None
            if warning['label_position'] is not None:
                title = title or f"Section {warning['label_position']}"
            else:
                title = 'Navigation'
            pieces.extend((raw[cursor:begin], escape(title).encode('ascii', 'xmlcharrefreplace')))
            cursor = end
        pieces.append(raw[cursor:])
        raw = b''.join(pieces)
    return raw


def get_epub_navigation_export_bytes(raw, resource=None, *, replacement_title=None,
                                     retained_only=False, evidence=None, on_warning=None):
    """Prepare navigation text for the retained book and any generated nav.

    Use the same navigation readings as narration. Replace mixed titles
    with a safe placeholder and refuse damaged prose or structural values.
    """
    # A repaired link does not establish the encoding of the rest of the file.
    ambiguous = []
    labels = _get_checked_navigation_labels(
        raw, resource, exporting=True, on_ambiguous=ambiguous.append, retained_only=retained_only)
    if labels is None:
        return raw  # The retained XML reader owns structural refusals.
    raw = _replace_navigation_text(raw, labels, replacement_title)
    raw, warnings = _get_navigation_reading(
        raw, resource, evidence, exporting=True, retained_only=retained_only)
    if not warnings and ambiguous:
        warnings = ambiguous
    if on_warning:
        for warning in warnings:
            on_warning(warning)
    return raw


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


_XML_DECL_ENCODING_RE = re.compile(
    r'^(\s*<\?xml(?=\s)[^>]*?\bencoding\s*=\s*[\'"])([^\'"]*)([\'"])', re.ASCII)


def _normalize_xml_declaration_to_utf8(text: str) -> str:
    """Point a document's XML declaration at the UTF-8 it was read with.

    Only a real declaration is rewritten: ``<?xml-stylesheet ...?>`` is a
    processing instruction, not the declaration, even when it carries an
    ``encoding`` pseudo-attribute (review 3 N3).
    """
    if text.startswith('\ufeff'):
        text = text[1:]
    return _XML_DECL_ENCODING_RE.sub(r'\1utf-8\3', text, count=1)


def encode_epub_markup_as_utf8(text: str, *, preserve_declaration_limit=False) -> bytes:
    """Encode decoded EPUB markup as UTF-8 with a matching XML declaration.

    ``decode_epub_markup`` returns a chapter's own text and leaves the XML
    declaration naming its source codec. A caller that hands the text to a
    parser reading the declaration (``load_epub``'s hidden-subtree
    substitution and read-aloud's chapter tree reader) must therefore
    re-encode it: otherwise the parser decodes UTF-8 bytes as the old codec.
    One normaliser serves both (Rule 15); this changes only the declaration,
    never document text.

    Retained export validates the original declaration before decoding.
    With ``preserve_declaration_limit``, compact XML declaration whitespace
    if rewriting a short encoding name would push it past the byte limit.
    """
    text = _normalize_xml_declaration_to_utf8(text)
    if preserve_declaration_limit and len(text) > EPUB_XML_DECL_MAX_BYTES:
        # A validated declaration is ASCII and grows by at most the length of
        # the replacement name. The decoded body is outside this window.
        prolog = text[:EPUB_XML_DECL_MAX_BYTES + len('utf-8')]
        end, _unterminated = _find_epub_xml_declaration_span(prolog)
        if end is not None and end > EPUB_XML_DECL_MAX_BYTES:
            text = re.sub(r'[ \t\r\n]+', ' ', prolog[:end]) + text[end:]
    return text.encode('utf-8')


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


def cut_xml_subtrees(content, *, skip_tags=(), omit_hidden=True,
                     omit_processing_instructions=False, empty_cdata=False, plain_prefixes=False,
                     literal_entities=False, project_foreign=False,
                     doctype_hazard=None, on_element=None, omit_xhtml_head=False,
                     keep_subtree_at=None, relocate_element=None, limit_navigation_labels=False,
                     omit_excess_headings=False):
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
        nonlocal cursor
        if skip_set and not ignored_depth:
            candidate.extend(view[cursor:parser.CurrentByteIndex])
            cursor = parser.CurrentByteIndex + len(b'<![CDATA[')
        elif not ignored_depth and not html_cdata_depth:
            # Keep the delimiters: joining the surrounding character data
            # could manufacture a forbidden literal "]]>" in valid XML.
            candidate.extend(view[cursor:parser.CurrentByteIndex + len(b'<![CDATA[')])
            parser.CharacterDataHandler = None

    def end_cdata():
        nonlocal cursor, omitted
        if skip_set and not ignored_depth:
            end = parser.CurrentByteIndex
            candidate.extend(escape(data[cursor:end].decode('utf-8'), quote=False).encode('utf-8'))
            cursor = end + len(b']]>')
            omitted = True
        elif not ignored_depth and not html_cdata_depth:
            cursor = parser.CurrentByteIndex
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
        if empty_cdata and name.lower() in _HTML_CDATA_KEPT:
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
        if empty_cdata and name.lower() in _HTML_CDATA_KEPT:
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
                       project_foreign=False):
    """Project a whole chapter or its head body for the HTML tokenizers."""
    return cut_xml_subtrees(content, skip_tags=HTML_SKIPPED_TAGS, project_foreign=project_foreign,
                            omit_processing_instructions=True,
                            doctype_hazard=is_extraction_doctype_hazard,
                            omit_hidden=omit_hidden, omit_xhtml_head=omit_head,
                            keep_subtree_at=keep_subtree_at, on_element=on_element,
                            relocate_element=relocate_element)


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
    except (UnicodeEncodeError, UnicodeDecodeError, ValueError, TypeError,
            LookupError):
        return None


def _extract_bs4_visible_text(soup) -> str:
    """Join inline text literally. Separate blocks and projected graphic labels.

    Skip subtrees without calling decompose() so large chapters stay linear.
    A text/html item can include the whole head. Skip title like the importer
    does (#2369). The projection has already marked visible SVG titles as
    foreign text. XHTML CDATA reaches this walk as escaped text, so ignore
    CDATA nodes left by the HTML tokenizer.
    """
    string_types = soup.interesting_string_types or soup.MAIN_CONTENT_STRING_TYPES
    chunks = []
    ruby = None
    boundary = False
    stack = [(node, False) for node in reversed(soup.contents)]
    while stack:
        node, closing = stack.pop()
        if isinstance(node, NavigableString):
            # The collector decides what a ruby speaks. An rt or rp outside
            # one is ordinary text, as the other readers read it (#3298).
            if not (type(node) in string_types and type(node) is not CData
                    or isinstance(node, (RubyTextString, RubyParenthesisString))):
                continue
            text = str(node)
            if ruby is not None:
                ruby.add(text)
                continue
        else:
            name = getattr(node, 'name', None)
            if not isinstance(name, str) or name in HTML_SKIPPED_TAGS:
                continue
            if not closing:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(node.contents))
            if ruby is not None:
                if not closing:
                    ruby.start_tag(name)
                    continue
                if not ruby.end_tag(name):
                    continue
                text, ruby = ruby.get_spoken_text(), None
            else:
                if name == _RUBY_TAG and not closing:
                    ruby = _get_ruby_collector()
                if name in HTML_BLOCKS or name in HTML_CONTAINERS or name in ('br', 'hr', 'option', 'body'):
                    boundary = True
                continue
        if text:
            if chunks and (boundary or text.isspace() or chunks[-1].isspace()):
                chunks.append(' ')
            chunks.append(text)
            boundary = False
    return get_epub_word_text(''.join(chunks))


# ── Source loaders ─────────────────────────────────────────────────────────────
EPUB_MAX_ARCHIVE_BYTES = 512 * 1024**2
EPUB_MAX_MEMBERS = 10_000
EPUB_MAX_EXPANDED_BYTES = 256 * 1024**2
EPUB_MAX_EXPANSION_RATIO = 1_000


class EpubCorruptStreamError(zipfile.BadZipFile):
    """A ZIP member whose compressed data is corrupt."""


# Every error that means the archive itself is damaged: the ZIP structure
# (EpubCorruptStreamError is a BadZipFile) or a DEFLATE or LZMA member stream.
# zipfile imports both codecs optionally. Storage errors stay OSError.
EPUB_CORRUPT_ARCHIVE_ERRORS = (zipfile.BadZipFile,) + tuple(
    codec_error for codec_error in (getattr(zipfile.zlib, 'error', None),
                                    getattr(zipfile.lzma, 'LZMAError', None))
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


def validate_epub_archive(path: str | BinaryIO, *, archive_bytes: bytes | None = None) -> None:
    """Reject EPUBs that would exhaust memory before either parser sees them."""
    if archive_bytes is not None and not isinstance(archive_bytes, bytes):
        raise ValueError("captured EPUB archive must be bytes")
    if archive_bytes is not None:
        size = len(archive_bytes)
    elif not isinstance(path, (str, os.PathLike, bytes)):
        size = os.fstat(path.fileno()).st_size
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
            if member.is_dir():
                continue
            ratio = member.file_size / max(1, member.compress_size)
            if ratio > EPUB_MAX_EXPANSION_RATIO:
                raise ValueError("EPUB archive has an excessive expansion ratio")
            member_expanded = 0
            with archive.open(member) as content:
                while chunk := read_epub_member_chunk(content, member, 64 * 1024):
                    member_expanded += len(chunk)
                    expanded += len(chunk)
                    if expanded > EPUB_MAX_EXPANDED_BYTES:
                        raise ValueError("EPUB archive expands beyond 256 MB")
                    if member_expanded / max(1, member.compress_size) > EPUB_MAX_EXPANSION_RATIO:
                        raise ValueError("EPUB archive has an excessive expansion ratio")


# EPUB 3 calls manifest `properties` a space-separated list; XML separates the
# tokens with space, tab, CR or LF. str.split() would also split on NBSP and
# other Unicode spaces, which that grammar does not treat as separators. Form
# feed is kept for tolerance even though XML 1.0 forbids it in attribute values.
_XML_WHITESPACE = re.compile(r'[ \t\n\f\r]+')


def split_xml_tokens(value):
    """Return the tokens of an XML token-list attribute such as ``properties``.

    Tokens are separated by XML whitespace (:data:`_XML_WHITESPACE`), never by
    NBSP or other Unicode spaces. One rule for the manifest ``properties`` and
    the nav ``epub:type`` lists (Rule 15).
    """
    return _XML_WHITESPACE.split(value or '')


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


def is_toc_navigation(element):
    """Only a nav with the lowercase EPUB type token toc qualifies."""
    return (isinstance(element.tag, str) and element.tag.rsplit('}', 1)[-1] == 'nav'
            and 'toc' in split_xml_tokens(element.get(_EPUB_TYPE)))


def get_toc_navigation(root):
    """Use the first typed nav even when its link list is empty (#2673)."""
    return next((element for element in root.iter() if is_toc_navigation(element)), None)


if EPUB_AVAILABLE:
    class _MissingToc(Exception):
        pass


    class _NavigationReader(epub.EpubReader):
        recovered_ordered_list = False
        allow_missing_toc = False

        def read_file(self, name):
            # Use the actual ZIP path, including for EbookLib's manifest reads.
            path = (_get_epub_package_path(self.zf, name) if name == getattr(self, 'opf_file', None)
                    else posixpath.normpath(name))
            if not is_safe_epub_member_name(path):
                raise ValueError(f"Unsafe EPUB archive member: {name}")
            if hasattr(self, 'resolver'):
                resolved, _ = self.resolver.resolve(path)
                if resolved is not None:
                    path = resolved
            return super().read_file(path)

        def _load_manifest(self):
            # Import lazily: the CLI starts with only the root on sys.path,
            # and epub_package imports this module's decoder.
            try:
                import epub_package
            except ModuleNotFoundError as error:
                if error.name != 'epub_package':
                    raise
                from app import epub_package
            self.package_reader = epub_package
            self.namespace = f"{{{epub.NAMESPACES['OPF']}}}"
            items = self.container.find(self.namespace + 'manifest').iterfind(self.namespace + 'item')
            self.manifest, _ = epub_package.get_epub_manifest(self.opf_file, items)
            self.resolver = epub_package.EpubResourceResolver(
                self.zf.namelist(), epub_package.get_declared_manifest_paths(self.manifest),
                package_path=self.opf_file)
            # EbookLib opens every manifest item, even an advisory nav.
            missing = set()
            omitted = epub_package.get_epub_navigation_omissions(
                self.zf, self.container.getroot(), self.namespace, self.manifest, self.resolver,
                on_missing=missing.add)
            if omitted or missing:
                # Hide missing files only from EbookLib. Keep their declarations
                # for title selection so a second NCX cannot take over.
                root = epub_package.get_package_without_nav(
                    self.container.getroot(), self.namespace, missing.union(omitted))
                self.container = root.getroottree()
                for nav_id in omitted:
                    del self.manifest[nav_id]
            super()._load_manifest()

        def _parse_ncx(self, data):
            # _load_spine selects the NCX together with the EPUB 3 navigation.
            pass

        def _load_spine(self):
            package = self.container.getroot()
            spine = package.find(self.namespace + 'spine')
            ncx_id = None
            if spine is not None and spine.get('toc'):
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

        def _parse_nav(self, data, base_path, navtype="toc"):
            if navtype == "toc":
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
            manifest = self.container.find(f"{opf}manifest")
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
    book = reader.load()
    reader.process()
    if validate_recovered_naming and reader.recovered_ordered_list:
        load_epub(path)
    return book


def read_epub_book(path: str, options=None, *, recover_manifest_properties=False,
                   validate_recovered_naming=False):
    """Recover malformed navigation while leaving reader callback failures visible."""
    if validate_recovered_naming:
        # Reuse the descriptor across EbookLib and package/spine validation.
        # A concurrent rename can replace the path as soon as EbookLib closes its ZIP.
        with open(path, 'rb') as source:
            return _read_epub_book(source, options, recover_manifest_properties, True)
    return _read_epub_book(path, options, recover_manifest_properties, False)


def _read_epub_book(path, options, recover_manifest_properties, validate_recovered_naming):
    reader = _NavigationReader(path, options=options)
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
    return raw.replace(b' refines">"#pub-i"', b'')


def validate_epub_manifest_ids(item_ids) -> None:
    """Require every declared, nonempty OPF manifest id to be unique.

    Apply this to all manifest items, including off-spine items and items
    without an href. Read-aloud checks uniqueness among items with an href.
    Missing or empty ids are left to the caller's manifest and spine checks.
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
            container = parse_string(archive.read('META-INF/container.xml'))
            container_ns = epub.NAMESPACES['CONTAINERNS']
            rootfiles = container.findall(
                f'.//{{{container_ns}}}rootfile'
                "[@media-type='application/oebps-package+xml']")
            opf_path = rootfiles[-1].get('full-path') if rootfiles else None
            if opf_path is None:
                return
            raw = archive.read(_get_epub_package_path(archive, opf_path))
    except (XMLSyntaxError, KeyError, LookupError, OSError, RuntimeError,
            ValueError, zipfile.BadZipFile):
        # The book reader owns errors that prevent package discovery.
        return

    # Also inspect the known Sigil repair that extraction can apply.
    repaired = repair_sigil_opf_identifier(raw)
    opf = f"{{{epub.NAMESPACES['OPF']}}}"
    for xml in (raw,) if repaired == raw else (raw, repaired):
        try:
            package = parse_string(xml)
        except (XMLSyntaxError, LookupError, ValueError):
            continue
        manifest = package.find(f'{opf}manifest')
        if manifest is not None:
            validate_epub_manifest_ids(item.get('id')
                                       for item in manifest.iterfind(f'{opf}item'))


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
    book = _read_epub_book(path, options=None, recover_manifest_properties=True,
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
                original_content = item.content
                try:
                    item.content = _utf8_markup(visible_xml)
                    text = _get_epub_item_text(item)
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
            text = _get_epub_item_text(item)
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


def load_source(path: str) -> str:
    p = Path(path)
    if p.suffix.lower() == '.epub':
        return load_epub(path)
    return p.read_text(encoding='utf-8', errors='replace')


# ── Source-load cleanups (EPUB OCR / Unicode artefacts) ───────────────────────
# EPUB OCR sometimes drops a stray digit between letters of a word
# ('thos1e', 't1he', 'Kars1a', 'S1leep'). The chunk's ASR transcription
# doesn't have the digit, so the merged output ends up with letter-digit-
# letter glitches in otherwise-correct prose. Strip these during source
# loading. Letter-digit endings ('M9', 'B4', 'iPhone3') aren't matched,
# only digits sandwiched between letters.
_OCR_DIGIT_GLITCH = re.compile(r'(?<=[A-Za-z])[0-9](?=[A-Za-z])')

# EPUB extraction sometimes separates a precomposed Latin diacritic from its
# stem ('fianc é' instead of 'fiancé', 'caf é' instead of 'café'). The audio
# narrator says one word, so the chunk has 'fiancé' as one token while the
# source has it split — alignment treats them as two separate words and the
# merge ends up with a stray 'é' floating in the output. Rejoin: ASCII letter
# + whitespace + single Latin-1/Latin-Extended letter followed by a word
# boundary. Range U+00C0–U+024F covers Latin-1 Supplement (À–ÿ) plus Latin
# Extended-A and -B. Constrained to a single trailing diacritic so we don't
# accidentally merge legitimate two-letter words like 'I é'/etc.
_DIACRITIC_REJOIN = re.compile(r'([A-Za-z])\s+([À-ɏ])(?=\W|$)')

# Mirror of the above for feminine -ée forms ('fiancée', 'née', 'protégée')
# that EPUBs split as 'fiancé e' / 'né e' / 'protégé e' (diacritic + space +
# lone ASCII letter). Restricted to a *lowercase* trailing letter so
# legitimate constructions like 'fiancé I once knew' (where 'I' starts a
# nested clause) stay split. Followed by a word boundary so we never join
# into the start of a real word ('fiancé event' → 'fiancée vent' would
# obviously be wrong).
_DIACRITIC_REJOIN_TAIL = re.compile(r'([À-ɏ])\s+([a-z])(?=\W|$)(?!\.[A-Za-z])')


def clean_source_text(text: str) -> str:
    """Apply the standard EPUB/source cleanups in one call.

    This is the canonical entry point for callers (compare / preparer) that
    want a cleaned source string before tokenisation. Stays in sync with
    whatever the cleanup pipeline grows to over time.
    """
    text = _OCR_DIGIT_GLITCH.sub('', text)
    text = _DIACRITIC_REJOIN.sub(r'\1\2', text)
    text = _DIACRITIC_REJOIN_TAIL.sub(r'\1\2', text)
    return text


# ── Alignment thresholds ──────────────────────────────────────────────────────
_FUZZY_KEEP_THRESHOLD = 0.55   # min char-level similarity to keep a boundary word.
# Lowered from 0.6 so 'saint'↔'st' (ratio 0.571, source has 'St.' abbreviated)
# and 'conali'↔'connolly' (ratio 0.571) survive trailing extension. False
# positives still very rare: 'cuttin'↔'karen' is 0.18, 'two'↔'002' is 0.0, etc.

_FUZZY_KEEP_THRESHOLD_LONG = 0.50  # relaxed bar for 1↔1 long-word boundaries.
# ASR-mistranscribed character names cluster just under 0.55: 'carser'↔'karsa'
# = 0.545, 'sineag'↔'synyg' = 0.545, 'beiroffs'↔'bairoth' = 0.533. With both
# words ≥5 chars the ratio carries enough signal; shorter words stay at 0.55
# so 'the'↔'she', 'of'↔'or'-class noise can't slip in.

_FUZZY_KEEP_THRESHOLD_PROPER_NOUN = 0.35  # deeper relaxation for known proper nouns.
# Japanese romanizations get severely ASR-mangled in ways char-fuzzy can't
# bridge: 'coodo'↔'kudou' = 0.40, 'youth'↔'yurie' = 0.40, 'caia'↔'kaya' = 0.50.
# K↔C substitution, vowel collapse, length drift. When we KNOW the source-
# side token is a recurring proper noun in this specific book (built into
# the per-book lexicon at source load), the boundary alignment is almost certainly
# correct — relax the bar to 0.35 so the name actually lands in the span.

# Words frequently Title-cased mid-sentence in novels but NOT proper nouns —
# honorifics in direct address ('Father', 'Miss', 'Lord'), region adjectives
# ('Imperial', 'Western'), nationalities ('Japanese'), and a few structural
# words. Filtered out of the lexicon so the proper-noun threshold relaxation
# doesn't admit boundary matches like 'fish'/'miss' or 'rather'/'father'
# that happen to clear 0.35 but would be coincidental.
_PROPER_NOUN_STOPWORDS = frozenset({
    'father', 'mother', 'sister', 'brother', 'miss', 'mister', 'mistress',
    'doctor', 'lord', 'lady', 'madam', 'queen', 'king', 'prince', 'princess',
    'duke', 'duchess', 'son', 'daughter', 'uncle', 'aunt', 'cousin',
    'imperial', 'royal', 'western', 'eastern', 'northern', 'southern',
    'japanese', 'chinese', 'english', 'french', 'german', 'american',
    'contents', 'prologue', 'epilogue', 'chapter', 'preface', 'introduction',
    'special', 'general', 'major', 'minor', 'private', 'public',
})


def _build_proper_nouns(source_text: str) -> frozenset:
    """Extract recurring Title-cased tokens from source — character names and
    story-specific proper nouns like 'Grotesqueries', 'Spirit Sight'.

    Detection heuristic: a Title-cased word (≥4 chars) that appears at least
    twice **immediately after a lowercase word** so we catch mid-sentence
    occurrences and skip sentence-initial common words ('The'/'And'/'She').
    A character named 'Kudou' that shows up 100 times in the book will
    almost always appear mid-sentence at least twice; one-off Title-cased
    tokens (chapter titles, ALL CAPS headings) won't make the cut.
    `_PROPER_NOUN_STOPWORDS` drops common honorifics, region/nationality
    adjectives, and structural words that pass the frequency gate but
    shouldn't relax the boundary threshold.

    Returns a frozenset of normalized (lowercased) forms suitable for direct
    membership testing against `orig_match[i]` at trim boundaries.
    """
    matches = re.findall(r'\b[a-z]+\b\s+(\b[A-Z][a-z]{3,}\b)', source_text)
    counts = Counter(matches)
    return frozenset(
        m.lower() for m, n in counts.items()
        if n >= 2 and m.lower() not in _PROPER_NOUN_STOPWORDS
    )


def _step_threshold(chunk_word: str, src_word: str, dc: int, ds: int,
                    proper_nouns: frozenset) -> float:
    """Acceptance threshold for one trim extension step.

    Three tiers, applied only to 1↔1 steps (compound forms keep the default
    bar because their concatenated side already inflates length):
      - 0.35 when src_word is a known proper noun in this book
      - 0.50 when both words are ≥5 chars (the long-word relaxation)
      - 0.55 default
    """
    if dc == 1 and ds == 1:
        if len(chunk_word) >= 3 and src_word in proper_nouns:
            return _FUZZY_KEEP_THRESHOLD_PROPER_NOUN
        if len(chunk_word) >= 5 and len(src_word) >= 5:
            return _FUZZY_KEEP_THRESHOLD_LONG
    return _FUZZY_KEEP_THRESHOLD


# Cached because the same (chunk-word, source-word) pairs recur constantly
# across the trim loops of every entry — e.g. proper-noun ASR mistranscriptions
# ('carser'↔'karsa') and short fillers show up at hundreds of boundaries per
# book. lru_cache lets repeat calls skip the ratio() work entirely.
@functools.lru_cache(maxsize=8192)
def _char_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


# ── Number ↔ word equivalence ────────────────────────────────────────────────
# Audiobook narrators read digits aloud — "1611 hours" → "sixteen hundred eleven
# hours", "M9" → "M nine", chapter "002" → "two". The char-level fuzzy ext
# can't bridge these because "two" vs "002" has 0 common characters. We add
# a separate path: at boundary positions, try parsing the chunk side as a
# spelled number and the source side as a digit (or vice versa) and match
# numerically. Covers 0–9999 which is enough for years, page numbers, chapter
# markers, and ages.
_NUM_ONES  = {'zero':0,'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,
              'seven':7,'eight':8,'nine':9}
_NUM_TEENS = {'ten':10,'eleven':11,'twelve':12,'thirteen':13,'fourteen':14,
              'fifteen':15,'sixteen':16,'seventeen':17,'eighteen':18,'nineteen':19}
_NUM_TENS  = {'twenty':20,'thirty':30,'forty':40,'fifty':50,'sixty':60,
              'seventy':70,'eighty':80,'ninety':90}
_NUM_TOKENS = set(_NUM_ONES) | set(_NUM_TEENS) | set(_NUM_TENS) | {'hundred','thousand','and'}
_CARDINAL_NUMBER_TOKENS = set(_NUM_ONES) | set(_NUM_TEENS) | set(_NUM_TENS)


def is_spelled_number(words) -> bool:
    """True when these words could be one number written out instead of digits.

    Used where a digit is missing from one side and a word sequence may be its
    spoken form. Every word must be a number word and at least one must be a
    cardinal, so a bare "and" or "hundred" is not a rendering of a number.
    """
    tokens = [str(word).lower() for word in words]
    return (bool(tokens)
            and all(token in _NUM_TOKENS for token in tokens)
            and any(token in _CARDINAL_NUMBER_TOKENS for token in tokens))


def _parse_number(words: list):
    """Parse a list of tokens as an integer 0–9999. Returns int or None.

    Handles: digit strings ("2008"), single words ("two"), and spelled
    sequences ("forty seven", "two thousand eight", "sixteen hundred eleven",
    "two thousand and eight"), and paired year forms ("nineteen ninety",
    "twenty twenty-four"). Hyphenated forms ("forty-seven") split first.
    """
    if not words:
        return None
    # Pure digit token (single word)
    if len(words) == 1 and re.fullmatch(r'\d{1,4}', words[0]):
        return int(words[0])
    # Year readings pair a century (ten through twenty) with a two-digit
    # cardinal. A one-digit suffix stays cardinal: "twenty five" is 25.
    tokens = [part for word in words for part in word.lower().split('-')]
    century = _NUM_TEENS.get(tokens[0], 20 if tokens[0] == 'twenty' else None)
    if century is not None and len(tokens) in (2, 3):
        if len(tokens) == 2 or (tokens[1] in _NUM_TENS and tokens[2] in _NUM_ONES):
            suffix = _parse_number(tokens[1:])
            if suffix is not None and 10 <= suffix <= 99:
                return century * 100 + suffix
    # Page/address readings can pair one hundreds digit with a two-digit suffix.
    hundreds = _NUM_ONES.get(tokens[0])
    if hundreds and len(tokens) in (2, 3) and (tokens[1] in _NUM_TEENS or tokens[1] in _NUM_TENS):
        if len(tokens) == 2 or (tokens[1] in _NUM_TENS and tokens[2] in _NUM_ONES):
            suffix = _parse_number(tokens[1:])
            if suffix is not None and 10 <= suffix <= 99:
                return hundreds * 100 + suffix
    # Spelled out — must contain at least one number word, no foreign words
    total, current = 0, 0
    saw_num = False
    for w in words:
        w = w.lower()
        # Hyphenated like "forty-seven" → recurse on parts
        if '-' in w:
            sub = _parse_number(w.split('-'))
            if sub is None:
                return None
            current += sub
            saw_num = True
            continue
        if w in _NUM_ONES:
            current += _NUM_ONES[w]; saw_num = True
        elif w in _NUM_TEENS:
            current += _NUM_TEENS[w]; saw_num = True
        elif w in _NUM_TENS:
            current += _NUM_TENS[w]; saw_num = True
        elif w == 'hundred':
            current = max(1, current) * 100; saw_num = True
        elif w == 'thousand':
            total += max(1, current) * 1000; current = 0; saw_num = True
        elif w == 'and':
            continue
        else:
            return None
    if not saw_num:
        return None
    n = total + current
    return n if 0 <= n <= 9999 else None


def _num_eq(a_words: list, b_words: list) -> bool:
    """True iff a_words and b_words parse to the same integer."""
    a = _parse_number(a_words)
    b = _parse_number(b_words)
    return a is not None and b is not None and a == b


# Public name for callers outside this module. The is_ prefix follows Rule 16's
# verb-first naming for a predicate; callers must not reach for _num_eq.
is_same_number = _num_eq


def trim_span_to_alignment(
    chunk_words: list,
    orig_words: list,
    start: int,
    end: int,
    proper_nouns: frozenset = frozenset(),
) -> tuple:
    """Shrink an orig_words[start:end] span down to its actually-aligned region.

    find_best_match / realign return a fixed-width window (size == len(chunk_words)
    plus slop). The audio chunk rarely fills that window exactly — it may stop
    earlier than the window's tail (extra trailing source words) or skip leading
    source material (extra leading source words from prior content). Without
    trimming, the ORIGINAL display in the review UI shows source words that
    aren't actually in the audio.

    Two-stage trim:
      1. Anchor on the first and last EXACT-match ('equal') source words.
      2. Then extend OUTWARD greedily while the unmatched chunk word(s) adjacent
         to the boundary are character-level similar (≥ threshold) to the next
         source word(s). Each step tries 1↔1, 1↔2 (chunk merged / source split),
         and 2↔1 (chunk split / source contraction) so we handle ASR-merged
         compounds like 'lapcoat' ↔ 'lab coat'.
    """
    if end <= start:
        return start, end
    span = orig_words[start:end]
    sm = difflib.SequenceMatcher(None, chunk_words, span, autojunk=False)
    first_i = first_j = last_i = last_j = None
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            if first_j is None:
                first_i, first_j = i1, j1
            last_i, last_j = i2, j2
    if first_j is None:
        return start, end

    # Switch to absolute indices into orig_words so the extension can grow
    # past the input [start, end) window. That matters when find_best_match's
    # search picked a window that's one word short of the chunk's actual
    # source content.
    abs_first = start + first_j
    abs_last  = start + last_j

    # Trailing extension — walks forward from the last 'equal'. Each step
    # tries 1↔1, 1↔2 (chunk merged ↔ source split), 2↔1 (chunk split ↔
    # source contraction), and number-equivalence over N↔1/1↔N for cases
    # like chunk "two thousand eight" ↔ source "2008".
    ci, sj = last_i, abs_last
    while ci < len(chunk_words) and sj < len(orig_words):
        s11 = _char_sim(chunk_words[ci], orig_words[sj])
        s12 = _char_sim(chunk_words[ci],
                        orig_words[sj] + orig_words[sj + 1]) \
              if sj + 1 < len(orig_words) else 0.0
        s21 = _char_sim(chunk_words[ci] + chunk_words[ci + 1],
                        orig_words[sj]) \
              if ci + 1 < len(chunk_words) else 0.0
        sim, dc, ds = max(((s11, 1, 1), (s12, 1, 2), (s21, 2, 1)),
                          key=lambda t: t[0])
        step_th = _step_threshold(chunk_words[ci], orig_words[sj], dc, ds, proper_nouns)
        # Number-equivalence override: if the chunk's leading N words spell a
        # number that matches the source's digit token (or vice versa), accept
        # it as a perfect (1.0) match.
        if sim < step_th:
            nsim, ndc, nds = _num_eq_step_trailing(chunk_words, ci, orig_words, sj)
            if nsim >= _FUZZY_KEEP_THRESHOLD:
                sim, dc, ds = nsim, ndc, nds
        # 1↔N fuzzy fallback for moderately-mashed source phrases
        if sim < step_th:
            nsim, ndc, nds = _one_to_N_trailing(chunk_words, ci, orig_words, sj)
            if nsim >= _FUZZY_KEEP_THRESHOLD:
                sim, dc, ds = nsim, ndc, nds
        # 2↔2 fallback for "short-filler + character-name" boundaries:
        # chunk 'id beroth' ↔ source 'eyed bairoth' where neither word alone
        # fuzzy-matches but the pair clears the bar.
        if sim < step_th:
            tsim, tdc, tds = _two_by_two_trailing(chunk_words, ci, orig_words, sj)
            if tsim >= _FUZZY_KEEP_THRESHOLD:
                sim, dc, ds = tsim, tdc, tds
        # Lookahead anchor (strongest fallback for ASR-mashed compound names)
        if sim < step_th:
            asim, adc, ads = _lookahead_anchor_trailing(chunk_words, ci, orig_words, sj)
            if asim >= _FUZZY_KEEP_THRESHOLD:
                sim, dc, ds = asim, adc, ads
        if sim < step_th:
            break
        ci += dc
        sj += ds
    abs_last = sj

    # Leading extension — walks backward from the first 'equal'. Concat order
    # on either side preserves reading order, so chunk[ci-1]+chunk[ci] reads
    # 'should'+'have' (not the reverse) and src[sj-1]+src[sj] reads 'lab'+'coat'.
    ci, sj = first_i - 1, abs_first - 1
    while ci >= 0 and sj >= 0:
        s11 = _char_sim(chunk_words[ci], orig_words[sj])
        s12 = _char_sim(chunk_words[ci],
                        orig_words[sj - 1] + orig_words[sj]) \
              if sj - 1 >= 0 else 0.0
        s21 = _char_sim(chunk_words[ci - 1] + chunk_words[ci],
                        orig_words[sj]) \
              if ci - 1 >= 0 else 0.0
        sim, dc, ds = max(((s11, 1, 1), (s12, 1, 2), (s21, 2, 1)),
                          key=lambda t: t[0])
        step_th = _step_threshold(chunk_words[ci], orig_words[sj], dc, ds, proper_nouns)
        # Number-equivalence override on the leading side too.
        if sim < step_th:
            nsim, ndc, nds = _num_eq_step_leading(chunk_words, ci, orig_words, sj)
            if nsim >= _FUZZY_KEEP_THRESHOLD:
                sim, dc, ds = nsim, ndc, nds
        # 1↔N fuzzy fallback (leading direction)
        if sim < step_th:
            nsim, ndc, nds = _one_to_N_leading(chunk_words, ci, orig_words, sj)
            if nsim >= _FUZZY_KEEP_THRESHOLD:
                sim, dc, ds = nsim, ndc, nds
        # 2↔2 fallback (leading direction)
        if sim < step_th:
            tsim, tdc, tds = _two_by_two_leading(chunk_words, ci, orig_words, sj)
            if tsim >= _FUZZY_KEEP_THRESHOLD:
                sim, dc, ds = tsim, tdc, tds
        # Lookahead anchor (leading direction)
        if sim < step_th:
            asim, adc, ads = _lookahead_anchor_leading(chunk_words, ci, orig_words, sj)
            if asim >= _FUZZY_KEEP_THRESHOLD:
                sim, dc, ds = asim, adc, ads
        if sim < step_th:
            break
        abs_first = sj - ds + 1
        ci -= dc
        sj -= ds

    return abs_first, abs_last


def _num_eq_step_trailing(chunk_words, ci, orig_words, sj):
    """At trailing boundary (chunk[ci], src[sj]), try N↔1 and 1↔N number
    equivalence. Returns (1.0, dc, ds) on match, else (0.0, 0, 0).

    Only fires when at least one side contains a number-shaped token, to
    avoid wasted parsing on every step.
    """
    # Quick reject: at least one side needs to look numeric
    if not (_token_looks_numeric(chunk_words[ci]) or _token_looks_numeric(orig_words[sj])):
        return 0.0, 0, 0
    # Try N↔1: chunk has spelled number across multiple words, source has digit
    for N in (1, 2, 3, 4):
        if ci + N > len(chunk_words):
            break
        if _num_eq(chunk_words[ci:ci+N], [orig_words[sj]]):
            return 1.0, N, 1
    # Try 1↔N: source has spelled number, chunk has digit (rare)
    for N in (2, 3, 4):
        if sj + N > len(orig_words):
            break
        if _num_eq([chunk_words[ci]], orig_words[sj:sj+N]):
            return 1.0, 1, N
    return 0.0, 0, 0


def _num_eq_step_leading(chunk_words, ci, orig_words, sj):
    """At leading boundary (walking backward), try N↔1 and 1↔N number equivalence.
    Reading order is preserved (chunk[ci-N+1:ci+1] is the earlier→later sequence)."""
    if not (_token_looks_numeric(chunk_words[ci]) or _token_looks_numeric(orig_words[sj])):
        return 0.0, 0, 0
    # Try N↔1: chunk has spelled number, source has digit
    for N in (1, 2, 3, 4):
        if ci - N + 1 < 0:
            break
        if _num_eq(chunk_words[ci-N+1:ci+1], [orig_words[sj]]):
            return 1.0, N, 1
    # Try 1↔N: source has spelled number, chunk has digit
    for N in (2, 3, 4):
        if sj - N + 1 < 0:
            break
        if _num_eq([chunk_words[ci]], orig_words[sj-N+1:sj+1]):
            return 1.0, 1, N
    return 0.0, 0, 0


def _token_looks_numeric(w: str) -> bool:
    """Cheap precheck — token contains digits or is a known number word."""
    if not w:
        return False
    if any(c.isdigit() for c in w):
        return True
    return w.lower() in _NUM_TOKENS


# ── 1↔N fuzzy + lookahead anchor (handles ASR-mashed compound names) ─────────
# Pattern: chunk has a single mashup word ("Marentolvas") that the audiobook
# narrator collapsed from a multi-word source phrase ("the woman in the
# long grey raincoat—Maren Tolvas"). The 1↔1 / 1↔2 / 2↔1 alignment can't
# bridge this gap because the source has too many words for one chunk token.
# Two fallbacks, tried in order:
#   1. 1↔N fuzzy: concatenate N=3..5 source words and fuzzy-match against
#      the single chunk word. Catches "lapcoat"↔"lab coat tan"-like cases.
#   2. Lookahead anchor: if 1↔N fails, look for the chunk's NEXT TWO words
#      as a consecutive exact pair in the next ~20 source words. Strong
#      anchor (2 consecutive exact matches in a 20-word window) implies
#      the chunk's prior mashup word covers everything before that anchor.

def _one_to_N_trailing(chunk_words, ci, orig_words, sj):
    """Try 1↔N (N=3..5) at trailing boundary. Returns (sim, 1, N) or (0,0,0)."""
    if len(chunk_words[ci]) < 6:    # short chunk words → too many false positives
        return 0.0, 0, 0
    best = (0.0, 0, 0)
    for N in (3, 4, 5):
        if sj + N > len(orig_words):
            break
        concat = ''.join(orig_words[sj:sj+N])
        sim = _char_sim(chunk_words[ci], concat)
        if sim > best[0]:
            best = (sim, 1, N)
    return best if best[0] >= _FUZZY_KEEP_THRESHOLD else (0.0, 0, 0)


def _one_to_N_leading(chunk_words, ci, orig_words, sj):
    """Try 1↔N at leading boundary (walking backward)."""
    if len(chunk_words[ci]) < 6:
        return 0.0, 0, 0
    best = (0.0, 0, 0)
    for N in (3, 4, 5):
        if sj - N + 1 < 0:
            break
        concat = ''.join(orig_words[sj-N+1:sj+1])
        sim = _char_sim(chunk_words[ci], concat)
        if sim > best[0]:
            best = (sim, 1, N)
    return best if best[0] >= _FUZZY_KEEP_THRESHOLD else (0.0, 0, 0)


def _two_by_two_trailing(chunk_words, ci, orig_words, sj):
    """Try aligning a two-word chunk block to a two-word source block.

    Catches the "short-filler + character-name" pattern at the boundary:
    chunk 'id beroth' ↔ source 'eyed bairoth', or 'ay dalis' ↔ 'i dayliss'.
    Neither word alone fuzzy-matches the corresponding source word, but the
    concatenated pair does because the character-name fuzzy match carries
    enough signal across the joined string.

    Combined length gated at ≥6 chars on each side so trivial filler pairs
    ('at he' vs 'as the') can't slip in.
    """
    if ci + 1 >= len(chunk_words) or sj + 1 >= len(orig_words):
        return 0.0, 0, 0
    chunk_cat = chunk_words[ci] + chunk_words[ci + 1]
    src_cat   = orig_words[sj]  + orig_words[sj + 1]
    if len(chunk_cat) < 6 or len(src_cat) < 6:
        return 0.0, 0, 0
    sim = _char_sim(chunk_cat, src_cat)
    return (sim, 2, 2) if sim >= _FUZZY_KEEP_THRESHOLD else (0.0, 0, 0)


def _two_by_two_leading(chunk_words, ci, orig_words, sj):
    """Try aligning a two-word chunk block to a two-word source block at the
    leading boundary (walking backward). Concat order preserves reading
    direction: chunk[ci-1]+chunk[ci] and orig[sj-1]+orig[sj].
    """
    if ci - 1 < 0 or sj - 1 < 0:
        return 0.0, 0, 0
    chunk_cat = chunk_words[ci - 1] + chunk_words[ci]
    src_cat   = orig_words[sj - 1]  + orig_words[sj]
    if len(chunk_cat) < 6 or len(src_cat) < 6:
        return 0.0, 0, 0
    sim = _char_sim(chunk_cat, src_cat)
    return (sim, 2, 2) if sim >= _FUZZY_KEEP_THRESHOLD else (0.0, 0, 0)


def _lookahead_anchor_trailing(chunk_words, ci, orig_words, sj,
                                max_lookahead=20):
    """At trailing boundary, if chunk[ci] can't be aligned, see if chunk[ci+1]
    and chunk[ci+2] form a consecutive exact pair in orig_words[sj:sj+max_lookahead].
    A 2-word exact match in a 20-word window is a strong signal that chunk[ci]
    covers a long source phrase. Returns (1.0, 1, gap) where gap is how many
    source words to skip past, or (0, 0, 0).

    Both anchor words must be ≥4 chars to avoid spurious common-word anchors
    like "the the" or "a a".
    """
    if ci + 2 >= len(chunk_words):
        return 0.0, 0, 0
    a, b = chunk_words[ci + 1], chunk_words[ci + 2]
    if len(a) < 4 or len(b) < 4:
        return 0.0, 0, 0
    end = min(sj + max_lookahead - 1, len(orig_words) - 1)
    for k in range(sj, end):
        if orig_words[k] == a and orig_words[k + 1] == b:
            gap = k - sj
            if gap == 0:
                return 0.0, 0, 0     # anchor IS at sj; let the normal loop handle it
            return 1.0, 1, gap
    return 0.0, 0, 0


def _lookahead_anchor_leading(chunk_words, ci, orig_words, sj,
                               max_lookahead=20):
    """Mirror of _lookahead_anchor_trailing for the leading boundary."""
    if ci - 2 < 0:
        return 0.0, 0, 0
    # chunk[ci-2], chunk[ci-1] should be the anchor pair (preceding the mashup)
    a, b = chunk_words[ci - 2], chunk_words[ci - 1]
    if len(a) < 4 or len(b) < 4:
        return 0.0, 0, 0
    start = max(sj - max_lookahead + 1, 1)
    for k in range(sj, start - 1, -1):
        if orig_words[k] == b and orig_words[k - 1] == a:
            gap = sj - k
            if gap == 0:
                return 0.0, 0, 0
            return 1.0, 1, gap
    return 0.0, 0, 0


def _ratio(chunk_words: list, span_words: list) -> float:
    if not span_words:
        return 0.0
    return difflib.SequenceMatcher(None, chunk_words, span_words, autojunk=False).ratio()


def _span_size(n: int) -> int:
    """Source-side window size for a chunk of n ASR words.

    Source coverage rarely equals chunk word count exactly — ASR merges
    multiple source words into one (e.g., "a right" → "aright") and some
    chunks straddle a few extra source words. A fixed window of exactly n
    drops the chunk's trailing words when this happens. We add a small slop
    here; trim_span_to_alignment clips the result back to the actual
    aligned region, so the user-visible span is still tight.
    """
    return n + max(2, n // 10)


def find_best_match(
    chunk_words: list,
    orig_words: list,
    cursor: int,
    window: int = 1000,
    backtrack: int = 200,
    proper_nouns: frozenset = frozenset(),
) -> tuple:
    """
    Slide a fixed-width window (len == chunk) over orig_words near cursor,
    then trim the winning window down to its actually-aligned region.
    Returns (best_start, best_end, ratio) where the ratio reflects the trimmed
    span (so it represents how well the chunk matches the audio content it
    actually covers, not how well it matches a fixed-width window).
    """
    n = len(chunk_words)
    if n == 0:
        return cursor, cursor, 1.0

    if cursor >= len(orig_words):
        return cursor, cursor, 0.0

    span_size = _span_size(n)

    best_ratio = 0.0
    best_start = cursor
    best_end   = min(cursor + span_size, len(orig_words))

    search_start = max(0, cursor - backtrack)
    search_end   = min(cursor + window, max(1, len(orig_words) - n // 2))

    # Reuse one SequenceMatcher across the scanning loop. chunk_words is
    # constant; setting it as seq2 (via set_seq2) builds the expensive b2j
    # position index once. Each iteration then only calls set_seq1(span),
    # which is cheap. ratio() is value-symmetric so the result is unchanged.
    sm = difflib.SequenceMatcher(None, autojunk=False)
    sm.set_seq2(chunk_words)

    if search_end <= search_start:
        end_i = min(cursor + span_size, len(orig_words))
        span  = orig_words[cursor:end_i]
        if span:
            sm.set_seq1(span)
            r = sm.ratio()
            t_start, t_end = trim_span_to_alignment(
                chunk_words, orig_words, cursor, end_i, proper_nouns)
            if t_end > t_start:
                return t_start, t_end, _ratio(chunk_words, orig_words[t_start:t_end])
            return cursor, end_i, r
        return cursor, cursor, 0.0

    for i in range(search_start, search_end):
        end_i = min(i + span_size, len(orig_words))
        span  = orig_words[i:end_i]
        if not span:
            continue
        sm.set_seq1(span)
        r = sm.ratio()
        if r > best_ratio or (r == best_ratio and abs(i - cursor) < abs(best_start - cursor)):
            best_ratio = r
            best_start = i
            best_end   = end_i

    t_start, t_end = trim_span_to_alignment(
        chunk_words, orig_words, best_start, best_end, proper_nouns)
    if t_end > t_start:
        best_start, best_end = t_start, t_end
        best_ratio = _ratio(chunk_words, orig_words[best_start:best_end])

    return best_start, best_end, best_ratio


def find_anchor_position(
    chunk_words: list,
    orig_match: list,
    overlap_ratio_hint: float = 0.4,
) -> tuple:
    """
    Wide search across the ENTIRE source for the best position for this chunk.
    Used to determine where the audio first connects to the text, skipping
    any audio-only intro material (credits, narrator intros, etc.).
    Returns (start, end, ratio).

    overlap_ratio_hint only tunes the coarse-search prefilter (how much
    overlap a candidate window must have before being scored) - it does NOT
    gate the return value the way realign's same-shaped min_ratio does.
    Every current caller already re-checks the returned ratio itself before
    trusting it. See FIXED.md F-105.
    """
    n = len(chunk_words)
    if n == 0 or len(orig_match) < n:
        return 0, n, 0.0

    stride = max(1, n // 4)
    chunk_set = set(chunk_words)
    required_overlap = max(1, int(overlap_ratio_hint * 0.6 * n))

    best_ratio = -1.0
    best_start = 0

    # Reuse SequenceMatcher across both coarse and refine passes (see
    # find_best_match for rationale).
    sm = difflib.SequenceMatcher(None, autojunk=False)
    sm.set_seq2(chunk_words)

    # Coarse search with fast set-overlap prefilter
    for i in range(0, len(orig_match) - n + 1, stride):
        span = orig_match[i : i + n]
        overlap = sum(1 for w in span if w in chunk_set)
        if overlap < required_overlap:
            continue
        sm.set_seq1(span)
        r = sm.ratio()
        if r > best_ratio:
            best_ratio = r
            best_start = i

    # Refine ±stride at stride=1 around the best coarse position
    refine_lo = max(0, best_start - stride)
    refine_hi = min(len(orig_match) - n, best_start + stride)
    for i in range(refine_lo, refine_hi + 1):
        span = orig_match[i : i + n]
        sm.set_seq1(span)
        r = sm.ratio()
        if r > best_ratio:
            best_ratio = r
            best_start = i

    return best_start, best_start + n, max(0.0, best_ratio)


def auto_anchor(
    entries: list,
    orig_match: list,
    max_attempts: int = 20,
    min_words: int = 10,
    min_ratio: float = 0.4,
) -> tuple:
    """
    Search the first few JSONL entries for a confident source position.
    Prefer the earliest high-confidence match, or the strongest weaker match.
    Returns (entry_idx, source_word_idx, ratio).
    If none anchor confidently, returns (0, 0, 0.0).
    """
    best = (0, 0, 0.0)
    for entry_idx in range(min(max_attempts, len(entries))):
        chunk_words = to_words(entries[entry_idx].get('text', ''))
        if len(chunk_words) < min_words:
            continue
        start, _, ratio = find_anchor_position(chunk_words, orig_match, min_ratio)
        if ratio >= 0.9:
            return entry_idx, start, ratio
        if ratio >= min_ratio and ratio > best[2]:
            best = (entry_idx, start, ratio)
    return best


def realign(
    chunk_words: list,
    orig_match: list,
    cursor: int,
    max_search: int = 3000,
    min_ratio: float = 0.45,
    proper_nouns: frozenset = frozenset(),
) -> tuple:
    """
    Wider search ahead of cursor for a confident match. Called when the normal
    window search returns a weak ratio (cursor is lost). Returns
    (start, end, ratio) or (cursor, cursor, ratio) if no confident match
    found — indicating this entry has no source equivalent.
    """
    n = len(chunk_words)
    if n == 0 or cursor >= len(orig_match):
        return cursor, cursor, 0.0

    span_size = _span_size(n)

    search_end = min(cursor + max_search, len(orig_match) - n + 1)
    if cursor >= search_end:
        return cursor, cursor, 0.0

    stride = max(1, n // 4)
    chunk_set = set(chunk_words)
    required_overlap = max(1, int(min_ratio * 0.6 * n))

    best_ratio = -1.0
    best_start = cursor

    # Reuse SequenceMatcher across both passes (see find_best_match).
    sm = difflib.SequenceMatcher(None, autojunk=False)
    sm.set_seq2(chunk_words)

    for i in range(cursor, search_end, stride):
        span = orig_match[i : i + span_size]
        overlap = sum(1 for w in span if w in chunk_set)
        if overlap < required_overlap:
            continue
        sm.set_seq1(span)
        r = sm.ratio()
        if r > best_ratio:
            best_ratio = r
            best_start = i

    refine_lo = max(cursor, best_start - stride)
    refine_hi = min(max(cursor, len(orig_match) - span_size), best_start + stride)
    for i in range(refine_lo, refine_hi + 1):
        span = orig_match[i : i + span_size]
        sm.set_seq1(span)
        r = sm.ratio()
        if r > best_ratio:
            best_ratio = r
            best_start = i

    best_ratio = max(0.0, best_ratio)
    if best_ratio < min_ratio:
        return cursor, cursor, best_ratio

    win_start = best_start
    win_end   = min(best_start + span_size, len(orig_match))
    t_start, t_end = trim_span_to_alignment(
        chunk_words, orig_match, win_start, win_end, proper_nouns)
    if t_end > t_start:
        return t_start, t_end, _ratio(chunk_words, orig_match[t_start:t_end])
    return win_start, win_end, best_ratio


class AlignmentMatch(NamedTuple):
    start: int
    end: int
    ratio: float
    no_source_match: bool
    reanchored: bool


class AlignmentSample(NamedTuple):
    entry_idx: int
    cursor: int
    chunk_words: tuple
    match: AlignmentMatch


class AlignmentPrescan(NamedTuple):
    source_words: tuple
    threshold: float
    proper_nouns: frozenset
    metrics: tuple
    samples: tuple


def get_alignment_match(chunk_words, orig_match, cursor, threshold, proper_nouns=frozenset(),
                        *, find_match=None, realign_match=None, find_anchor=None, trim_match=None):
    """Read one alignment through the existing local/wide/full recovery gates."""
    find_match = find_match or find_best_match
    realign_match = realign_match or realign
    find_anchor = find_anchor or find_anchor_position
    trim_match = trim_match or trim_span_to_alignment
    start, end, ratio = find_match(chunk_words, orig_match, cursor, proper_nouns=proper_nouns)
    no_source_match = False
    reanchored = False
    if ratio < threshold and len(chunk_words) >= 5:
        r_start, r_end, r_ratio = realign_match(chunk_words, orig_match, cursor, proper_nouns=proper_nouns)
        if r_ratio >= 0.55 and r_ratio > ratio + 0.15:
            start, end, ratio = r_start, r_end, r_ratio
        else:
            a_start, a_end, a_ratio = find_anchor(chunk_words, orig_match, overlap_ratio_hint=0.6)
            if a_ratio >= 0.6 and a_ratio > ratio + 0.4:
                t_start, t_end = trim_match(chunk_words, orig_match, a_start, a_end, proper_nouns)
                if t_end > t_start:
                    start, end = t_start, t_end
                    ratio = _ratio(chunk_words, orig_match[start:end])
                else:
                    start, end, ratio = a_start, a_end, a_ratio
                reanchored = True
            else:
                no_source_match = True
    return AlignmentMatch(start, end, ratio, no_source_match, reanchored)


def get_alignment_quality_prescan(entries, orig_match, initial_cursor, max_samples=30,
                                  start_entry_idx=0, threshold=0.45, proper_nouns=frozenset()):
    """Return quality metrics and immutable results for matching review states."""
    cursor = initial_cursor
    ratios = []
    samples = []
    for idx in range(start_entry_idx, min(start_entry_idx + max_samples, len(entries))):
        chunk_words = to_words(entries[idx].get('text', ''))
        if len(chunk_words) < 5:
            continue
        match = get_alignment_match(chunk_words, orig_match, cursor, threshold, proper_nouns)
        samples.append(AlignmentSample(idx, cursor, tuple(chunk_words), match))
        ratios.append(match.ratio)
        if match.ratio >= threshold:
            cursor = match.end
    metrics = ((sum(ratios) / len(ratios), len(ratios),
                sum(r < 0.60 for r in ratios), sum(r < 0.90 for r in ratios))
               if ratios else (0.0, 0, 0, 0))
    return AlignmentPrescan(tuple(orig_match), threshold, frozenset(proper_nouns), metrics, tuple(samples))


def estimate_alignment_quality(entries, orig_match, initial_cursor, max_samples=30,
                               start_entry_idx=0, threshold=0.45, proper_nouns=frozenset()):
    """Return the existing average/count/low/review quality metrics."""
    return get_alignment_quality_prescan(
        entries, orig_match, initial_cursor, max_samples, start_entry_idx,
        threshold, proper_nouns).metrics


def find_text_in_source(text: str, orig_match: list) -> int:
    """
    Fuzzy-find the given text in the source. Returns the source word index of
    the match, or -1 if not found with reasonable confidence.
    """
    text_words = to_words(text)
    n = len(text_words)
    if n == 0 or len(orig_match) < n:
        return -1

    text_set = set(text_words)
    required_overlap = max(1, int(0.5 * n))

    best_ratio = -1.0
    best_start = -1
    for i in range(0, len(orig_match) - n + 1):
        span = orig_match[i : i + n]
        overlap = sum(1 for w in span if w in text_set)
        if overlap < required_overlap:
            continue
        r = difflib.SequenceMatcher(None, text_words, span, autojunk=False).ratio()
        if r > best_ratio:
            best_ratio = r
            best_start = i

    return best_start if best_ratio >= 0.5 else -1


# ── LLM annotation parsing + merge ────────────────────────────────────────────
# Moved here from alexandria_compare.py so the preparer can call them too
# (post-LLM-call, to GUARANTEE the saved text uses source-words even when the
# LLM's annotation drifted from the input it was given). In compare these
# back the [m]erge option in the interactive review. Same logic, same code.

def parse_annotated_tokens(text: str) -> list:
    """
    Parse a TTS-annotated string into tokens carrying their prosody markers.
    Each token = {'word', 'leading_pause', 'trailing_pause', 'emphasized'}.
    Used by merge_annotations_with_source to preserve markers while replacing
    the actual words with the cleaner source text.
    """
    tokens = []
    pending_leading = ''
    # Expand multi-word emphasis spans ("*Trull Sengar*") into per-word
    # emphasis ("*Trull* *Sengar*") so the whitespace tokenizer below sees
    # each emphasized word as a self-contained *word* token. Without this,
    # *Trull splits off (starts with * but doesn't end with one) and so
    # does Sengar*, and the emphasis is lost on both.
    text = re.sub(
        r'\*([^*]+)\*',
        lambda m: ' '.join(f'*{w}*' for w in m.group(1).split()) or m.group(0),
        text,
    )
    # LLM/ASR output sometimes joins words with `...` instead of spaces
    # ("YOU...*DERONDL*...THE..."). Split those dot-runs out so the
    # whitespace tokenizer below sees each word and each pause separately —
    # otherwise the whole chain collapses into one garbled token and every
    # *emphasis* marker in it is silently dropped from the merge.
    text = re.sub(r'\.{3,}', r' \g<0> ', text)
    for raw in text.split():
        # Pure pause token (e.g. "..." or "....") — attach to NEXT word
        if re.fullmatch(r'\.{3,}', raw):
            if len(raw) > len(pending_leading):
                pending_leading = raw
            continue

        leading = pending_leading
        pending_leading = ''

        # Leading dots fused to the start of this token
        m = re.match(r'^(\.{3,})', raw)
        if m:
            d = m.group(1)
            leading = d if len(d) > len(leading) else leading
            raw = raw[len(d):]

        # Trailing dots fused to the end
        trailing = ''
        m = re.search(r'(\.{3,})$', raw)
        if m:
            trailing = m.group(1)
            raw = raw[:-len(m.group(1))]

        # LLM sometimes attaches sentence punctuation directly to the closing
        # emphasis marker ("*HULLO*!", "*PLEASANT*,", "*DURONDYL*?"). That
        # hides the closing * inside the token, so the endswith('*') check
        # below misses the emphasis. Peel any trailing non-word junk off a
        # clean *…* group; source punctuation comes back naturally through
        # the source spelling during merge.
        m = re.match(r'^(\*[^*\s]+\*)([\W_]+)$', raw)
        if m:
            raw = m.group(1)

        # Emphasis (*word*)
        emphasized = False
        if raw.startswith('*') and raw.endswith('*') and len(raw) >= 3:
            emphasized = True
            raw = raw[1:-1]

        # Strip surrounding non-word punctuation for matching
        word_for_match = re.sub(r"[^\w']", '', raw.translate(_SMART_QUOTES).lower())
        if not word_for_match:
            if trailing:
                pending_leading = trailing
            continue

        tokens.append({
            'word':           word_for_match,
            'leading_pause':  leading,
            'trailing_pause': trailing,
            'emphasized':     emphasized,
        })
    # Trailing `...` after the final word has nowhere to attach as
    # leading_pause — flush it onto the last token's trailing_pause so
    # terminal pauses aren't lost.
    if pending_leading and tokens:
        if len(pending_leading) > len(tokens[-1]['trailing_pause']):
            tokens[-1]['trailing_pause'] = pending_leading
    return tokens


def merge_annotations_with_source(annotated_text: str, source_words: list) -> str:
    """
    Return a new string using `source_words` (correct content/spelling/punct)
    while preserving the LLM's prosody markers (...., *word*) from
    `annotated_text` wherever words align.

    In compare this is the heart of the [m]erge option — it lets users fix
    ASR errors without throwing away the prosody hints that keep TTS output
    expressive. In the preparer it's called post-LLM-annotation to guarantee
    the saved text uses source-words even when the LLM's annotation drifted
    from the cleaned source input it was given.
    """
    if not source_words:
        return ''

    annotated = parse_annotated_tokens(annotated_text)
    annot_words = [t['word'] for t in annotated]

    src_match = [
        re.sub(r"[^\w']", '', w.translate(_SMART_QUOTES).lower())
        for w in source_words
    ]

    # Word-level alignment between annotated and source.
    #
    # 'equal' opcodes are the easy case — chunk and source agree exactly.
    # 'replace' opcodes are where ASR mistranscribes a word (chunk "amander"
    # vs source "Amanda") or compounds get split differently (chunk "first"
    # "hand" vs source "firsthand"). Without same-position fuzzy mapping
    # inside 'replace' blocks, those chunk words' prosody markers (*emphasis*
    # and pauses) get dropped on the floor and the merge silently produces
    # plain source text, indistinguishable from [a]ccept original.
    sm = difflib.SequenceMatcher(None, annot_words, src_match, autojunk=False)
    src_to_tok = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            for k in range(i2 - i1):
                src_to_tok[j1 + k] = annotated[i1 + k]
        elif tag == 'replace':
            for k in range(min(i2 - i1, j2 - j1)):
                sim = difflib.SequenceMatcher(
                    None, annot_words[i1 + k], src_match[j1 + k], autojunk=False
                ).ratio()
                if sim >= _FUZZY_KEEP_THRESHOLD:
                    src_to_tok[j1 + k] = annotated[i1 + k]
            # Imbalanced replace: ASR may mash a multi-word name into one
            # token ("Tralesengar" vs "Trull Sengar") or split one into many
            # ("nine hundred forty third" vs "943rd"). The 1↔1 pass above
            # only checks paired positions, so the unpaired side gets no
            # emphasis. Try a concatenation match on whichever side is
            # longer and, if it clears the fuzzy bar, broadcast the chunk
            # emphasis across the matched source positions.
            chunk_n, src_n = i2 - i1, j2 - j1
            if chunk_n == 1 and src_n > 1:
                cat = ''.join(src_match[j1:j2])
                sim = difflib.SequenceMatcher(
                    None, annot_words[i1], cat, autojunk=False
                ).ratio()
                if sim >= _FUZZY_KEEP_THRESHOLD:
                    for k in range(src_n):
                        token = dict(annotated[i1])
                        if k:
                            token['leading_pause'] = ''
                        if k < src_n - 1:
                            token['trailing_pause'] = ''
                        src_to_tok[j1 + k] = token
            elif src_n == 1 and chunk_n > 1 and j1 not in src_to_tok:
                cat = ''.join(annot_words[i1:i2])
                sim = difflib.SequenceMatcher(
                    None, cat, src_match[j1], autojunk=False
                ).ratio()
                if sim >= _FUZZY_KEEP_THRESHOLD:
                    # Prefer the first emphasized chunk token so the
                    # emphasis carries onto the single source word.
                    chosen = next(
                        (annotated[i1 + k] for k in range(chunk_n)
                         if annotated[i1 + k]['emphasized']),
                        annotated[i1],
                    )
                    src_to_tok[j1] = chosen

    parts = []
    for i, src_word in enumerate(source_words):
        tok = src_to_tok.get(i)
        if tok:
            if tok['leading_pause']:
                parts.append(tok['leading_pause'])
            if tok['emphasized']:
                # Wrap the word's *letters* in asterisks, leaving any
                # surrounding punctuation outside: "library." -> "*library*."
                m = re.match(r"^(\W*)(.*?)(\W*)$", src_word)
                if m and m.group(2):
                    parts.append(f"{m.group(1)}*{m.group(2)}*{m.group(3)}")
                else:
                    parts.append(f"*{src_word}*")
            else:
                parts.append(src_word)
            if tok['trailing_pause']:
                parts.append(tok['trailing_pause'])
        else:
            parts.append(src_word)

    return ' '.join(parts)
