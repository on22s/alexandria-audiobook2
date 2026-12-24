"""Shared HTML5 (selectolax / Lexbor) chapter parser and dispatch for EPUB readers.

One decision function (:func:`select_epub_chapter_parser`, Rule 15) governs
which parser reads an EPUB chapter across all four readers:
  1. import (``app/routers/script.py``)
  2. alignment (``alexandria_alignment.load_epub``)
  3. visibility check (``alexandria_alignment.strip_hidden_xml``)
  4. read-along (``app/epub_readaloud.py``)

Well-formed ``application/xhtml+xml`` stays on the XML parser (Expat).
``text/html`` (and other non-XHTML HTML media types) use ``selectolax``'s
Lexbor HTML5 parser, falling back to the legacy ``HtmlFlowParser`` / XML
paths with an actionable warning if ``selectolax`` is unavailable or fails,
or when read-along retries an older saved script (``legacy_fallback=True``).
"""
from __future__ import annotations

from html.parser import HTMLParser
import logging
import re
import threading
from typing import Literal
import xml.etree.ElementTree as ET

try:
    from selectolax.lexbor import LexborHTMLParser as _LexborHTMLParser
    SELECTOLAX_AVAILABLE = True
except ImportError:
    _LexborHTMLParser = None
    SELECTOLAX_AVAILABLE = False

ParserKind = Literal["xml", "html5", "legacy_html"]

XHTML_NS = "http://www.w3.org/1999/xhtml"
SVG_NS = "http://www.w3.org/2000/svg"
MATH_NS = "http://www.w3.org/1998/Math/MathML"
XML_NS = "http://www.w3.org/XML/1998/namespace"
EPUB_NS = "http://www.idpf.org/2007/ops"
XLINK_NS = "http://www.w3.org/1999/xlink"

INSTALL_SELECTOLAX_HINT = (
    "Install selectolax==1.0.2 "
    "(uv pip install -r app/requirements.txt or pip install selectolax==1.0.2)."
)

# Read-along ElementTree serialization recurses in Python/C; cap tree depth
# before building elements so 100,000-deep hostile nesting fails closed cleanly
# with the existing "too deeply nested" refusal instead of crashing the process.
MAX_HTML5_XHTML_DEPTH = 400

# WHATWG HTML5 §13.2.4.2 foreign integration points.
_SVG_HTML_INTEGRATION = frozenset({"foreignObject", "desc", "title"})
_MATH_TEXT_INTEGRATION = frozenset({"mi", "mo", "mn", "ms", "mtext"})
_ANNOTATION_HTML_ENCODINGS = frozenset({"text/html", "application/xhtml+xml"})

# WHATWG HTML5 §13.2.4.3 active formatting elements: the only elements HTML5
# tree construction (adoption agency / reconstruct active formatting elements)
# can clone with their attributes (including `id`).
_HTML5_FORMATTING_TAGS = frozenset({
    "a", "b", "big", "code", "em", "font", "i", "nobr",
    "s", "small", "strike", "strong", "tt", "u",
})

# WHATWG HTML5 mixed-case SVG/MathML element and attribute names that must NOT
# be lowercased when rewriting uppercase HTML CSS type selectors (#3651).
_FOREIGN_CAMEL_TAGS_LOWER = frozenset({
    name.lower() for name in (
        "altGlyph", "altGlyphDef", "altGlyphItem", "animateColor",
        "animateMotion", "animateTransform", "clipPath", "feBlend",
        "feColorMatrix", "feComponentTransfer", "feComposite",
        "feConvolveMatrix", "feDiffuseLighting", "feDisplacementMap",
        "feDistantLight", "feDropShadow", "feFlood", "feFuncA", "feFuncB",
        "feFuncG", "feFuncR", "feGaussianBlur", "feImage", "feMerge",
        "feMergeNode", "feMorphology", "feOffset", "fePointLight",
        "feSpecularLighting", "feSpotLight", "feTile", "feTurbulence",
        "foreignObject", "glyphRef", "linearGradient", "radialGradient",
        "textPath",
    )
})
_FOREIGN_CAMEL_ATTRS_LOWER = frozenset({
    name.lower() for name in (
        "attributeName", "attributeType", "baseFrequency", "baseProfile",
        "calcMode", "clipPathUnits", "diffuseConstant", "edgeMode",
        "filterUnits", "gradientTransform", "gradientUnits", "kernelMatrix",
        "kernelUnitLength", "keyPoints", "keySplines", "keyTimes",
        "lengthAdjust", "limitingConeAngle", "markerHeight", "markerUnits",
        "markerWidth", "maskContentUnits", "maskUnits", "numOctaves",
        "pathLength", "patternContentUnits", "patternTransform",
        "patternUnits", "pointsAtX", "pointsAtY", "pointsAtZ",
        "preserveAlpha", "preserveAspectRatio", "primitiveUnits", "refX",
        "refY", "repeatCount", "repeatDur", "requiredExtensions",
        "requiredFeatures", "specularConstant", "specularExponent",
        "spreadMethod", "startOffset", "stdDeviation", "stitchTiles",
        "surfaceScale", "systemLanguage", "tableValues", "targetX", "targetY",
        "textLength", "viewBox", "viewTarget", "xChannelSelector",
        "yChannelSelector", "zoomAndPan", "definitionURL",
    )
})

# Invalid XML 1.0 characters (C0 controls other than \t, \n, \r; surrogates; FFFE/FFFF).
_INVALID_XML_CHAR_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]"
)
_XML_NCNAME_RE = re.compile(
    r"^[A-Za-z_\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02FF\u0370-\u037D\u037F-\u1FFF"
    r"\u200C-\u200D\u2070-\u218F\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF\uFDF0-\uFFFD]"
    r"[A-Za-z0-9_.\-\u00B7\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u037D\u037F-\u1FFF"
    r"\u200C-\u200D\u203F-\u2040\u2070-\u218F\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF\uFDF0-\uFFFD]*$"
)

_ASCII_LOWER = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)

_NS_REGISTERED = False
_WARN_LOCK = threading.Lock()
_WARNED_KEYS: set[tuple[str, str]] = set()

_UNCLOSED_TEMPLATE_TAG = "aa2-unclosed-template"
_RAWTEXT_SKIP_TAGS = ("script", "style", "title")
_HTML_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})


def _get_lexbor_parser_cls():
    if not SELECTOLAX_AVAILABLE or _LexborHTMLParser is None:
        return None
    return _LexborHTMLParser


def select_epub_chapter_parser(
    media_type: str | None,
    *,
    xml_well_formed: bool | None = None,
    legacy_fallback: bool = False,
) -> ParserKind:
    """Single source of dispatch (Rule 15) for which parser reads an EPUB chapter.

    Used by all four readers (import, alignment, visibility check, read-along):
    - Well-formed ``application/xhtml+xml`` stays on ``"xml"``.
    - Broken ``application/xhtml+xml`` (``xml_well_formed is False``) returns
      ``"legacy_html"`` for forgiving readers (preserving main's documented
      ``omit_hidden=False`` contract) and ``"xml"`` when strict XML is required.
    - ``text/html`` (and other non-XHTML HTML media types) returns ``"html5"``
      unless ``legacy_fallback`` is requested or ``selectolax`` is unavailable,
      in which case it returns ``"legacy_html"``.
    """
    mt = (media_type or "").split(";", 1)[0].strip().lower()
    if mt == "application/xhtml+xml":
        return "legacy_html" if xml_well_formed is False else "xml"
    if "html" not in mt:
        return "xml"
    if legacy_fallback or _get_lexbor_parser_cls() is None:
        return "legacy_html"
    return "html5"


def _load_review_startup():
    try:
        import review_startup
        return review_startup
    except ModuleNotFoundError as error:
        if error.name != "review_startup":
            raise
    try:
        from app import review_startup
        return review_startup
    except ModuleNotFoundError:
        return None


def reset_html5_fallback_warnings() -> None:
    """Clear per-session warning deduplication state (intended for tests)."""
    with _WARN_LOCK:
        _WARNED_KEYS.clear()


def warn_html5_fallback(
    reason: str,
    *,
    resource: str | None = None,
    error: BaseException | None = None,
) -> None:
    """Emit a warning to both the AlexandriaUI logger and the app diagnostics log.

    Rule C: when ``selectolax`` is missing or fails, chapters fall back to the
    legacy parser and never fail silently. Logging to both ``AlexandriaUI`` and
    ``review_startup.record_failure`` puts the warning in the app's log
    (``diagnostics.log``) as well as the console.
    """
    review_startup = _load_review_startup()
    log_key = ""
    if review_startup is not None:
        try:
            log_key = str(review_startup.get_failure_log_path())
        except (OSError, RuntimeError, ValueError, TypeError):
            log_key = ""
    dedup_key = (reason, log_key) if reason == "missing_selectolax" else None
    if dedup_key is not None:
        with _WARN_LOCK:
            if dedup_key in _WARNED_KEYS:
                return
            _WARNED_KEYS.add(dedup_key)

    if reason == "missing_selectolax":
        message = (
            "selectolax is not installed; reading text/html EPUB chapters with "
            f"the legacy HTML parser. {INSTALL_SELECTOLAX_HINT}"
        )
    else:
        err_name = type(error).__name__ if error is not None else "Error"
        target = f" for {resource!r}" if resource else ""
        message = (
            f"selectolax HTML5 parse failed ({err_name}){target}; falling back "
            f"to the legacy HTML parser. {INSTALL_SELECTOLAX_HINT}"
        )

    logging.getLogger("AlexandriaUI").warning("%s", message)
    if review_startup is not None:
        try:
            review_startup.record_failure(
                "epub_html5_fallback",
                error if error is not None else ImportError(message),
                task="epub_html5",
                operation=reason,
                category="install-selectolax",
                resource=resource,
                level=logging.WARNING,
            )
        except (OSError, RuntimeError, ValueError, TypeError):
            logging.getLogger("AlexandriaUI").debug(
                "Could not write epub_html5 fallback diagnostic entry",
                exc_info=True,
            )


def _ensure_namespaces_registered() -> None:
    global _NS_REGISTERED
    if _NS_REGISTERED:
        return
    ET.register_namespace("", XHTML_NS)
    ET.register_namespace("epub", EPUB_NS)
    ET.register_namespace("svg", SVG_NS)
    ET.register_namespace("m", MATH_NS)
    ET.register_namespace("xlink", XLINK_NS)
    _NS_REGISTERED = True


def _clean_xml_text(text: str) -> str:
    if not text:
        return ""
    if _INVALID_XML_CHAR_RE.search(text):
        return _INVALID_XML_CHAR_RE.sub("", text)
    return text


def _coerce_ncname(name: str) -> str:
    coerced = name.replace(":", "U00003A")
    if _XML_NCNAME_RE.match(coerced):
        return coerced
    out = []
    for i, ch in enumerate(coerced):
        piece = ch if _XML_NCNAME_RE.match(("a" if i else "") + ch) else f"U{ord(ch):06X}"
        out.append(piece)
    res = "".join(out)
    if not res or not _XML_NCNAME_RE.match(res):
        return "U" + res
    return res


def _strip_hidden_attr_from_starttag(raw_tag: str) -> str:
    """Remove standalone ``hidden`` attributes from one HTML start tag string.

    Respects quoted attribute values so ``class="foo hidden"`` and
    ``aria-hidden="true"`` / ``data-hidden=""`` are never modified.
    """
    n = len(raw_tag)
    if n < 3 or raw_tag[0] != "<":
        return raw_tag
    i = 1
    while i < n and not raw_tag[i].isspace() and raw_tag[i] not in "/>":
        i += 1
    out = [raw_tag[:i]]
    while i < n:
        ws_start = i
        while i < n and raw_tag[i].isspace():
            i += 1
        if i >= n or raw_tag[i] in "/>":
            out.append(raw_tag[ws_start:])
            break
        attr_start = i
        while i < n and not raw_tag[i].isspace() and raw_tag[i] not in "=/>":
            i += 1
        name = raw_tag[attr_start:i]
        j = i
        while j < n and raw_tag[j].isspace():
            j += 1
        if j < n and raw_tag[j] == "=":
            j += 1
            while j < n and raw_tag[j].isspace():
                j += 1
            if j < n and raw_tag[j] in ("'", '"'):
                quote = raw_tag[j]
                j += 1
                while j < n and raw_tag[j] != quote:
                    j += 1
                if j < n:
                    j += 1
            else:
                while j < n and not raw_tag[j].isspace() and raw_tag[j] != ">":
                    j += 1
            i = j
        if name.lower() == "hidden":
            continue
        out.append(raw_tag[ws_start:i])
    return "".join(out)


def _rename_template_starttag(raw_tag: str) -> str:
    """Rename ``<template...`` to ``<aa2-unclosed-template...`` preserving attrs."""
    if raw_tag[:9].lower() == "<template" and (
        len(raw_tag) == 9 or raw_tag[9].isspace() or raw_tag[9] in "/>"
    ):
        return f"<{_UNCLOSED_TEMPLATE_TAG}" + raw_tag[9:]
    return raw_tag


def _line_starts(text: str) -> list[int]:
    starts = [0]
    pos = text.find("\n")
    while pos != -1:
        starts.append(pos + 1)
        pos = text.find("\n", pos + 1)
    return starts


def guard_unclosed_html5_hiding(markup: str) -> str:
    """Apply the #3304 safety rule before Lexbor parses a ``text/html`` chapter.

    In WHATWG HTML5, an unclosed ``<div hidden>`` or ``<template>`` hides every
    following word to the end of its parent or chapter. Rule #3304 keeps those
    words readable by neutralizing:
    - ``hidden`` on an element that lacks its end tag (leaving optional-end
      elements whose parent is closed, and leaving ``aria-hidden``, untouched),
    - ``<template>`` start tags that may lack a matching ``</template>``.

    Fast path: returns ``markup`` unchanged when neither ``hidden`` nor
    ``<template`` occurs in the chapter.
    """
    folded = markup.lower()
    if "hidden" not in folded and "<template" not in folded:
        return markup
    import alexandria_alignment as al

    scan = al._MissingEndScan()
    scan.feed_tags(markup)
    missing = scan.get_missing_ends()
    if not missing:
        return markup
    has_unclosed_template = "template" in missing
    if not (scan.has_hidden or has_unclosed_template):
        return markup

    starts = _line_starts(markup)
    edits: list[tuple[int, int, str]] = []

    class _GuardPass(al.HtmlFlowParser):
        def __init__(self):
            super().__init__(html_rcdata=True, omit_hidden=False)
            self._rules = self._HTML_RULES
            self._scopes = self._HIDDEN_SCOPES
            self._missing_ends = missing if scan.has_hidden else {"template": missing["template"]}

        def feed(self, data):
            HTMLParser.feed(self, data)

        def handle_starttag(self, tag, attrs):
            if self._template_depth:
                if tag == "template":
                    self._template_depth += 1
                return
            if tag == "template":
                if self._may_lack_end("template"):
                    raw_tag = self.get_starttag_text() or ""
                    if raw_tag:
                        line, col = self.getpos()
                        pos = starts[line - 1] + col
                        if markup[pos:pos + len(raw_tag)] == raw_tag:
                            edits.append((pos, pos + len(raw_tag), _rename_template_starttag(raw_tag)))
                else:
                    self._template_depth += 1
                return
            has_hidden_attr = any(k.lower() == "hidden" for k, _ in attrs)
            if has_hidden_attr and scan.has_hidden and self._may_lack_end(tag):
                raw_tag = self.get_starttag_text() or ""
                if raw_tag:
                    line, col = self.getpos()
                    pos = starts[line - 1] + col
                    if markup[pos:pos + len(raw_tag)] == raw_tag:
                        edits.append((pos, pos + len(raw_tag), _strip_hidden_attr_from_starttag(raw_tag)))
            super().handle_starttag(tag, attrs)

        def handle_endtag(self, tag):
            if self._template_depth:
                if tag == "template":
                    self._template_depth -= 1
                return
            super().handle_endtag(tag)

        def handle_data(self, data):
            pass

        def on_start(self, tag, attrs):
            pass

        def on_end(self, tag):
            pass

    _GuardPass().feed(markup)
    if not edits:
        return markup
    pieces: list[str] = []
    cursor = 0
    for start, end, repl in edits:
        if start < cursor:
            continue
        pieces.append(markup[cursor:start])
        pieces.append(repl)
        cursor = end
    pieces.append(markup[cursor:])
    return "".join(pieces)


def check_unclosed_skipped_rawtext(markup: str) -> str | None:
    """Return the tag name when a ``<script>``, ``<style>``, or HTML ``<title>``
    is left unclosed at EOF (Rule C: skipped rawtext would hide the rest of the
    chapter silently), or ``None`` when all skipped rawtext elements are closed.
    """
    folded = markup.lower()
    if not any(folded.count(f"<{tag}") > folded.count(f"</{tag}") for tag in _RAWTEXT_SKIP_TAGS):
        return None
    import alexandria_alignment as al

    class _RawtextBalanceScan(al.Html5CommentMixin, HTMLParser):
        def __init__(self):
            super().__init__()
            self.CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + tuple(al.HTML_RCDATA_TAGS)
            self._foreign_depth = 0
            self._template_depth = 0

        def set_cdata_mode(self, elem, **options):
            if elem == "title" and self._foreign_depth > 0:
                return
            super().set_cdata_mode(elem, **options)

        def handle_starttag(self, tag, attrs):
            if self._template_depth:
                if tag == "template":
                    self._template_depth += 1
                return
            if tag == "template":
                self._template_depth += 1
                return
            if tag in ("svg", "math"):
                self._foreign_depth += 1

        def handle_endtag(self, tag):
            if self._template_depth:
                if tag == "template":
                    self._template_depth -= 1
                return
            if tag in ("svg", "math") and self._foreign_depth > 0:
                self._foreign_depth -= 1

        def handle_data(self, data):
            pass

    scan = _RawtextBalanceScan()
    scan.feed(markup)
    if scan.cdata_elem in _RAWTEXT_SKIP_TAGS and not scan._template_depth:
        if scan.cdata_elem != "title" or scan._foreign_depth == 0:
            return scan.cdata_elem
    return None


def _count_source_ids(markup: str) -> dict[str, int]:
    """Count real HTML ``id`` / ``xml:id`` attribute occurrences in decoded source.

    Uses ``HTMLParser`` with ``Html5CommentMixin`` so text nodes, comments,
    ``<script>``, ``<style>``, and ``<textarea>`` payloads are ignored and HTML
    character references inside attribute values are decoded accurately.
    """
    import alexandria_alignment as al

    counts: dict[str, int] = {}

    class _IdCounter(al.Html5CommentMixin, HTMLParser):
        def __init__(self):
            super().__init__()
            self.CDATA_CONTENT_ELEMENTS = HTMLParser.CDATA_CONTENT_ELEMENTS + tuple(al.HTML_RCDATA_TAGS)

        def handle_starttag(self, tag, attrs):
            seen_attr_names: set[str] = set()
            for name, val in attrs:
                low = name.lower()
                if low in ("id", "xml:id"):
                    if low in seen_attr_names:
                        continue
                    seen_attr_names.add(low)
                    if val:
                        counts[val] = counts.get(val, 0) + 1

        def handle_data(self, data):
            pass

    counter = _IdCounter()
    counter.feed(markup)
    return counts


def _next_element_namespaces(
    raw_tag: str,
    attrs: dict[str, str | None],
    cur_ns: str,
) -> tuple[str, str]:
    """Return ``(elem_ns, child_ns)`` per WHATWG HTML5 foreign-content rules."""
    if cur_ns == XHTML_NS:
        if raw_tag == "svg":
            return SVG_NS, SVG_NS
        if raw_tag == "math":
            return MATH_NS, MATH_NS
        return XHTML_NS, XHTML_NS
    if cur_ns == SVG_NS:
        if raw_tag in _SVG_HTML_INTEGRATION:
            return SVG_NS, XHTML_NS
        return SVG_NS, SVG_NS
    if cur_ns == MATH_NS:
        if raw_tag in _MATH_TEXT_INTEGRATION:
            return MATH_NS, XHTML_NS
        if raw_tag == "annotation-xml":
            enc = (attrs.get("encoding") or "").strip().lower()
            if enc in _ANNOTATION_HTML_ENCODINGS:
                return MATH_NS, XHTML_NS
        return MATH_NS, MATH_NS
    return cur_ns, cur_ns


def _is_lexbor_node_hidden(raw_tag: str, attrs: dict[str, str | None], elem_ns: str) -> tuple[bool, bool]:
    """Return ``(is_hidden, by_aria)`` for one Lexbor element."""
    aria_val = attrs.get("aria-hidden")
    by_aria = aria_val is not None and aria_val.strip().lower() == "true"
    if by_aria:
        return True, True
    if elem_ns == XHTML_NS and raw_tag != "head" and "hidden" in attrs:
        return True, False
    return False, False


def _find_first_hidden_tag_line(markup: str, tag: str, *, by_aria: bool) -> int:
    attr = "aria-hidden" if by_aria else "hidden"
    match = re.search(
        rf"<{re.escape(tag)}\b[^>]*?(?<![\w-]){attr}(?=[\s=/>]|$)",
        markup,
        re.IGNORECASE,
    )
    if match is None:
        match = re.search(rf"<{re.escape(tag)}(?=[\s/>]|$)", markup, re.IGNORECASE)
    if match is None:
        return 1
    return markup.count("\n", 0, match.start()) + 1


def _parse_lexbor(markup: str):
    parser_cls = _get_lexbor_parser_cls()
    if parser_cls is None:
        raise ImportError("selectolax is not installed")
    return parser_cls(markup, scripting=False)


def feed_html5_to_extractor(
    markup: str,
    extractor,
    *,
    xml_stats: dict | None = None,
    reject_unclosed_skipped: bool = True,
) -> None:
    """Parse ``text/html`` with Lexbor and drive ``_HTMLTextExtractor`` iteratively.

    Runs iteratively with an explicit Python stack so 100,000-deep hostile
    nesting never hits Python's recursion limit.
    """
    import alexandria_alignment as al

    if reject_unclosed_skipped:
        unclosed = check_unclosed_skipped_rawtext(markup)
        if unclosed is not None:
            extractor._skip_stack.append(unclosed)
            return
    guarded = guard_unclosed_html5_hiding(markup)
    tree = _parse_lexbor(guarded)
    root = tree.root
    if root is None:
        return

    labels = al.ForeignLabelSpacing(html=True)
    # Stack items:
    #   (node, is_exit, cur_ns, hidden_depth, in_svg, in_ruby, flow_tag, elem_depth)
    stack: list[tuple] = [(root, False, XHTML_NS, 0, False, False, "", 0)]
    hidden_elements = 0
    first_hidden_location: str | None = None

    while stack:
        node, is_exit, cur_ns, hidden_depth, in_svg, in_ruby, flow_tag, elem_depth = stack.pop()
        if is_exit:
            if hidden_depth == 0:
                if in_svg and not in_ruby:
                    labels.end_element(elem_depth)
                extractor.on_end(flow_tag)
            continue

        raw_tag = node.tag
        if raw_tag == "-text":
            if hidden_depth == 0:
                txt = node.text_content or ""
                if txt:
                    if not in_ruby and labels.consume_text(txt):
                        extractor.on_text(" ")
                    extractor.on_text(txt)
            continue
        if raw_tag in ("-comment", "-doctype") or not raw_tag:
            continue

        attrs = node.attributes or {}
        elem_ns, child_ns = _next_element_namespaces(raw_tag, attrs, cur_ns)

        # Skip non-spoken subtrees completely (script/style in any namespace,
        # title outside SVG, and closed template in HTML namespace).
        if raw_tag in ("script", "style"):
            continue
        if raw_tag == "title" and elem_ns != SVG_NS:
            continue
        if elem_ns == XHTML_NS and raw_tag == "template":
            continue

        is_hidden, by_aria = _is_lexbor_node_hidden(raw_tag, attrs, elem_ns)
        next_hidden_depth = hidden_depth
        if hidden_depth == 0 and is_hidden:
            next_hidden_depth = 1
            if raw_tag not in _HTML_VOID_TAGS:
                hidden_elements += 1
                if first_hidden_location is None:
                    line = _find_first_hidden_tag_line(markup, raw_tag, by_aria=by_aria)
                    first_hidden_location = f"line {line}, <{raw_tag}>"
        elif hidden_depth > 0:
            next_hidden_depth = hidden_depth + 1

        attrs_list = [(k, "" if v is None else str(v)) for k, v in attrs.items()]
        next_in_svg = in_svg or elem_ns == SVG_NS
        next_in_ruby = in_ruby or (elem_ns == XHTML_NS and raw_tag == "ruby")

        if raw_tag == _UNCLOSED_TEMPLATE_TAG or (elem_ns != XHTML_NS and raw_tag not in ("svg", "math")):
            out_tag = "aa2-foreign"
        else:
            out_tag = raw_tag

        next_depth = elem_depth + 1
        if next_hidden_depth == 0:
            if next_in_svg and raw_tag not in _HTML_VOID_TAGS and not next_in_ruby:
                labels.start_element(next_depth, "", raw_tag)
            extractor.on_start(out_tag, attrs_list)
            if raw_tag not in _HTML_VOID_TAGS:
                stack.append((node, True, cur_ns, 0, next_in_svg, next_in_ruby, out_tag, next_depth))
        else:
            extractor.on_hidden_start(raw_tag, attrs_list)

        children = []
        ch = node.child
        while ch is not None:
            children.append(ch)
            ch = ch.next
        for ch in reversed(children):
            stack.append((ch, False, child_ns, next_hidden_depth, next_in_svg, next_in_ruby, "", next_depth))

    if xml_stats is not None:
        xml_stats["hidden_elements"] = hidden_elements
        xml_stats["first_hidden_location"] = first_hidden_location
        xml_stats["hidden_anchors"] = extractor.hidden_anchors


def extract_html5_alignment_text(
    markup: str,
) -> tuple[str, bool, bool, bool]:
    """Extract alignment visible text from ``text/html`` using Lexbor iteratively.

    Returns ``(text, item_hidden, hidden_text_removed, visible_text_remains)``
    matching ``alexandria_alignment.load_epub``'s exact visibility and word
    boundary rules without EbookLib/lxml/BeautifulSoup double-parsing.
    """
    import alexandria_alignment as al

    guarded = guard_unclosed_html5_hiding(markup)
    tree = _parse_lexbor(guarded)
    root = tree.root
    if root is None:
        return "", False, False, False

    block_tags = al.HTML_BLOCKS | al.HTML_CONTAINERS | {"br", "hr", "option", "body"}
    labels = al.ForeignLabelSpacing(html=True)
    chunks: list[str] = []
    ruby = None
    boundary = False
    hidden_text_removed = False

    # Stack items:
    #   (node, is_exit, cur_ns, hidden_depth, hidden_by_aria, in_svg, elem_depth)
    stack: list[tuple] = [(root, False, XHTML_NS, 0, False, False, 0)]

    while stack:
        node, is_exit, cur_ns, hidden_depth, hidden_by_aria, in_svg, elem_depth = stack.pop()
        if is_exit:
            raw_tag = node.tag or ""
            if hidden_depth == 0:
                if in_svg and ruby is None:
                    labels.end_element(elem_depth)
                if ruby is not None:
                    if ruby.end_tag(raw_tag):
                        spoken = ruby.get_spoken_text()
                        ruby = None
                        if spoken:
                            if chunks and (boundary or spoken.isspace() or chunks[-1].isspace()):
                                chunks.append(" ")
                            chunks.append(spoken)
                            boundary = False
                elif cur_ns == XHTML_NS and raw_tag in block_tags:
                    boundary = True
            continue

        raw_tag = node.tag
        if raw_tag == "-text":
            txt = node.text_content or ""
            if not txt:
                continue
            if hidden_depth > 0:
                if not hidden_by_aria and txt.strip():
                    hidden_text_removed = True
                continue
            if ruby is not None:
                ruby.add(txt)
                continue
            if labels.consume_text(txt):
                boundary = True
            if chunks and (boundary or txt.isspace() or chunks[-1].isspace()):
                chunks.append(" ")
            chunks.append(txt)
            boundary = False
            continue
        if raw_tag in ("-comment", "-doctype") or not raw_tag:
            continue

        attrs = node.attributes or {}
        elem_ns, child_ns = _next_element_namespaces(raw_tag, attrs, cur_ns)

        if raw_tag in ("script", "style"):
            continue
        if raw_tag == "title" and elem_ns != SVG_NS:
            continue
        if elem_ns == XHTML_NS and raw_tag == "template":
            continue

        is_hidden, by_aria = _is_lexbor_node_hidden(raw_tag, attrs, elem_ns)
        if hidden_depth == 0 and is_hidden:
            next_hidden_depth = 1
            next_by_aria = by_aria
        elif hidden_depth > 0:
            next_hidden_depth = hidden_depth + 1
            next_by_aria = hidden_by_aria
        else:
            next_hidden_depth = 0
            next_by_aria = False

        next_in_svg = in_svg or elem_ns == SVG_NS
        next_depth = elem_depth + 1

        if next_hidden_depth == 0:
            if ruby is not None:
                ruby.start_tag(raw_tag)
            else:
                if elem_ns == XHTML_NS and raw_tag == al._RUBY_TAG:
                    ruby = al._get_ruby_collector()
                if next_in_svg and raw_tag not in _HTML_VOID_TAGS and ruby is None:
                    labels.start_element(next_depth, "", raw_tag)
                if elem_ns == XHTML_NS and raw_tag in block_tags:
                    boundary = True

        stack.append((node, True, elem_ns, next_hidden_depth, next_by_aria, next_in_svg, next_depth))
        children = []
        ch = node.child
        while ch is not None:
            children.append(ch)
            ch = ch.next
        for ch in reversed(children):
            stack.append((ch, False, child_ns, next_hidden_depth, next_by_aria, next_in_svg, next_depth))

    text = al.get_epub_word_text("".join(chunks))
    item_hidden = hidden_text_removed
    visible_text_remains = bool(text.strip())
    return text, item_hidden, hidden_text_removed, visible_text_remains


def html5_to_xhtml_element(
    markup: str,
    *,
    dedup_reconstructed_ids: bool = True,
    max_depth: int = MAX_HTML5_XHTML_DEPTH,
) -> ET.Element:
    """Parse ``text/html`` with Lexbor and build a well-formed XHTML ElementTree.

    Built iteratively with an explicit depth limit (raises ``RecursionError``
    if exceeded, matching ``epub_readaloud.get_xhtml_segments``'s existing
    nesting refusal).

    Cloned ``id``s (WHATWG active formatting reconstruction): when a later copy
    of one of the 14 formatting tags carries an ``id`` already emitted earlier,
    that cloned ``id`` is dropped **only** when that ``id`` occurs exactly once
    in the decoded source (``source_id_counts.get(val, 0) == 1``). Genuine
    source duplicates are preserved so ``epub_readaloud`` refuses ambiguous SMIL
    targets.
    """
    _ensure_namespaces_registered()
    guarded = guard_unclosed_html5_hiding(markup)
    tree = _parse_lexbor(guarded)
    root_node = tree.root
    if root_node is None:
        return ET.Element(f"{{{XHTML_NS}}}html")

    source_id_counts: dict[str, int] | None = None
    emitted_ids: set[str] = set()

    def _make_element(
        node,
        cur_ns: str,
        ns_decls: dict[str, str],
    ) -> tuple[ET.Element, str, dict[str, str], str]:
        nonlocal source_id_counts
        raw_tag = node.tag or "div"
        attrs_raw = node.attributes or {}

        local_ns_decls = ns_decls
        for k, v in attrs_raw.items():
            if k.startswith("xmlns:") and v:
                prefix = k[6:]
                if _XML_NCNAME_RE.match(prefix):
                    if local_ns_decls is ns_decls:
                        local_ns_decls = dict(ns_decls)
                    local_ns_decls[prefix] = v
                    if prefix not in ("", "xml", "xmlns"):
                        ET.register_namespace(prefix, v)

        elem_ns, child_ns = _next_element_namespaces(raw_tag, attrs_raw, cur_ns)
        et_tag = f"{{{elem_ns}}}{_coerce_ncname(raw_tag)}"
        el = ET.Element(et_tag)

        seen_attrs: set[str] = set()
        for k, v in attrs_raw.items():
            if k == "xmlns" or k.startswith("xmlns:"):
                continue
            val = _clean_xml_text("" if v is None else str(v))
            if elem_ns != XHTML_NS and k.lower() == "hidden":
                # SVG/MathML elements ignore HTML `hidden`; strip before XML export.
                continue
            if ":" in k:
                prefix, _, local = k.partition(":")
                if prefix == "xml" and _XML_NCNAME_RE.match(local):
                    et_key = f"{{{XML_NS}}}{local}"
                elif prefix == "xlink" and _XML_NCNAME_RE.match(local):
                    et_key = f"{{{XLINK_NS}}}{local}"
                elif prefix == "epub" and _XML_NCNAME_RE.match(local):
                    et_key = f"{{{local_ns_decls.get('epub', EPUB_NS)}}}{local}"
                elif prefix in local_ns_decls and _XML_NCNAME_RE.match(local):
                    et_key = f"{{{local_ns_decls[prefix]}}}{local}"
                else:
                    et_key = _coerce_ncname(k)
            else:
                et_key = k if _XML_NCNAME_RE.match(k) else _coerce_ncname(k)

            if et_key in seen_attrs:
                continue
            if (
                dedup_reconstructed_ids
                and et_key == "id"
                and elem_ns == XHTML_NS
                and raw_tag in _HTML5_FORMATTING_TAGS
                and val
                and val in emitted_ids
            ):
                if source_id_counts is None:
                    source_id_counts = _count_source_ids(guarded)
                if source_id_counts.get(val, 0) == 1:
                    continue
            seen_attrs.add(et_key)
            if et_key in ("id", f"{{{XML_NS}}}id") and val:
                emitted_ids.add(val)
            el.set(et_key, val)
        return el, child_ns, local_ns_decls, elem_ns

    def _iter_children(node, elem_ns: str):
        # Preserve closed <template> fragment children so read-along's
        # _scan_hidden_elements can diagnose older scripts containing template words.
        if elem_ns == XHTML_NS and node.tag == "template":
            out = []
            for frag in node.template_fragments() or ():
                ch = frag.child
                while ch is not None:
                    out.append(ch)
                    ch = ch.next
            return out
        out = []
        ch = node.child
        while ch is not None:
            out.append(ch)
            ch = ch.next
        return out

    root_el, root_child_ns, root_ns_decls, root_elem_ns = _make_element(
        root_node, XHTML_NS, {"xml": XML_NS}
    )
    # Explicit stack entries: (lexbor_children_list, idx, parent_el, child_ns, ns_decls, depth, last_child)
    stack: list[list] = [
        [_iter_children(root_node, root_elem_ns), 0, root_el, root_child_ns, root_ns_decls, 1, None]
    ]

    while stack:
        frame = stack[-1]
        children, idx, parent_el, child_ns, ns_decls, depth, last_child = frame
        if idx >= len(children):
            stack.pop()
            continue
        ch = children[idx]
        frame[1] = idx + 1
        ctag = ch.tag
        if ctag == "-text":
            txt = _clean_xml_text(ch.text_content or "")
            if txt:
                if last_child is None:
                    parent_el.text = (parent_el.text or "") + txt
                else:
                    last_child.tail = (last_child.tail or "") + txt
            continue
        if ctag in ("-comment", "-doctype") or not ctag:
            continue
        if depth >= max_depth:
            raise RecursionError("HTML5 document exceeds maximum element nesting depth")
        sub_el, sub_child_ns, sub_ns_decls, sub_elem_ns = _make_element(ch, child_ns, ns_decls)
        parent_el.append(sub_el)
        frame[6] = sub_el
        sub_children = _iter_children(ch, sub_elem_ns)
        if sub_children:
            stack.append([sub_children, 0, sub_el, sub_child_ns, sub_ns_decls, depth + 1, None])

    return root_el


# ---------------------------------------------------------------------------
# #3651: CSS type selector lowercasing for text/html -> XHTML conversion
# ---------------------------------------------------------------------------

_NESTED_RULE_AT_RULES = frozenset({
    "media", "supports", "layer", "container", "document", "scope", "starting-style",
})
_SELECTOR_PSEUDO_FUNCS = frozenset({
    "is", "where", "not", "has", "matches", "-webkit-any", "-moz-any",
})


def _is_css_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch == "_" or ch == "-" or ord(ch) >= 0x80


def _is_css_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "-") or ord(ch) >= 0x80


def _read_css_string(css: str, i: int) -> int:
    quote = css[i]
    n = len(css)
    i += 1
    while i < n:
        ch = css[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i + 1
        i += 1
    return n


def _read_css_comment(css: str, i: int) -> int:
    end = css.find("*/", i + 2)
    return len(css) if end < 0 else end + 2


def _read_css_ident(css: str, i: int) -> int:
    n = len(css)
    while i < n:
        ch = css[i]
        if ch == "\\":
            i += 2
            continue
        if _is_css_ident_char(ch):
            i += 1
            continue
        break
    return i


def _lowercase_css_html_ident(ident: str, *, is_attr: bool = False) -> str:
    if not ident or ident.startswith("--") or "\\" in ident:
        return ident
    folded = ident.translate(_ASCII_LOWER)
    if folded == ident:
        return ident
    if is_attr:
        if folded in _FOREIGN_CAMEL_ATTRS_LOWER:
            return ident
        return folded
    if folded in _FOREIGN_CAMEL_TAGS_LOWER:
        return ident
    return folded


def _rewrite_css_selector_list(sel: str) -> str:
    """Rewrite uppercase HTML type selectors (and HTML attribute names) in a CSS selector list.

    Preserves class/ID selectors (``.Lead``, ``#Chap1``), quoted attribute values,
    custom properties (``--Var``), namespace-prefixed selectors (``svg|text``),
    and SVG/MathML mixed-case names (``linearGradient``, ``viewBox``).
    """
    n = len(sel)
    out: list[str] = []
    i = 0
    # State:
    #   expect_type: True at start of a compound selector or after combinator/comma
    #   prev_sig: last non-whitespace/non-comment punctuation ('.', '#', ':', '|', etc.)
    expect_type = True
    prev_sig = ""

    while i < n:
        ch = sel[i]
        if ch.isspace():
            start = i
            while i < n and sel[i].isspace():
                i += 1
            out.append(sel[start:i])
            if prev_sig not in (".", "#", ":", "|"):
                expect_type = True
                prev_sig = " "
            continue
        if ch == "/" and i + 1 < n and sel[i + 1] == "*":
            end = _read_css_comment(sel, i)
            out.append(sel[i:end])
            i = end
            continue
        if ch in ("'", '"'):
            end = _read_css_string(sel, i)
            out.append(sel[i:end])
            i = end
            expect_type = False
            prev_sig = '"'
            continue
        if ch == "[":
            # Attribute selector: [attr] or [attr="val" i] or [ns|attr="val"]
            out.append("[")
            i += 1
            # Skip leading whitespace/comments
            while i < n:
                if sel[i].isspace():
                    out.append(sel[i])
                    i += 1
                elif sel[i] == "/" and i + 1 < n and sel[i + 1] == "*":
                    end = _read_css_comment(sel, i)
                    out.append(sel[i:end])
                    i = end
                else:
                    break
            # Read optional namespace prefix or attribute name
            if i < n and _is_css_ident_start(sel[i]):
                end = _read_css_ident(sel, i)
                ident = sel[i:end]
                if end < n and sel[end] == "|":
                    # Namespace-prefixed attribute (e.g. epub|type): keep verbatim
                    out.append(ident)
                    out.append("|")
                    i = end + 1
                    if i < n and _is_css_ident_start(sel[i]):
                        end2 = _read_css_ident(sel, i)
                        out.append(sel[i:end2])
                        i = end2
                else:
                    out.append(_lowercase_css_html_ident(ident, is_attr=True))
                    i = end
            # Copy the rest of [...] verbatim (operator, value, case flag)
            while i < n:
                c2 = sel[i]
                if c2 in ("'", '"'):
                    end = _read_css_string(sel, i)
                    out.append(sel[i:end])
                    i = end
                elif c2 == "/" and i + 1 < n and sel[i + 1] == "*":
                    end = _read_css_comment(sel, i)
                    out.append(sel[i:end])
                    i = end
                elif c2 == "]":
                    out.append("]")
                    i += 1
                    break
                else:
                    out.append(c2)
                    i += 1
            expect_type = False
            prev_sig = "]"
            continue
        if ch in (",", ">", "+", "~"):
            out.append(ch)
            i += 1
            expect_type = True
            prev_sig = ch
            continue
        if ch in (".", "#"):
            out.append(ch)
            i += 1
            if i < n and _is_css_ident_start(sel[i]):
                end = _read_css_ident(sel, i)
                out.append(sel[i:end])
                i = end
            expect_type = False
            prev_sig = ch
            continue
        if ch == ":":
            out.append(":")
            i += 1
            if i < n and sel[i] == ":":
                out.append(":")
                i += 1
            if i < n and _is_css_ident_start(sel[i]):
                end = _read_css_ident(sel, i)
                pseudo = sel[i:end]
                out.append(pseudo)
                i = end
                if i < n and sel[i] == "(":
                    # Match balanced (...)
                    depth = 1
                    start_inner = i + 1
                    j = start_inner
                    while j < n and depth > 0:
                        cj = sel[j]
                        if cj in ("'", '"'):
                            j = _read_css_string(sel, j)
                        elif cj == "/" and j + 1 < n and sel[j + 1] == "*":
                            j = _read_css_comment(sel, j)
                        elif cj == "(":
                            depth += 1
                            j += 1
                        elif cj == ")":
                            depth -= 1
                            if depth == 0:
                                break
                            j += 1
                        else:
                            j += 1
                    inner = sel[start_inner:j]
                    out.append("(")
                    if pseudo.lower() in _SELECTOR_PSEUDO_FUNCS:
                        out.append(_rewrite_css_selector_list(inner))
                    elif pseudo.lower() in ("nth-child", "nth-last-child"):
                        # Handle `An+B of <selector-list>`
                        m_of = re.search(r"(?<=\s)of(?=\s)", inner, re.IGNORECASE)
                        if m_of is not None:
                            out.append(inner[:m_of.end()])
                            out.append(_rewrite_css_selector_list(inner[m_of.end():]))
                        else:
                            out.append(inner)
                    else:
                        out.append(inner)
                    if j < n and sel[j] == ")":
                        out.append(")")
                        i = j + 1
                    else:
                        i = j
            expect_type = False
            prev_sig = ":"
            continue
        if ch == "*":
            out.append("*")
            i += 1
            if i < n and sel[i] == "|":
                out.append("|")
                i += 1
                # *|P -> *|p (any-namespace selector)
                if i < n and _is_css_ident_start(sel[i]):
                    end = _read_css_ident(sel, i)
                    out.append(_lowercase_css_html_ident(sel[i:end]))
                    i = end
            expect_type = False
            prev_sig = "*"
            continue
        if ch == "|":
            out.append("|")
            i += 1
            expect_type = False
            prev_sig = "|"
            continue
        if _is_css_ident_start(ch):
            end = _read_css_ident(sel, i)
            ident = sel[i:end]
            if end < n and sel[end] == "|":
                # Explicit CSS namespace prefix (e.g. svg|linearGradient, x|P): preserve both.
                out.append(ident)
                out.append("|")
                i = end + 1
                if i < n and _is_css_ident_start(sel[i]):
                    end2 = _read_css_ident(sel, i)
                    out.append(sel[i:end2])
                    i = end2
                expect_type = False
                prev_sig = "|"
                continue
            if expect_type and prev_sig not in (".", "#", ":", "|"):
                out.append(_lowercase_css_html_ident(ident))
            else:
                out.append(ident)
            i = end
            expect_type = False
            prev_sig = "I"
            continue
        out.append(ch)
        i += 1
        expect_type = False
        prev_sig = ch

    return "".join(out)


def rewrite_html_css_type_selectors(css_text: str) -> str:
    """Lowercase uppercase HTML type selectors in CSS for ``text/html`` -> XHTML export (#3651).

    Linear-time single pass over CSS blocks. Rewrites selectors of style rules
    (including inside ``@media``, ``@supports``, ``@layer``, ``@container``,
    ``@document``, ``@scope``) without modifying declaration blocks, ``@font-face``,
    ``@keyframes``, ``@import``, ``@charset``, ``@namespace``, comments, strings,
    ``url(...)``, class/ID selectors, custom properties, or SVG/MathML mixed-case
    names.
    """
    if not css_text:
        return css_text
    # Fast path: if there is no uppercase ASCII letter, nothing can change.
    if css_text == css_text.translate(_ASCII_LOWER):
        return css_text

    n = len(css_text)
    out: list[str] = []
    i = 0

    def _copy_block_verbatim(pos: int) -> int:
        # pos points right after '{'; copy until matching '}'.
        depth = 1
        start = pos
        while pos < n and depth > 0:
            c = css_text[pos]
            if c in ("'", '"'):
                pos = _read_css_string(css_text, pos)
            elif c == "/" and pos + 1 < n and css_text[pos + 1] == "*":
                pos = _read_css_comment(css_text, pos)
            elif c == "{":
                depth += 1
                pos += 1
            elif c == "}":
                depth -= 1
                pos += 1
            else:
                pos += 1
        out.append(css_text[start:pos])
        return pos

    # Mode stack: 'rules' (top-level or nested rule-list at-rule)
    mode_stack = ["rules"]

    while i < n:
        ch = css_text[i]
        if ch.isspace():
            start = i
            while i < n and css_text[i].isspace():
                i += 1
            out.append(css_text[start:i])
            continue
        if ch == "/" and i + 1 < n and css_text[i + 1] == "*":
            end = _read_css_comment(css_text, i)
            out.append(css_text[i:end])
            i = end
            continue
        if ch == "}":
            out.append("}")
            i += 1
            if len(mode_stack) > 1:
                mode_stack.pop()
            continue
        if ch == "@":
            start = i
            i += 1
            ident_end = _read_css_ident(css_text, i)
            at_name = css_text[i:ident_end].lower()
            i = ident_end
            # Read prelude until ';' or '{'
            while i < n:
                c = css_text[i]
                if c in ("'", '"'):
                    i = _read_css_string(css_text, i)
                elif c == "/" and i + 1 < n and css_text[i + 1] == "*":
                    i = _read_css_comment(css_text, i)
                elif c in (";", "{"):
                    break
                else:
                    i += 1
            if i < n and css_text[i] == ";":
                out.append(css_text[start:i + 1])
                i += 1
            elif i < n and css_text[i] == "{":
                out.append(css_text[start:i + 1])
                i += 1
                if at_name in _NESTED_RULE_AT_RULES:
                    mode_stack.append("rules")
                else:
                    i = _copy_block_verbatim(i)
            else:
                out.append(css_text[start:i])
            continue

        # Style rule selector prelude until '{' or ';' or '}'
        sel_start = i
        while i < n:
            c = css_text[i]
            if c in ("'", '"'):
                i = _read_css_string(css_text, i)
            elif c == "/" and i + 1 < n and css_text[i + 1] == "*":
                i = _read_css_comment(css_text, i)
            elif c in ("{", ";", "}"):
                break
            else:
                i += 1
        prelude = css_text[sel_start:i]
        if i < n and css_text[i] == "{":
            out.append(_rewrite_css_selector_list(prelude))
            out.append("{")
            i += 1
            i = _copy_block_verbatim(i)
        else:
            out.append(prelude)
            if i < n and css_text[i] == ";":
                out.append(";")
                i += 1

    return "".join(out)
