"""Read a ``text/html`` EPUB chapter as a browser does, and write it as XHTML.

Import, alignment and the read-along export call :func:`get_html5_chapter` for
each chapter, and give the XHTML to the code that reads XHTML chapters. So one
function decides which parser reads a chapter, and the readers agree on its words.

No word may get lost on the way. If the library is missing or fails, or if its
tree lacks a letter that the older HTML code reads, that code reads the chapter
as before, and a warning says so.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from html import escape
import logging
import re
import sys
import xml.etree.ElementTree as ET

import alexandria_alignment as al

try:
    from selectolax.lexbor import LexborHTMLParser
    SELECTOLAX_AVAILABLE = True
except Exception:  # a broken binary raises more than ImportError
    LexborHTMLParser = None
    SELECTOLAX_AVAILABLE = False

XHTML_NS = "http://www.w3.org/1999/xhtml"
SVG_NS = "http://www.w3.org/2000/svg"
MATH_NS = "http://www.w3.org/1998/Math/MathML"

INSTALL_SELECTOLAX_HINT = (
    "Install selectolax==1.0.2 "
    "(uv pip install -r app/requirements.txt or pip install selectolax==1.0.2)."
)

# HTML5 opens these again in every later paragraph until their end tag comes.
_FORMATTING_TAGS = frozenset({
    "b", "big", "code", "em", "font", "i", "s", "small", "strike", "strong", "tt", "u"})
# The library compares each attribute of a tag with all the others.
_MAX_ATTRIBUTES = 2000
_SELF_CLOSED_RE = re.compile(r"""(?:[\s"']|\A<[^\s/>]+)/>\Z""")
_INVALID_XML_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_XML_PREFIXES = ' xmlns:epub="http://www.idpf.org/2007/ops" xmlns:xlink="http://www.w3.org/1999/xlink"'
# XHTML readers would take the text in these for markup, or not show it.
_TEXT_TAGS = {"xmp": "pre", "plaintext": "pre", "iframe": "span", "noembed": "span",
              "noframes": "span", "textarea": "span", "aa2-foreign": "span"}
_warned = set()


@lru_cache(maxsize=1000)
def _is_xml_name(name):
    """Say whether an attribute may have the name in XML. HTML allows more."""
    try:
        # The parser gets one empty element, and no entities.
        ET.fromstring(f'<a{_XML_PREFIXES} {name}=""/>')  # nosec B314
    except ET.ParseError:
        return False
    return True


def _get_xml_text(text):
    """Return the text without the characters that XML forbids."""
    return _INVALID_XML_RE.sub(lambda match: " " if match[0].isspace() else "", text)


class _OldReading(al.HtmlFlowParser):
    """What the older HTML code reads aloud, and what the new parser must know."""

    def __init__(self, **options):
        super().__init__(**options)
        self.letters = Counter()
        self.ids = Counter()
        self.xhtml = b""
        self._self_closed = []  # (end offset, tag)
        self._unclosed = self._reopened = 0

    def parse_starttag(self, i):
        end = super().parse_starttag(i)
        if end > 0 and self.lasttag not in al.HTML_VOID_TAGS and _SELF_CLOSED_RE.search(self.rawdata[i:end]):
            self._self_closed.append((end, self.lasttag))
        return end

    def handle_starttag(self, tag, attrs):
        if len(attrs) > _MAX_ATTRIBUTES:
            raise ValueError("a tag has too many attributes")
        self.ids.update({value for name, value in attrs if name in ("id", "xml:id")})
        if tag in _FORMATTING_TAGS:
            self._unclosed += 1
        else:
            self._reopened += self._unclosed
        super().handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag in _FORMATTING_TAGS and self._unclosed:
            self._unclosed -= 1
        super().handle_endtag(tag)

    def on_text(self, data):
        super().on_text(data)
        if self.cdata_elem not in al.HTML_SKIPPED_TAGS:
            self.letters.update(data)

    def close(self):
        # Python 3.10.11 reads a tag that the end of the file cuts as text.
        if self.cdata_elem or not self.rawdata.startswith("<"):
            super().close()

    def get_pages(self, markup):
        """Return the page for the new parser, then the page that this reader shows."""
        if self.cdata_elem in al.HTML_SKIPPED_TAGS:
            raise ValueError(f"<{self.cdata_elem}> has no end tag")
        if self._reopened > 100_000 + len(markup):
            raise ValueError("too many unclosed formatting tags")
        # HTML5 ignores the slash of <script src="x"/>, and the rest of the
        # chapter would be a script. A book that writes this means an empty tag.
        parts, start = [], 0
        for end, tag in self._self_closed:
            parts += markup[start:end - 2], f"></{tag}>"
            start = end
        yield "".join(parts) + markup[start:]
        yield "".join(self.parts)


def _get_children(node):
    fragments = node.template_fragments() or () if node.tag == "template" else (node,)
    for fragment in fragments:
        child = fragment.child
        while child is not None:
            yield child
            child = child.next


def _get_xhtml(root, ids, get_stylesheet):
    """Return the tree as XHTML, and a count of the characters that it shows."""
    parts, letters, seen = [], Counter(), set()
    # (node or end tag, namespace of the parent, namespace for its children, hidden)
    todo = [(root, None, XHTML_NS, False)]
    while todo:
        node, scope, namespace, silent = todo.pop()
        if isinstance(node, str):
            parts.append(node)
            continue
        tag = node.tag or "-"
        if tag == "-text":
            text = _get_xml_text(node.text_content)
            parts.append(escape(text, quote=False))
            if not silent:
                letters.update(text)
        if tag[0] == "-":
            continue
        if tag == "svg":
            namespace = SVG_NS
        elif tag == "math" and namespace == XHTML_NS:
            namespace = MATH_NS
        foreign = namespace != XHTML_NS
        attributes = {name: value or "" for name, value in node.attributes.items()
                      if name != "xmlns" and _is_xml_name(name)
                      # Graphics and formulas have no such attribute.
                      and not (foreign and name == "hidden")}
        for name in ("id", "xml:id"):
            value = attributes.get(name)
            if value in seen and ids[value] == 1:
                del attributes[name]  # HTML5 opened the same element again
            seen.add(value)
        if tag == "link" and get_stylesheet and "stylesheet" in attributes.get("rel", "").lower().split():
            attributes["href"] = get_stylesheet(attributes.get("href", ""))
        if foreign and tag in ("script", "style"):
            attributes["aria-hidden"] = "true"  # XHTML readers read those of a graphic aloud
        silent = (silent or tag in al.HTML_SKIPPED_TAGS and not (foreign and tag == "title")
                  or al.is_html_hidden(tag, attributes, foreign=foreign))
        # A page never shows a title outside its head, and XHTML readers do.
        children = ([] if tag == "title" and not foreign and node.parent.tag != "head"
                    else list(_get_children(node)))
        name = tag if ":" not in tag and _is_xml_name(tag) else "span"  # HTML has no prefixes
        if children and not foreign:
            name = _TEXT_TAGS.get(tag, name)
        declared = f' xmlns="{namespace}"' if namespace != scope else ""
        if scope is None:
            declared += _XML_PREFIXES
        parts.append(f"<{name}{declared}" + "".join(
            f' {key}="{escape(_get_xml_text(value))}"' for key, value in attributes.items()))
        if tag in al.HTML_VOID_TAGS and not foreign:
            parts.append("/>")
            continue
        parts.append(">")
        inner = XHTML_NS if (tag.lower() in al._HTML_INTEGRATION_POINTS and (
            tag != "annotation-xml" or attributes.get("encoding", "").lower()
            in ("text/html", "application/xhtml+xml"))) else namespace
        todo.append((f"</{name}>", None, None, False))
        if tag == "style":
            css = "".join(child.text_content or "" for child in children)
            parts.append(escape(get_xhtml_stylesheet(_get_xml_text(css)), quote=False))
        else:
            todo += [(child, namespace, inner, silent) for child in reversed(children)]
    return "".join(parts), letters


def get_html5_chapter(data, media_type, resource, *, on_warning=None, get_stylesheet=None):
    """Return the old reading of a ``text/html`` chapter with its ``xhtml``.

    None means that the caller reads the chapter as it always did: it is XHTML,
    its bytes cannot be decoded, or the new parser cannot read it.
    ``on_warning`` then gets the sentence for the user. ``get_stylesheet`` gets
    the link to each stylesheet, and returns the link to write.
    """
    if not al._is_html_document(media_type) or al._normalized_media_type(media_type) == al._XHTML_MEDIA_TYPE:
        return None
    try:
        markup = al.decode_epub_markup(data, resource=resource)
    except ValueError:
        return None  # the older code refuses it and says why
    try:
        if not SELECTOLAX_AVAILABLE:
            raise ImportError("selectolax is not installed")
        old = _OldReading.read_chapter(markup, omit_hidden=True)
        for page in old.get_pages(markup):
            xhtml, letters = _get_xhtml(LexborHTMLParser(page, scripting=False).root, old.ids, get_stylesheet)
            # U+FFFD marks a damaged byte. decode_epub_markup accepts it only
            # where the older code does not read it aloud.
            if not any(map(str.isalnum, old.letters - letters)) and letters["\ufffd"] <= old.letters["\ufffd"]:
                old.xhtml = xhtml.encode("utf-8")
                return old
        raise ValueError("the new one leaves out some of its words")
    except Exception as error:  # whatever happens, the older code reads the chapter
        message = _log_fallback(error, resource)
        if on_warning is not None:
            on_warning(message)
        return None


def _log_fallback(error, resource):
    """Write the reason to the app's log and its diagnostics, and return it."""
    missing = isinstance(error, ImportError)
    message = (f"selectolax is not installed; HTML chapters are read with the older HTML reader. {INSTALL_SELECTOLAX_HINT}"
               if missing else f"{resource} is read with the older HTML reader: {error}")
    # The missing package concerns every chapter. Once per run is enough.
    if message not in _warned:
        _warned.add(message)
        logging.getLogger("AlexandriaUI").warning("%s", message)
        # The app's own log. A command-line tool has none.
        diagnostics = sys.modules.get("review_startup")
        if diagnostics is not None:
            diagnostics.record_failure(
                "epub_html5_fallback", error, task="epub_html5",
                operation="missing_selectolax" if missing else "parse_error",
                category="install-selectolax" if missing else None,
                resource=resource, level=logging.WARNING)
    return message


# XHTML matches the names in a stylesheet by case, and HTML does not (#3651).
_CSS_SKIP = r"""/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|(?i:url)\(\s*[^"'\s)][^)]*\)"""
_CSS_PIECE_RE = re.compile(rf"(?:{_CSS_SKIP}|\\.|[^{{}};])*[{{}};]?", re.S)
_CSS_NAME = r"(?:[\w-]|[^\x00-\x7f]|\\.)+"
_CSS_NAME_RE = re.compile(
    rf"{_CSS_SKIP}|\[\s*(?P<attr>{_CSS_NAME})[^\]\"']*|:{{1,2}}(?i:lang|dir|state|part|nth-[\w-]+)\([^()]*?(?=\)|\sof\s)"
    rf"|[.#:]{{1,2}}{_CSS_NAME}|(?P<tag>{_CSS_NAME})", re.S)


def get_xhtml_stylesheet(css):
    """Write the HTML tag and attribute names of all selectors in small letters."""
    def lower(match):
        name = match["attr"] or match["tag"] or ""
        # linearGradient and viewBox start with a small letter, and keep their capitals.
        return match[0].replace(name, name.lower(), 1) if name[:1].isupper() and "\\" not in name else match[0]

    return "".join(
        _CSS_NAME_RE.sub(lower, piece)
        if piece.endswith("{") and not re.sub(r"/\*.*?\*/", "", piece, flags=re.S).lstrip().startswith("@")
        else piece for piece in _CSS_PIECE_RE.findall(css))
