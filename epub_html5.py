"""Read a ``text/html`` EPUB chapter as a browser does, and write it as XHTML.

Import, alignment and the read-along export call :func:`get_html5_chapter` for
each chapter, and give the XHTML to the code that reads XHTML chapters. So one
function decides which parser reads a chapter, and the readers agree on its words.

No word may get lost, joined to the next one, or moved on the way. If the library
is missing or fails, or if its tree lacks a letter or a pause that the older
HTML code reads, or has them in another order, that code reads the chapter as
before, and a warning says so.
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

_LOAD_ERROR = "selectolax is not installed"
try:
    from selectolax.lexbor import LexborHTMLParser
    SELECTOLAX_AVAILABLE = True
except Exception as error:  # a broken binary raises more than ImportError
    LexborHTMLParser = None
    SELECTOLAX_AVAILABLE = False
    if not isinstance(error, ModuleNotFoundError):
        _LOAD_ERROR = f"selectolax does not load ({error})"

XHTML_NS = "http://www.w3.org/1999/xhtml"
SVG_NS = "http://www.w3.org/2000/svg"
MATH_NS = "http://www.w3.org/1998/Math/MathML"

INSTALL_SELECTOLAX_COMMAND = "pip install selectolax==1.0.2"
INSTALL_SELECTOLAX_HINT = (
    "Install selectolax==1.0.2 "
    f"(uv pip install -r app/requirements.txt or {INSTALL_SELECTOLAX_COMMAND})."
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
# The older code puts a pause around these. No chapter has a U+0000.
_PAUSE_TAGS = al.HTML_BLOCKS | al.HTML_CONTAINERS | {"br", "hr", "option"}
_PAUSE = "\0"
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


def _get_words(parts):
    """Return the letters and digits, with only a space or a pause between two words."""
    return re.sub(r"[\W_]+", lambda match: f" {_PAUSE} " if _PAUSE in match[0] else " ", "".join(parts)).strip(" \0")


def _has_words_in_order(words, older):
    """Say whether ``words`` has each letter, space and pause of the older reading, in its order."""
    rest = iter(words)
    return all(char in rest for char in older)


class _OldReading(al.HtmlFlowParser):
    """What the older HTML code reads aloud, and what the new parser must know."""

    def __init__(self, **options):
        super().__init__(**options)
        self.shown = []
        self.ids = Counter()
        self.xhtml = b""
        self._self_closed = []  # (end offset, tag)
        self._unclosed = self._reopened = 0
        # How many pieces of text may join the text before them, whether a tag came that
        # leaves nothing between two pieces, the last tag that opened or closed something,
        # and for each open table whether a cell or a caption is open in it.
        self._joined, self._joins, self._last_tag, self._cells = 0, False, "", []

    def parse_starttag(self, i):
        end = super().parse_starttag(i)
        if end > 0 and self.lasttag not in al.HTML_VOID_TAGS and _SELF_CLOSED_RE.search(self.rawdata[i:end]):
            self._self_closed.append((end, self.lasttag))
        return end

    def parse_endtag(self, i):
        end = super().parse_endtag(i)
        self._joins = self._joins or end > 0 and "=" in self.rawdata[i:end]
        return end

    def handle_decl(self, decl):
        self._joins = True

    def handle_starttag(self, tag, attrs):
        if len(attrs) > _MAX_ATTRIBUTES:
            raise ValueError("a tag has too many attributes")
        self.ids.update({value for name, value in attrs if name in ("id", "xml:id")})
        if tag in _FORMATTING_TAGS:
            self._unclosed += 1
        else:
            self._reopened += self._unclosed
        # A dropped row makes the older reader close a form that HTML5 leaves open.
        if (tag in ("html", "head", "body", "form") or tag == "col" and not self._positions.get("table")
                or self._is_left_empty(tag)):
            self._joins = self._joins or bool(attrs)
        else:
            self._joins = False
        self._last_tag = tag
        if tag == "table":
            self._cells.append(False)
        elif self._cells and (tag in self._TABLE or tag == "col"):
            self._cells[-1] = tag in ("td", "th", "caption")
        super().handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag in _FORMATTING_TAGS and self._unclosed:
            self._unclosed -= 1
        if self._positions.get(tag):
            self._last_tag = tag
        if tag == "table":
            del self._cells[-1:]
        elif self._cells and tag in self._TABLE:
            self._cells[-1] = False
        # HTML5 puts a comment that follows </body> somewhere else than the text.
        self._joins = self._joins or tag in ("html", "body")
        super().handle_endtag(tag)

    def on_start(self, tag, attrs):
        super().on_start(tag, attrs)
        if tag in _PAUSE_TAGS:
            self.shown.append(_PAUSE)

    def on_end(self, tag):
        super().on_end(tag)
        if tag in _PAUSE_TAGS:
            self.shown.append(_PAUSE)

    def on_text(self, data):
        super().on_text(data)
        if self.cdata_elem not in al.HTML_SKIPPED_TAGS:
            self.shown.append(_get_xml_text(data))

    def handle_data(self, data):
        # HTML5 drops a cell without a table, and moves loose text and elements out of a
        # table. The text around them joins, and the library copies all of it each time.
        # The indentation of a good table follows a part of the table. A template can hold
        # table parts without a table, and no book needs one: all text in and after it counts.
        if self._joins or self.has_template or self._cells and not self._cells[-1] and (
                self._last_tag not in self._TABLE_CONTENT or data.strip("\t\n\f\r ")):
            self._joined += 1
        self._joins = False
        super().handle_data(data)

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
        # Each of them copies at most the whole chapter. This needs no guess about the rest.
        if self._joined * len(markup.encode("utf-8", "replace")) > 300_000_000:
            raise ValueError("too much text between damaged tags")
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
    """Return the tree as XHTML, and a list of the texts that it shows."""
    parts, shown, seen = [], [], set()
    # (node or end tag, namespace of the parent, namespace for its children or pause, hidden)
    todo = [(root, None, XHTML_NS, False)]
    while todo:
        node, scope, namespace, silent = todo.pop()
        if isinstance(node, str):
            parts.append(node)
            shown.append(namespace)
            continue
        tag = node.tag or "-"
        if tag == "-text":
            text = _get_xml_text(node.text_content)
            parts.append(escape(text, quote=False))
            if not silent:
                shown.append(text)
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
        # Nobody hears a pause in a hidden element. Labels of a graphic get a space.
        pause = "" if silent else _PAUSE if tag in _PAUSE_TAGS else " " if foreign else ""
        shown.append(pause)
        parts.append(f"<{name}{declared}" + "".join(
            f' {key}="{escape(_get_xml_text(value))}"' for key, value in attributes.items()))
        if tag in al.HTML_VOID_TAGS and not foreign:
            parts.append("/>")
            continue
        parts.append(">")
        inner = XHTML_NS if (tag.lower() in al._HTML_INTEGRATION_POINTS and (
            tag != "annotation-xml" or attributes.get("encoding", "").lower()
            in ("text/html", "application/xhtml+xml"))) else namespace
        todo.append((f"</{name}>", None, pause, False))
        if tag == "style":
            css = "".join(child.text_content or "" for child in children)
            parts.append(escape(get_xhtml_stylesheet(_get_xml_text(css)), quote=False))
        else:
            todo += [(child, namespace, inner, silent) for child in reversed(children)]
    return "".join(parts), shown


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
            raise ImportError(_LOAD_ERROR)
        old = _OldReading.read_chapter(markup, omit_hidden=True)
        for page in old.get_pages(markup):
            xhtml, shown = _get_xhtml(LexborHTMLParser(page, scripting=False).root, old.ids, get_stylesheet)
            # U+FFFD marks a damaged byte. decode_epub_markup accepts it only
            # where the older code does not read it aloud.
            if (_has_words_in_order(_get_words(shown), _get_words(old.shown))
                    and "".join(shown).count("\ufffd") <= "".join(old.shown).count("\ufffd")):
                old.xhtml = xhtml.encode("utf-8")
                return old
        raise ValueError("the new one leaves out, joins or moves some of its words")
    except Exception as error:  # whatever happens, the older code reads the chapter
        message = _log_fallback(error, resource)
        if on_warning is not None:
            on_warning(message)
        return None


def _log_fallback(error, resource):
    """Write the reason to the app's log and its diagnostics, and return it."""
    missing = isinstance(error, ImportError)
    message = (f"{error}; HTML chapters are read with the older HTML reader. {INSTALL_SELECTOLAX_HINT}"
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
