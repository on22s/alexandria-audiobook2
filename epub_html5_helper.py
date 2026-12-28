"""Read HTML pages with ``selectolax`` in a process of its own, one after the other.

A damaged page can make the library fill the memory, run for minutes, or crash.
Here it ends only this process. ``epub_html5.Html5Reader`` starts it, sends it each
page, and lets the older code read the chapter if no answer comes.

A message is one or more byte strings, each after its length in eight bytes. The app
sends the ids and the page, and gets an empty string, the XHTML and the words that it
shows, or only the reason why there are none. Nobody writes before the other one has
read everything, so a full pipe cannot stop both.
"""
from __future__ import annotations

from functools import lru_cache
from html import escape
import json
import os
from pathlib import Path
import re
import sys
import time
import xml.etree.ElementTree as ET

XHTML_NS = "http://www.w3.org/1999/xhtml"
SVG_NS = "http://www.w3.org/2000/svg"
MATH_NS = "http://www.w3.org/1998/Math/MathML"

_INVALID_XML_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_XML_NAMESPACE_PREFIXES = {
    "epub": "http://www.idpf.org/2007/ops",
    "xlink": "http://www.w3.org/1999/xlink",
}
_XML_NAMESPACES = {
    "xml": "http://www.w3.org/XML/1998/namespace",
    **_XML_NAMESPACE_PREFIXES,
}
_XML_PREFIXES = "".join(f' xmlns:{prefix}="{uri}"' for prefix, uri in _XML_NAMESPACE_PREFIXES.items())
_INVALID_XML_NAME_CHAR_RE = re.compile(r"""[\s="'<>/\x00-\x1f\x7f-\x9f\ud800-\udfff\ufffe\uffff]""")
# XHTML readers would take the text in these for markup, or not show it.
_TEXT_TAGS = {"xmp": "pre", "plaintext": "pre", "iframe": "span", "noembed": "span",
              "noframes": "span", "textarea": "span", "aa2-foreign": "span"}
# The older code puts a pause around these. get_xml_text removes both marks from the page.
PAUSE = "\0"
STYLESHEET = "\1"  # stands before the link to a stylesheet, which the app may change


def get_pause_tags():
    # The XHTML tokenizer needs neither EbookLib nor BeautifulSoup.
    import alexandria_alignment as al
    return al.HTML_BLOCKS | al.HTML_CONTAINERS | {"br", "hr", "option"}


def send(stream, *parts):
    """Write the byte strings, each after its length."""
    for part in parts:
        stream.write(len(part).to_bytes(8, "big"))
        stream.write(part)
    stream.flush()


def receive(stream, limit):
    """Read one byte string of at most ``limit`` bytes."""
    size = int.from_bytes(_read(stream, 8), "big")
    if size > limit:
        raise ValueError(f"it gives {size} bytes, and the limit is {limit}")
    return _read(stream, size)


def _read(stream, size):
    data = stream.read(size)
    if len(data) < size:
        raise EOFError
    return data


@lru_cache(maxsize=1000)
def _is_xml_name(name):
    """Say whether an attribute may have the name in XML. HTML allows more."""
    if not isinstance(name, str) or not name or _INVALID_XML_NAME_CHAR_RE.search(name):
        return False
    prefix, sep, local = name.partition(":")
    if sep:
        namespace = _XML_NAMESPACES.get(prefix)
        if namespace is None or not local or ":" in local:
            return False
        expected = f"{{{namespace}}}{local}"
    else:
        expected = name
    try:
        # The parser gets one empty element, and no entities.
        element = ET.fromstring(f'<a{_XML_PREFIXES} {name}=""/>')  # nosec B314
    except ET.ParseError:
        return False
    return element.tag == "a" and len(element.attrib) == 1 and element.attrib.get(expected) == ""


def get_xml_text(text):
    """Return the text without the characters that XML forbids."""
    return _INVALID_XML_RE.sub(lambda match: " " if match[0].isspace() else "", text)


def _get_children(node):
    fragments = node.template_fragments() or () if node.tag == "template" else (node,)
    for fragment in fragments:
        child = fragment.child
        while child is not None:
            yield child
            child = child.next


def get_xhtml(root, ids):
    """Return the tree as XHTML, and the text that it shows.

    ``ids`` are those that the page itself writes only once.
    """
    import alexandria_alignment as al
    pause_tags = get_pause_tags()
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
            text = get_xml_text(node.text_content)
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
            if value in seen and value in ids:
                del attributes[name]  # HTML5 opened the same element again
            seen.add(value)
        link = "href" if tag == "link" and "stylesheet" in attributes.get("rel", "").lower().split() else ""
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
        pause = "" if silent else PAUSE if tag in pause_tags else " " if foreign else ""
        shown.append(pause)
        parts.append(f"<{name}{declared}" + "".join(
            f' {key}="{STYLESHEET if key == link else ""}{escape(get_xml_text(value))}"'
            for key, value in attributes.items()))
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
            parts.append(escape(get_xhtml_stylesheet(get_xml_text(css)), quote=False))
        else:
            todo += [(child, namespace, inner, silent) for child in reversed(children)]
    return "".join(parts), "".join(shown)


# XHTML matches the names in a stylesheet by case, and HTML does not (#3651).
_CSS_SKIP = r"""/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|(?i:url)\(\s*[^"'\s)][^)]*(?:\)|\Z)"""
_CSS_PIECE_RE = re.compile(rf"(?:{_CSS_SKIP}|\\.|[^{{}};])*[{{}};]?", re.S)
_CSS_AT_RE = re.compile(r"(?:\s|/\*(?:[^*]|\*(?!/))*\*/)*@")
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
        if piece.endswith("{") and not _CSS_AT_RE.match(piece) else piece
        for piece in _CSS_PIECE_RE.findall(css))


def _set_limit(kind, value):
    import resource

    hard = resource.getrlimit(kind)[1]
    resource.setrlimit(kind, (value if hard == resource.RLIM_INFINITY else min(value, hard), hard))


def _apply_limits(app, memory):
    """Keep this process small, and let the system end it together with the app."""
    if sys.platform == "win32":
        return  # the app put this process into a job that does both
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C in a terminal is meant for the app
    if sys.platform != "linux":
        return  # macOS has no such limits, so there the app looks at the memory
    import ctypes
    import resource

    # The limit counts addresses. Python and its files already have some.
    used = int(Path("/proc/self/statm").read_text("ascii").split()[0]) * resource.getpagesize()
    _set_limit(resource.RLIMIT_AS, used + memory)
    libc = ctypes.CDLL(None)
    libc.prctl(4, 0)  # PR_SET_DUMPABLE: a crash writes no copy of the memory to the disk
    libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: end with the thread that started this process
    if os.getppid() != app:
        sys.exit()  # the app ended before that call


_XML_DECL = re.compile(r"\A<\?xml\s[^<>]*\?>")
_EMPTY_ELEMENT = re.compile(r"<([a-z][a-z0-9:._-]*)( [^<>]*)?/>")


def _get_xhtml_events(parse, markup):
    """Tokenize projected XHTML only when Lexbor round-trips it exactly.

    Prefix every name so HTML rules cannot close a paragraph, move a table
    cell or drop the body. A fragment keeps even the outer whitespace.
    Expand XML empty elements because HTML ignores their closing slash.
    """
    markup = _XML_DECL.sub("", markup)
    if "<!" in markup or "<?" in markup or "\r" in markup:
        return b""
    markup = _EMPTY_ELEMENT.sub(r"<\1\2></\1>", markup)
    markup = markup.replace("<", "<x-").replace("<x-/", "</x-").replace("\xa0", "&nbsp;")
    tree = parse(markup, is_fragment=True)
    if tree.html != markup:
        return b""
    events = []
    pending = [tree.root]
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            events.append((node, None))
            continue
        if node.next is not None:
            pending.append(node.next)
        if node.tag == "-text":
            events.append(("", node.text_content))
            continue
        tag = node.tag[2:]
        if not re.fullmatch("[a-z][a-z0-9:._-]*", tag):
            return b""
        events.append((tag, True))
        pending.append(tag)
        if node.child is not None:
            pending.append(node.child)
    return json.dumps(events, ensure_ascii=False, separators=(",", ":")).encode()


def _get_answer(parse, ids, page):
    try:
        markup = page.decode("utf-8", "surrogatepass")
        if not ids:  # HTML requests always send a JSON list, even for zero ids.
            return b"", _get_xhtml_events(parse, markup), b""
        tree = parse(markup, scripting=False)
        xhtml, shown = get_xhtml(tree.root, set(json.loads(ids)))
        return b"", xhtml.encode("utf-8"), shown.encode("utf-8")
    except Exception as error:  # the app writes it into its log
        return ((str(error) or type(error).__name__).encode("utf-8", "replace")[:1000],)


def main():
    app, memory, seconds = map(int, sys.argv[1:])
    source, target = sys.stdin.buffer, sys.stdout.buffer
    _apply_limits(app, memory)
    send(target, b"")  # Python and this file work, so what comes next is about the package
    reason = ""
    try:
        from selectolax.lexbor import LexborHTMLParser
    except ModuleNotFoundError:
        reason = "selectolax is not installed"
    except Exception as error:  # a broken binary raises more than ImportError
        reason = f"selectolax does not load ({error})"
    send(target, reason.encode("utf-8", "replace")[:1000])
    while True:
        try:
            ids, page = receive(source, sys.maxsize), receive(source, sys.maxsize)
        except EOFError:
            return
        if sys.platform != "win32":
            import resource

            # The app ends this process much earlier. This is for the case that there is no app any more.
            _set_limit(resource.RLIMIT_CPU, int(time.process_time()) + seconds + 2)
        send(target, *_get_answer(LexborHTMLParser, ids, page))


if __name__ == "__main__":
    main()
