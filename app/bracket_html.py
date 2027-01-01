"""Distinguish literal angle messages from HTML in the surrounding book."""
import html.parser
import re
from collections import OrderedDict
from html.parser import HTMLParser
from typing import Any

_html_parser: Any = html.parser
attrfind_tolerant = _html_parser.attrfind_tolerant
tagfind_tolerant = _html_parser.tagfind_tolerant

# WHATWG HTML attribute index (https://html.spec.whatwg.org/multipage/indices.html#attributes-3).
# Keep older book tags and table-cell nowrap. A tag with no entry beyond
# the globals still counts as markup, but <menu open> is a game message.
_GLOBAL_ATTRIBUTES = frozenset("""
    accesskey autocapitalize autocorrect autofocus class contenteditable dir draggable enterkeyhint
    hidden id inert inputmode is itemid itemprop itemref itemscope itemtype lang nonce part popover
    role slot spellcheck style tabindex title translate writingsuggestions
    aria-activedescendant aria-atomic aria-autocomplete aria-braillelabel aria-brailleroledescription
    aria-busy aria-checked aria-colcount aria-colindex aria-colindextext aria-colspan aria-controls
    aria-current aria-describedby aria-description aria-details aria-disabled aria-dropeffect
    aria-errormessage aria-expanded aria-flowto aria-grabbed aria-haspopup aria-hidden aria-invalid
    aria-keyshortcuts aria-label aria-labelledby aria-level aria-live aria-modal aria-multiline
    aria-multiselectable aria-orientation aria-owns aria-placeholder aria-posinset aria-pressed
    aria-readonly aria-relevant aria-required aria-roledescription aria-rowcount aria-rowindex
    aria-rowindextext aria-rowspan aria-selected aria-setsize aria-sort aria-valuemax aria-valuemin
    aria-valuenow aria-valuetext
    onabort onauxclick onbeforeinput onbeforematch onbeforetoggle onblur oncancel oncanplay
    oncanplaythrough onchange onclick onclose oncommand oncontextlost oncontextmenu oncontextrestored
    oncopy oncuechange oncut ondblclick ondrag ondragend ondragenter ondragleave ondragover ondragstart
    ondrop ondurationchange onemptied onended onerror onfocus onformdata oninput oninvalid onkeydown
    onkeypress onkeyup onload onloadeddata onloadedmetadata onloadstart onmousedown onmouseenter
    onmouseleave onmousemove onmouseout onmouseover onmouseup onpaste onpause onplay onplaying
    onprogress onratechange onreset onresize onscroll onscrollend onsecuritypolicyviolation onseeked
    onseeking onselect onslotchange onstalled onsubmit onsuspend ontimeupdate ontoggle onvolumechange
    onwaiting onwheel
    xmlns xml:lang xml:space xml:base epub:type epub:prefix
""".split())
_TAG_ATTRIBUTES = {
    **dict.fromkeys("""
        abbr acronym address applet article aside b basefont bdi bdo big br caption center cite code
        datalist dd dfn dir div dl dt em figcaption figure footer frameset h1 h2 h3 h4 h5 h6 head
        header hgroup hr html i kbd legend main mark menu nav nobr noframes noscript p picture pre
        rb rp rt rtc ruby s samp search section selectedcontent small span strike strong sub summary
        sup table tbody tfoot thead title tr tt u ul var wbr xmp
    """.split(), frozenset()),
    "a": {"href", "target", "download", "ping", "rel", "hreflang", "type", "referrerpolicy"},
    "area": {"alt", "coords", "shape", "href", "target", "download", "ping", "rel", "referrerpolicy"},
    "audio": {"src", "crossorigin", "preload", "autoplay", "loading", "loop", "muted", "controls"},
    "base": {"href", "target"},
    "blockquote": {"cite"},
    "body": {"onafterprint", "onbeforeprint", "onbeforeunload", "onhashchange", "onlanguagechange",
             "onmessage", "onmessageerror", "onoffline", "ononline", "onpageswap", "onpagehide",
             "onpagereveal", "onpageshow", "onpopstate", "onrejectionhandled", "onstorage",
             "onunhandledrejection", "onunload"},
    "button": {"command", "commandfor", "disabled", "form", "formaction", "formenctype", "formmethod",
               "formnovalidate", "formtarget", "name", "popovertarget", "popovertargetaction", "type", "value"},
    "canvas": {"width", "height"},
    "col": {"span"},
    "colgroup": {"span"},
    "data": {"value"},
    "del": {"cite", "datetime"},
    "details": {"name", "open"},
    "dialog": {"open", "closedby"},
    "embed": {"src", "type", "width", "height"},
    "fieldset": {"disabled", "form", "name"},
    "font": {"color", "face", "size"},
    "form": {"accept-charset", "action", "autocomplete", "enctype", "method", "name", "novalidate", "rel", "target"},
    "frame": {"src", "name", "frameborder", "marginwidth", "marginheight", "noresize", "scrolling"},
    "iframe": {"src", "srcdoc", "name", "sandbox", "allow", "allowfullscreen", "width", "height",
               "referrerpolicy", "loading"},
    "img": {"alt", "src", "srcset", "sizes", "crossorigin", "usemap", "ismap", "controls", "width",
            "height", "referrerpolicy", "decoding", "loading", "fetchpriority"},
    "input": {"accept", "alpha", "alt", "autocomplete", "checked", "colorspace", "dirname", "disabled",
              "form", "formaction", "formenctype", "formmethod", "formnovalidate", "formtarget",
              "height", "list", "max", "maxlength", "min", "minlength", "multiple", "name", "pattern",
              "placeholder", "popovertarget", "popovertargetaction", "readonly", "required", "size",
              "src", "step", "switch", "type", "value", "width"},
    "ins": {"cite", "datetime"},
    "label": {"for"},
    "li": {"value"},
    "link": {"href", "crossorigin", "rel", "as", "media", "hreflang", "type", "sizes", "imagesrcset",
             "imagesizes", "referrerpolicy", "integrity", "blocking", "color", "disabled", "fetchpriority"},
    "map": {"name"},
    "marquee": {"behavior", "direction", "height", "loop", "scrollamount", "scrolldelay", "width"},
    "math": {"display", "xmlns"},
    "meta": {"name", "http-equiv", "content", "charset", "media"},
    "meter": {"value", "min", "max", "low", "high", "optimum"},
    "object": {"data", "type", "name", "form", "width", "height"},
    "ol": {"reversed", "start", "type"},
    "optgroup": {"disabled", "label"},
    "option": {"disabled", "label", "selected", "value"},
    "output": {"for", "form", "name"},
    "param": {"name", "value"},
    "progress": {"value", "max"},
    "q": {"cite"},
    "script": {"src", "type", "nomodule", "async", "defer", "crossorigin", "integrity",
               "referrerpolicy", "blocking", "fetchpriority"},
    "select": {"autocomplete", "disabled", "form", "multiple", "name", "required", "size"},
    "slot": {"name"},
    "source": {"type", "media", "src", "srcset", "sizes", "width", "height"},
    "style": {"media", "blocking"},
    "svg": {"xmlns", "viewbox", "width", "height", "preserveaspectratio"},
    "td": {"colspan", "rowspan", "headers", "nowrap"},
    "template": {"for", "shadowrootmode", "shadowrootdelegatesfocus", "shadowrootserializable",
                 "shadowrootslotassignment", "shadowrootclonable", "shadowrootcustomelementregistry"},
    "textarea": {"autocomplete", "cols", "dirname", "disabled", "form", "maxlength", "minlength",
                 "name", "placeholder", "readonly", "required", "rows", "wrap"},
    "th": {"colspan", "rowspan", "headers", "scope", "abbr", "nowrap"},
    "time": {"datetime"},
    "track": {"default", "kind", "label", "src", "srclang"},
    "video": {"src", "crossorigin", "poster", "preload", "autoplay", "playsinline", "loading",
              "loop", "muted", "controls", "width", "height"},
}
# WHATWG section 16 obsolete attributes, which older books still carry.
_OBSOLETE_ATTRIBUTES = {
    "a": {"charset", "coords", "shape", "methods", "name", "rev", "urn"},
    "area": {"hreflang", "type", "nohref"},
    "body": {"alink", "background", "bgcolor", "link", "marginbottom", "marginheight", "marginleft",
             "marginright", "margintop", "marginwidth", "text", "vlink"},
    "br": {"clear"},
    "caption": {"align"},
    "col": {"align", "char", "charoff", "valign", "width"},
    "colgroup": {"align", "char", "charoff", "valign", "width"},
    "div": {"align"},
    "dl": {"compact"},
    "embed": {"align", "hspace", "name", "vspace"},
    **{tag: {"align"} for tag in ("h1", "h2", "h3", "h4", "h5", "h6", "legend", "p")},
    "head": {"profile"},
    "hr": {"align", "color", "noshade", "size", "width"},
    "html": {"version"},
    "iframe": {"align", "frameborder", "longdesc", "marginheight", "marginwidth", "scrolling"},
    "img": {"align", "border", "hspace", "longdesc", "lowsrc", "name", "vspace"},
    "input": {"align", "ismap", "usemap"},
    "li": {"type"},
    "link": {"charset", "rev", "target"},
    "menu": {"compact"},
    "meta": {"scheme"},
    "object": {"align", "archive", "border", "classid", "codebase", "codetype", "declare", "hspace",
               "standby", "typemustmatch", "vspace"},
    "ol": {"compact"},
    "param": {"type", "valuetype"},
    "pre": {"width"},
    "script": {"charset", "event", "for", "language"},
    "table": {"align", "bgcolor", "border", "cellpadding", "cellspacing", "frame", "height", "rules",
              "summary", "width"},
    **{tag: {"align", "char", "charoff", "valign"} for tag in ("tbody", "tfoot", "thead")},
    "tr": {"align", "bgcolor", "char", "charoff", "height", "valign"},
    **{tag: {"abbr", "align", "axis", "bgcolor", "char", "charoff", "height",
             "scope", "valign", "width"} for tag in ("td", "th")},
    "ul": {"compact", "type"},
}
_TAG_ATTRIBUTES.update((tag, frozenset(_TAG_ATTRIBUTES[tag]) | names)
                       for tag, names in _OBSOLETE_ATTRIBUTES.items())

_DECLARATION = re.compile(
    r"<(?:!--(?:[^-]|-(?!->))*--|(?i:!doctype\s+[^<>]+)|\?xml\s+(?:[^?]|\?(?!>))*\?|!ENTITY\s+[^<>]+|!\[CDATA\[(?:[^\]]|\](?!\]>))*\]\])>")
# HTMLParser repairs malformed attributes. Require real separators and values.
_START = re.compile(r"""<[A-Za-z][A-Za-z0-9]*(?:\s+[\w:-]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*\s*/?>""")
_END = re.compile(r"</[A-Za-z][A-Za-z0-9]*\s*>")
_VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())
# Optional ends with a required parent, including older ruby elements.
_OPTIONAL_PARENTS = {
    "li": {"ul", "ol", "menu"}, "dt": {"dl"}, "dd": {"dl"},
    "optgroup": {"select"}, "option": {"select", "optgroup", "datalist"},
    "colgroup": {"table"}, "thead": {"table"}, "tbody": {"table"}, "tfoot": {"table"},
    "tr": {"table", "tbody", "thead", "tfoot"}, "td": {"tr"}, "th": {"tr"},
    "rb": {"ruby"}, "rtc": {"ruby"}, "rt": {"ruby", "rtc"}, "rp": {"ruby", "rtc"},
}
_PARENTS = {**_OPTIONAL_PARENTS, "input": {"form"},
            "source": {"audio", "video", "picture"}, "track": {"audio", "video"}}


_NUMERIC_CHARREF = re.compile(r"&#(?:([xX])([0-9a-fA-F]+)|([0-9]+))")
_OVERSIZED_NUMERIC_CHARREF = re.compile(r"&#(?:[xX][0-9a-fA-F]{7,}|[0-9]{8,})")


def _clamp_numeric_charref(match):
    hex_prefix, hex_digits, dec_digits = match.groups()
    if hex_prefix is not None:
        digits = hex_digits.lstrip("0")
        if not digits:
            return "&#x0"
        if len(digits) > 6:
            return "&#x110000"
        return f"&#{hex_prefix}{digits}"
    digits = dec_digits.lstrip("0")
    if not digits:
        return "&#0"
    if len(digits) > 7:
        return "&#1114112"
    return f"&#{digits}"


class _TagParser(HTMLParser):
    tag: tuple[str, dict[str, str | None]] | None = None
    duplicate = False

    def __init__(self):
        super().__init__(convert_charrefs=False)

    def parse_starttag(self, i):
        if "&#" not in self.rawdata:
            return super().parse_starttag(i)
        endpos = self.check_for_whole_start_tag(i)
        if endpos < 0:
            return endpos
        rawdata = self.rawdata
        if not _OVERSIZED_NUMERIC_CHARREF.search(rawdata, i, endpos):
            return super().parse_starttag(i)
        match = tagfind_tolerant.match(rawdata, i + 1)
        if not match:
            return super().parse_starttag(i)
        pieces = []
        cursor = i
        k = match.end()
        changed = False
        while k < endpos:
            m = attrfind_tolerant.match(rawdata, k)
            if not m:
                break
            attrvalue = m.group(3)
            if attrvalue and _OVERSIZED_NUMERIC_CHARREF.search(attrvalue):
                start, stop = m.span(3)
                pieces.append(rawdata[cursor:start])
                pieces.append(_NUMERIC_CHARREF.sub(_clamp_numeric_charref, attrvalue))
                cursor = stop
                changed = True
            k = m.end()
        if not changed:
            return super().parse_starttag(i)
        pieces.append(rawdata[cursor:endpos])
        saved = self.rawdata
        self.rawdata = "".join(pieces)
        try:
            super().parse_starttag(0)
        finally:
            self.rawdata = saved
        return endpos

    def handle_starttag(self, tag, attrs):
        if tag not in _TAG_ATTRIBUTES:
            return
        for name, _ in attrs:
            custom = any(name.startswith(prefix) and len(name) > len(prefix)
                         for prefix in ("data-", "xmlns:"))
            if name not in _TAG_ATTRIBUTES[tag] and name not in _GLOBAL_ATTRIBUTES and not custom:
                return
        values = dict(attrs)
        if len(values) != len(attrs):
            self.duplicate = True
            return
        self.tag = tag, values

    def handle_endtag(self, tag):
        if tag in _TAG_ATTRIBUTES:
            self.tag = "/" + tag, {}

    handle_startendtag = handle_starttag


def get_html_tag(text):
    """Parse one complete tag. Invalid names and attributes are story text."""
    if _DECLARATION.fullmatch(text):
        return "!", {}
    if not (_START.fullmatch(text) or _END.fullmatch(text)):
        return None
    return _parse_tag(text).tag


def _parse_tag(text):
    parser = _TagParser()
    parser.feed(text)
    parser.close()
    return parser


def is_damaged_html_tag(text):
    """Recognize broken attribute syntax without accepting unknown story attributes."""
    if not text.startswith("<") or "\n" in text:
        return False
    tokens = re.findall(r"<[^<>]+>", text)
    if len(tokens) > 1 and "".join(text.split()) == "".join("".join(tokens).split()):
        # A line of several tags is damaged when one tag is damaged and the
        # rest are tags, so its attribute values never become speech.
        return (any(is_damaged_html_tag(token) for token in tokens)
                and all(get_html_tag(token) or is_damaged_html_tag(token) for token in tokens))
    if _START.fullmatch(text):
        return _parse_tag(text).duplicate
    if "=" not in text or not re.fullmatch(r"<[A-Za-z][A-Za-z0-9]*\s+[^<>\n]*>", text):
        return False
    # HTMLParser tolerates missing separators and extra equals signs. A
    # dangling delimiter needs closing before it can check the attribute names.
    parser = _parse_tag(text)
    if parser.tag or parser.duplicate:
        return True
    return any(text.count(quote) % 2 and get_html_tag(text[:-1] + quote + ">")
               for quote in ('"', "'"))


def get_html_lines(chunks):
    """Return decisions by chunk and line offset, including across chunk cuts.

    A matching pair or a fitting parent is stronger evidence than adjacency.
    Two bare status-like controls or contradictory neighbours need a reader.
    """
    results = [{} for _ in chunks]
    if not any("<" in chunk for chunk in chunks):
        return results
    lines = []
    explicit = set()
    for index, chunk in enumerate(chunks):
        for match in re.finditer(r"[^\n]+", chunk):
            text = match[0].strip()
            if not text:
                continue
            start = match.start() + len(match[0]) - len(match[0].lstrip())
            tag = get_html_tag(text) if text.startswith("<") else None
            # Several complete tags on the same line are neighbours too.
            if not tag and text.startswith("<") and text.count("<") > 1:
                tokens = re.findall(r"<[^<>]+>", text)
                if "".join(text.split()) == "".join("".join(tokens).split()):
                    tags = [get_html_tag(token) for token in tokens]
                    if all(tags):
                        bare_names = all(not attrs and name != "!" and not name.startswith("/")
                                         and not token.endswith("/>")
                                         for token, (name, attrs) in zip(tokens, tags, strict=True))
                        # Pair each token separately. They share one decision at the
                        # original line offset, even when a name occurs twice.
                        if not bare_names:
                            explicit.update(range(len(lines), len(lines) + len(tags)))
                        lines.extend((index, start, token, parsed)
                                     for token, parsed in zip(tokens, tags, strict=True))
                        continue
            lines.append((index, start, text, tag))

    # Link optional children to the opening that can actually close them.
    # An intervening </div> must neither close a list item nor lose it
    # before </ul>. Ordered keys allow exact removal even for crossed tags.
    pairs, parents, openings, children = set(), {}, {}, {}
    unsupported = set()
    for i, (_, _, text, tag) in enumerate(lines):
        if not tag:
            continue
        name, attrs = tag
        if name.startswith("/"):
            if not openings.get(name[1:]):
                continue
            opened, _ = openings[name[1:]].popitem()
            pairs.update((opened, i))
            # A paragraph can end at any enclosing closer.
            while openings.get("p") and next(reversed(openings["p"])) > opened:
                pairs.add(openings["p"].popitem()[0])
            pending = [opened]
            while pending:
                for child, position in children.pop(pending.pop(), ()):
                    if position not in pairs:
                        del openings[child][position]
                        pairs.add(position)
                        pending.append(position)
        elif name != "!":
            parents[i] = max((next(reversed(openings[p])) for p in _PARENTS.get(name, ())
                              if openings.get(p)), default=None)
            if name in _OPTIONAL_PARENTS and (parents[i] is None or parents[i] in unsupported):
                unsupported.add(i)
            if name not in _VOID and not text.endswith("/>"):
                openings.setdefault(name, OrderedDict())[i] = None
                if parents[i] is not None:
                    children.setdefault(parents[i], []).append((name, i))

    # Resolve bare names after both neighbours have their own decisions.
    # Only declarations and trusted tags with assigned values can vouch
    # for a bare name. A borderline input cannot certify a nearby menu.
    bare, evidence = [], set()
    for i, (index, start, text, tag) in enumerate(lines):
        if not tag:
            if is_damaged_html_tag(text):
                # Mask attribute quotes, but give no HTML evidence to neighbours.
                results[index][start] = None
            continue
        name, attrs = tag
        adjacent = [adj_tag for j in (i - 1, i + 1)
                    if 0 <= j < len(lines) and (adj_tag := lines[j][3]) is not None]
        neighbours = [n for n, _ in adjacent]
        prev_tag = lines[i - 1][3] if i - 1 in pairs else None
        next_tag = lines[i + 1][3] if i + 1 in pairs else None
        if (i in explicit or name == "!" or i in pairs or parents.get(i) in pairs
                or (name in ("audio", "video") and attrs.get("src"))
                or (name in _VOID and name not in _PARENTS and (
                    (prev_tag is not None and not prev_tag[0].startswith("/"))
                    or (next_tag is not None and next_tag[0].startswith("/"))))):
            result = "markup"
        elif not neighbours:
            result = "story"
        elif parents.get(i) == i - 1 or parents.get(i + 1) == i:
            # An adjacent row cannot vouch for a section missing its table.
            result = "borderline" if i in unsupported else "markup"
        elif (name.startswith("/") or all(n.startswith("/") for n in neighbours)
              or name in _PARENTS or (attrs and all(v is None for v in attrs.values()))):
            result = "borderline"
        elif not attrs:
            bare.append((i, index, start))
            result = "borderline"
        else:
            result = "markup"
        if result == "markup" and (i in explicit or name == "!" or any(v is not None for v in attrs.values())):
            evidence.add(i)
        if results[index].get(start) != "markup":
            results[index][start] = result
    for i, index, start in bare:
        if i - 1 in evidence or i + 1 in evidence:
            results[index][start] = "markup"
    return results


def get_masked_attributes(chunk, lines):
    """Hide attribute quotes from the dialogue walker without shifting offsets."""
    used = set(chunk)
    unused = (chr(i) for i in range(0xE000, 0x110000) if chr(i) not in used)
    quotes = {ord(c): next(unused) for c in "\"'"}
    pieces, cursor = [], 0
    for start in lines:
        end = chunk.find("\n", start)
        if end < 0:
            end = len(chunk)
        pieces.extend((chunk[cursor:start], chunk[start:end].translate(quotes)))
        cursor = end
    pieces.append(chunk[cursor:])
    return "".join(pieces), {ord(v): k for k, v in quotes.items()}
