"""The per-book choice for whole-bracket paragraphs (#2808, #2838).

Some books print a line in brackets as a paragraph of its own: a creature's
speech (`[Hello?]`), a game window (`【Level up】`) or telepathy (`<Over
here.>`). Step 1 reads it as narration. A book's owner can choose, per bracket
shape, to read such a paragraph as speech (Pass 2 finds the speaker) or to
give it the fixed SYSTEM speaker. Every decision about it is made here (Rule
15): which paragraphs count, the read-only view the Step 1 gate checks, the
rows after Step 1, and the speaker.

The default, narration for every shape, is `None` everywhere. No caller runs
any of this at the default, so a book that keeps it is unchanged.

Only whole paragraphs count: the paragraph is nothing but spans of one shape
and punctuation, and it lies outside every quotation. Brackets inside a
sentence or a quotation keep today's handling. The brackets stay in the text.
"""
import re

from dialogue_spans import BLANK_LINE

BRACKET_SHAPES = {
    "square": (("[", "]"), ("［", "］")),
    "angle": (("<", ">"), ("〈", "〉"), ("＜", "＞"), ("⟨", "⟩")),
    "double_angle": (("《", "》"), ("≪", "≫")),
    "lenticular": (("【", "】"), ("〖", "〗")),
}
BRACKET_ROLES = ("narration", "speech", "system")
BRACKET_ROLE_FIELD = "bracket_role"
SYSTEM_SPEAKER = "SYSTEM"
# The key in the active book's state.json and in a saved book's .meta.json.
# Present only off the default.
BRACKET_ROLES_KEY = "three_pass_bracket_roles"

_MAX_SPAN_CHARS = 600
_SPAN_PATTERNS = tuple(
    (shape, re.compile(re.escape(opener) + "[^" + re.escape(opener + closer) + "\n]{1,"
                       + str(_MAX_SPAN_CHARS) + "}" + re.escape(closer)))
    for shape, pairs in BRACKET_SHAPES.items() for opener, closer in pairs)
# What may stand beside the spans in a whole-bracket paragraph.
_RESIDUE = re.compile(r"[\s.,!?;:…—–\-~*]+")
_TOKEN = re.compile(r"\S+")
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
    **dict.fromkeys(("h1", "h2", "h3", "h4", "h5", "h6", "legend", "p"), {"align"}),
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
    **dict.fromkeys(("tbody", "tfoot", "thead"), {"align", "char", "charoff", "valign"}),
    "tr": {"align", "bgcolor", "char", "charoff", "height", "valign"},
    **dict.fromkeys(("td", "th"), {"abbr", "align", "axis", "bgcolor", "char", "charoff", "height",
                                   "scope", "valign", "width"}),
    "ul": {"compact", "type"},
}
_TAG_ATTRIBUTES.update((tag, frozenset(_TAG_ATTRIBUTES[tag]) | names)
                       for tag, names in _OBSOLETE_ATTRIBUTES.items())
_MARKUP = re.compile(
    r"<(?:!--.*--|(?i:!doctype\s+.+)|\?xml\s+.*\?|!ENTITY\s+.+|!\[CDATA\[.*\]\]|"
    r"/[\w:-]+\s*|[\w:-]+\s*/)>")
_TAG = re.compile(r"<([a-z][a-z0-9]*)")
_ATTRIBUTE = re.compile(r"""\s+([\w:-]+)(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?""")


def _is_markup(span):
    if _MARKUP.fullmatch(span):
        return True
    # A bare name must be lowercase. <Mark> and <MENU> are story text.
    tag = _TAG.match(span)
    if not tag or tag[1] not in _TAG_ATTRIBUTES:
        return False
    attributes = _TAG_ATTRIBUTES[tag[1]]
    body = span[:-1].rstrip().removesuffix("/").rstrip()
    pos = tag.end()
    while pos < len(body):
        match = _ATTRIBUTE.match(body, pos)
        if not match:
            return False
        name = match[1].lower()
        custom_data = any(name.startswith(prefix) and len(name) > len(prefix)
                          for prefix in ("data-", "xmlns:"))
        if name not in attributes and name not in _GLOBAL_ATTRIBUTES and not custom_data:
            return False
        pos = match.end()
    return True


def get_bracket_roles(value):
    """-> {shape: role} for every shape, or None when every shape is narration.

    `value` is a saved or requested choice: None, or a dict from shape name to
    role. A missing shape is narration. An unknown shape or role raises
    ValueError. None is the default signal everywhere.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("bracket roles must be an object of shape names")
    unknown = sorted(str(shape) for shape in value if shape not in BRACKET_SHAPES)
    if unknown:
        raise ValueError(f"unknown bracket shape(s): {', '.join(unknown)}")
    roles = {}
    for shape in BRACKET_SHAPES:
        role = value.get(shape, "narration")
        if role not in BRACKET_ROLES:
            raise ValueError(f"bracket role for {shape} must be one of {', '.join(BRACKET_ROLES)}")
        roles[shape] = role
    return None if all(role == "narration" for role in roles.values()) else roles


def get_book_bracket_roles(state):
    """-> the choice a book's state.json or .meta.json records, or None.

    A malformed record raises ValueError rather than reading as narration,
    so a damaged book is refused instead of silently changing its voices.
    """
    if not isinstance(state, dict):
        return None
    return get_bracket_roles(state.get(BRACKET_ROLES_KEY))


def _get_whole_bracket_shape(paragraph):
    """-> the one shape a paragraph is made of, or None."""
    spans = sorted((match.start(), match.end(), shape)
                   for shape, pattern in _SPAN_PATTERNS for match in pattern.finditer(paragraph))
    kept, last = [], -1
    for start, end, shape in spans:
        if start >= last:
            span = paragraph[start:end]
            if not any(char.isalnum() for char in span) or _is_markup(span):
                return None
            kept.append((start, end, shape))
            last = end
    if not kept:
        return None
    residue = paragraph
    for start, end, _ in reversed(kept):
        residue = residue[:start] + residue[end:]
    if _RESIDUE.sub("", residue):
        return None
    shapes = {shape for _, _, shape in kept}
    return shapes.pop() if len(shapes) == 1 else None


def _iter_paragraphs(chunk):
    """-> (start, end) of each non-blank paragraph, stripped."""
    position = 0
    for match in [*BLANK_LINE.finditer(chunk), None]:
        end = match.start() if match else len(chunk)
        text = chunk[position:end]
        if text.strip():
            start = position + len(text) - len(text.lstrip())
            yield start, position + len(text.rstrip())
        if match:
            position = match.end()


def _find_collapsed(chunk, text, start):
    """-> the (start, end) of the first copy of `text` in `chunk` at or after
    `start`, with every whitespace run equal to any other, or None.

    The one comparison behind the gate view and the rows (Rule 15): a model
    may join two paragraphs with one space, and both readers must still agree
    which row holds a paragraph.
    """
    words = text.split()
    if not words:
        return None
    body = r"\s+".join(re.escape(word) for word in words)
    match = re.compile(body).search(chunk, start)
    return (match.start(), match.end()) if match else None


def _locate_rows(chunk, rows):
    """-> one (start, end) or None per row: where it lies in the chunk, in order."""
    spans, cursor = [], 0
    for row in rows:
        text = row.get("text") if isinstance(row, dict) else None
        span = _find_collapsed(chunk, text, cursor) if isinstance(text, str) else None
        spans.append(span)
        if span is not None:
            cursor = span[1]
    return spans


def get_bracket_paragraphs(chunk, quote_analysis, roles):
    """-> [(start, end, shape, role)] for the paragraphs `roles` changes, in order.

    A paragraph counts when it is made of spans of one shape and punctuation,
    its shape's role is not narration, and it lies inside a NARRATOR region of
    `quote_analysis`, the analysis the Step 1 gate reads. A paragraph inside a
    quotation, including one the chunk opens inside, is in a SPOKEN region.
    """
    if not roles or not isinstance(chunk, str):
        return []
    quote_analysis = quote_analysis or {}
    regions = [region for region in quote_analysis.get("regions") or () if isinstance(region, dict)]
    narration = [span for region, span in zip(regions, _locate_rows(chunk, regions))
                 if span is not None and region.get("type") == "NARRATOR"]
    if not regions and not quote_analysis.get("initial_depth"):
        # A chunk with no quotation at all is one stretch of narration.
        narration = [(0, len(chunk))]
    paragraphs = []
    for start, end in _iter_paragraphs(chunk):
        shape = _get_whole_bracket_shape(chunk[start:end])
        role = roles.get(shape, "narration") if shape else "narration"
        if role != "narration" and any(low <= start and end <= high for low, high in narration):
            paragraphs.append((start, end, shape, role))
    return paragraphs


def _get_paragraph_rows(chunk, spans, paragraph):
    """Return the row holding the paragraph and the rows that cover it exactly.

    Located spans are ordered and disjoint. A later quote can repeat the
    words inside an omitted paragraph, so require both paragraph edges and
    only whitespace between consecutive rows before retyping them.
    """
    start, end = paragraph[:2]
    indices = [i for i, span in enumerate(spans)
               if span is not None and span[0] < end and start < span[1]]
    if not indices:
        return None, []
    first, last = indices[0], indices[-1]
    holder = first if first == last and spans[first][0] <= start and end <= spans[last][1] else None
    if spans[first][0] != start or spans[last][1] != end:
        return holder, []
    for left, right in zip(indices, indices[1:]):
        if right != left + 1 or not chunk[spans[left][1]:spans[right][0]].isspace():
            return None, []
    return holder, indices


def get_bracket_gate_rows(chunk, rows, paragraphs):
    """-> a copy of `rows` for the Step 1 gate to check.

    A SPOKEN row in a complete Speech paragraph is typed NARRATOR,
    which is what the gate expects outside quotations. Rows are never split,
    merged or renumbered, so the gate's entry numbers still name the reply's
    rows. The rows the caller keeps are not changed (Rule 17).
    """
    speech = [paragraph for paragraph in paragraphs if paragraph[3] == "speech"]
    if not speech:
        return list(rows)
    spans = _locate_rows(chunk, rows)
    view = list(rows)
    for paragraph in speech:
        _, inside = _get_paragraph_rows(chunk, spans, paragraph)
        for index in inside:
            if rows[index].get("type") == "SPOKEN":
                view[index] = {**rows[index], "type": "NARRATOR"}
    return view


def _get_bracket_row(row, text, role):
    row = {**row, "text": text, BRACKET_ROLE_FIELD: role}
    row["type"] = "SPOKEN" if role == "speech" else "NARRATOR"
    return row


def _split_row(chunk, row, span, inside):
    """-> the pieces of a NARRATOR row that holds the `inside` paragraphs."""
    text = row["text"]
    sources = [(span[0] + match.start(), span[0] + match.end())
               for match in _TOKEN.finditer(chunk[span[0]:span[1]])]
    targets = [(match.start(), match.end()) for match in _TOKEN.finditer(text)]
    pieces, cursor = [], 0
    for start, end, _shape, role in inside:
        first = next(index for index, token in enumerate(sources) if token[0] >= start)
        last = max(index for index, token in enumerate(sources) if token[1] <= end)
        before = text[cursor:targets[first][0]].strip()
        if before:
            pieces.append({**row, "text": before})
        pieces.append(_get_bracket_row(row, text[targets[first][0]:targets[last][1]], role))
        cursor = targets[last][1]
    if after := text[cursor:].strip():
        pieces.append({**row, "text": after})
    return pieces


def get_bracket_role_rows(chunk, rows, paragraphs):
    """-> (rows, {'applied', 'unapplied'}) with each paragraph given its role.

    A NARRATOR row that holds a paragraph is split at it into before /
    paragraph / after, and empty pieces are dropped. Rows that lie wholly
    inside a paragraph and together cover it are retyped. Speech is SPOKEN and
    System is NARRATOR, each with `bracket_role`. A paragraph that no row
    holds whole, for example because the reply changed its words or split it
    across a row boundary, keeps the rows it has and is counted unapplied.
    The input rows are not changed (Rule 17).
    """
    counts = {"applied": 0, "unapplied": 0}
    if not paragraphs:
        return list(rows), counts
    spans = _locate_rows(chunk, rows)
    splits, retypes = {}, {}
    for paragraph in paragraphs:
        holder, inside = _get_paragraph_rows(chunk, spans, paragraph)
        if (holder is not None and rows[holder].get("type") == "NARRATOR"
                and holder not in retypes):
            splits.setdefault(holder, []).append(paragraph)
        elif inside:
            retypes.update((index, paragraph[3]) for index in inside)
        else:
            counts["unapplied"] += 1
            continue
        counts["applied"] += 1
    result = []
    for index, row in enumerate(rows):
        if index in splits:
            result.extend(_split_row(chunk, row, spans[index], splits[index]))
        elif index in retypes:
            result.append(_get_bracket_row(row, row["text"], retypes[index]))
        else:
            result.append(row)
    return result, counts


def get_source_typed_rows(rows):
    """-> a copy with every Speech row typed NARRATOR, as the source reads it.

    The checkpoint prefix walk compares row types with the quote marks. A
    Speech row is the user's choice, not the marks', so the walk reads it as
    the narration the marks make it. System rows are NARRATOR already.
    """
    return [{**row, "type": "NARRATOR"}
            if isinstance(row, dict) and row.get(BRACKET_ROLE_FIELD) == "speech" else row
            for row in rows]


def is_bracket_system_row(entry):
    """Is this a System row, whose speaker is SYSTEM without a model call?"""
    return isinstance(entry, dict) and entry.get(BRACKET_ROLE_FIELD) == "system"
