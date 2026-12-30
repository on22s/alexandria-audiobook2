import re
import codecs
import xml.parsers.expat as expat
from html import escape, unescape
from html.parser import HTMLParser

from nanahoshi_alignment_text_match import (
    BeautifulSoup,
    BeautifulSoupHTMLParser,
    EPUB_AVAILABLE,
    HTMLParserTreeBuilder,
)


# ── HTML hidden attribute predicate (shared across all EPUB/XHTML paths) ──────
_XHTML_NS = 'http://www.w3.org/1999/xhtml'


def is_aria_hidden(attrs, *, html_names=False) -> bool:
    """ARIA applies to spoken labels and prose in every vocabulary."""
    items = attrs.items() if hasattr(attrs, 'items') else attrs or ()
    return any((name.lower() if html_names else name) == 'aria-hidden'
               and (value or '').strip().lower() == 'true'
               for name, value in items)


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


# Stands in for each replacement a tolerant decode makes, so the decision can
# tell it from a literal U+FFFD and see where it sits (#2449). U+FDD0 is a
# noncharacter; a member that holds it literally is decided as narrated.
_DECODE_DAMAGE_MARK = '\ufdd0'
_INVALID_UTF8_BYTE_MARK = '\ufdd1'
_DECODE_DAMAGE_ERRORS = 'alexandria-epub-decode-damage'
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
                         skip_set=HTML_SKIPPED_TAGS, include_svg_code=True):
    """Foreign vocabularies can use script, style and title as body prose.

    Keep XHTML, unqualified HTML, and inline SVG style/script names silent.
    Outside an XHTML root, preserve import's historical treatment of foreign
    prefixed prose.
    """
    local = name.rpartition(':')[2].lower()
    if local not in skip_set:
        return False
    if xhtml_root:
        return (not in_body or namespace in ('', _XHTML_NS)
                or include_svg_code and namespace == _SVG_NS and local in ('style', 'script'))
    return ':' not in name or namespace in ('', _XHTML_NS, _SVG_NS)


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
    from nanahoshi_epub_text_decode import check_epub_xml_dtd
    check_epub_xml_dtd(text, attributes_only=True)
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
# The fallback must also project overlong numbers before an HTML reader
# converts them. 640 is Python's lowest configurable integer digit limit.
_LONG_HTML_REFERENCE_RE = re.compile(r'&(?=#(?:[0-9]{640}|[xX][0-9a-fA-F]{640}))')
_HTML_CUT_ENTITY_RE = re.compile(r'&[^\s;<&]{0,33}\Z|' + _LONG_HTML_REFERENCE_RE.pattern)
# With ``convert_charrefs`` off, ``HTMLParser`` waits at a decimal reference
# before a hex letter (``&#1a;``) and at ``&#`` before anything else, and
# close() then reads the rest of the chapter, tags included, as text (#4565).
_STALLING_HTML_REFERENCE_RE = re.compile(r'&#(?:([0-9]+)(?=[a-fA-F])|(?![0-9]|[xX][0-9a-fA-F]))')
_HTML_CHARREF_BEFORE_AMP_RE = re.compile(r'&#([0-9]+|[xX][0-9a-fA-F]+)\Z')
_HTML_ENTITYREF_BEFORE_AMP_RE = re.compile(r'&([a-zA-Z][-.a-zA-Z0-9]*)\Z')
MAX_HTML_TAGS = 131_072
MAX_HTML_DEPTH = 4_096


def _raise_html_limit(message):
    from nanahoshi_epub_text_decode import EpubMarkupRefusal
    raise EpubMarkupRefusal(message)


def unescape_html_bounded(text):
    """Decode HTML character references while keeping overlong numeric references literal."""
    if '&#' in text:
        text = _LONG_HTML_REFERENCE_RE.sub('&amp;', text)
    return unescape(text)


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

    def feed(self, data):
        # HTMLParser decodes attributes even with convert_charrefs off, and
        # BeautifulSoup converts each number in text itself. Quote overlong
        # references here so every reader that shares this mixin is bounded.
        if '&#' in data:
            data = _LONG_HTML_REFERENCE_RE.sub('&amp;', data)
        super().feed(data)

    def _advance_pos(self, text):
        nlines = text.count('\n')
        if nlines:
            self.lineno += nlines
            self.offset = len(text) - text.rindex('\n') - 1
        else:
            self.offset += len(text)

    def goahead(self, end):
        if self.convert_charrefs or '&#' not in self.rawdata:
            super().goahead(end)
            return
        pending = self.rawdata
        match = _STALLING_HTML_REFERENCE_RE.search(pending)
        if match is None:
            super().goahead(end)
            return
        # Handle stalling '&#' runs in one O(n) pass over ``pending`` without
        # mutating raw-text elements (<xmp>, <script>, <style>), comments, tag
        # attributes, or references split across chunked feed() calls (#4565).
        self.rawdata = ''
        cursor = 0
        n = len(pending)
        unfinished_at = -1
        # Only the last call below reads the end of the chapter. Until then a
        # comment without its end is unfinished, not complete.
        at_end, self._html5_at_end = self._html5_at_end, False
        while match is not None:
            start = match.start()
            is_raw_text = self.cdata_elem is not None and not getattr(self, '_escapable', False)
            if is_raw_text and not (self.rawdata and self.interesting.match(self.rawdata)):
                end_match = self.interesting.search(pending, cursor)
                if end_match is None or end_match.start() == n:
                    break
                # HTMLParser wants the character after the name, but not a '&'.
                next_pos = end_match.end() + (pending[end_match.end() - 1] != '>')
                self.rawdata += pending[cursor:next_pos]
                cursor = next_pos
                super().goahead(0)
                match = _STALLING_HTML_REFERENCE_RE.search(pending, cursor)
                continue

            if start > cursor:
                gap = pending[cursor:start]
                cursor = start
                if not self.rawdata and '<' not in gap and '&' not in gap:
                    self.handle_data(gap)
                    self._advance_pos(gap)
                else:
                    self.rawdata += gap
                    super().goahead(0)
                    if self.cdata_elem is not None and not getattr(self, '_escapable', False):
                        continue

            if self.rawdata.startswith('&'):
                ch = _HTML_CHARREF_BEFORE_AMP_RE.match(self.rawdata)
                if ch is not None:
                    digits = ch.group(1)
                    if len(digits.lstrip('xX')) >= 640:
                        self.handle_data(self.rawdata)
                    else:
                        self.handle_charref(digits)
                else:
                    ent = _HTML_ENTITYREF_BEFORE_AMP_RE.match(self.rawdata)
                    if ent is not None:
                        self.handle_entityref(ent.group(1))
                    else:
                        self.handle_data(self.rawdata)
                self._advance_pos(self.rawdata)
                self.rawdata = ''
            elif self.rawdata and (self.rawdata == '<' or self.cdata_elem is not None
                                   and not self.interesting.match(self.rawdata)):
                # '&' follows. So '<' starts no tag, and in <textarea> or
                # <title> the text that HTMLParser holds back is complete.
                self.handle_data(self.rawdata)
                self._advance_pos(self.rawdata)
                self.rawdata = ''
            elif self.rawdata:
                # An unfinished tag or comment holds the reference. Read on to
                # a '>', twice as far each time, and go back to where it ends.
                buf_start = cursor - len(self.rawdata)
                if self.rawdata.startswith('<!--'):
                    close_m = _HTML5_COMMENT_END_RE.search(pending, cursor)
                    if close_m is None:
                        break
                    next_pos = close_m.end()
                else:
                    gt = pending.find('>', cursor)
                    if gt < 0:
                        break
                    if unfinished_at == buf_start:
                        gt = pending.find('>', min(n, cursor + len(self.rawdata)))
                    next_pos = gt + 1 if gt >= 0 else n
                self.rawdata += pending[cursor:next_pos]
                cursor = next_pos
                super().goahead(0)
                new_start = cursor - len(self.rawdata)
                if new_start == buf_start:
                    unfinished_at = buf_start
                else:
                    cursor = new_start
                    self.rawdata = ''
                match = _STALLING_HTML_REFERENCE_RE.search(pending, cursor)
                continue

            digits = match.group(1)
            if digits is not None:
                if len(digits) >= 640:
                    self.handle_data(match.group(0))
                else:
                    self.handle_charref(digits)
                self._advance_pos(match.group(0))
                cursor = match.end()
            else:
                rem = n - start
                if not end and (rem == 2 or (rem == 3 and pending[start + 2] in 'xX')):
                    break
                self.handle_data('&#')
                self._advance_pos('&#')
                cursor = start + 2
            match = _STALLING_HTML_REFERENCE_RE.search(pending, cursor)

        self._html5_at_end = at_end
        self.rawdata += pending[cursor:]
        if self.rawdata or end:
            super().goahead(end)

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

    def __init__(self, *, html_rcdata, omit_hidden=None, resource=None):
        super().__init__()
        self._xhtml = not html_rcdata
        self._resource = resource
        self._tag_count = 0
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
        # HTMLParser decodes attributes even with convert_charrefs off.
        # Quote only the ampersand before either pass sees the chapter.
        data = _LONG_HTML_REFERENCE_RE.sub('&amp;', data)
        folded = data.lower()
        if self._omit_hidden and 'hidden' in folded or '<template' in folded:
            scan = _MissingEndScan(resource=self._resource)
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

    def _check_html_tag_count(self):
        self._tag_count += 1
        if self._tag_count > MAX_HTML_TAGS:
            suffix = f': {self._resource!r}' if self._resource else ''
            _raise_html_limit(f'EPUB HTML chapter exceeds tag count limit{suffix}')

    def _check_html_depth(self):
        if len(self._open) + self._template_depth > MAX_HTML_DEPTH:
            suffix = f': {self._resource!r}' if self._resource else ''
            _raise_html_limit(f'EPUB HTML chapter exceeds nesting depth limit{suffix}')

    def handle_starttag(self, tag, attrs):
        if self._xhtml:
            self.on_start(tag, attrs)
            return
        self._check_html_tag_count()
        self.has_template = self.has_template or tag == 'template'
        if self._template_depth or tag == 'template' and not self._may_lack_end(tag):
            self._template_depth += tag == 'template'
            self._check_html_depth()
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
            self._check_html_depth()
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
        else:
            # HTML5 makes an element of a stray ``</p>`` or ``</br>`` too.
            self._check_html_tag_count()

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

    def __init__(self, *, resource=None):
        super().__init__(html_rcdata=True, omit_hidden=False, resource=resource)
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


class _HtmlLimitScan(HtmlFlowParser):
    """Enforce text/html tag-count and nesting-depth bounds without building output."""

    def __init__(self, *, resource=None):
        super().__init__(html_rcdata=True, omit_hidden=True, resource=resource)

    def feed(self, data):
        if '&#' in data:
            data = _LONG_HTML_REFERENCE_RE.sub('&amp;', data)
        HTMLParser.feed(self, data)

    def handle_data(self, data):
        """Text changes neither tag count nor nesting depth."""

    def on_start(self, tag, attrs):
        """Keep no markup."""

    def on_end(self, tag):
        """Keep no markup."""


def check_epub_html_limits(markup, *, resource=None):
    """Refuse a text/html chapter that exceeds tag-count or nesting-depth bounds (#4552)."""
    if markup.count('<') <= MAX_HTML_DEPTH:
        return
    _HtmlLimitScan(resource=resource).feed(markup)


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


def _parse_html_soup(markup, *, bounded=True):
    """Return ``load_epub``'s BeautifulSoup tree of ``markup`` (Rule 15).

    Pass ``bounded=False`` for a chapter that ``load_epub`` already checked, or
    for XHTML, which has no text/html limits (#4552).
    """
    if not bounded:
        pass
    elif isinstance(markup, bytes):
        if markup.count(b'<') > MAX_HTML_DEPTH:
            check_epub_html_limits(markup.decode('utf-8', 'ignore'))
    elif isinstance(markup, str):
        check_epub_html_limits(markup)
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
