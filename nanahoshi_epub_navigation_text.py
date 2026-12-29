import re
import codecs
import xml.parsers.expat as expat
import xml.etree.ElementTree as ET
from html import escape

from nanahoshi_epub_html_flow import _NS_ABSENT
from nanahoshi_epub_text_decode import (
    EpubMarkupRefusal,
    _CP1251_AMBIGUOUS_NBSP_RE,
    _CP1251_NUMERO_COLLISION_RE,
    _CP1251_PUNCTUATION_COLLISION_RE,
    _CP1251_QUOTE_LOOKALIKE_RE,
    _INVALID_UTF8_BYTE_RE,
    _LATIN_EPUB_CODECS,
    _UTF8_CONTRADICTION_MIN_SEQUENCES,
    _UTF8_CONTRADICTION_MIN_SEQUENCES_SINGLE_BYTE,
    _UTF8_SEQUENCE_RE,
    _XML_NAMED_ENTITIES,
    _XML_NUMERIC_CHAR_REF_RE,
    _XML_QUOTED_LITERAL_RE,
    _check_retained_epub_xml_declaration,
    _decode_head_encoding,
    _decode_xml_runs_visible_chars,
    _get_cp1251_quoted_ends,
    _get_encoding_contradiction,
    _get_epub_legacy_encoding,
    _get_utf8_contradiction_threshold,
    _has_mixed_navigation_bytes,
    _is_epub_utf8_reading_plausible,
    _mask_cp1251_visible_spans,
    check_epub_xml_dtd,
    encode_epub_markup_as_utf8,
    get_epub_declared_encoding,
    get_epub_utf8_recovery,
    get_epub_xml_parser_encoding,
    parse_epub_tree,
)
from nanahoshi_epub_markup_cleanup import (
    EPUB_HEADING_TAGS,
    _MAX_NAVIGATION_LABEL_NESTING,
    _NAVIGATION_LABEL_TAGS,
    _get_contradicted_declaration_refusal,
    _xml_start_tag_end,
    cut_xml_subtrees,
)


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


def _get_inline_visibility(node, inherited=True):
    """Return None for a suppressed subtree, else the box's inherited or explicit visibility."""
    style = node.get('style', '')
    if not style:
        return inherited
    normal = {}
    priority = {}
    for tokens in _iter_css_inline_declarations(style):
        if (len(tokens) < 3 or tokens[1][0] != 'colon'
                or tokens[0] not in (('ident', 'display'), ('ident', 'visibility'))):
            continue
        name = tokens[0][1]
        value_tokens = tokens[2:]
        important = (len(value_tokens) >= 2 and value_tokens[-2][0] == 'bang'
                     and value_tokens[-1] == ('ident', 'important'))
        if important:
            value_tokens = value_tokens[:-2]
        if not value_tokens:
            continue
        keywords = tuple(val for _, val in value_tokens)
        if name == 'display':
            if not _is_valid_css_display_value(keywords):
                continue
        elif len(keywords) != 1 or keywords[0] not in (
                'visible', 'hidden', 'collapse', 'initial', 'inherit', 'unset', 'revert', 'revert-layer'):
            continue
        declarations = priority if important else normal
        declarations[name] = keywords[0]
    normal.update(priority)
    if normal.get('display') == 'none':
        return None
    visibility = normal.get('visibility')
    if visibility in ('visible', 'initial'):
        return True
    if visibility in ('hidden', 'collapse'):
        return False
    return inherited


def _is_navigation_display_none(node):
    """Navigation skips only subtrees suppressed by inline display."""
    return _get_inline_visibility(node) is None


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
_MAX_NAVIGATION_DEPTH = 64
# NCX fill serializes the retained page recursively, including landmark layout.
_MAX_LANDMARK_LAYOUT_DEPTH = 256
_EPUB_OPS_NS = 'http://www.idpf.org/2007/ops'
_EPUB_TYPE = f'{{{_EPUB_OPS_NS}}}type'
_MAX_NAVIGATION_TEXT_WORK = 8 * 1024**2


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
                roots.append(parse_epub_tree(raw.decode(codec, errors)))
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
    return parse_epub_tree(visible)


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
    check_epub_xml_dtd(raw, resource)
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


def is_toc_navigation(element):
    """Only a nav with the lowercase EPUB type token toc qualifies."""
    return (isinstance(element.tag, str) and element.tag.rsplit('}', 1)[-1] == 'nav'
            and 'toc' in split_xml_tokens(element.get(_EPUB_TYPE)))


def get_toc_navigation(root):
    """Use the first typed nav even when its link list is empty (#2673)."""
    return next((element for element in root.iter() if is_toc_navigation(element)), None)
