"""Read classic scripts in page order. Use joined text only for source checks."""

import atexit
from html.parser import HTMLParser
from inspect import signature
import json
import os
from pathlib import Path
import posixpath
import shutil
import sys
import tempfile
from urllib.parse import unquote, urlsplit

STATIC = Path(__file__).resolve().parent.parent / 'static'
HELPER = Path(__file__).with_suffix('.cjs')
BEFORE = 'app-script-recovery.js'
AFTER = 'app-ui-followups.js'
SUPPORTS_SCRIPTING = 'scripting' in signature(HTMLParser).parameters


class _Scripts(HTMLParser):
    """Read the page's active script elements, retaining their original spelling."""

    TEXT_ELEMENTS = ('textarea', 'title', 'noscript', 'iframe', 'noembed', 'noframes', 'xmp', 'plaintext', 'style')
    FOREIGN_HTML = {'svg': {'foreignobject', 'desc'}, 'math': {'mi', 'mo', 'mn', 'ms', 'mtext'}}
    MATH_TEXT_EXCEPTIONS = {'mglyph', 'malignmark'}
    FOREIGN_CONTEXTS = {'svg', 'math'} | MATH_TEXT_EXCEPTIONS
    MATH_CONTEXTS = {'math'} | FOREIGN_HTML['math'] | MATH_TEXT_EXCEPTIONS
    # HTML tree construction, "The rules for parsing tokens in foreign content".
    # A breakout before <style/> makes the slash ineffective again.
    HTML_BREAKOUT = {
        'body', 'head', 'meta', 'div', 'span', 'p', 'br', 'hr', 'img', 'embed', 'table',
        'blockquote', 'center', 'listing', 'pre', 'menu', 'ul', 'ol', 'li', 'dl', 'dt', 'dd',
        'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'b', 'i', 'u', 's', 'tt', 'em', 'code', 'var',
        'sub', 'sup', 'strong', 'strike', 'small', 'big', 'ruby', 'nobr',
    }

    def __init__(self, html):
        # Some Python maintenance releases backported the scripting flag.
        options = {'scripting': True} if SUPPORTS_SCRIPTING else {}
        super().__init__(convert_charrefs=False, **options)
        if not SUPPORTS_SCRIPTING:
            self.CDATA_CONTENT_ELEMENTS = (*HTMLParser.CDATA_CONTENT_ELEMENTS, *self.TEXT_ELEMENTS)
        self.html = html
        self.offsets = [0]
        self.offsets.extend(i + 1 for i, char in enumerate(html) if char == '\n')
        self.scripts = []
        self.templates = 0
        self.select_scopes = set()
        self.foreign = []
        self.text_element = None
        self.script_body = False
        self.feed(html)
        self.close()

    def get_offset(self):
        line, column = self.getpos()
        return self.offsets[line - 1] + column

    def handle_comment(self, data):
        # Older HTMLParser versions can consume a real script after <!-->
        # as part of a longer comment. Refuse ambiguous comment boundaries.
        if (data.startswith(('>', '->')) or '<!--' in data or '--!>' in data
                or not self.html.startswith('<!--' + data + '-->', self.get_offset())):
            raise ValueError('Malformed HTML comment')

    def handle_decl(self, decl):
        if decl.lower().split() != ['doctype', 'html']:
            self.unknown_decl(decl)

    def in_foreign_content(self):
        return bool(self.foreign) and self.foreign[-1] in self.FOREIGN_CONTEXTS

    def leave_foreign_content(self):
        while self.in_foreign_content():
            self.foreign.pop()

    def unknown_decl(self, data):
        if not (self.in_foreign_content() and data.startswith('CDATA[')):
            raise ValueError('Unexpected HTML declaration')

    handle_pi = unknown_decl

    def set_cdata_mode(self, elem, *args, **kwargs):
        # HTML plaintext consumes the rest of the page. In foreign content
        # its closing tag still matters, so keep receiving tag callbacks.
        if elem != 'plaintext' or not self.in_foreign_content():
            super().set_cdata_mode(elem, *args, **kwargs)

    def handle_data(self, data):
        # HTMLParser treats script bodies as raw text and can end a
        # double-escaped script early. The page uses ordinary classic tags.
        if self.script_body and '<!--' in data and '<script' in data.lower():
            raise ValueError('Unexpected escaped script body')
        # In foreign content, the HTML tokenizer can treat markup as tags
        # where HTMLParser consumes it as text, for example inside SVG style.
        if self.in_foreign_content() and self.text_element and '<' in data:
            raise ValueError('Unexpected markup in foreign text element')

    def is_html_integration_point(self, tag, attrs):
        if not self.foreign:
            return False
        parent = self.foreign[-1]
        if parent in self.MATH_TEXT_EXCEPTIONS:
            parent = 'math'
        if parent == 'math' and tag == 'annotation-xml':
            encoding = dict(attrs).get('encoding') or ''
            return encoding.lower() in {'text/html', 'application/xhtml+xml'}
        return tag in self.FOREIGN_HTML.get(parent, ())

    def handle_endtag(self, tag):
        if self.text_element:
            if tag == self.text_element and (tag != 'plaintext' or self.in_foreign_content()):
                self.text_element = None
        elif tag in {'br', 'p'}:
            self.leave_foreign_content()
        elif self.foreign and tag == self.foreign[-1]:
            self.foreign.pop()
        elif tag == 'select' and not self.in_foreign_content():
            self.select_scopes.discard(self.templates)
        elif tag == 'template' and self.templates:
            self.select_scopes.discard(self.templates)
            self.templates -= 1
        elif tag == 'script':
            self.script_body = False

    def handle_startendtag(self, tag, attrs):
        if tag in self.TEXT_ELEMENTS or tag in {'script', 'template', 'frameset', 'select'}:
            # HTML ignores the slash. SVG and MathML acknowledge it, so
            # there is no body to consume and no open element to pop.
            if not self.in_foreign_content():
                raise ValueError('Invalid core script context')
            if self.text_element or (tag == 'script' and attrs):
                raise ValueError('Unexpected markup in foreign text element')
            return
        super().handle_startendtag(tag, attrs)

    def handle_starttag(self, tag, attrs):
        if self.text_element:
            if self.in_foreign_content():
                raise ValueError('Unexpected markup in foreign text element')
            return
        if tag in self.HTML_BREAKOUT or (tag == 'font' and {'color', 'face', 'size'}.intersection(dict(attrs))):
            self.leave_foreign_content()
        if self.templates in self.select_scopes:
            # In the select insertion mode these controls first pop the
            # select. A second select is itself ignored. Templates have
            # their own insertion mode and restore the outer one on exit.
            if tag in {'input', 'keygen', 'textarea', 'select'}:
                self.select_scopes.remove(self.templates)
                if tag == 'select':
                    return
            elif tag in self.TEXT_ELEMENTS or tag in {'svg', 'math'}:
                # Legacy parsers ignore the start tag, leaving scripts
                # active where a customizable select can hide them.
                raise ValueError('Unexpected text in select')
        if tag in self.TEXT_ELEMENTS:
            self.text_element = tag
        elif tag == 'select' and not self.in_foreign_content():
            self.select_scopes.add(self.templates)
        elif tag == 'frameset' and not self.templates:
            raise ValueError('Unexpected frameset for core scripts')
        elif tag == 'template':
            if self.in_foreign_content():
                # A foreign template can be left by an HTML breakout tag.
                # Treating its contents as inert can hide a script or base.
                raise ValueError('Unexpected template in foreign content')
            self.templates += 1
        elif (tag in {'svg', 'math'} or self.is_html_integration_point(tag, attrs)
              or (tag in self.MATH_TEXT_EXCEPTIONS and self.foreign and self.foreign[-1] in self.MATH_CONTEXTS)):
            self.foreign.append(tag)
        elif tag == 'base' and not self.templates and any(key == 'href' for key, _ in attrs):
            raise ValueError('Unexpected base URL for script tags')
        elif tag == 'script':
            if self.in_foreign_content() and not attrs:
                self.text_element = tag
                return
            self.script_body = True
            if self.templates:
                return
            if self.foreign and attrs:
                raise ValueError('Unexpected script in foreign content')
            sources = [value for key, value in attrs if key == 'src']
            if len(sources) > 1:
                raise ValueError('Invalid core script with duplicate src')
            src = (sources[0] or '') if sources else ''
            path = unquote(urlsplit(src.replace('\\', '/').strip()).path)
            path = posixpath.normpath('/' + path.lstrip('/'))
            self.scripts.append((self.get_offset(), path))


def _get_part_names(html, expected_order):
    """Check the exact classic tags between the two unchanged neighbours."""
    scripts = _Scripts(html).scripts
    before = [i for i, (_, path) in enumerate(scripts) if path == '/static/js/' + BEFORE]
    after = [i for i, (_, path) in enumerate(scripts) if path == '/static/js/' + AFTER]
    if len(before) != 1 or len(after) != 1 or before[0] >= after[0]:
        raise ValueError('Missing, repeated or reversed core script boundaries')
    cursor = scripts[before[0]][0]
    names = []
    for offset, path in scripts[before[0]:after[0] + 1]:
        name = posixpath.basename(path)
        tag = f'<script src="/static/js/{name}?v=__APP_BUILD__"></script>'
        if (not name.endswith('.js') or not name[:-3].replace('-', '_').isidentifier()
                or not html.startswith(tag, offset) or html[cursor:offset].strip()):
            raise ValueError('Invalid core script tag')
        cursor = offset + len(tag)
        names.append(name)
    parts = tuple(names[1:-1])
    if not parts or parts[0] != 'app-core.js' or len(set(parts)) != len(parts):
        raise ValueError('Invalid core script tags or order')
    if expected_order is not None and parts != tuple(expected_order):
        raise ValueError(f'Unexpected core script order: {parts}')
    paths = {'/static/js/' + name for name in parts}
    for _, path in scripts[:before[0]] + scripts[after[0] + 1:]:
        if path in paths:
            raise ValueError(f'Repeated core script outside its block: {path}')
    return parts


def read_core_source(static=STATIC, *, expected_order=None):
    """Use page order. A split fixture can also check it against its original cuts."""
    order = None if expected_order is None else tuple(expected_order)
    names = _get_part_names((static / 'index.html').read_text(encoding='utf-8'), order)
    parts = []
    for name in names:
        source = (static / 'js' / name).read_bytes().decode('utf-8')
        if not source.strip():
            raise ValueError(f'Empty core script {name}')
        parts.append(source)
    return ''.join(parts)


_DIR_CACHE = {}


def _cleanup_dir(path, owner_pid):
    if os.getpid() == owner_pid:
        shutil.rmtree(path, ignore_errors=True)


def build_frontend_js_dir(static=STATIC, *, expected_order=None):
    """Give path-based tests a private joined app-core.js and its real siblings."""
    order = None if expected_order is None else tuple(expected_order)
    js_dir = static / 'js'
    index_path = static / 'index.html'
    index_stat = index_path.stat()
    js_stats = tuple(sorted(
        (p.name, st.st_mtime_ns, st.st_size)
        for p in js_dir.iterdir()
        if p.is_file() and (st := p.stat())
    ))
    cache_key = (static.resolve(), order, index_stat.st_mtime_ns, index_stat.st_size, js_stats)
    cached = _DIR_CACHE.get(cache_key)
    if cached is not None and (cached / 'app-core.js').is_file():
        return cached
    source = read_core_source(static, expected_order=order)
    root = Path(tempfile.mkdtemp(prefix='frontend-'))
    target = root / 'static' / 'js'
    try:
        shutil.copytree(js_dir, target)
        (target / 'app-core.js').write_bytes(source.encode('utf-8'))
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    atexit.register(_cleanup_dir, root, os.getpid())
    _DIR_CACHE[cache_key] = target
    return target


def extract_section(source, start, end, offset=0):
    """Include the start marker, exclude the next end marker, never slice to -1."""
    if (not all(isinstance(marker, str) and marker for marker in (start, end))
            or type(offset) is not int or offset < 0):
        raise ValueError('Invalid section markers or offset')
    first = source.index(start, offset)
    last = source.index(end, first + len(start))
    if source.find(start, first + 1) >= 0 or source.find(end, last + 1) >= 0:
        raise ValueError('Ambiguous section markers')
    return source[first:last]


if __name__ == '__main__':
    # The Node VM uses the same parser and order checks as the Python tests.
    print(json.dumps(_get_part_names(sys.stdin.buffer.read().decode('utf-8'), json.loads(sys.argv[1]))))
