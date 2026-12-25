"""Static, contrast, and rendered contracts for the PC-98 themes (#3490).

Every rule that guards the shipped PC-98 CSS and tokens is paired with a
negative case (Rule 21) so a validator bug cannot make the suite pass
vacuously. Every test names the behaviour it verifies (Rule 12):

1. Each PC-98 token block in index.html uses at most 16 distinct literal
   colours, all 12-bit (#RRGGBB with doubled hex digits per channel).
2. Every style selector in pc98-theme.css starts with an exact PC-98
   html[data-theme] scope (only @font-face and @media/@supports wrappers
   around scoped rules are exempt; @import and other at-rules are rejected),
   guaranteeing switching away leaves no style leftovers.
3. pc98-theme.css names no literal colours (hex, functional, or CSS named
   colours) outside pixel SVG data URIs and #000 mask values.
4. Every WCAG contrast pair from the design palette check passes against
   the real tokens parsed from index.html, navbar-theme.css and
   pc98-theme.css (including the Light title-bar rescope).
5. Every @font-face URL in pc98-theme.css resolves to a tracked entry in
   app/static/vendor/provenance.json.
6. Rendered Chromium checks prove button variants (rest, hover, active,
   disabled), .btn-link states, tooltip/popover and locale font stacks,
   trash-icon override, close-button filter, 16 px type scale, toast frames,
   voices header uniformity, palette checkboxes (16 px bare, 16 px review
   toggle, forced-colors restore), checked radio dot contrast, and polish
   chrome consistency match the design in both PC-98 themes.
"""
import html
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote

from PIL import ImageColor

from tests.test_dropdown_layers import find_browser


STATIC = Path(__file__).resolve().parent.parent / "static"
INDEX_PATH = STATIC / "index.html"
CASTING_CSS_PATH = STATIC / "css" / "casting.css"
ADVANCED_INTROS_CSS_PATH = STATIC / "css" / "advanced-intros.css"
NAVBAR_CSS_PATH = STATIC / "css" / "navbar-theme.css"
PC98_CSS_PATH = STATIC / "css" / "pc98-theme.css"
BOOTSTRAP_CSS_PATH = STATIC / "vendor" / "bootstrap-5.3.0" / "bootstrap.min.css"
PROVENANCE_PATH = STATIC / "vendor" / "provenance.json"

ALLOWED_SCOPES = (
    'html[data-theme^="pc98"]',
    'html[data-theme="pc98"]',
    'html[data-theme="pc98-dark"]',
)
_ALLOWED_WRAPPER_RE = re.compile(r"^@(?:media|supports)(?:\s|\()")
_FORCED_COLORS_MEDIA_RE = re.compile(
    r"^@media\s+(?:(?:screen|all)\s+and\s+)?\(\s*forced-colors\s*:\s*active\s*\)$",
    re.I,
)
_IMPORTANT_RE = re.compile(r"\s*!\s*important\s*$", re.I)
_PC98_SCOPE_PREFIX_RE = re.compile(
    r'^(html\[data-theme\^="pc98"\]|html\[data-theme="pc98"\]|html\[data-theme="pc98-dark"\])(?:\s+|$)'
)
_BARE_CHECKBOX_EXACT_SUBJECT_RE = re.compile(
    r'^input\[type=["\']checkbox["\']\]'
    r'(?::not\(\s*\.form-check-input\s*\)|:where\(\s*:not\(\s*\.form-check-input\s*\)\s*\))$'
)
_CONDITIONAL_MEDIA_OTHER_RE = re.compile(r"^@(?:media|container|layer)\b", re.I)
_SUPPORTS_RE = re.compile(r"^@supports\b", re.I)
CSS_NAMED_COLOURS = frozenset(name.lower() for name in ImageColor.colormap)
CSS_SYSTEM_COLOURS = frozenset({
    # CSS Color Module Level 4 system colours
    "accentcolor", "accentcolortext", "activetext", "buttonborder", "buttonface",
    "buttontext", "canvas", "canvastext", "field", "fieldtext", "graytext",
    "highlight", "highlighttext", "linktext", "mark", "marktext",
    "selecteditem", "selecteditemtext", "visitedtext",
    # Deprecated CSS2 system colours still parsed as colours by browsers
    "activeborder", "activecaption", "appworkspace", "background",
    "buttonhighlight", "buttonshadow", "captiontext", "inactiveborder",
    "inactivecaption", "inactivecaptiontext", "infobackground", "infotext",
    "menu", "menutext", "scrollbar", "threeddarkshadow", "threedface",
    "threedhighlight", "threedlightshadow", "threedshadow", "window",
    "windowframe", "windowtext",
})

_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_SVG_URI_RE = re.compile(r'url\(\s*["\']?data:image/svg\+xml[^)]*\)', re.I)
_HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")
_FUNC_COLOR_RE = re.compile(r"\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color-mix)\s*\(", re.I)
_QUOTED_STR_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_URL_CALL_RE = re.compile(r"url\([^)]*\)", re.I)
_BARE_IDENT_RE = re.compile(r"(?<![-\w])([a-zA-Z]+)(?![-\w(])")


def strip_comments(css_text):
    """Remove CSS block comments without disturbing strings."""
    return _COMMENT_RE.sub("", css_text)


def extract_theme_blocks(source, theme):
    """Return every exact `html[data-theme="<theme>"] { ... }` body from CSS/HTML."""
    pattern = re.compile(r'html\[data-theme="' + re.escape(theme) + r'"\]\s*\{([^}]*)\}')
    return [match.group(1) for match in pattern.finditer(strip_comments(source))]


def validate_token_block_palette(block_text):
    """Return errors if a PC-98 token block exceeds 16 colours or breaks 12-bit hex."""
    cleaned = strip_comments(block_text)
    errors = []
    if not cleaned.strip():
        return ["token block is empty"]
    for match in _FUNC_COLOR_RE.finditer(cleaned):
        errors.append(f"non-12-bit functional colour: {match.group(0)}")
    colours = set()
    for hexcode in _HEX_RE.findall(cleaned):
        lower = hexcode.lower()
        if len(lower) != 7 or not all(lower[i] == lower[i + 1] for i in (1, 3, 5)):
            errors.append(f"colour {hexcode} is not a 12-bit #RRGGBB hex value")
        colours.add(lower)
    if not colours:
        errors.append("token block declares no literal colours")
    if len(colours) > 16:
        errors.append(f"palette has {len(colours)} distinct colours (limit 16): {sorted(colours)}")
    return errors


def _split_top_level_commas(selector_text):
    """Split a CSS selector list on commas outside (), [], and quoted strings."""
    parts = []
    buf = []
    depth_paren = 0
    depth_bracket = 0
    quote = None
    i = 0
    while i < len(selector_text):
        ch = selector_text[i]
        if quote:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(selector_text):
                i += 1
                buf.append(selector_text[i])
            elif ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth_paren += 1
            buf.append(ch)
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
            buf.append(ch)
        elif ch == "[":
            depth_bracket += 1
            buf.append(ch)
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
            buf.append(ch)
        elif ch == "," and depth_paren == 0 and depth_bracket == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_comments_spaced(css_text):
    """Replace CSS block comments with a single space so split tokens cannot merge."""
    return _COMMENT_RE.sub(" ", css_text)


def _iter_css_items(cleaned):
    """Yield `(prelude, body)` for top-level blocks and `(stmt, None)` for `;` statements."""
    i = 0
    n = len(cleaned)
    while i < n:
        while i < n and cleaned[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        quote = None
        is_statement = False
        while i < n:
            ch = cleaned[i]
            if quote:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
            elif ch in ("'", '"'):
                quote = ch
            elif ch == "{":
                break
            elif ch == ";":
                is_statement = True
                break
            i += 1
        if is_statement:
            stmt = cleaned[start:i].strip()
            i += 1
            if stmt:
                yield stmt, None
            continue
        if i >= n:
            tail = cleaned[start:n].strip()
            if tail:
                yield tail, None
            break
        prelude = cleaned[start:i].strip()
        i += 1
        body_start = i
        depth = 1
        quote = None
        while i < n and depth > 0:
            ch = cleaned[i]
            if quote:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
            elif ch in ("'", '"'):
                quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        body = cleaned[body_start:i]
        i += 1
        yield prelude, body


def _parse_css_items(css_text):
    """Yield `(prelude, body)` for top-level blocks and `(stmt, None)` for `;` statements."""
    yield from _iter_css_items(strip_comments(css_text))


def _parse_css_blocks(css_text):
    """Yield `(prelude, body)` pairs for top-level `{...}` blocks in `css_text`."""
    for prelude, body in _parse_css_items(css_text):
        if body is not None:
            yield prelude, body


def validate_css_scoping(css_text):
    """Return errors for any selector or at-rule outside exact PC-98 rules."""
    errors = []
    scoped_rule_count = 0

    def walk(text):
        nonlocal scoped_rule_count
        for prelude, body in _parse_css_items(text):
            if body is None:
                if prelude.startswith("@"):
                    errors.append(f"disallowed at-rule: {prelude}")
                else:
                    errors.append(f"unexpected top-level statement: {prelude}")
                continue
            if prelude == "@font-face":
                continue
            if _ALLOWED_WRAPPER_RE.match(prelude):
                walk(body)
                continue
            if prelude.startswith("@"):
                errors.append(f"disallowed at-rule: {prelude}")
                continue
            selectors = _split_top_level_commas(prelude)
            if not selectors:
                errors.append("empty selector block")
                continue
            for selector in selectors:
                if not any(selector.startswith(prefix) for prefix in ALLOWED_SCOPES):
                    errors.append(f"unscoped selector: {selector}")
                else:
                    scoped_rule_count += 1

    walk(css_text)
    if scoped_rule_count == 0:
        errors.append("stylesheet contains no scoped rules")
    return errors


def validate_no_literal_colours(css_text):
    """Return errors for hex, functional, or CSS named colours outside SVG/masks."""
    cleaned = _SVG_URI_RE.sub("url(SVG)", strip_comments(css_text))
    errors = []
    for match in _FUNC_COLOR_RE.finditer(cleaned):
        errors.append(f"literal colour function outside SVG: {match.group(0)}")
    for line in cleaned.splitlines():
        for hexcode in _HEX_RE.findall(line):
            if hexcode.lower() == "#000" and any(kw in line for kw in ("mask", "gradient")):
                continue
            errors.append(f"literal hex colour outside SVG/mask: {hexcode} in {line.strip()!r}")

    def walk_named(text, in_forced_colors=False):
        for prelude, body in _parse_css_blocks(text):
            if prelude == "@font-face":
                continue
            if _ALLOWED_WRAPPER_RE.match(prelude):
                forced = in_forced_colors or bool(_FORCED_COLORS_MEDIA_RE.fullmatch(prelude.strip()))
                walk_named(body, in_forced_colors=forced)
                continue
            for chunk in body.split(";"):
                if ":" not in chunk:
                    continue
                prop, value = chunk.split(":", 1)
                scrubbed = _URL_CALL_RE.sub(" ", _QUOTED_STR_RE.sub(" ", value))
                for match in _BARE_IDENT_RE.finditer(scrubbed):
                    token = match.group(1).lower()
                    if token in CSS_NAMED_COLOURS:
                        errors.append(
                            f"literal named colour outside SVG: {match.group(1)} in "
                            f"{prop.strip()}: {value.strip()!r}"
                        )
                    elif token in CSS_SYSTEM_COLOURS and not in_forced_colors:
                        errors.append(
                            f"CSS system colour outside @media (forced-colors: active): "
                            f"{match.group(1)} in {prop.strip()}: {value.strip()!r}"
                        )

    walk_named(cleaned)
    return errors


def _split_top_level_subject(selector):
    """Return `(has_combinator, subject)` split at the last top-level combinator."""
    depth = 0
    quote = None
    last_comb = -1
    i = 0
    n = len(selector)
    while i < n:
        ch = selector[i]
        if quote:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch in ("(", "["):
            depth += 1
        elif ch in (")", "]") and depth > 0:
            depth -= 1
        elif depth == 0 and (ch.isspace() or ch in (">", "+", "~")):
            last_comb = i
        i += 1
    if last_comb < 0:
        return False, selector.strip()
    return True, selector[last_comb + 1 :].strip()


def _css_specificity(selector):
    """Compute CSS `(ids, classes_attrs_pseudos, types)` specificity."""
    ids = 0
    classes = 0
    types = 0
    i = 0
    n = len(selector)
    while i < n:
        ch = selector[i]
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if selector[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if selector[i] == quote:
                    i += 1
                    break
                i += 1
        elif ch == "[":
            classes += 1
            i += 1
            while i < n and selector[i] != "]":
                if selector[i] in ("'", '"'):
                    q = selector[i]
                    i += 1
                    while i < n:
                        if selector[i] == "\\" and i + 1 < n:
                            i += 2
                            continue
                        if selector[i] == q:
                            i += 1
                            break
                        i += 1
                else:
                    i += 1
            i += 1
        elif ch == ":":
            if i + 1 < n and selector[i + 1] == ":":
                types += 1
                i += 2
                while i < n and (selector[i].isalnum() or selector[i] in ("-", "_")):
                    i += 1
            else:
                i += 1
                name_start = i
                while i < n and (selector[i].isalnum() or selector[i] in ("-", "_")):
                    i += 1
                pseudo = selector[name_start:i].lower()
                if i < n and selector[i] == "(":
                    depth = 1
                    arg_start = i + 1
                    i += 1
                    while i < n and depth > 0:
                        if selector[i] == "(":
                            depth += 1
                        elif selector[i] == ")":
                            depth -= 1
                        i += 1
                    arg = selector[arg_start : i - 1]
                    if pseudo == "where":
                        continue
                    if pseudo in ("is", "not", "has"):
                        best = (0, 0, 0)
                        for part in _split_top_level_commas(arg):
                            cand = _css_specificity(part.strip())
                            if cand > best:
                                best = cand
                        ids += best[0]
                        classes += best[1]
                        types += best[2]
                    else:
                        classes += 1
                else:
                    classes += 1
        elif ch == "#":
            ids += 1
            i += 1
            while i < n and (selector[i].isalnum() or selector[i] in ("-", "_")):
                i += 1
        elif ch == ".":
            classes += 1
            i += 1
            while i < n and (selector[i].isalnum() or selector[i] in ("-", "_")):
                i += 1
        elif ch.isalpha() or ch == "_":
            types += 1
            while i < n and (selector[i].isalnum() or selector[i] in ("-", "_")):
                i += 1
        else:
            i += 1
    return (ids, classes, types)


def _strip_functional_not(compound):
    """Remove `:not(...)` and `:where(...)` segments when checking base subject tags/classes."""
    out = []
    i = 0
    n = len(compound)
    while i < n:
        if compound[i] == ":":
            j = i + 1
            while j < n and (compound[j].isalnum() or compound[j] in ("-", "_")):
                j += 1
            pseudo = compound[i + 1 : j].lower()
            if pseudo in ("not", "where") and j < n and compound[j] == "(":
                depth = 1
                j += 1
                while j < n and depth > 0:
                    if compound[j] == "(":
                        depth += 1
                    elif compound[j] == ")":
                        depth -= 1
                    j += 1
                i = j
                continue
        out.append(compound[i])
        i += 1
    return "".join(out)


def _classify_bare_checkbox_selector(selector):
    """Return `(themes, is_exact)` for a selector that can match bare checkboxes, else `None`."""
    sel = " ".join(selector.strip().split())
    if not sel:
        return None
    m = _PC98_SCOPE_PREFIX_RE.match(sel)
    if m:
        scope = m.group(1)
        if scope == 'html[data-theme="pc98"]':
            themes = ("pc98",)
        elif scope == 'html[data-theme="pc98-dark"]':
            themes = ("pc98-dark",)
        else:
            themes = ("pc98", "pc98-dark")
        rest = sel[m.end() :].strip()
    else:
        themes = ("pc98", "pc98-dark")
        rest = sel
    if not rest:
        return None
    has_comb, subject = _split_top_level_subject(rest)
    if not subject:
        return None
    # Exact restore: no extra ancestor/combinator, exact scope + input[type="checkbox"]:not(...)
    if m and not has_comb and _BARE_CHECKBOX_EXACT_SUBJECT_RE.fullmatch(rest):
        return (themes, scope == 'html[data-theme^="pc98"]')
    stripped = _strip_functional_not(subject)
    # Require the subject itself to be an input (or wildcard) that can match type="checkbox"
    # and does not require `.form-check-input`.
    if re.search(r"\.form-check-input\b", stripped):
        return None
    type_match = re.search(r'\[type\s*=\s*["\']?([a-zA-Z-]+)["\']?\]', stripped, re.I)
    if type_match and type_match.group(1).lower() != "checkbox":
        return None
    lead_tag = re.match(r"^([a-zA-Z]+|\*)", stripped)
    if lead_tag:
        tag = lead_tag.group(1).lower()
        if tag not in ("input", "*"):
            return None
    elif not type_match:
        if stripped:
            fn_match = re.match(r"^:(is|where)\(", stripped, re.I)
            if fn_match:
                depth = 1
                j = fn_match.end()
                while j < len(stripped) and depth > 0:
                    if stripped[j] == "(":
                        depth += 1
                    elif stripped[j] == ")":
                        depth -= 1
                    j += 1
                inner = stripped[fn_match.end() : j - 1] if depth == 0 else ""
                if not any(_classify_bare_checkbox_selector(arg) is not None for arg in _split_top_level_commas(inner)):
                    return None
            elif not (stripped.startswith(":") and "." not in stripped and "#" not in stripped):
                return None
    if re.search(r':not\(\s*\[type=["\']checkbox["\']\]\s*\)', subject, re.I):
        return None
    return (themes, False)


def _expand_nested_selectors(parents, child_prelude):
    """Expand CSS nesting selectors like `&:disabled` against parent selector list."""
    expanded = []
    for child in _split_top_level_commas(child_prelude):
        child = child.strip()
        if not child:
            continue
        if "&" in child:
            for parent in parents:
                expanded.append(child.replace("&", parent))
        else:
            for parent in parents:
                expanded.append(f"{parent} {child}")
    return expanded


def validate_forced_colors_checkbox_restore(css_text):
    """Return errors if @media (forced-colors: active) does not unconditionally restore bare checkboxes."""
    cleaned = _strip_comments_spaced(css_text)
    restores = {
        theme: {"appearance": [], "-webkit-appearance": []}
        for theme in ("pc98", "pc98-dark")
    }
    overrides = {
        theme: {"appearance": [], "-webkit-appearance": []}
        for theme in ("pc98", "pc98-dark")
    }
    seq = 0

    def record_decl(selectors, stmt, in_forced_colors, in_supports):
        nonlocal seq
        if ":" not in stmt:
            return
        prop, val = stmt.split(":", 1)
        prop_l = prop.strip().lower()
        is_all = prop_l == "all"
        if is_all:
            target_props = ("appearance", "-webkit-appearance")
        elif prop_l in ("appearance", "-webkit-appearance"):
            target_props = (prop_l,)
        else:
            return
        raw_val = val.strip()
        is_imp = bool(_IMPORTANT_RE.search(raw_val))
        val_l = _IMPORTANT_RE.sub("", raw_val).strip().lower()
        seq += 1
        cur_order = seq
        for sel in selectors:
            classified = _classify_bare_checkbox_selector(sel)
            if classified is None:
                continue
            themes, is_exact = classified
            spec = _css_specificity(sel)
            for theme in themes:
                for target_prop in target_props:
                    if not is_all and val_l == "auto":
                        if is_exact and in_forced_colors and not in_supports:
                            restores[theme][target_prop].append((is_imp, spec, cur_order))
                    else:
                        overrides[theme][target_prop].append(
                            (is_imp, spec, cur_order, is_exact, in_forced_colors)
                        )

    def walk(text, in_forced_colors=False, in_supports=False, parent_selectors=None):
        for prelude, body in _iter_css_items(text):
            if body is None:
                if parent_selectors:
                    record_decl(parent_selectors, prelude, in_forced_colors, in_supports)
                continue
            if prelude.startswith("@"):
                if _FORCED_COLORS_MEDIA_RE.fullmatch(prelude.strip()):
                    walk(body, in_forced_colors=True, in_supports=in_supports, parent_selectors=parent_selectors)
                elif _SUPPORTS_RE.match(prelude.strip()):
                    walk(body, in_forced_colors=in_forced_colors, in_supports=True, parent_selectors=parent_selectors)
                elif _CONDITIONAL_MEDIA_OTHER_RE.match(prelude.strip()):
                    # Conditional blocks other than exact forced-colors: active cannot satisfy
                    # the restore, but overrides inside them can still break it.
                    walk(body, in_forced_colors=False, in_supports=True, parent_selectors=parent_selectors)
                else:
                    walk(body, in_forced_colors=in_forced_colors, in_supports=True, parent_selectors=parent_selectors)
            else:
                if parent_selectors:
                    selectors = _expand_nested_selectors(parent_selectors, prelude)
                else:
                    selectors = [sel.strip() for sel in _split_top_level_commas(prelude) if sel.strip()]
                walk(body, in_forced_colors=in_forced_colors, in_supports=in_supports, parent_selectors=selectors)

    walk(cleaned)
    errors = []
    for theme in ("pc98", "pc98-dark"):
        for prop_l in ("appearance", "-webkit-appearance"):
            prop_restores = restores[theme][prop_l]
            if not prop_restores:
                errors.append(
                    f"@media (forced-colors: active) must keep final {prop_l}: auto on bare checkboxes "
                    f"for {theme} (got unset)"
                )
                continue
            best_restore = max(prop_restores)
            r_imp, r_spec, r_order = best_restore
            for ov_imp, ov_spec, ov_order, ov_exact, ov_in_fc in overrides[theme][prop_l]:
                if ov_exact:
                    if (ov_imp, ov_spec, ov_order) > best_restore:
                        errors.append(
                            f"{theme} {prop_l}: auto restore is overridden by a later or higher-priority rule"
                        )
                else:
                    if r_imp and not ov_imp:
                        continue
                    if ov_imp and not r_imp:
                        errors.append(
                            f"{theme} {prop_l}: auto restore is overridden by an !important non-auto rule"
                        )
                    elif ov_in_fc or ov_order > r_order or ov_spec >= r_spec:
                        errors.append(
                            f"{theme} {prop_l}: auto restore can be overridden by a nested, variant, "
                            f"post-@media, or higher-specificity non-auto rule"
                        )
    return errors


def validate_font_provenance(css_text, provenance_assets):
    """Return errors if any @font-face URL is missing from provenance.json."""
    errors = []
    recorded = {row["file"]: row for row in provenance_assets}
    font_urls = []
    for prelude, body in _parse_css_blocks(css_text):
        if prelude.startswith("@font-face"):
            font_urls.extend(re.findall(r'url\(\s*["\']?([^)"\']+)["\']?\s*\)', body))
    if not font_urls:
        return ["no @font-face URLs found"]
    prefix = "/static/vendor/"
    for url in font_urls:
        if not url.startswith(prefix):
            errors.append(f"@font-face URL is not under {prefix}: {url}")
            continue
        rel = url[len(prefix):]
        if rel not in recorded:
            errors.append(f"@font-face URL missing from provenance.json: {rel}")
    return errors


def _luminance(hex_color):
    channels = [int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast_ratio(first, second):
    bright, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (bright + 0.05) / (dark + 0.05)


def _parse_declarations(block_text):
    decls = {}
    for chunk in strip_comments(block_text).split(";"):
        if ":" not in chunk:
            continue
        prop, value = chunk.split(":", 1)
        prop = prop.strip()
        if prop.startswith("--"):
            decls[prop] = value.strip()
    return decls


def _resolve_tokens(raw_tokens):
    resolved = {}

    def resolve_one(name, seen=()):
        if name in resolved:
            return resolved[name]
        if name in seen:
            raise ValueError(f"cyclic token reference: {name}")
        val = raw_tokens[name]
        match = re.fullmatch(r"var\((--[\w-]+)\)", val)
        if match and match.group(1) in raw_tokens:
            val = resolve_one(match.group(1), seen + (name,))
        resolved[name] = val.lower() if val.startswith("#") else val
        return resolved[name]

    for key in raw_tokens:
        resolve_one(key)
    return resolved


def parse_theme_tokens(index_text, navbar_text, theme):
    """Collect and resolve all custom properties for `theme` from index.html + navbar-theme.css."""
    raw = {}
    root_match = re.search(r":root\s*\{([^}]*)\}", strip_comments(index_text))
    if root_match:
        raw.update(_parse_declarations(root_match.group(1)))
    nav_root = re.search(r":root\s*\{([^}]*)\}", strip_comments(navbar_text))
    if nav_root:
        raw.update(_parse_declarations(nav_root.group(1)))
    for block in extract_theme_blocks(index_text, theme):
        raw.update(_parse_declarations(block))
    for block in extract_theme_blocks(navbar_text, theme):
        raw.update(_parse_declarations(block))
    return _resolve_tokens(raw)


def parse_light_title_rescope(pc98_css_text, base_tokens):
    """Parse Light's title-bar rescoped tokens directly from pc98-theme.css."""
    raw = dict(base_tokens)
    for prelude, body in _parse_css_blocks(pc98_css_text):
        if prelude.startswith('html[data-theme="pc98"]') and ".card-header" in prelude and ":is(.btn" not in prelude:
            raw.update(_parse_declarations(body))
    return _resolve_tokens(raw)


def validate_pc98_contrast(index_text, navbar_text, pc98_css_text):
    """Run every WCAG pair from the design palette check against parsed tokens."""
    failures = []
    surfaces = ("--bg-page", "--bg-card", "--bg-card-header", "--bg-input", "--bg-modal")

    for theme in ("pc98", "pc98-dark"):
        tokens = parse_theme_tokens(index_text, navbar_text, theme)
        checks = []

        # 1. Exact pairs checked by test_ui_contract.
        for fg in ("--text-primary", "--text-muted", "--text-heading", "--accent-strong", "--border-input"):
            for bg in surfaces:
                checks.append((fg, bg, 3.0 if fg == "--border-input" else 4.5, "contract"))
        for fg, bg in (("--step-color", "--step-bg"), ("--log-color", "--log-bg"), ("--progress-text", "--progress-bg")):
            checks.append((fg, bg, 4.5, "contract"))

        # 2. Chrome, semantic, tint, row, navbar, and focus pairs from palette.py.
        chrome_pairs = (
            ("--pc98-btn-ink", "--pc98-face", 4.5, "button text"),
            ("--pc98-btn-ink-hover", "--pc98-face-hover", 4.5, "button hover text"),
            ("--pc98-field-ink", "--pc98-field", 4.5, "field text"),
            ("--pc98-field-muted", "--pc98-field", 4.5, "placeholder"),
            ("--pc98-sel-ink", "--pc98-sel-bg", 4.5, "selected / active / primary button"),
            ("--accent-ink", "--accent-fill", 4.5, "accent-ink on accent-fill"),
            ("--pc98-bar-ink", "--pc98-bar-bg", 4.5, "menu bar text"),
            ("--pc98-bar-muted", "--pc98-bar-bg", 4.5, "menu bar muted"),
            ("--pc98-bar-ink", "--pc98-bar-hover", 4.5, "menu bar hover"),
            ("--pc98-title-ink", "--pc98-title-bg", 4.5, "title bar text"),
            ("--pc98-title-heading", "--pc98-title-bg", 4.5, "title bar heading"),
            ("--pc98-title-bg", "--pc98-bar-bg", 3.0, "active nav tab box vs menu bar"),
            ("--pc98-title-muted", "--pc98-title-bg", 4.5, "title bar muted"),
            ("--pc98-title-accent", "--pc98-title-bg", 4.5, "title bar link"),
            ("--tp-ink-text", "--tp-ink", 4.5, "progress fill label"),
            ("--text-heading", "--pc98-field", 4.5, "indeterminate progress plate"),
            ("--pc98-warning-fill-ink", "--pc98-warning-fill", 4.5, "btn-warning / tooltip"),
            ("--pc98-info-fill-ink", "--pc98-info-fill", 4.5, "bg-info badge / toast"),
            ("--nav-control", "--pc98-face", 4.5, "theme button ink on face"),
            ("--nav-link", "--pc98-bar-bg", 4.5, "navbar link on bar"),
            ("--pc98-bar-focus", "--pc98-bar-bg", 3.0, "focus ring on menu bar"),
            ("--pc98-bar-focus", "--pc98-bar-hover", 3.0, "focus ring on hovered menu item"),
            ("--pc98-bar-accent", "--pc98-bar-bg", 4.5, "menu bar accent"),
            ("--text-primary", "--accent-soft", 4.5, "soft tint text"),
            ("--accent-strong", "--accent-soft", 4.5, "link on soft tint"),
            ("--pc98-fill-ink", "--success", 4.5, "btn-success / badge"),
            ("--pc98-fill-ink", "--danger", 4.5, "btn-danger / badge"),
            ("--pc98-fill-ink", "--text-muted", 4.5, "bg-secondary badge"),
            ("--text-primary", "--pc98-tint-danger", 4.5, "danger row / alert"),
            ("--text-primary", "--pc98-tint-success", 4.5, "success row / alert"),
            ("--text-primary", "--pc98-tint-warning", 4.5, "warning row / alert"),
            ("--text-primary", "--pc98-tint-info", 4.5, "info row / alert"),
            ("--danger", "--pc98-tint-danger", 4.5, "text-danger on alert-danger"),
            ("--success", "--pc98-tint-success", 4.5, "text-success on alert-success"),
            ("--warning", "--pc98-tint-warning", 4.5, "text-warning on alert-warning"),
            ("--accent-strong", "--pc98-tint-danger", 4.5, "link on danger tint"),
            ("--accent-strong", "--pc98-tint-success", 4.5, "link on success tint"),
            ("--accent-strong", "--pc98-tint-warning", 4.5, "link on warning tint"),
            ("--text-muted", "--pc98-tint-danger", 4.5, "muted on danger row"),
            ("--text-muted", "--pc98-tint-success", 4.5, "muted on success row"),
            ("--text-muted", "--pc98-tint-warning", 4.5, "muted on warning row"),
            ("--text-muted", "--pc98-tint-info", 4.5, "muted on info row"),
            ("--text-primary", "--pc98-row-striped", 4.5, "striped row"),
            ("--text-muted", "--pc98-row-striped", 4.5, "muted on striped row"),
            ("--accent-strong", "--pc98-row-striped", 4.5, "link on striped row"),
            ("--text-primary", "--pc98-row-active", 4.5, "active row"),
            ("--accent-strong", "--pc98-row-active", 4.5, "link on active row"),
            ("--pc98-field-muted", "--pc98-field", 4.5, "status field icons"),
            ("--danger", "--pc98-field", 4.5, "status field danger"),
            ("--warning", "--pc98-field", 4.5, "status field warning"),
            ("--pc98-focus", "--pc98-field", 3.0, "focus on field"),
        )
        checks.extend(chrome_pairs)
        for surface in surfaces + ("--pc98-face",):
            checks.append(("--pc98-focus", surface, 3.0, "focus ring"))
            if surface != "--pc98-face":
                checks.append(("--border-input", surface, 3.0, "field edge"))
        for fg in ("--success", "--warning", "--danger", "--secondary-accent"):
            for bg in ("--bg-card", "--bg-card-header", "--bg-page", "--pc98-face"):
                checks.append((fg, bg, 4.5, "semantic text / outline button"))

        for fg_name, bg_name, minimum, why in checks:
            if fg_name not in tokens or bg_name not in tokens:
                failures.append(f"{theme}: missing token {fg_name} or {bg_name} ({why})")
                continue
            fg_val, bg_val = tokens[fg_name], tokens[bg_name]
            if not (fg_val.startswith("#") and len(fg_val) == 7 and bg_val.startswith("#") and len(bg_val) == 7):
                failures.append(f"{theme}: unresolved token {fg_name}={fg_val} / {bg_name}={bg_val}")
                continue
            r = contrast_ratio(fg_val, bg_val)
            if r < minimum:
                failures.append(f"{theme}: {fg_name}({fg_val}) on {bg_name}({bg_val}) = {r:.2f} < {minimum} [{why}]")

        # Progress stripe contrast check.
        pb = tokens.get("--progress-bg", "")
        pt = tokens.get("--progress-text", "")
        if len(pb) == 7 and len(pt) == 7:
            stripe = "#" + "".join(f"{round(int(pb[i:i + 2], 16) * 0.85 + 255 * 0.15):02x}" for i in (1, 3, 5))
            r = contrast_ratio(pt, stripe)
            if r < 4.5:
                failures.append(f"{theme}: --progress-text({pt}) on stripe({stripe}) = {r:.2f} < 4.5")
        else:
            failures.append(f"{theme}: missing --progress-bg or --progress-text")

        # 3. Light title-bar rescope, parsed directly from pc98-theme.css.
        if theme == "pc98":
            rescoped = parse_light_title_rescope(pc98_css_text, tokens)
            title_bg = rescoped["--pc98-title-bg"]
            for tok, minimum in (
                ("--text-primary", 4.5),
                ("--text-heading", 4.5),
                ("--text-muted", 4.5),
                ("--accent", 4.5),
                ("--accent-strong", 4.5),
                ("--focus-ring", 3.0),
                ("--pc98-focus", 3.0),
                ("--border-input", 3.0),
                ("--success", 4.5),
                ("--warning", 4.5),
                ("--danger", 4.5),
            ):
                val = rescoped[tok]
                r = contrast_ratio(val, title_bg)
                if r < minimum:
                    failures.append(f"pc98 title-bar rescope: {tok}({val}) on {title_bg} = {r:.2f} < {minimum}")

    return failures


class Pc98ThemeCssTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index_text = INDEX_PATH.read_text(encoding="utf-8")
        cls.navbar_text = NAVBAR_CSS_PATH.read_text(encoding="utf-8")
        cls.pc98_css = PC98_CSS_PATH.read_text(encoding="utf-8")
        cls.provenance = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))["assets"]

    def test_token_blocks_stay_within_16_12bit_colours(self):
        """Each PC-98 token block defines at most 16 distinct 12-bit colours."""
        for theme in ("pc98", "pc98-dark"):
            blocks = extract_theme_blocks(self.index_text, theme)
            self.assertTrue(blocks, f"index.html is missing a token block for {theme}")
            combined = "\n".join(blocks)
            with self.subTest(theme=theme):
                self.assertEqual([], validate_token_block_palette(combined))

    def test_palette_validator_rejects_17th_colour_and_non_12bit_hex(self):
        """Rule 21 negative cases: a 17th colour or non-12-bit #123456 fails."""
        light_block = "\n".join(extract_theme_blocks(self.index_text, "pc98"))
        with_17th = light_block + "\n--pc98-extra: #112233;"
        self.assertTrue(any("limit 16" in err for err in validate_token_block_palette(with_17th)))
        with_non_12bit = light_block.replace("#0000cc", "#123456", 1)
        self.assertTrue(any("not a 12-bit" in err for err in validate_token_block_palette(with_non_12bit)))
        self.assertTrue(validate_token_block_palette("/* empty */"))

    def test_all_pc98_selectors_are_strictly_scoped(self):
        """Every selector in pc98-theme.css is scoped so switching themes leaves no leftovers."""
        self.assertEqual([], validate_css_scoping(self.pc98_css))

    def test_scope_validator_rejects_unscoped_rules(self):
        """Rule 21 negative cases: unscoped selectors and disallowed at-rules (incl. @import) fail."""
        self.assertTrue(validate_css_scoping(".btn { padding: 0; }"))
        self.assertTrue(validate_css_scoping('html[data-theme^="pc98"] .a, .btn { padding: 0; }'))
        self.assertTrue(validate_css_scoping("@media (min-width: 992px) { .navbar { margin: 0; } }"))
        self.assertTrue(validate_css_scoping("@keyframes leak { from { opacity: 0; } to { opacity: 1; } }"))
        self.assertTrue(
            any("@import" in err for err in validate_css_scoping('@import url("/static/css/casting.css");\nhtml[data-theme^="pc98"] .a { color: inherit; }'))
        )
        self.assertTrue(
            any("@charset" in err for err in validate_css_scoping('@charset "utf-8";\nhtml[data-theme^="pc98"] .a { color: inherit; }'))
        )
        self.assertTrue(
            any("@layer" in err for err in validate_css_scoping('@layer base { html[data-theme^="pc98"] .a { color: inherit; } }'))
        )

    def test_pc98_stylesheet_has_no_literal_colours_outside_svg_or_masks(self):
        """pc98-theme.css reads tokens only; no literal hex, rgb(), or named colour leaks."""
        self.assertEqual([], validate_no_literal_colours(self.pc98_css))

    def test_literal_colour_validator_rejects_hardcoded_colours(self):
        """Rule 21 negative cases: hex, rgb(), named colours, and system colours outside forced-colors fail."""
        self.assertTrue(validate_no_literal_colours('html[data-theme^="pc98"] .btn { color: #ff0000; }'))
        self.assertTrue(validate_no_literal_colours('html[data-theme^="pc98"] .btn { background: rgba(0, 0, 0, 0.5); }'))
        self.assertTrue(
            any("red" in err for err in validate_no_literal_colours('html[data-theme^="pc98"] .casting-tag-purple { color: red; }'))
        )
        self.assertTrue(
            any("navy" in err for err in validate_no_literal_colours('html[data-theme^="pc98"] .btn { border: 1px solid navy; }'))
        )
        self.assertTrue(
            any("black" in err for err in validate_no_literal_colours('html[data-theme^="pc98"] .x { background: linear-gradient(black, white); }'))
        )
        for sample, keyword in (
            ('html[data-theme^="pc98"] .x { color: CanvasText; }', "CanvasText"),
            ('html[data-theme^="pc98"] .x { background: Canvas; }', "Canvas"),
            ('html[data-theme^="pc98"] .x { color: LinkText; }', "LinkText"),
            ('html[data-theme^="pc98"] .x { background-color: ButtonFace; }', "ButtonFace"),
            ('html[data-theme^="pc98"] .x { outline-color: Highlight; }', "Highlight"),
            ('@media (prefers-contrast: more) { html[data-theme^="pc98"] .x { color: CanvasText; } }', "CanvasText"),
            ('@media (forced-colors: none) { html[data-theme^="pc98"] .x { outline-color: Highlight; } }', "Highlight"),
        ):
            with self.subTest(system_colour=keyword, sample=sample):
                errs = validate_no_literal_colours(sample)
                self.assertTrue(any(keyword in err for err in errs), errs)
        self.assertTrue(
            any(
                "red" in err
                for err in validate_no_literal_colours(
                    '@media (forced-colors: active) { html[data-theme^="pc98"] .x { color: red; } }'
                )
            )
        )
        self.assertEqual(
            [],
            validate_no_literal_colours(
                'html[data-theme^="pc98"] .x { background: transparent; color: currentColor; '
                'border-color: inherit; '
                'background-image: url("data:image/svg+xml,%3Cpath fill=\'%23fff\'/%3E"); }\n'
                '@media (forced-colors: active) { html[data-theme^="pc98"] .x { outline-color: Highlight; color: CanvasText; } }'
            ),
        )

    def test_all_pc98_contrast_pairs_pass_on_parsed_tokens(self):
        """All 244+ palette, chrome, semantic, and Light title-bar rescope pairs pass WCAG AA."""
        self.assertEqual([], validate_pc98_contrast(self.index_text, self.navbar_text, self.pc98_css))

    def test_contrast_validator_rejects_low_contrast_mutations(self):
        """Rule 21 negative cases: Light --warning: #887700 and low-contrast title-bar accent fail."""
        bad_warning = self.index_text.replace("--warning:               #664400;", "--warning:               #887700;", 1)
        self.assertNotEqual(bad_warning, self.index_text)
        errors = validate_pc98_contrast(bad_warning, self.navbar_text, self.pc98_css)
        self.assertTrue(any("--warning(#887700)" in err for err in errors), errors)

        bad_title_accent = self.index_text.replace(
            "--pc98-title-accent:     #ffcc00;",
            "--pc98-title-accent:     #0000cc;",
            1,
        )
        self.assertNotEqual(bad_title_accent, self.index_text)
        title_errors = validate_pc98_contrast(bad_title_accent, self.navbar_text, self.pc98_css)
        self.assertTrue(any("title-bar rescope" in err for err in title_errors), title_errors)

    def test_every_font_face_url_is_recorded_in_provenance(self):
        """Every @font-face URL in pc98-theme.css maps to a vendored provenance.json row."""
        self.assertEqual([], validate_font_provenance(self.pc98_css, self.provenance))

    def test_font_provenance_validator_rejects_untracked_or_remote_fonts(self):
        """Rule 21 negative cases: untracked vendor path or remote font URL fails."""
        rogue = '@font-face { font-family: "X"; src: url("/static/vendor/unknown/x.woff2") format("woff2"); }'
        self.assertTrue(validate_font_provenance(rogue, self.provenance))
        remote = '@font-face { font-family: "X"; src: url("https://example.com/x.woff2") format("woff2"); }'
        self.assertTrue(validate_font_provenance(remote, self.provenance))

    def test_font_stacks_and_bootstrap_sans_serif_are_declared(self):
        """Root sets --bs-font-sans-serif, body sets var(--pc98-font), and zh puts Han before Dot."""
        root_decls = {}
        zh_decls = {}
        body_has_font = False
        for prelude, body in _parse_css_blocks(self.pc98_css):
            if prelude == 'html[data-theme^="pc98"]':
                root_decls.update(_parse_declarations(body))
            elif prelude == 'html[data-theme^="pc98"]:lang(zh)':
                zh_decls.update(_parse_declarations(body))
            elif 'html[data-theme^="pc98"] body' in _split_top_level_commas(prelude):
                if re.search(r"font-family\s*:\s*var\(--pc98-font\)\s*;", body):
                    body_has_font = True
        self.assertEqual("var(--pc98-font)", root_decls.get("--bs-font-sans-serif"))
        self.assertEqual("var(--pc98-font)", root_decls.get("--bs-body-font-family"))
        self.assertEqual("var(--pc98-font)", root_decls.get("--bs-font-monospace"))
        self.assertTrue(body_has_font, "body rule must declare font-family: var(--pc98-font)")
        zh_font = zh_decls.get("--pc98-font", "")
        self.assertIn('"PC98 Dot Latin"', zh_font)
        self.assertIn('"PC98 Han"', zh_font)
        self.assertIn('"PC98 Dot"', zh_font)
        self.assertLess(zh_font.index('"PC98 Dot Latin"'), zh_font.index('"PC98 Han"'))
        self.assertLess(zh_font.index('"PC98 Han"'), zh_font.index('"PC98 Dot"'))

    def test_chrome_guard_declarations_match_design(self):
        """Static checks pin 16 px text scale, trash-icon override, and uninverted .btn-close."""
        trash_override = False
        close_filter = None
        has_16px_rule = False
        for prelude, body in _parse_css_blocks(self.pc98_css):
            if prelude == 'html[data-theme^="pc98"] .chunk-action-btn .fa-trash':
                trash_override = bool(re.search(r"color\s*:\s*var\(--danger\)\s*!important\s*;", body))
            elif prelude == 'html[data-theme^="pc98"] .btn-close':
                match = re.search(r"filter\s*:\s*([^;]+);", body)
                close_filter = match.group(1).strip() if match else None
            elif prelude.startswith('html[data-theme^="pc98"] body :where(:not('):
                has_16px_rule = bool(re.search(r"font-size\s*:\s*16px\s*!important\s*;", body))
        self.assertTrue(trash_override, ".chunk-action-btn .fa-trash must override inline colour with var(--danger) !important")
        self.assertEqual("none", close_filter, ".btn-close must keep filter: none (never invert the bevelled face)")
        self.assertTrue(has_16px_rule, "universal PC-98 text rule must enforce font-size: 16px !important")

    def test_forced_colors_restores_native_bare_checkbox(self):
        """@media (forced-colors: active) restores native checkbox rendering (with negative cases)."""
        self.assertEqual([], validate_forced_colors_checkbox_restore(self.pc98_css))
        mutated = self.pc98_css.replace(
            '    html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) {\n        appearance: auto;',
            '    html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) {\n        appearance: none;',
            1,
        )
        self.assertNotEqual(mutated, self.pc98_css)
        self.assertTrue(validate_forced_colors_checkbox_restore(mutated))
        negative_cases = (
            (
                "outside-forced-colors",
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; }',
            ),
            (
                "disabled-only-selector",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input):disabled '
                '{ appearance: auto; -webkit-appearance: auto; } }',
            ),
            (
                "checked-only-selector",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input):checked '
                '{ appearance: auto; -webkit-appearance: auto; } }',
            ),
            (
                "later-decl-resets-appearance-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; appearance: none; } }',
            ),
            (
                "later-decl-resets-webkit-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; -webkit-appearance: none; } }',
            ),
            (
                "later-rule-resets-appearance-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: none; } }',
            ),
            (
                "later-rule-resets-webkit-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ -webkit-appearance: none; } }',
            ),
            (
                "state-override-resets-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input):disabled '
                '{ appearance: none; } }',
            ),
            (
                "later-unscoped-media-override",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } } '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: none; -webkit-appearance: none; }',
            ),
            (
                "nested-supports-resets-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } '
                '@supports (appearance: none) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: none; } } }',
            ),
            (
                "outer-supports-wrapping-restore",
                '@supports (not-a-real-prop: 1) { '
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } } }',
            ),
            (
                "variant-exact-pc98-resets-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } '
                'html[data-theme="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: none; } }',
            ),
            (
                "css-nesting-disabled-resets-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; &:disabled { appearance: none; } } }',
            ),
            (
                "higher-specificity-disabled-before-auto",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input):disabled '
                '{ appearance: none; } '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } }',
            ),
            (
                "ancestor-higher-specificity-resets-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } '
                'html[data-theme^="pc98"] .card input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: none; } }',
            ),
            (
                "broader-checkbox-resets-to-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } '
                'html[data-theme^="pc98"] input[type="checkbox"] '
                '{ appearance: none; } }',
            ),
            (
                "important-none-before-normal-auto",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: none !important; appearance: auto; -webkit-appearance: auto; } }',
            ),
            (
                "comment-split-property-name",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appea/*x*/rance: auto; -webkit-appearance: auto; } }',
            ),
            (
                "comment-inside-important-resets-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto !important; -webkit-appearance: auto; appearance: none !/*c*/important; } }',
            ),
            (
                "where-not-beaten-by-earlier-not-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: none; } '
                'html[data-theme^="pc98"] input[type="checkbox"]:where(:not(.form-check-input)) '
                '{ appearance: auto; -webkit-appearance: auto; } }',
            ),
            (
                "descendant-combinator-after-checkbox",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) + label '
                '{ appearance: auto; -webkit-appearance: auto; } }',
            ),
            (
                "post-media-variant-override",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } } '
                'html[data-theme="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: none; }',
            ),
            (
                "pre-media-higher-specificity-override",
                'html[data-theme^="pc98"] #app-main input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: none; } '
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } }',
            ),
            (
                "post-media-is-input-override",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } } '
                'html[data-theme^="pc98"] :is(input) { appearance: none; }',
            ),
            (
                "post-media-bare-not-form-check-override",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } } '
                'html[data-theme^="pc98"] :not(.form-check-input) { appearance: none; }',
            ),
            (
                "post-media-pseudo-checked-only-override",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } } '
                'html[data-theme^="pc98"] :checked { appearance: none; }',
            ),
            (
                "all-unset-after-auto",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; all: unset; } }',
            ),
        )
        for label, sample in negative_cases:
            with self.subTest(case=label):
                self.assertTrue(validate_forced_colors_checkbox_restore(sample), label)
        positive_cases = (
            (
                "important-auto-beats-normal-none",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto !important; -webkit-appearance: auto !important; appearance: none; } }',
            ),
            (
                "earlier-lower-spec-outside-media-then-restore",
                'html[data-theme^="pc98"] input[type="checkbox"]:where(:not(.form-check-input)) '
                '{ appearance: none; -webkit-appearance: none; } '
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } }',
            ),
            (
                "post-media-is-select-ignored",
                '@media (forced-colors: active) { '
                'html[data-theme^="pc98"] input[type="checkbox"]:not(.form-check-input) '
                '{ appearance: auto; -webkit-appearance: auto; } } '
                'html[data-theme^="pc98"] :is(select, textarea) { appearance: none; }',
            ),
        )
        for label, sample in positive_cases:
            with self.subTest(case=label):
                self.assertEqual([], validate_forced_colors_checkbox_restore(sample), label)


def _hex_to_rgb(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgb({r}, {g}, {b})"


def _extract_svg_fill_hex(bg_value):
    """Extract and normalize the fill #RRGGBB colour from an SVG data URI."""
    decoded = unquote(bg_value or "")
    match = re.search(r"fill=['\"](#[0-9a-fA-F]{3,6})['\"]", decoded)
    if not match:
        return None
    raw = match.group(1).lower()
    if len(raw) == 4:
        return "#" + "".join(ch * 2 for ch in raw[1:])
    if len(raw) == 7:
        return raw
    return None


def render_pc98_chrome_cases():
    """Render shipped index.html + Bootstrap + PC-98 CSS in headless Chromium."""
    source = INDEX_PATH.read_text(encoding="utf-8")
    source = re.sub(r"<script\b[^>]*>.*?</script>", "", source, flags=re.S | re.I)
    source = re.sub(r"<link\b[^>]*>", "", source, flags=re.I)
    bootstrap = BOOTSTRAP_CSS_PATH.read_text(encoding="utf-8")
    casting = CASTING_CSS_PATH.read_text(encoding="utf-8")
    advanced_intros = ADVANCED_INTROS_CSS_PATH.read_text(encoding="utf-8")
    navbar = NAVBAR_CSS_PATH.read_text(encoding="utf-8")
    pc98 = PC98_CSS_PATH.read_text(encoding="utf-8")
    source = source.replace(
        "<style>",
        "<style>" + bootstrap + "</style><style>" + casting + "</style><style>" + navbar + "</style><style>",
        1,
    )
    source = source.replace(
        "</head>",
        "<style>" + advanced_intros + "</style><style>" + pc98 + "</style></head>",
        1,
    )

    probe = r"""
(() => {
    const out = {};
    const variants = [
        'btn', 'btn-primary', 'btn-success', 'btn-danger', 'btn-warning', 'btn-info',
        'btn-secondary', 'btn-light', 'btn-dark',
        'btn-outline-secondary', 'btn-outline-light', 'btn-outline-dark',
        'btn-outline-primary', 'btn-outline-info', 'btn-outline-success',
        'btn-outline-danger', 'btn-outline-warning', 'btn-link'
    ];
    const solidVariants = ['btn-primary', 'btn-success', 'btn-danger', 'btn-warning', 'btn-info'];
    const setupTab = document.getElementById('setup-tab');
    const voicesTab = document.getElementById('voices-tab');
    const editorTab = document.getElementById('editor-tab');
    const scriptTab = document.getElementById('script-tab');
    const designerTab = document.getElementById('designer-tab');
    const reportsTab = document.getElementById('reports-tab');
    for (const tab of [setupTab, voicesTab, editorTab, scriptTab, designerTab, reportsTab]) {
        if (tab) { tab.style.display = 'block'; }
    }
    const reportsIntro = reportsTab ? reportsTab.querySelector('[data-advanced-intro="reports"]') : null;
    if (reportsIntro) { reportsIntro.className = 'advanced-intro'; }
    const designerIntro = designerTab ? designerTab.querySelector('[data-advanced-intro="designer"]') : null;
    if (designerIntro) { designerIntro.className = 'advanced-intro'; }
    const modal = document.getElementById('confirmModal');
    if (modal) { modal.style.display = 'block'; modal.classList.add('show'); }

    const host = document.createElement('div');
    host.id = 'pc98-probe-host';
    (setupTab.querySelector('.card-body') || document.body).appendChild(host);

    const colorProbe = document.createElement('span');
    colorProbe.style.cssText = 'position:fixed;width:0;height:0;visibility:hidden;';
    document.body.appendChild(colorProbe);
    const resolveCssColor = (val) => {
        colorProbe.style.backgroundColor = '';
        colorProbe.style.backgroundColor = (val || '').trim();
        return getComputedStyle(colorProbe).backgroundColor;
    };

    const tooltip = document.createElement('div');
    tooltip.className = 'tooltip bs-tooltip-auto fade show';
    tooltip.innerHTML = '<div class="tooltip-inner">Help text</div>';
    document.body.appendChild(tooltip);

    const popover = document.createElement('div');
    popover.className = 'popover bs-popover-auto fade show';
    popover.innerHTML = '<div class="popover-body">Popover text</div>';
    document.body.appendChild(popover);

    const toast = document.createElement('div');
    toast.className = 'toast align-items-center text-white bg-danger border-0 show';
    toast.innerHTML = '<div class="d-flex"><div class="toast-body">Saved</div></div>';
    document.body.appendChild(toast);

    const trashBtn = document.createElement('button');
    trashBtn.type = 'button';
    trashBtn.className = 'btn btn-sm chunk-action-btn';
    trashBtn.innerHTML = '<i class="fas fa-trash" style="color:#dc3545;"></i>';
    editorTab.appendChild(trashBtn);

    const inlineSmall = document.createElement('span');
    inlineSmall.setAttribute('style', 'font-size: 0.78rem;');
    inlineSmall.textContent = 'Inline small';
    host.appendChild(inlineSmall);

    const heading2 = document.createElement('h2');
    heading2.textContent = 'Heading';
    host.appendChild(heading2);

    const confirmOk = document.getElementById('confirmModalOk');
    confirmOk.classList.remove('btn-primary');
    confirmOk.classList.add('btn-danger');

    window.setVoiceReviewVisibility = () => {};
    const probeReviewToggle = () => {
        const reviewCheck = document.getElementById('voices-show-reviews');
        const reviewLabel = reviewCheck.closest('label.voice-review-toggle');
        const reviewSpan = reviewLabel.querySelector('span');
        reviewCheck.checked = true;
        const checkStyle = getComputedStyle(reviewCheck);
        const checkRect = reviewCheck.getBoundingClientRect();
        const labelStyle = getComputedStyle(reviewLabel);
        const labelRect = reviewLabel.getBoundingClientRect();
        reviewCheck.focus();
        const focusStyle = getComputedStyle(reviewLabel);
        const focusOutline = {
            style: focusStyle.outlineStyle,
            width: focusStyle.outlineWidth,
            color: focusStyle.outlineColor,
        };
        reviewCheck.blur();
        const beforeClick = reviewCheck.checked;
        reviewSpan.click();
        const afterFirstClick = reviewCheck.checked;
        reviewSpan.click();
        const afterSecondClick = reviewCheck.checked;
        return {
            appearance: checkStyle.appearance,
            bg: checkStyle.backgroundColor,
            bgImage: checkStyle.backgroundImage,
            bgSize: checkStyle.backgroundSize,
            width: checkStyle.width,
            height: checkStyle.height,
            rectWidth: Math.round(checkRect.width),
            rectHeight: Math.round(checkRect.height),
            flexGrow: checkStyle.flexGrow,
            flexShrink: checkStyle.flexShrink,
            accentColor: checkStyle.accentColor,
            labelDisplay: labelStyle.display,
            labelMinHeight: labelStyle.minHeight,
            labelRectWidth: Math.round(labelRect.width),
            labelRectHeight: Math.round(labelRect.height),
            labelCursor: labelStyle.cursor,
            focusOutline,
            togglesOnLabelClick: beforeClick === true && afterFirstClick === false && afterSecondClick === true,
        };
    };
    out.defaultReviewCheckbox = probeReviewToggle();

    for (const theme of ['pc98', 'pc98-dark']) {
        document.documentElement.setAttribute('data-theme', theme);
        document.documentElement.lang = 'en';
        const row = { variants: {}, disabledSolids: {}, langFonts: {} };
        for (const cls of variants) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = cls === 'btn' ? 'btn' : 'btn ' + cls;
            btn.textContent = 'Action';
            host.appendChild(btn);
            const cs = getComputedStyle(btn);
            row.variants[cls] = {
                bg: cs.backgroundColor,
                color: cs.color,
                decoration: cs.textDecorationLine,
                hoverBg: resolveCssColor(cs.getPropertyValue('--bs-btn-hover-bg')),
                hoverColor: resolveCssColor(cs.getPropertyValue('--bs-btn-hover-color')),
                activeBg: resolveCssColor(cs.getPropertyValue('--bs-btn-active-bg')),
                activeColor: resolveCssColor(cs.getPropertyValue('--bs-btn-active-color')),
            };
            btn.remove();
        }
        const disabledLink = document.createElement('button');
        disabledLink.type = 'button';
        disabledLink.className = 'btn btn-link';
        disabledLink.disabled = true;
        disabledLink.textContent = 'Disabled link';
        host.appendChild(disabledLink);
        const dlCs = getComputedStyle(disabledLink);
        row.btnLinkBodyDisabled = {
            bg: dlCs.backgroundColor,
            color: dlCs.color,
            boxShadow: dlCs.boxShadow,
            textShadow: dlCs.textShadow,
            opacity: dlCs.opacity,
            decoration: dlCs.textDecorationLine,
        };
        disabledLink.remove();

        const disabledAnchor = document.createElement('a');
        disabledAnchor.className = 'btn btn-link disabled';
        disabledAnchor.href = '#';
        disabledAnchor.setAttribute('aria-disabled', 'true');
        disabledAnchor.textContent = 'Disabled anchor';
        host.appendChild(disabledAnchor);
        const daCs = getComputedStyle(disabledAnchor);
        row.btnLinkAnchorBodyDisabled = {
            bg: daCs.backgroundColor,
            color: daCs.color,
            boxShadow: daCs.boxShadow,
            textShadow: daCs.textShadow,
            opacity: daCs.opacity,
        };
        disabledAnchor.remove();

        const setupHeader = setupTab.querySelector('.card-header');
        const headerAnchorDisabled = document.createElement('a');
        headerAnchorDisabled.className = 'btn btn-sm btn-link disabled';
        headerAnchorDisabled.href = '#';
        headerAnchorDisabled.setAttribute('aria-disabled', 'true');
        headerAnchorDisabled.textContent = 'Disabled title anchor';
        setupHeader.appendChild(headerAnchorDisabled);
        const hadCs = getComputedStyle(headerAnchorDisabled);
        row.btnLinkAnchorTitleDisabled = {
            bg: hadCs.backgroundColor,
            color: hadCs.color,
            boxShadow: hadCs.boxShadow,
            textShadow: hadCs.textShadow,
            opacity: hadCs.opacity,
        };
        headerAnchorDisabled.remove();

        const headerLink = document.createElement('button');
        headerLink.type = 'button';
        headerLink.className = 'btn btn-sm btn-link';
        headerLink.textContent = 'Title link';
        setupHeader.appendChild(headerLink);
        const hlCs = getComputedStyle(headerLink);
        row.btnLinkTitleRest = {
            bg: hlCs.backgroundColor,
            color: hlCs.color,
            boxShadow: hlCs.boxShadow,
            decoration: hlCs.textDecorationLine,
        };
        headerLink.disabled = true;
        const hldCs = getComputedStyle(headerLink);
        row.btnLinkTitleDisabled = {
            bg: hldCs.backgroundColor,
            color: hldCs.color,
            boxShadow: hldCs.boxShadow,
            textShadow: hldCs.textShadow,
            opacity: hldCs.opacity,
        };
        headerLink.remove();

        const voicesBody = voicesTab.querySelector('.card-body');
        const voicesDisabledLink = document.createElement('button');
        voicesDisabledLink.type = 'button';
        voicesDisabledLink.className = 'btn btn-sm btn-link';
        voicesDisabledLink.disabled = true;
        voicesDisabledLink.textContent = 'Disabled voices link';
        voicesBody.appendChild(voicesDisabledLink);
        const vdlCs = getComputedStyle(voicesDisabledLink);
        row.btnLinkVoicesBodyDisabled = {
            bg: vdlCs.backgroundColor,
            color: vdlCs.color,
            boxShadow: vdlCs.boxShadow,
            textShadow: vdlCs.textShadow,
            opacity: vdlCs.opacity,
        };
        voicesDisabledLink.remove();

        const voicesHeader = voicesTab.querySelector('.card-header');
        const voicesHeaderDisabledLink = document.createElement('button');
        voicesHeaderDisabledLink.type = 'button';
        voicesHeaderDisabledLink.className = 'btn btn-sm btn-link';
        voicesHeaderDisabledLink.disabled = true;
        voicesHeaderDisabledLink.textContent = 'Disabled voices header link';
        voicesHeader.appendChild(voicesHeaderDisabledLink);
        const vhdlCs = getComputedStyle(voicesHeaderDisabledLink);
        row.btnLinkVoicesHeaderDisabled = {
            bg: vhdlCs.backgroundColor,
            color: vhdlCs.color,
            boxShadow: vhdlCs.boxShadow,
            textShadow: vhdlCs.textShadow,
            opacity: vhdlCs.opacity,
        };
        voicesHeaderDisabledLink.remove();
        for (const cls of solidVariants) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'btn ' + cls;
            btn.disabled = true;
            btn.textContent = 'Disabled';
            host.appendChild(btn);
            const cs = getComputedStyle(btn);
            row.disabledSolids[cls] = {
                bg: cs.backgroundColor,
                color: cs.color,
                opacity: cs.opacity,
            };
            btn.remove();
        }
        const okStyle = getComputedStyle(confirmOk);
        row.confirmModalDanger = {
            bg: okStyle.backgroundColor,
            color: okStyle.color,
            hoverBg: resolveCssColor(okStyle.getPropertyValue('--bs-btn-hover-bg')),
            hoverColor: resolveCssColor(okStyle.getPropertyValue('--bs-btn-hover-color')),
            activeBg: resolveCssColor(okStyle.getPropertyValue('--bs-btn-active-bg')),
            activeColor: resolveCssColor(okStyle.getPropertyValue('--bs-btn-active-color')),
        };

        for (const lang of ['en', 'ja', 'zh-CN']) {
            document.documentElement.lang = lang;
            row.langFonts[lang] = {
                body: getComputedStyle(document.body).fontFamily,
                tooltip: getComputedStyle(tooltip).fontFamily,
                tooltipInner: getComputedStyle(tooltip.querySelector('.tooltip-inner')).fontFamily,
                popover: getComputedStyle(popover).fontFamily,
            };
        }
        document.documentElement.lang = 'en';

        const trashIcon = trashBtn.querySelector('.fa-trash');
        row.trashColor = getComputedStyle(trashIcon).color;

        const closeBtn = modal.querySelector('.btn-close');
        const closeStyle = getComputedStyle(closeBtn);
        row.btnClose = {
            filter: closeStyle.filter,
            bg: closeStyle.backgroundColor,
            closeBgVar: closeStyle.getPropertyValue('--bs-btn-close-bg').trim(),
        };

        const seriesSummary = document.querySelector('#series-cast-card > summary');
        const ingestItem = document.querySelector('.script-ingest-steps-list > li');
        row.fontSizes = {
            body: getComputedStyle(document.body).fontSize,
            inlineSmall: getComputedStyle(inlineSmall).fontSize,
            smallBtn: getComputedStyle(confirmOk).fontSize,
            h2: getComputedStyle(heading2).fontSize,
            seriesAfter: seriesSummary ? getComputedStyle(seriesSummary, '::after').fontSize : null,
            ingestBefore: ingestItem ? getComputedStyle(ingestItem, '::before').fontSize : null,
        };

        const toastStyle = getComputedStyle(toast);
        row.toastBorder = {
            width: toastStyle.borderTopWidth,
            style: toastStyle.borderTopStyle,
            color: toastStyle.borderTopColor,
        };

        row.voicesHeaderButtons = ['voices-expand-sections', 'voices-collapse-sections', 'voices-open-casting'].map((id) => {
            const el = document.getElementById(id);
            const s = getComputedStyle(el);
            return { id, bg: s.backgroundColor, color: s.color };
        });

        row.reviewCheckbox = probeReviewToggle();

        const bareCheck = document.createElement('input');
        bareCheck.type = 'checkbox';
        bareCheck.checked = true;
        host.appendChild(bareCheck);
        const bareStyle = getComputedStyle(bareCheck);
        const bareRect = bareCheck.getBoundingClientRect();
        row.bareCheckbox = {
            appearance: bareStyle.appearance,
            width: bareStyle.width,
            height: bareStyle.height,
            rectWidth: Math.round(bareRect.width),
            rectHeight: Math.round(bareRect.height),
            bg: bareStyle.backgroundColor,
            bgImage: bareStyle.backgroundImage,
        };
        bareCheck.remove();

        const radio = document.createElement('input');
        radio.type = 'radio';
        radio.className = 'form-check-input';
        radio.checked = true;
        host.appendChild(radio);
        const radioStyle = getComputedStyle(radio);
        row.checkedRadioBgVar = radioStyle.getPropertyValue('--bs-form-check-bg-image').trim();
        row.checkedRadioBgColor = radioStyle.backgroundColor;
        radio.remove();

        const voiceBadge = document.createElement('span');
        voiceBadge.className = 'badge bg-light text-dark';
        voiceBadge.textContent = 'Script estimate';
        document.getElementById('voices-list').appendChild(voiceBadge);
        row.voiceBadgeWhiteSpace = getComputedStyle(voiceBadge).whiteSpace;
        voiceBadge.remove();

        const warnBadge = document.createElement('span');
        warnBadge.className = 'badge bg-warning text-dark';
        warnBadge.textContent = 'Warning';
        host.appendChild(warnBadge);
        const wbCs = getComputedStyle(warnBadge);
        row.warnBadgeDarkInk = { color: wbCs.color, bg: wbCs.backgroundColor };
        warnBadge.remove();

        const infoBadge = document.createElement('span');
        infoBadge.className = 'badge bg-info text-dark';
        infoBadge.textContent = 'Info';
        host.appendChild(infoBadge);
        const ibCs = getComputedStyle(infoBadge);
        row.infoBadgeDarkInk = { color: ibCs.color, bg: ibCs.backgroundColor };
        infoBadge.remove();

        const nestedWarn = document.createElement('span');
        nestedWarn.className = 'badge bg-warning';
        nestedWarn.innerHTML = '<span class="text-dark">Nested</span>';
        host.appendChild(nestedWarn);
        const nwCs = getComputedStyle(nestedWarn.querySelector('.text-dark'));
        row.nestedWarnDarkInk = { color: nwCs.color, bg: getComputedStyle(nestedWarn).backgroundColor };
        nestedWarn.remove();

        const tintedWarn = document.createElement('span');
        tintedWarn.className = 'badge bg-warning bg-opacity-10 text-dark';
        tintedWarn.textContent = 'Tinted';
        host.appendChild(tintedWarn);
        const twCs = getComputedStyle(tintedWarn);
        row.tintedWarnInk = { color: twCs.color, bg: twCs.backgroundColor };
        tintedWarn.remove();

        const successDark = document.createElement('span');
        successDark.className = 'badge bg-success text-dark';
        successDark.textContent = 'Success';
        host.appendChild(successDark);
        row.successBadgeDarkInk = getComputedStyle(successDark).color;
        successDark.remove();

        const setupStep = setupHeader.querySelector('.step-indicator.step-active');
        const setupStepCs = setupStep ? getComputedStyle(setupStep) : null;
        const batchSwitch = document.getElementById('script-batch-mode');
        if (batchSwitch) { batchSwitch.checked = false; }
        const batchSwitchCs = batchSwitch ? getComputedStyle(batchSwitch) : null;
        const shortcutsBadge = document.getElementById('btn-editor-shortcuts');
        const shortcutsCs = shortcutsBadge ? getComputedStyle(shortcutsBadge) : null;
        const ingestBtn = scriptTab ? scriptTab.querySelector('.script-ingest-steps-list .btn') : null;
        const ingestBtnCs = ingestBtn ? getComputedStyle(ingestBtn) : null;
        const editorToolbar = editorTab ? editorTab.querySelector('.editor-toolbar') : null;
        const editorToolbarCs = editorToolbar ? getComputedStyle(editorToolbar) : null;
        const reportsIntroCs = reportsIntro ? getComputedStyle(reportsIntro) : null;
        const designerIntroCs = designerIntro ? getComputedStyle(designerIntro) : null;
        row.polish = {
            stepActive: setupStepCs ? { bg: setupStepCs.backgroundColor, color: setupStepCs.color } : null,
            scriptBatchSwitchBorderInput: batchSwitchCs
                ? resolveCssColor(batchSwitchCs.getPropertyValue('--border-input'))
                : null,
            scriptBatchSwitchBorderTopColor: batchSwitchCs ? batchSwitchCs.borderTopColor : null,
            shortcutsBadgeBorder: shortcutsCs
                ? { width: shortcutsCs.borderTopWidth, style: shortcutsCs.borderTopStyle, color: shortcutsCs.borderTopColor }
                : null,
            shortcutsBadgeColor: shortcutsCs ? shortcutsCs.color : null,
            ingestBtnDecoration: ingestBtnCs ? ingestBtnCs.textDecorationLine : null,
            editorToolbarBorder: editorToolbarCs
                ? {
                    top: editorToolbarCs.borderTopWidth,
                    left: editorToolbarCs.borderLeftWidth,
                    right: editorToolbarCs.borderRightWidth,
                    bottomWidth: editorToolbarCs.borderBottomWidth,
                    bottomStyle: editorToolbarCs.borderBottomStyle,
                    boxShadow: editorToolbarCs.boxShadow,
                }
                : null,
            reportsIntro: reportsIntroCs
                ? {
                    borderWidth: reportsIntroCs.borderTopWidth,
                    borderStyle: reportsIntroCs.borderTopStyle,
                    boxShadow: reportsIntroCs.boxShadow,
                }
                : null,
            designerIntro: designerIntroCs
                ? {
                    borderWidth: designerIntroCs.borderTopWidth,
                    borderStyle: designerIntroCs.borderTopStyle,
                    boxShadow: designerIntroCs.boxShadow,
                }
                : null,
        };

        out[theme] = row;
    }

    const pre = document.createElement('pre');
    pre.id = 'pc98-rendered-results';
    pre.textContent = JSON.stringify(out);
    document.body.appendChild(pre);
})();
"""
    source = source.replace("</body>", "<script>" + probe + "</script></body>")
    with tempfile.TemporaryDirectory(prefix="aa2-pc98-chrome-") as directory:
        fixture = Path(directory) / "fixture.html"
        fixture.write_text(source, encoding="utf-8")
        result = subprocess.run(
            [
                find_browser(),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                "--user-data-dir=" + str(Path(directory) / "profile"),
                "--window-size=1280,900",
                "--virtual-time-budget=3000",
                "--dump-dom",
                fixture.as_uri(),
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
        )
    if result.returncode:
        raise RuntimeError(f"Browser failed ({result.returncode}): {result.stderr[-2000:]}")
    match = re.search(r'<pre id="pc98-rendered-results">(.*?)</pre>', result.stdout, re.S)
    if not match:
        raise RuntimeError(f"Rendered PC-98 checks did not finish: {result.stderr[-2000:]}")
    return json.loads(html.unescape(match.group(1)))


class Pc98RenderedChromeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index_text = INDEX_PATH.read_text(encoding="utf-8")
        cls.navbar_text = NAVBAR_CSS_PATH.read_text(encoding="utf-8")
        cls.tokens = {
            theme: parse_theme_tokens(cls.index_text, cls.navbar_text, theme)
            for theme in ("pc98", "pc98-dark")
        }
        cls.rendered = render_pc98_chrome_cases()

    def test_every_button_variant_matches_design_table_in_both_themes(self):
        """Every Bootstrap button variant and the confirm danger button render their design colours."""
        table = {
            "btn": ("--pc98-face", "--pc98-btn-ink"),
            "btn-primary": ("--pc98-sel-bg", "--pc98-sel-ink"),
            "btn-success": ("--success", "--pc98-fill-ink"),
            "btn-danger": ("--danger", "--pc98-fill-ink"),
            "btn-warning": ("--pc98-warning-fill", "--pc98-warning-fill-ink"),
            "btn-info": ("--pc98-info-fill", "--pc98-info-fill-ink"),
            "btn-secondary": ("--pc98-face", "--pc98-btn-ink"),
            "btn-light": ("--pc98-face", "--pc98-btn-ink"),
            "btn-dark": ("--pc98-face", "--pc98-btn-ink"),
            "btn-outline-secondary": ("--pc98-face", "--pc98-btn-ink"),
            "btn-outline-light": ("--pc98-face", "--pc98-btn-ink"),
            "btn-outline-dark": ("--pc98-face", "--pc98-btn-ink"),
            "btn-outline-primary": ("--pc98-face", "--accent-strong"),
            "btn-outline-info": ("--pc98-face", "--accent-strong"),
            "btn-outline-success": ("--pc98-face", "--success"),
            "btn-outline-danger": ("--pc98-face", "--danger"),
            "btn-outline-warning": ("--pc98-face", "--warning"),
        }
        for theme in ("pc98", "pc98-dark"):
            toks = self.tokens[theme]
            row = self.rendered[theme]
            for cls, (bg_tok, ink_tok) in table.items():
                with self.subTest(theme=theme, variant=cls):
                    got = row["variants"][cls]
                    self.assertEqual(_hex_to_rgb(toks[bg_tok]), got["bg"], f"{theme} .{cls} bg")
                    self.assertEqual(_hex_to_rgb(toks[ink_tok]), got["color"], f"{theme} .{cls} ink")
            with self.subTest(theme=theme, variant="btn-link"):
                link = row["variants"]["btn-link"]
                self.assertEqual("rgba(0, 0, 0, 0)", link["bg"])
                self.assertEqual(_hex_to_rgb(toks["--accent-strong"]), link["color"])
                self.assertEqual("underline", link["decoration"])
            with self.subTest(theme=theme, variant="confirmModalDanger"):
                confirm = row["confirmModalDanger"]
                self.assertEqual(_hex_to_rgb(toks["--danger"]), confirm["bg"])
                self.assertEqual(_hex_to_rgb(toks["--pc98-fill-ink"]), confirm["color"])
                self.assertEqual(_hex_to_rgb(toks["--danger"]), confirm["hoverBg"])
                self.assertEqual(_hex_to_rgb(toks["--pc98-fill-ink"]), confirm["hoverColor"])
                self.assertEqual(_hex_to_rgb(toks["--danger"]), confirm["activeBg"])
                self.assertEqual(_hex_to_rgb(toks["--pc98-fill-ink"]), confirm["activeColor"])
            for solid_cls, (bg_tok, ink_tok) in (
                ("btn-primary", ("--pc98-sel-bg", "--pc98-sel-ink")),
                ("btn-success", ("--success", "--pc98-fill-ink")),
                ("btn-danger", ("--danger", "--pc98-fill-ink")),
                ("btn-warning", ("--pc98-warning-fill", "--pc98-warning-fill-ink")),
                ("btn-info", ("--pc98-info-fill", "--pc98-info-fill-ink")),
            ):
                with self.subTest(theme=theme, solid_hover_active=solid_cls):
                    got = row["variants"][solid_cls]
                    self.assertEqual(_hex_to_rgb(toks[bg_tok]), got["hoverBg"], f"{theme} .{solid_cls} hover bg")
                    self.assertEqual(_hex_to_rgb(toks[ink_tok]), got["hoverColor"], f"{theme} .{solid_cls} hover ink")
                    self.assertEqual(_hex_to_rgb(toks[bg_tok]), got["activeBg"], f"{theme} .{solid_cls} active bg")
                    self.assertEqual(_hex_to_rgb(toks[ink_tok]), got["activeColor"], f"{theme} .{solid_cls} active ink")

    def test_btn_link_disabled_and_title_bar_states(self):
        """Disabled .btn-link drops bevel/etch with disabled ink; Light title-bar .btn-link uses title accent."""
        for theme in ("pc98", "pc98-dark"):
            toks = self.tokens[theme]
            row = self.rendered[theme]
            with self.subTest(theme=theme, check="btn-link-disabled-body"):
                got = row["btnLinkBodyDisabled"]
                self.assertEqual("rgba(0, 0, 0, 0)", got["bg"])
                self.assertEqual("none", got["boxShadow"])
                self.assertEqual("none", got["textShadow"])
                self.assertEqual("1", got["opacity"])
                self.assertEqual(_hex_to_rgb(toks["--pc98-disabled-ink"]), got["color"])
            with self.subTest(theme=theme, check="btn-link-title-rest"):
                got = row["btnLinkTitleRest"]
                self.assertEqual("rgba(0, 0, 0, 0)", got["bg"])
                self.assertEqual("none", got["boxShadow"])
                self.assertEqual("underline", got["decoration"])
                want_tok = "--pc98-title-accent" if theme == "pc98" else "--accent-strong"
                self.assertEqual(_hex_to_rgb(toks[want_tok]), got["color"])
                self.assertGreaterEqual(contrast_ratio(toks[want_tok], toks["--pc98-title-bg"]), 4.5)
            with self.subTest(theme=theme, check="btn-link-title-disabled"):
                got = row["btnLinkTitleDisabled"]
                self.assertEqual("rgba(0, 0, 0, 0)", got["bg"])
                self.assertEqual("none", got["boxShadow"])
                self.assertEqual("none", got["textShadow"])
                self.assertEqual("1", got["opacity"])
                self.assertEqual(_hex_to_rgb(toks["--pc98-disabled-ink"]), got["color"])
            for check_name, key in (
                ("btn-link-anchor-body-disabled", "btnLinkAnchorBodyDisabled"),
                ("btn-link-anchor-title-disabled", "btnLinkAnchorTitleDisabled"),
                ("btn-link-voices-body-disabled", "btnLinkVoicesBodyDisabled"),
                ("btn-link-voices-header-disabled", "btnLinkVoicesHeaderDisabled"),
            ):
                with self.subTest(theme=theme, check=check_name):
                    got = row[key]
                    self.assertEqual("rgba(0, 0, 0, 0)", got["bg"])
                    self.assertEqual("none", got["boxShadow"])
                    self.assertEqual("none", got["textShadow"])
                    self.assertEqual("1", got["opacity"])
                    self.assertEqual(_hex_to_rgb(toks["--pc98-disabled-ink"]), got["color"])

    def test_disabled_solid_buttons_fall_back_to_plain_face_and_disabled_ink(self):
        """Disabled solid variants revert to --pc98-face and --pc98-disabled-ink at full opacity."""
        for theme in ("pc98", "pc98-dark"):
            toks = self.tokens[theme]
            want_bg = _hex_to_rgb(toks["--pc98-face"])
            want_ink = _hex_to_rgb(toks["--pc98-disabled-ink"])
            for cls, got in self.rendered[theme]["disabledSolids"].items():
                with self.subTest(theme=theme, variant=cls):
                    self.assertEqual(want_bg, got["bg"])
                    self.assertEqual(want_ink, got["color"])
                    self.assertEqual("1", got["opacity"])

    def test_body_tooltips_and_popovers_use_pc98_font_stacks_per_locale(self):
        """Body, tooltips, and popovers use DotGothic16 in en/ja and Unifont-Han-first in zh-CN."""
        for theme in ("pc98", "pc98-dark"):
            lang_fonts = self.rendered[theme]["langFonts"]
            for lang in ("en", "ja"):
                for target, family in lang_fonts[lang].items():
                    with self.subTest(theme=theme, lang=lang, target=target):
                        self.assertIn("PC98 Dot", family)
                        self.assertLess(family.index("PC98 Dot"), family.index("PC98 Han"))
            for target, family in lang_fonts["zh-CN"].items():
                with self.subTest(theme=theme, lang="zh-CN", target=target):
                    self.assertIn("PC98 Dot Latin", family)
                    self.assertIn("PC98 Han", family)
                    self.assertIn("PC98 Dot", family)
                    self.assertLess(family.index("PC98 Dot Latin"), family.index("PC98 Han"))
                    self.assertLess(family.index("PC98 Han"), family.index('"PC98 Dot"'))

    def test_trash_icon_close_button_type_scale_toasts_voices_header_and_checkbox(self):
        """Rendered checks enforce trash override, uninverted close X, 16 px scale, toasts, voices bar, checkbox."""
        for theme in ("pc98", "pc98-dark"):
            toks = self.tokens[theme]
            row = self.rendered[theme]
            with self.subTest(theme=theme, check="trash-icon"):
                self.assertEqual(_hex_to_rgb(toks["--danger"]), row["trashColor"])
            with self.subTest(theme=theme, check="btn-close"):
                self.assertEqual("none", row["btnClose"]["filter"])
                self.assertEqual(_hex_to_rgb(toks["--pc98-face"]), row["btnClose"]["bg"])
                self.assertIn("data:image/svg+xml", row["btnClose"]["closeBgVar"])
            with self.subTest(theme=theme, check="type-scale"):
                sizes = row["fontSizes"]
                for key in ("body", "inlineSmall", "smallBtn", "seriesAfter", "ingestBefore"):
                    self.assertEqual("16px", sizes[key], f"{theme} {key}")
                self.assertEqual("32px", sizes["h2"])
            with self.subTest(theme=theme, check="toast-frame"):
                if theme == "pc98":
                    self.assertEqual("1px", row["toastBorder"]["width"])
                    self.assertEqual("solid", row["toastBorder"]["style"])
                    self.assertEqual(_hex_to_rgb(toks["--pc98-frame"]), row["toastBorder"]["color"])
                else:
                    self.assertEqual("3px", row["toastBorder"]["width"])
                    self.assertEqual("double", row["toastBorder"]["style"])
                    self.assertEqual(_hex_to_rgb(toks["--border-color"]), row["toastBorder"]["color"])
            with self.subTest(theme=theme, check="voices-header-uniform"):
                styles = {(b["bg"], b["color"]) for b in row["voicesHeaderButtons"]}
                self.assertEqual(1, len(styles), f"{theme} voices header buttons differ: {row['voicesHeaderButtons']}")
                self.assertEqual(
                    (_hex_to_rgb(toks["--pc98-face"]), _hex_to_rgb(toks["--accent-strong"])),
                    next(iter(styles)),
                    f"{theme} voices header buttons should use standard face and accent ink",
                )
            if theme == "pc98-dark":
                with self.subTest(theme=theme, check="warning-info-dark-ink-palette"):
                    want_ink = _hex_to_rgb(toks["--pc98-warning-fill-ink"])
                    self.assertEqual(want_ink, row["warnBadgeDarkInk"]["color"])
                    self.assertEqual(_hex_to_rgb(toks["--pc98-warning-fill"]), row["warnBadgeDarkInk"]["bg"])
                    self.assertEqual(want_ink, row["infoBadgeDarkInk"]["color"])
                    self.assertEqual(_hex_to_rgb(toks["--pc98-info-fill"]), row["infoBadgeDarkInk"]["bg"])
                    self.assertEqual(want_ink, row["nestedWarnDarkInk"]["color"])
                    self.assertEqual(_hex_to_rgb(toks["--text-primary"]), row["tintedWarnInk"]["color"])
                    self.assertNotEqual(_hex_to_rgb(toks["--text-primary"]), row["successBadgeDarkInk"])
            with self.subTest(theme=theme, check="review-checkbox-palette"):
                chk = row["reviewCheckbox"]
                self.assertEqual("none", chk["appearance"])
                self.assertIn("data:image/svg+xml", chk["bgImage"])
                self.assertEqual("16px", chk["width"])
                self.assertEqual("16px", chk["height"])
                self.assertEqual(16, chk["rectWidth"])
                self.assertEqual(16, chk["rectHeight"])
                self.assertEqual("12px 12px", chk["bgSize"])
                self.assertEqual("0", chk["flexGrow"])
                self.assertEqual("0", chk["flexShrink"])
                self.assertEqual("auto", chk["accentColor"])
                self.assertEqual("flex", chk["labelDisplay"])
                self.assertEqual("44px", chk["labelMinHeight"])
                self.assertGreaterEqual(chk["labelRectHeight"], 44)
                self.assertGreaterEqual(chk["labelRectWidth"], 44)
                self.assertEqual("pointer", chk["labelCursor"])
                self.assertEqual(
                    {"style": "solid", "width": "3px", "color": _hex_to_rgb(toks["--pc98-title-ink"] if theme == "pc98" else toks["--text-primary"])},
                    chk["focusOutline"],
                )
                self.assertTrue(chk["togglesOnLabelClick"])
                want_bg_hex = toks["--pc98-title-accent"] if theme == "pc98" else toks["--pc98-sel-bg"]
                self.assertEqual(_hex_to_rgb(want_bg_hex), chk["bg"])
                check_fill = _extract_svg_fill_hex(chk["bgImage"])
                self.assertEqual("#000000", check_fill)
                self.assertGreaterEqual(contrast_ratio(check_fill, want_bg_hex), 3.0)
            with self.subTest(theme=theme, check="bare-checkbox-16px"):
                bare = row["bareCheckbox"]
                self.assertEqual("none", bare["appearance"])
                self.assertEqual("16px", bare["width"])
                self.assertEqual("16px", bare["height"])
                self.assertEqual(16, bare["rectWidth"])
                self.assertEqual(16, bare["rectHeight"])
                self.assertEqual(_hex_to_rgb(toks["--pc98-sel-bg"]), bare["bg"])
                self.assertIn("data:image/svg+xml", bare["bgImage"])
            with self.subTest(theme=theme, check="radio-dot-and-voice-badge"):
                self.assertIn("M4 3h4v1H4z", row["checkedRadioBgVar"])
                self.assertEqual(_hex_to_rgb(toks["--pc98-sel-bg"]), row["checkedRadioBgColor"])
                dot_hex = _extract_svg_fill_hex(row["checkedRadioBgVar"])
                self.assertIsNotNone(dot_hex, f"{theme} checked radio SVG missing fill hex")
                self.assertEqual(toks["--pc98-sel-ink"], dot_hex)
                self.assertGreaterEqual(
                    contrast_ratio(dot_hex, toks["--pc98-sel-bg"]),
                    3.0,
                    f"{theme} radio dot {dot_hex} on {toks['--pc98-sel-bg']} below 3:1",
                )
                self.assertEqual("normal", row["voiceBadgeWhiteSpace"])
        with self.subTest(theme="default", check="review-checkbox-normal-size"):
            chk = self.rendered["defaultReviewCheckbox"]
            self.assertGreater(chk["rectWidth"], 0)
            self.assertGreater(chk["rectHeight"], 0)
            self.assertLessEqual(chk["rectWidth"], 20)
            self.assertLessEqual(chk["rectHeight"], 20)
            self.assertEqual("0", chk["flexGrow"])
            self.assertEqual("0", chk["flexShrink"])
            self.assertNotEqual("auto", chk["accentColor"])
            self.assertEqual("flex", chk["labelDisplay"])
            self.assertEqual("44px", chk["labelMinHeight"])
            self.assertGreaterEqual(chk["labelRectHeight"], 44)
            self.assertGreaterEqual(chk["labelRectWidth"], 44)
            self.assertEqual("pointer", chk["labelCursor"])
            self.assertEqual("solid", chk["focusOutline"]["style"])
            self.assertEqual("3px", chk["focusOutline"]["width"])
            self.assertNotIn(chk["focusOutline"]["color"], ("transparent", "rgba(0, 0, 0, 0)"))
            self.assertTrue(chk["togglesOnLabelClick"])

    def test_polish_pass_chrome_consistency(self):
        """Rendered polish checks pin step discs, Light header switch knob, shortcut badge frame, ingest buttons, editor toolbar, and top-level intros."""
        for theme in ("pc98", "pc98-dark"):
            toks = self.tokens[theme]
            polish = self.rendered[theme]["polish"]
            with self.subTest(theme=theme, check="P1-step-indicator"):
                step = polish["stepActive"]
                if theme == "pc98":
                    self.assertEqual(_hex_to_rgb(toks["--pc98-title-ink"]), step["bg"])
                    self.assertEqual(_hex_to_rgb(toks["--pc98-title-bg"]), step["color"])
                else:
                    self.assertEqual(_hex_to_rgb(toks["--pc98-sel-bg"]), step["bg"])
                    self.assertEqual(_hex_to_rgb(toks["--pc98-sel-ink"]), step["color"])
            if theme == "pc98":
                with self.subTest(theme=theme, check="P2-header-switch-knob"):
                    self.assertEqual(
                        _hex_to_rgb(toks["--pc98-win-border-input"]),
                        polish["scriptBatchSwitchBorderInput"],
                    )
                    self.assertEqual(
                        _hex_to_rgb(toks["--pc98-frame"]),
                        polish["scriptBatchSwitchBorderTopColor"],
                    )
            with self.subTest(theme=theme, check="P3-shortcuts-badge-frame"):
                border = polish["shortcutsBadgeBorder"]
                self.assertEqual("1px", border["width"])
                self.assertEqual("solid", border["style"])
                self.assertEqual(_hex_to_rgb(toks["--pc98-frame"]), border["color"])
                self.assertEqual(_hex_to_rgb(toks["--text-primary"]), polish["shortcutsBadgeColor"])
            with self.subTest(theme=theme, check="P4-ingest-step-button-no-underline"):
                self.assertEqual("none", polish["ingestBtnDecoration"])
            with self.subTest(theme=theme, check="P5-editor-toolbar-no-nested-frame"):
                tb = polish["editorToolbarBorder"]
                self.assertEqual("0px", tb["top"])
                self.assertEqual("0px", tb["left"])
                self.assertEqual("0px", tb["right"])
                if theme == "pc98":
                    self.assertEqual("1px", tb["bottomWidth"])
                    self.assertEqual("solid", tb["bottomStyle"])
                else:
                    self.assertEqual("3px", tb["bottomWidth"])
                    self.assertEqual("double", tb["bottomStyle"])
                self.assertEqual("none", tb["boxShadow"])
            with self.subTest(theme=theme, check="P6-advanced-intro-window-framing"):
                top_intro = polish["reportsIntro"]
                nested_intro = polish["designerIntro"]
                if theme == "pc98":
                    self.assertEqual("1px", top_intro["borderWidth"])
                    self.assertEqual("solid", top_intro["borderStyle"])
                else:
                    self.assertEqual("3px", top_intro["borderWidth"])
                    self.assertEqual("double", top_intro["borderStyle"])
                self.assertNotEqual("none", top_intro["boxShadow"])
                self.assertEqual("1px", nested_intro["borderWidth"])
                self.assertEqual("solid", nested_intro["borderStyle"])
                self.assertEqual("none", nested_intro["boxShadow"])


if __name__ == "__main__":
    unittest.main()
