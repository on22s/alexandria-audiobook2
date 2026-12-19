"""Static and contrast contracts for the PC-98 Light and PC-98 Dark themes (#3490).

Every rule that guards the shipped PC-98 CSS and tokens is paired with a
negative case (Rule 21) so a validator bug cannot make the suite pass
vacuously. Every test names the behaviour it verifies (Rule 12):

1. Each PC-98 token block in index.html uses at most 16 distinct literal
   colours, all 12-bit (#RRGGBB with doubled hex digits per channel).
2. Every style selector in pc98-theme.css starts with an exact PC-98
   html[data-theme] scope (only @font-face and @media/@supports wrappers
   around scoped rules are exempt), guaranteeing switching away leaves no
   style leftovers.
3. pc98-theme.css names no literal colours outside pixel SVG data URIs and
   #000 mask values.
4. Every WCAG contrast pair from the design palette check passes against
   the real tokens parsed from index.html, navbar-theme.css and
   pc98-theme.css (including the Light title-bar rescope).
5. Every @font-face URL in pc98-theme.css resolves to a tracked entry in
   app/static/vendor/provenance.json.
"""
import json
import re
import unittest
from pathlib import Path


STATIC = Path(__file__).resolve().parent.parent / "static"
INDEX_PATH = STATIC / "index.html"
NAVBAR_CSS_PATH = STATIC / "css" / "navbar-theme.css"
PC98_CSS_PATH = STATIC / "css" / "pc98-theme.css"
PROVENANCE_PATH = STATIC / "vendor" / "provenance.json"

ALLOWED_SCOPES = (
    'html[data-theme^="pc98"]',
    'html[data-theme="pc98"]',
    'html[data-theme="pc98-dark"]',
)
ALLOWED_WRAPPERS = ("@media", "@supports")

_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_SVG_URI_RE = re.compile(r'url\(\s*["\']?data:image/svg\+xml[^)]*\)', re.I)
_HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")
_FUNC_COLOR_RE = re.compile(r"\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color-mix)\s*\(", re.I)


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


def _parse_css_blocks(css_text):
    """Yield `(prelude, body)` pairs for top-level blocks in `css_text`."""
    cleaned = strip_comments(css_text)
    i = 0
    n = len(cleaned)
    while i < n:
        while i < n and cleaned[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        quote = None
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
                start = i + 1
            i += 1
        if i >= n:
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


def validate_css_scoping(css_text):
    """Return errors for any selector in `css_text` outside an exact PC-98 scope."""
    errors = []
    scoped_rule_count = 0

    def walk(text):
        nonlocal scoped_rule_count
        for prelude, body in _parse_css_blocks(text):
            if prelude.startswith("@font-face"):
                continue
            if prelude.startswith(ALLOWED_WRAPPERS):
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
    """Return errors for literal colours outside pixel SVG data URIs and #000 masks."""
    cleaned = _SVG_URI_RE.sub("url(SVG)", strip_comments(css_text))
    errors = []
    for match in _FUNC_COLOR_RE.finditer(cleaned):
        errors.append(f"literal colour function outside SVG: {match.group(0)}")
    for line in cleaned.splitlines():
        for hexcode in _HEX_RE.findall(line):
            if hexcode.lower() == "#000" and any(kw in line for kw in ("mask", "gradient")):
                continue
            errors.append(f"literal hex colour outside SVG/mask: {hexcode} in {line.strip()!r}")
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
        """Rule 21 negative cases: unscoped selectors (top-level, comma-listed, or in @media) fail."""
        self.assertTrue(validate_css_scoping(".btn { padding: 0; }"))
        self.assertTrue(validate_css_scoping('html[data-theme^="pc98"] .a, .btn { padding: 0; }'))
        self.assertTrue(validate_css_scoping("@media (min-width: 992px) { .navbar { margin: 0; } }"))
        self.assertTrue(validate_css_scoping("@keyframes leak { from { opacity: 0; } to { opacity: 1; } }"))

    def test_pc98_stylesheet_has_no_literal_colours_outside_svg_or_masks(self):
        """pc98-theme.css reads tokens only; no literal hex or rgb() leaks into chrome rules."""
        self.assertEqual([], validate_no_literal_colours(self.pc98_css))

    def test_literal_colour_validator_rejects_hardcoded_colours(self):
        """Rule 21 negative cases: literal hex or rgb() outside SVG/masks fails."""
        self.assertTrue(validate_no_literal_colours('html[data-theme^="pc98"] .btn { color: #ff0000; }'))
        self.assertTrue(validate_no_literal_colours('html[data-theme^="pc98"] .btn { background: rgba(0, 0, 0, 0.5); }'))
        self.assertEqual(
            [],
            validate_no_literal_colours(
                'html[data-theme^="pc98"] .x { background: url("data:image/svg+xml,%3Cpath fill=\'%23fff\'/%3E"); }'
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


if __name__ == "__main__":
    unittest.main()
