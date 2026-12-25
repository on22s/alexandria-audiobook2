"""Alexandria-native tactile UI micro-interactions pack (#4188).

Bare-Python CI-safe suite (zero top-level hypothesis or third-party imports,
zero skips). Verifies:
  1. Minimal asset wiring in `index.html`, zero external URLs, valid JS syntax.
  2. WCAG 2.1 contrast (`>= 4.5:1` text, `>= 3.0:1` UI/waveform graphics)
     across all 8 themes (`light`, `night`, `super-night`, `leek`, `bread`,
     `cyberpunk`, `pc98`, `pc98-dark`), zero dark troughs on light surfaces,
     and strict 16-color 12-bit palette purity + untouched base controls on
     PC-98 Light and PC-98 Dark.
  3. Zero-CPU pause under `html.pa-hidden`, instant fallbacks under
     `prefers-reduced-motion: reduce` and `html[data-reduced-motion="true"]`,
     `forced-colors: active` contrast overrides, mobile `<= 575px` rules,
     and `.spinner-border` contract preservation alongside the 3 pure-CSS
     mini-instrument loaders (*VFD Equalizer*, *Ink-Dot Press*, *Astrolabe*).
  4. Real Node VM behavioral checks for `app-micro-interactions.js`:
     112-spire speech-cadence waveform scrubber, `#chunks-table-body` skip,
     keyboard/slider ARIA, Play/Pause & Volume cycling, split-flap odometer
     preserving clean `textContent`, active-job craft borders + 100% burst
     transition guard, copy/save/download confirmations, stamps/latches/shake,
     segmented highlight positioning, and `MutationObserver` pause/resume.
"""
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "app" / "static"
INDEX_PATH = STATIC / "index.html"
CSS_PATH = STATIC / "css" / "micro-interactions.css"
JS_PATH = STATIC / "js" / "app-micro-interactions.js"

THEMES = (
    "light",
    "night",
    "super-night",
    "leek",
    "bread",
    "cyberpunk",
    "pc98",
    "pc98-dark",
)


def _strip_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def _luminance(hex_color: str) -> float:
    channels = [int(hex_color[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(c1: str, c2: str) -> float:
    l1, l2 = _luminance(c1), _luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _extract_theme_tokens(css: str, theme: str) -> dict[str, str]:
    clean = _strip_comments(css)
    tokens: dict[str, str] = {}
    if theme == "light":
        pattern = r':root\s*,\s*html\[data-theme="light"\]\s*\{([^}]*)\}'
    else:
        pattern = r'html\[data-theme="' + re.escape(theme) + r'"\]\s*\{([^}]*)\}'
    for match in re.finditer(pattern, clean):
        for prop, val in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", match.group(1)):
            tokens[prop.strip()] = val.strip().lower()
    return tokens


def _check_pc98_palette(css_block: str, native_16: set[str]) -> list[str]:
    used = set(re.findall(r"#[0-9a-fA-F]{6}\b", _strip_comments(css_block).lower()))
    return sorted(used - native_16)


class AssetWiringAndSyntaxTests(unittest.TestCase):
    def test_index_loads_dedicated_css_and_js_in_safe_order(self):
        markup = INDEX_PATH.read_text(encoding="utf-8")
        css_tag = '<link rel="stylesheet" href="/static/css/micro-interactions.css?v=__APP_BUILD__">'
        js_tag = '<script src="/static/js/app-micro-interactions.js?v=__APP_BUILD__"></script>'
        self.assertEqual(1, markup.count(css_tag))
        self.assertEqual(1, markup.count(js_tag))
        self.assertGreater(
            markup.index(css_tag),
            markup.index('/static/css/pc98-theme.css?v=__APP_BUILD__'),
        )
        self.assertGreater(
            markup.index(css_tag),
            markup.index('/static/css/progress-bars.css?v=__APP_BUILD__'),
        )
        self.assertGreater(
            markup.index(css_tag),
            markup.index('/static/css/pixel-art.css?v=__APP_BUILD__'),
        )
        self.assertGreater(
            markup.index(js_tag),
            markup.index('/static/js/app-core.js?v=__APP_BUILD__'),
        )

    def test_assets_contain_zero_external_network_urls_and_valid_js_syntax(self):
        css = _strip_comments(CSS_PATH.read_text(encoding="utf-8"))
        self.assertNotRegex(css, r"https?://|@import")
        js = JS_PATH.read_text(encoding="utf-8")
        urls = re.findall(r"https?://[^\s'\"]+", js)
        self.assertEqual(["http://www.w3.org/2000/svg"], urls)
        proc = subprocess.run(
            ["node", "--check", str(JS_PATH)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(0, proc.returncode, proc.stderr or proc.stdout)


class EightThemeContrastAndPc98PurityTests(unittest.TestCase):
    def test_validator_rejects_broken_contrast_and_off_palette_pc98_colors(self):
        # Rule 21 negative cases so checks cannot pass vacuously.
        self.assertLess(_contrast("#777777", "#ffffff"), 4.5)
        self.assertEqual(["#123456"], _check_pc98_palette("--x: #123456;", {"#000000", "#ffffff"}))

    def test_all_eight_themes_clear_wcag_contrast_and_light_surface_rules(self):
        css = CSS_PATH.read_text(encoding="utf-8")
        text_pairs = (
            ("--ax-sc-bay-fg", "--ax-sc-bay-bg"),
            ("--ax-sc-bay-muted", "--ax-sc-bay-bg"),
            ("--ax-sc-ruler-tick", "--ax-sc-ruler-bg"),
            ("--ax-sc-tip-fg", "--ax-sc-tip-bg"),
            ("--ax-ok-fg", "--ax-ok-bg"),
            ("--ax-warn-fg", "--ax-warn-bg"),
            ("--ax-err-fg", "--ax-err-bg"),
            ("--ax-accent-ink", "--ax-accent-fill"),
        )
        ui_pairs = (
            ("--ax-sc-played-peak", "--ax-sc-bed"),
            ("--ax-sc-played-rms", "--ax-sc-bed"),
            ("--ax-sc-peak-dot", "--ax-sc-bed"),
            ("--ax-sc-needle", "--ax-sc-bed"),
            ("--ax-sc-reticle", "--ax-sc-bed"),
            ("--ax-sc-ghost", "--ax-sc-bed"),
            ("--ax-sc-frame", "--ax-sc-bed"),
            ("--ax-sc-led-run", "--ax-sc-bay-bg"),
            ("--ax-sc-led-hold", "--ax-sc-bay-bg"),
        )
        for theme in THEMES:
            tokens = _extract_theme_tokens(css, theme)
            with self.subTest(theme=theme):
                self.assertTrue(tokens, f"missing tokens for {theme}")
                if theme in ("light", "bread", "pc98"):
                    self.assertGreaterEqual(
                        _luminance(tokens["--ax-sc-bed"]),
                        0.70,
                        f"{theme} scrubber bed {tokens['--ax-sc-bed']} is too dark for a light card",
                    )
                for fg_k, bg_k in text_pairs:
                    ratio = _contrast(tokens[fg_k], tokens[bg_k])
                    self.assertGreaterEqual(
                        ratio,
                        4.5,
                        f"{theme} text {fg_k}({tokens[fg_k]}) vs {bg_k}({tokens[bg_k]}) = {ratio:.2f} < 4.5",
                    )
                for fg_k, bg_k in ui_pairs:
                    ratio = _contrast(tokens[fg_k], tokens[bg_k])
                    self.assertGreaterEqual(
                        ratio,
                        3.0,
                        f"{theme} UI {fg_k}({tokens[fg_k]}) vs {bg_k}({tokens[bg_k]}) = {ratio:.2f} < 3.0",
                    )

    def test_pc98_tokens_stay_within_native_16_colors_and_base_buttons_are_untouched(self):
        index_text = _strip_comments(INDEX_PATH.read_text(encoding="utf-8"))
        css = _strip_comments(CSS_PATH.read_text(encoding="utf-8"))
        for theme in ("pc98", "pc98-dark"):
            idx_blocks = re.findall(
                r'html\[data-theme="' + re.escape(theme) + r'"\]\s*\{([^{}]*)\}',
                index_text,
            )
            native_16 = set(re.findall(r"#[0-9a-fA-F]{6}\b", "\n".join(idx_blocks).lower()))
            self.assertEqual(16, len(native_16))
            css_blocks = re.findall(
                r'html\[data-theme="' + re.escape(theme) + r'"\][^{]*\{([^{}]*)\}',
                css,
            )
            self.assertTrue(css_blocks, f"missing {theme} block in micro-interactions.css")
            extra = _check_pc98_palette("\n".join(css_blocks), native_16)
            self.assertEqual([], extra, f"{theme} used off-palette hex: {extra}")

        # Base button keycap physics & checkbox pop stay scoped off PC-98 themes.
        self.assertIn('html:not([data-theme^="pc98"]) .btn:not(.btn-link):not(.btn-close):not(:disabled) {', css)
        self.assertNotRegex(css, r'(?m)^\s*\.btn:not\(')
        self.assertIn('html:not([data-theme^="pc98"]) .form-check-input[type="checkbox"]:not([role="switch"])', css)
        self.assertIn('html:not([data-theme^="pc98"]) .form-switch .form-check-input', css)
        self.assertIn('html[data-theme^="pc98"] .axScrubberSvg {\n    shape-rendering: crispEdges;\n}', css)
        # PC-98 Dark scrubber buttons use high-contrast native border (--pc98-field-muted #99bbdd),
        # never black #000000 (--pc98-frame) against #003388 card header.
        self.assertIn('html[data-theme="pc98-dark"] .axScrubberBtn {\n    border-color: var(--pc98-field-muted);\n}', css)
        self.assertGreaterEqual(_contrast("#99bbdd", "#003388"), 3.0)
        self.assertGreaterEqual(_contrast("#99bbdd", "#002266"), 3.0)


class AccessibilityPauseAndLoaderCssTests(unittest.TestCase):
    def test_pa_hidden_reduced_motion_forced_colors_mobile_and_loaders(self):
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertIn("@supports not (transition-timing-function: linear(0, 1))", css)
        self.assertIn("@media (min-resolution: 1.15dppx) and (max-resolution: 1.375dppx)", css)
        self.assertIn("--ax-px: 0.8px;", css)

        # Hidden-tab zero-CPU pause covers every running animation.
        for selector in (
            "html.pa-hidden .axJobCard.axJobRunning::before",
            "html.pa-hidden .axPlaying .axAuditionEq i",
            "html.pa-hidden .axVfdBar",
            "html.pa-hidden .axVfdDot",
            "html.pa-hidden .axLdPress i",
            "html.pa-hidden .axPressHead",
            "html.pa-hidden .axAstroHand",
            "html.pa-hidden .axSparkLayer.axBurst .axSpark",
            "html.pa-hidden .spinner-border",
            "html.pa-hidden .spinner-border::before",
            "html.pa-hidden .spinner-border::after",
            "html.pa-hidden .fa-spinner.fa-spin",
        ):
            self.assertIn(selector, css)
        self.assertIn("animation-play-state: paused !important;", css)
        # Inline VFD spinner uses compositor-only transform, never background-size keyframes.
        self.assertNotIn("background-size:", "\n".join(re.findall(r"@keyframes[^{]*\{(.*?)\n\}", css, flags=re.S)))
        # Phone-layout #casting-summary parity, flex-wrap odometer mirror, PC-98 sharp corners, and clean DotGothic16 digits.
        self.assertIn("#casting-summary + .axOdoMirror {\n        display: block;\n        margin-bottom: 0.5rem;\n    }", css)
        self.assertIn("flex-wrap: wrap;", css)
        self.assertIn('html[data-theme^="pc98"] .axOdoCol::after {\n    display: none;\n}', css)
        self.assertIn('html[data-theme^="pc98"] .axJobCard.axJobRunning::after {\n    display: none;\n}', css)
        self.assertIn(
            'html[data-theme^="pc98"] :is(#voices-tab, #designer-tab, #editor-tab, #audio-tab, #training-tab, #voicelab-tab) .spinner-border {\n    border-radius: 0 !important;\n}',
            css,
        )
        self.assertIn(".btn-group.axSegHost > .axSegThumb + .btn {", css)
        self.assertIn("margin-left: 0;", css)

        rm_block = css[css.index("@media (prefers-reduced-motion: reduce)") :]
        rm_rail = re.search(
            r"\.axJobCard\.axJobRunning::before\s*\{([^}]*)\}",
            rm_block,
        )
        self.assertIsNotNone(rm_rail)
        self.assertIn("animation: none !important;", rm_rail.group(1))
        self.assertIn("transition-duration: 0.01ms !important;", rm_block)
        self.assertIn('html[data-reduced-motion="true"]', rm_block)
        dm_rail = re.search(
            r'html\[data-reduced-motion="true"\]\s+\.axJobCard\.axJobRunning::before\s*\{([^}]*)\}',
            rm_block,
        )
        self.assertIsNotNone(dm_rail)
        self.assertIn("animation: none !important;", dm_rail.group(1))

        # Active job border sits outside .tp-wrap contents so PC-98 outline and kento marks never overlap text.
        self.assertIn("outline-offset: 4px;", css)
        self.assertIn("top: -5px;", css)

        fc_block = css[css.index("@media (forced-colors: active)") :]
        self.assertIn("1px solid CanvasText !important", fc_block)
        self.assertIn("background-color: Highlight !important;", fc_block)
        self.assertIn("HighlightText !important", fc_block)
        self.assertIn("forced-color-adjust: none;", fc_block)
        self.assertIn(".axOdoCol::before {\n        display: none !important;", fc_block)
        self.assertIn(
            ":is(#voices-tab, #designer-tab, #editor-tab, #audio-tab, #training-tab, #voicelab-tab) .spinner-border::after {\n        background: CanvasText !important;\n        forced-color-adjust: none;\n    }",
            fc_block,
        )
        for fc_sel in (
            ".axVfdBar",
            ".axVfdDot",
            ".axLdPress i",
            ".axPressHead",
            ".axAuditionEq i",
            ".axBayLed",
            ".axJobCard.axJobRunning::before",
            ".spinner-border",
        ):
            self.assertIn(fc_sel, fc_block)

        # Three pure-CSS mini-instrument loaders + preserved .spinner-border selector.
        for cls in (".axLoaderStage", ".axLdVfd", ".axLdPress", ".axAstroSvg", ".spinner-border"):
            self.assertIn(cls, css)
        self.assertIn("@media (max-width: 575px)", css)


class MicroInteractionsNodeBehaviorTests(unittest.TestCase):
    def test_js_runtime_contracts_in_node_vm(self):
        script = r"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const code = fs.readFileSync(process.argv[1], 'utf8');

class FakeClassList {
    constructor(el) {
        this._el = el;
        this._set = new Set();
    }
    _sync(str) {
        this._set = new Set(String(str || '').split(/\s+/).filter(Boolean));
    }
    add(...names) {
        for (const n of names) { if (n) { this._set.add(n); } }
    }
    remove(...names) {
        for (const n of names) { this._set.delete(n); }
    }
    toggle(name, force) {
        if (force === undefined) {
            if (this._set.has(name)) { this._set.delete(name); return false; }
            this._set.add(name); return true;
        }
        if (force) { this._set.add(name); return true; }
        this._set.delete(name); return false;
    }
    contains(name) { return this._set.has(name); }
    get length() { return this._set.size; }
    [Symbol.iterator]() { return this._set.values(); }
    item(i) { return Array.from(this._set)[i] || null; }
    toString() { return Array.from(this._set).join(' '); }
}

function makeStyle() {
    const props = new Map();
    return new Proxy({
        setProperty(k, v) { props.set(k, String(v)); },
        getPropertyValue(k) { return props.get(k) || ''; },
        _props: props,
    }, {
        get(target, prop) {
            if (prop in target) { return target[prop]; }
            return props.get(String(prop)) || '';
        },
        set(target, prop, value) {
            props.set(String(prop), String(value));
            return true;
        },
    });
}

class FakeNode {
    constructor(tag, ns = '') {
        this.nodeType = 1;
        this.tagName = String(tag).toUpperCase();
        this.namespaceURI = ns;
        this.attrs = new Map();
        this.classList = new FakeClassList(this);
        this.dataset = {};
        this.style = makeStyle();
        this.children = [];
        this.parentNode = null;
        this.listeners = new Map();
        this.hidden = false;
        this._text = '';
        this.rect = { left: 0, top: 0, width: 100, height: 32 };
        this.clientWidth = 320;
        this.offsetWidth = 100;
        // Audio defaults
        this.paused = true;
        this.ended = false;
        this.muted = false;
        this.volume = 1;
        this.currentTime = 0;
        this.duration = 40;
    }
    get id() { return this.attrs.get('id') || ''; }
    set id(v) { this.attrs.set('id', String(v)); }
    get className() { return this.classList.toString(); }
    set className(v) { this.classList._sync(v); }
    get parentElement() { return this.parentNode; }
    get firstChild() { return this.children[0] || null; }
    get firstElementChild() { return this.children[0] || null; }
    get nextSibling() {
        if (!this.parentNode) { return null; }
        const idx = this.parentNode.children.indexOf(this);
        return idx >= 0 ? (this.parentNode.children[idx + 1] || null) : null;
    }
    get previousElementSibling() {
        if (!this.parentNode) { return null; }
        const idx = this.parentNode.children.indexOf(this);
        for (let i = idx - 1; i >= 0; i--) {
            if (this.parentNode.children[i].nodeType === 1) { return this.parentNode.children[i]; }
        }
        return null;
    }
    get textContent() {
        if (this.children.length === 0) { return this._text; }
        return this.children.map((c) => c.textContent).join('');
    }
    set textContent(v) {
        this.children = [];
        this._text = String(v);
    }
    setAttribute(k, v) {
        this.attrs.set(k, String(v));
        if (k === 'class') { this.classList._sync(v); }
        if (k === 'id') { this.attrs.set('id', String(v)); }
    }
    getAttribute(k) { return this.attrs.has(k) ? this.attrs.get(k) : null; }
    removeAttribute(k) { this.attrs.delete(k); }
    appendChild(child) {
        if (child.parentNode) { child.remove(); }
        child.parentNode = this;
        this.children.push(child);
        return child;
    }
    insertBefore(child, ref) {
        if (child.parentNode) { child.remove(); }
        child.parentNode = this;
        const idx = ref ? this.children.indexOf(ref) : -1;
        if (idx < 0) { this.children.push(child); }
        else { this.children.splice(idx, 0, child); }
        return child;
    }
    remove() {
        if (!this.parentNode) { return; }
        const idx = this.parentNode.children.indexOf(this);
        if (idx >= 0) { this.parentNode.children.splice(idx, 1); }
        this.parentNode = null;
    }
    addEventListener(type, fn) {
        if (!this.listeners.has(type)) { this.listeners.set(type, []); }
        this.listeners.get(type).push(fn);
    }
    dispatch(type, ev = {}) {
        const list = this.listeners.get(type) || [];
        for (const fn of list) { fn(ev); }
    }
    getBoundingClientRect() { return this.rect; }
    play() { this.paused = false; this.ended = false; this.dispatch('play'); return Promise.resolve(); }
    pause() { this.paused = true; this.dispatch('pause'); }
    matches(sel) {
        for (const part of sel.split(',')) {
            const p = part.trim();
            if (!p) { continue; }
            if (p.startsWith('#') && this.id === p.slice(1)) { return true; }
            if (p.startsWith('.') && this.classList.contains(p.slice(1))) { return true; }
            if (p === '[aria-pressed="true"]' && this.getAttribute('aria-pressed') === 'true') { return true; }
            if (p === '[aria-selected="true"]' && this.getAttribute('aria-selected') === 'true') { return true; }
            if (p === '[aria-current="true"]' && this.getAttribute('aria-current') === 'true') { return true; }
            if (p === '[aria-invalid="true"]' && this.getAttribute('aria-invalid') === 'true') { return true; }
            if (p === '[data-ax-scrubber="true"]' && this.dataset.axScrubber === 'true') { return true; }
            if (p === '[data-ax-confirm="copy"]' && this.getAttribute('data-ax-confirm') === 'copy') { return true; }
            if (p === '[data-ax-confirm="download"]' && this.getAttribute('data-ax-confirm') === 'download') { return true; }
            if (p === '[data-ax-confirm="save"]' && this.getAttribute('data-ax-confirm') === 'save') { return true; }
            if (p === '[data-ax-segmented]' && this.getAttribute('data-ax-segmented') !== null) { return true; }
            if (p === '[data-config-save-action]' && this.getAttribute('data-config-save-action') !== null) { return true; }
            if (p === '.tp-indeterminate' && this.classList.contains('tp-indeterminate')) { return true; }
            if (p === '.bg-success' && this.classList.contains('bg-success')) { return true; }
            if (p === '.bg-danger' && this.classList.contains('bg-danger')) { return true; }
            if (p === '.bg-warning' && this.classList.contains('bg-warning')) { return true; }
            if (p === '.pa-hidden' && this.classList.contains('pa-hidden')) { return true; }
            if (p === '[type="checkbox"]' && this.getAttribute('type') === 'checkbox') { return true; }
            if (p === '[role="switch"]' && this.getAttribute('role') === 'switch') { return true; }
            if (p === '.form-switch' && this.classList.contains('form-switch')) { return true; }
            if (p === '.axDropZone' && this.classList.contains('axDropZone')) { return true; }
            if (p === '[data-ax-job-card]' && this.getAttribute('data-ax-job-card') !== null) { return true; }
            if (p.startsWith('[for="') && p.endsWith('"]')) {
                const want = p.slice(6, -2).replace(/\\(["\\])/g, '$1');
                if (this.getAttribute('for') === want) { return true; }
            }
            if (p === '[role="tab"]' && this.getAttribute('role') === 'tab') { return true; }
            if (p === 'button' && this.tagName === 'BUTTON') { return true; }
            if (p === 'a' && this.tagName === 'A') { return true; }
            if (p === '.btn' && this.classList.contains('btn')) { return true; }
            if (/^[a-zA-Z]+$/.test(p) && this.tagName === p.toUpperCase()) { return true; }
            if (p.includes('audio') && this.tagName === 'AUDIO') { return true; }
        }
        return false;
    }
    closest(sel) {
        let cur = this;
        while (cur) {
            if (cur.matches(sel)) { return cur; }
            cur = cur.parentNode;
        }
        return null;
    }
    querySelectorAll(sel) {
        const out = [];
        const walk = (n) => {
            for (const c of n.children) {
                if (c.matches(sel)) { out.push(c); }
                walk(c);
            }
        };
        walk(this);
        return out;
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

const observers = [];
class FakeMutationObserver {
    constructor(cb) { this.cb = cb; this.connected = false; this.target = null; this.takeCount = 0; observers.push(this); }
    observe(target, opts) { this.target = target; this.opts = opts; this.connected = true; }
    disconnect() { this.connected = false; }
    takeRecords() { this.takeCount += 1; return []; }
}

const rootEl = new FakeNode('html');
const bodyEl = new FakeNode('body');
const mainEl = new FakeNode('main');
mainEl.id = 'app-main';
bodyEl.appendChild(mainEl);
rootEl.appendChild(bodyEl);

const docListeners = new Map();
const winListeners = new Map();
let reducedMatches = false;

const sandbox = {
    console,
    Math,
    Number,
    String,
    Array,
    Object,
    Boolean,
    Set,
    Map,
    WeakMap,
    Promise,
    setTimeout,
    clearTimeout,
    MutationObserver: FakeMutationObserver,
    document: {
        readyState: 'complete',
        hidden: false,
        activeElement: null,
        documentElement: rootEl,
        body: bodyEl,
        createElement: (tag) => new FakeNode(tag),
        createElementNS: (ns, tag) => new FakeNode(tag, ns),
        querySelector: (sel) => rootEl.querySelector(sel),
        querySelectorAll: (sel) => rootEl.querySelectorAll(sel),
        getElementById: (id) => rootEl.querySelector('#' + id),
        addEventListener(type, fn) {
            if (!docListeners.has(type)) { docListeners.set(type, []); }
            docListeners.get(type).push(fn);
        },
        dispatch(type, ev = {}) {
            for (const fn of (docListeners.get(type) || [])) { fn(ev); }
        },
    },
    window: {
        matchMedia: () => ({ matches: reducedMatches }),
        addEventListener(type, fn) {
            if (!winListeners.has(type)) { winListeners.set(type, []); }
            winListeners.get(type).push(fn);
        },
        removeEventListener(type, fn) {
            const list = winListeners.get(type);
            if (!list) { return; }
            const idx = list.indexOf(fn);
            if (idx >= 0) { list.splice(idx, 1); }
        },
    },
};
sandbox.window.document = sandbox.document;
vm.createContext(sandbox);
vm.runInContext(code, sandbox);

const api = sandbox.window.AlexandriaMicro;
assert(api, 'window.AlexandriaMicro must be defined');
assert.deepStrictEqual(Array.from(api.THEMES), ['light', 'night', 'super-night', 'leek', 'bread', 'cyberpunk', 'pc98', 'pc98-dark']);

// 1. Speech-cadence envelope & 5-path 112-spire scrubber
const env1 = api.buildSpeechEnvelope('voice_a.wav');
const env2 = api.buildSpeechEnvelope('voice_b.wav');
assert.strictEqual(env1.length, 112);
assert.strictEqual(JSON.stringify(env1), JSON.stringify(api.buildSpeechEnvelope('voice_a.wav')), 'deterministic per seed');
assert.notStrictEqual(JSON.stringify(env1), JSON.stringify(env2), 'distinct clips produce distinct cadence');
const customEnv = api.buildSpeechEnvelope('x', [NaN, -5, 0.5, 9.9, Infinity]);
assert.strictEqual(customEnv.length, 112);
assert(customEnv.every((s) => s.peak >= 0.05 && s.peak <= 0.98 && s.rms > 0));
const paths = api.buildWaveformPathStrings(env1);
assert(paths.dPeak.startsWith('M1,') && paths.dRms.startsWith('M1,') && paths.dDots.length > 0);

// 2. Audio scrubber upgrade, unique clipPath IDs, chunk-table skip, keyboard & volume controls
const host = new FakeNode('div');
mainEl.appendChild(host);
const a1 = new FakeNode('audio');
a1.id = 'design-preview-audio';
a1.setAttribute('aria-label', 'Voice preview');
a1.duration = 42;
const a2 = new FakeNode('audio');
a2.id = 'pronunciation-player';
a2.hidden = true;
a2.duration = NaN;
host.appendChild(a1);
host.appendChild(a2);

const ctrl1 = api.upgradeAudio(a1);
const ctrl2 = api.upgradeAudio(a2);
assert(ctrl1 && ctrl2);
assert.strictEqual(api.upgradeAudio(a1), ctrl1, 'upgradeAudio must be idempotent');
assert.strictEqual(a1.classList.contains('axAudioNative'), true);
assert.strictEqual(a1.getAttribute('tabindex'), '-1', 'hidden native audio must not trap keyboard focus');
assert.strictEqual(a1.getAttribute('aria-hidden'), 'true', 'hidden native audio must be hidden from AT');
assert.strictEqual(a1.inert, true, 'hidden native audio must be inert');
assert.strictEqual(ctrl1.wrap.hidden, false);
assert.strictEqual(ctrl2.wrap.hidden, true, 'hidden <audio> keeps scrubber hidden');
// .d-none class hides scrubber too
const aDnone = new FakeNode('audio');
aDnone.classList.add('d-none');
host.appendChild(aDnone);
const ctrlDnone = api.upgradeAudio(aDnone);
assert.strictEqual(ctrlDnone.wrap.hidden, true, 'd-none audio keeps scrubber hidden');
// Label resolution: <label for> (non-adjacent) with CSS.escape, preceding sibling <label>/<h5>
const escLblWrap = new FakeNode('div');
const escLbl = new FakeNode('label');
escLbl.setAttribute('for', 'aud"x');
escLbl.textContent = 'Escaped Voice';
escLblWrap.appendChild(escLbl);
const escWrap = new FakeNode('div');
const escAudio = new FakeNode('audio');
escAudio.id = 'aud"x';
escWrap.appendChild(escAudio);
mainEl.appendChild(escLblWrap);
mainEl.appendChild(escWrap);
let sawUnescaped = false;
const origQS = sandbox.document.querySelector;
sandbox.document.querySelector = (sel) => {
    if (sel === '[for="aud"x"]') { sawUnescaped = true; throw new Error('Invalid selector'); }
    return origQS(sel);
};
const escCtrl = api.upgradeAudio(escAudio);
sandbox.document.querySelector = origQS;
assert.strictEqual(sawUnescaped, false, 'resolveAudioLabel must escape audio id');
assert.strictEqual(escCtrl.stage.getAttribute('aria-label'), 'Escaped Voice', 'label[for] resolves audio name');
assert.strictEqual(escCtrl.playBtn.getAttribute('aria-label'), 'Escaped Voice', 'playBtn inherits resolved name');
const sibWrap = new FakeNode('div');
const sibHeading = new FakeNode('h5');
sibHeading.textContent = 'Your Audiobook';
const sibAudio = new FakeNode('audio');
sibWrap.appendChild(sibHeading);
sibWrap.appendChild(sibAudio);
mainEl.appendChild(sibWrap);
const sibCtrl = api.upgradeAudio(sibAudio);
assert.strictEqual(sibCtrl.stage.getAttribute('aria-label'), 'Your Audiobook', 'preceding heading names audio scrubber');
assert.strictEqual(sibCtrl.playBtn.getAttribute('aria-label'), 'Your Audiobook');
const clipIds = [ctrl1.wrap, ctrl2.wrap].map((w) => w.querySelector('clipPath').id);
assert.notStrictEqual(clipIds[0], clipIds[1], 'distinct clipPath IDs per scrubber');
assert.strictEqual(ctrl1.stage.getAttribute('role'), 'slider');
assert.strictEqual(ctrl1.stage.getAttribute('aria-valuemin'), '0');
assert.strictEqual(ctrl1.stage.getAttribute('aria-valuemax'), '100');
assert.strictEqual(ctrl1.stage.getAttribute('aria-label'), 'Voice preview');

// Keyboard seeking, upper clamping, activeElement guard, & NaN duration safety
let prevented = false;
ctrl1.stage.dispatch('keydown', { key: 'ArrowRight', preventDefault() { prevented = true; } });
assert.strictEqual(prevented, true);
assert(a1.currentTime > 0, 'ArrowRight seeks forward');
const beforePgUp = a1.currentTime;
ctrl1.stage.dispatch('keydown', { key: 'PageUp', preventDefault() {} });
assert(a1.currentTime > beforePgUp, 'PageUp seeks forward by bigStep');
ctrl1.seekToFraction(1.8);
assert.strictEqual(a1.currentTime, 42, 'seekToFraction must clamp > 1');
assert.strictEqual(ctrl1.stage.getAttribute('aria-valuenow'), '100');
sandbox.document.activeElement = ctrl1.stage;
a1.currentTime = 0;
ctrl1.updateUI();
assert.strictEqual(ctrl1.stage.getAttribute('aria-valuenow'), '100', 'activeElement guard keeps keyboard slider value');
sandbox.document.activeElement = null;
ctrl1.stage.dispatch('keydown', { key: 'End', preventDefault() {} });
assert.strictEqual(a1.currentTime, 42);
assert.strictEqual(ctrl1.stage.getAttribute('aria-valuenow'), '100');
ctrl1.stage.dispatch('keydown', { key: 'Home', preventDefault() {} });
assert.strictEqual(a1.currentTime, 0);
assert.strictEqual(ctrl1.stage.getAttribute('aria-valuenow'), '0');
assert(!ctrl2.wrap.querySelector('.axBayCur').textContent.includes('NaN'), 'NaN duration must not render NaN');
assert(!api.formatTimecode(5, NaN).includes('NaN'), 'formatTimecode must guard NaN duration');

// Window drag listeners attach only on pointerdown and detach on pointerup and pointercancel
const pmCount = () => (winListeners.get('pointermove') || []).length;
const puCount = () => (winListeners.get('pointerup') || []).length;
const pcCount = () => (winListeners.get('pointercancel') || []).length;
assert.strictEqual(pmCount(), 0, 'upgradeAudio must not leak window pointermove listeners');
assert.strictEqual(puCount(), 0, 'upgradeAudio must not leak window pointerup listeners');
ctrl1.stage.dispatch('pointerdown', { clientX: 20 });
assert.strictEqual(pmCount(), 1);
assert.strictEqual(puCount(), 1);
assert.strictEqual(pcCount(), 1);
for (const fn of [...(winListeners.get('pointercancel') || [])]) { fn({}); }
assert.strictEqual(pmCount(), 0, 'pointercancel must clean up window pointermove listener');
assert.strictEqual(puCount(), 0, 'pointercancel must clean up window pointerup listener');
assert.strictEqual(pcCount(), 0, 'pointercancel must clean up window pointercancel listener');

// Play/Pause & Volume cycle
ctrl1.playBtn.dispatch('click');
assert.strictEqual(a1.paused, false);
assert.strictEqual(ctrl1.wrap.classList.contains('axPlaying'), true);
assert.strictEqual(ctrl1.playBtn.getAttribute('aria-pressed'), 'true');
ctrl1.playBtn.dispatch('click');
assert.strictEqual(a1.paused, true);
assert.strictEqual(ctrl1.wrap.classList.contains('axPlaying'), false);

ctrl1.volBtn.dispatch('click');
assert.strictEqual(a1.muted, true);
assert.strictEqual(ctrl1.volBtn.dataset.axVol, '0');
ctrl1.volBtn.dispatch('click');
assert.strictEqual(a1.muted, false);
assert.strictEqual(a1.volume, 0.35);
assert.strictEqual(ctrl1.volBtn.dataset.axVol, '1');

// Bulk chunk table rows must be skipped by default (#4009 protection)
const tbody = new FakeNode('tbody');
tbody.id = 'chunks-table-body';
const rowAudio = new FakeNode('audio');
rowAudio.className = 'chunk-audio';
tbody.appendChild(rowAudio);
mainEl.appendChild(tbody);
assert.strictEqual(api.upgradeAudio(rowAudio), null, 'chunk table audio skipped by default');

// 3. Split-flap odometer: clean textContent + DOM node reuse + sibling mirror
const odoEl = new FakeNode('div');
api.renderOdometer(odoEl, '069%', { hideLeadingZeros: true });
assert.strictEqual(odoEl.textContent, '069%', 'direct odometer must preserve exact textContent');
assert.strictEqual(odoEl.getAttribute('aria-label'), '69%');
const firstCols = odoEl.querySelectorAll('.axOdoCol');
assert.strictEqual(firstCols.length, 3);
assert.strictEqual(firstCols[0].style.visibility, 'hidden');
assert.strictEqual(firstCols[2].style.getPropertyValue('--axdigit'), '9');
api.renderOdometer(odoEl, '070%', { hideLeadingZeros: true });
assert.strictEqual(odoEl.textContent, '070%');
assert.strictEqual(odoEl.querySelectorAll('.axOdoCol')[2], firstCols[2], 'digit nodes reused for smooth roll');
assert.strictEqual(firstCols[1].style.getPropertyValue('--axdigit'), '7');
assert.strictEqual(firstCols[2].style.getPropertyValue('--axdigit'), '0');

// Sibling mirror keeps source textContent completely untouched
const counterWrap = new FakeNode('div');
const liveCounter = new FakeNode('b');
liveCounter.id = 'full-progress-value';
liveCounter.className = 'tp-value';
liveCounter.textContent = '64%';
counterWrap.appendChild(liveCounter);
mainEl.appendChild(counterWrap);
api.syncCounterMirror(liveCounter);
assert.strictEqual(liveCounter.textContent, '64%', 'source element textContent untouched');
assert.strictEqual(liveCounter.classList.contains('axOdoSrc'), true);
const mirror = liveCounter.nextSibling;
assert(mirror && mirror.classList.contains('axOdoMirror'));
assert.strictEqual(mirror.getAttribute('aria-hidden'), 'true');
assert.strictEqual(mirror.textContent, '64%');
// Long prose or empty text disables mirror cleanly without redundant classList.remove writes
liveCounter.textContent = '';
api.syncCounterMirror(liveCounter);
assert.strictEqual(mirror.hidden, true);
assert.strictEqual(liveCounter.classList.contains('axOdoSrc'), false);
let redundantRemoveCalls = 0;
const origRemove = liveCounter.classList.remove.bind(liveCounter.classList);
liveCounter.classList.remove = (...names) => { redundantRemoveCalls++; return origRemove(...names); };
api.syncCounterMirror(liveCounter);
assert.strictEqual(redundantRemoveCalls, 0, 'empty counter must not fire redundant classList.remove mutations');
// > 12 digits must not create an odometer mirror
liveCounter.textContent = '1234567890123';
api.syncCounterMirror(liveCounter);
assert.strictEqual(mirror.hidden, true, 'more than 12 digits must disable odometer mirror');

// 4. Active-job craft border & 100% completion micro-burst transition guard
const jobWrap = new FakeNode('div');
jobWrap.className = 'tp-wrap';
const jobVal = new FakeNode('b');
jobVal.className = 'tp-value';
jobVal.textContent = '50%';
const jobBar = new FakeNode('div');
jobBar.id = 'full-progress-bar';
jobBar.className = 'tp tp-craft-vfd';
jobBar.setAttribute('role', 'progressbar');
jobBar.dataset.tpState = 'done';
jobBar.setAttribute('aria-valuenow', '100');
const jobFill = new FakeNode('div');
jobFill.className = 'tp-fill';
jobBar.appendChild(jobFill);
jobWrap.appendChild(jobVal);
jobWrap.appendChild(jobBar);
mainEl.appendChild(jobWrap);

// Initial load already at done must NOT trigger a burst
assert.strictEqual(api.syncJobState(jobBar), 'done');
assert.strictEqual(jobWrap.classList.contains('axJobRunning'), false);
assert.strictEqual(jobWrap.classList.contains('axJobComplete'), true);
assert.strictEqual(jobVal.querySelector('.axSparkLayer'), null, 'no spurious burst on initial done');

// Transition running -> done triggers 12-spark burst once
jobBar.dataset.tpState = 'running';
jobBar.setAttribute('aria-valuenow', '64');
assert.strictEqual(api.syncJobState(jobBar), 'running');
assert.strictEqual(jobWrap.classList.contains('axJobRunning'), true);
jobBar.dataset.tpState = 'done';
jobBar.setAttribute('aria-valuenow', '100');
assert.strictEqual(api.syncJobState(jobBar), 'done');
assert.strictEqual(jobWrap.classList.contains('axJobRunning'), false);
assert.strictEqual(jobWrap.classList.contains('axJobComplete'), true);
const sparks = jobVal.querySelector('.axSparkLayer');
assert(sparks && sparks.children.length === 12 && sparks.classList.contains('axBurst'));

// Paused / failed / hidden job has zero running border, and .bg-danger/.bg-warning override numeric valuenow
jobBar.dataset.tpState = 'failed';
assert.strictEqual(api.syncJobState(jobBar), 'failed');
assert.strictEqual(jobWrap.classList.contains('axJobRunning'), false);
delete jobBar.dataset.tpState;
jobBar.setAttribute('aria-valuenow', '55');
jobFill.classList.add('bg-danger');
assert.strictEqual(api.syncJobState(jobBar), 'failed', '.bg-danger overrides numeric valuenow');
jobFill.classList.remove('bg-danger');
jobFill.classList.add('bg-warning');
assert.strictEqual(api.syncJobState(jobBar), 'paused', '.bg-warning overrides numeric valuenow');
jobFill.classList.remove('bg-warning');
jobBar.setAttribute('aria-valuenow', '100');
jobBar.dataset.tpState = 'paused';
assert.strictEqual(api.syncJobState(jobBar), 'paused');
assert.strictEqual(jobWrap.classList.contains('axJobRunning'), false);
jobBar.dataset.tpState = 'running';
jobWrap.hidden = true;
assert.strictEqual(api.syncJobState(jobBar), 'idle');
assert.strictEqual(jobWrap.classList.contains('axJobRunning'), false);
// Non-.tp-wrap bar inside .modal-body must NEVER add .axJobRunning to .modal-body
const modalBody = new FakeNode('div');
modalBody.className = 'modal-body';
const modalBar = new FakeNode('div');
modalBar.id = 'casting-review-progress';
modalBar.className = 'tp';
modalBar.setAttribute('role', 'progressbar');
modalBar.setAttribute('aria-valuenow', '40');
modalBody.appendChild(modalBar);
mainEl.appendChild(modalBody);
api.syncJobState(modalBar);
assert.strictEqual(modalBody.classList.contains('axJobRunning'), false, 'modal-body must not get axJobRunning');
assert.strictEqual(modalBody.classList.contains('axJobCard'), false, 'modal-body must not get axJobCard');

// 5. Reduced motion suppresses burst & shake
reducedMatches = true;
assert.strictEqual(api.triggerBurst(jobVal), false);
const badInput = new FakeNode('input');
api.shakeInvalid(badInput);
assert.strictEqual(badInput.classList.contains('axShaking'), false);
reducedMatches = false;
api.shakeInvalid(badInput);
assert.strictEqual(badInput.classList.contains('axShaking'), true);

// 6. Copy/Save/Download confirmations preserve localized button text
const copyBtn = new FakeNode('button');
copyBtn.textContent = 'Copy prompt';
api.confirmAction(copyBtn, 'copy');
assert.strictEqual(copyBtn.textContent, 'Copy prompt');
assert.strictEqual(copyBtn.classList.contains('axMorphDone'), true);
assert.strictEqual(copyBtn.dataset.axState, 'done');

const saveBtn = new FakeNode('button');
saveBtn.textContent = 'Save Configuration';
api.confirmAction(saveBtn, 'save');
assert.strictEqual(saveBtn.textContent, 'Save Configuration');
assert.strictEqual(saveBtn.classList.contains('axMorphBusy'), true);

const dlBtn = new FakeNode('button');
dlBtn.textContent = 'Download WAV';
api.confirmAction(dlBtn, 'download');
assert.strictEqual(dlBtn.textContent, 'Download WAV');
assert.strictEqual(dlBtn.classList.contains('axDlDrop'), true);

// Auto-wired delegated Save / Copy clicks use neutral ack/busy without false green .axMorphDone
const autoSaveBtn = new FakeNode('button');
autoSaveBtn.id = 'btn-design-save';
autoSaveBtn.textContent = 'Save Voice';
sandbox.document.dispatch('click', { target: autoSaveBtn });
assert.strictEqual(autoSaveBtn.classList.contains('axMorphBusy'), true);
assert.strictEqual(autoSaveBtn.classList.contains('axMorphDone'), false, 'auto-wired save must not flash false green done');
const autoCopyBtn = new FakeNode('button');
const autoCopyIco = new FakeNode('i');
autoCopyIco.className = 'fas fa-copy';
autoCopyBtn.appendChild(autoCopyIco);
sandbox.document.dispatch('click', { target: autoCopyBtn });
assert.strictEqual(autoCopyBtn.classList.contains('axMorphAck'), true);
assert.strictEqual(autoCopyBtn.classList.contains('axMorphDone'), false, 'auto-wired copy must use neutral ack');
const optInCopyBtn = new FakeNode('button');
optInCopyBtn.setAttribute('data-ax-confirm', 'copy');
sandbox.document.dispatch('click', { target: optInCopyBtn });
assert.strictEqual(optInCopyBtn.classList.contains('axMorphDone'), true, 'explicit data-ax-confirm opt-in sets axMorphDone');

// 7. Three pure-CSS mini-instrument loaders
const vfd = api.createLoader('vfd');
assert.strictEqual(vfd.querySelectorAll('.axVfdCol').length, 6);
assert.strictEqual(vfd.querySelectorAll('.axVfdDot').length, 6);
const press = api.createLoader('press');
assert.strictEqual(press.querySelector('.axLdPress').children.length, 16, '15 dots + 1 head');
const astro = api.createLoader('astrolabe');
assert(astro.querySelector('.axAstroSvg') && astro.querySelector('.axAstroHand'));

// 8. Segmented highlight thumb positioning & no-layout-read guard on unrelated class mutations
const seg = new FakeNode('div');
seg.setAttribute('data-ax-segmented', '1');
seg.rect = { left: 10, top: 20, width: 200, height: 34 };
const b1 = new FakeNode('button');
b1.className = 'btn';
b1.rect = { left: 12, top: 22, width: 90, height: 30 };
const b2 = new FakeNode('button');
b2.className = 'btn active';
b2.rect = { left: 108, top: 22, width: 96, height: 30 };
seg.appendChild(b1);
seg.appendChild(b2);
mainEl.appendChild(seg);
assert.strictEqual(api.syncSegmented(seg), true);
const thumb = seg.querySelector('.axSegThumb');
assert(thumb && thumb.classList.contains('axSegReady'));
assert.strictEqual(thumb.style.getPropertyValue('--axsegx'), '98.0px');
assert.strictEqual(thumb.style.getPropertyValue('--axsegw'), '96.0px');

// Non-segmented action btn-group (no active button) must not inject .axSegThumb
const actionGrp = new FakeNode('div');
actionGrp.className = 'btn-group';
actionGrp.setAttribute('role', 'group');
actionGrp.appendChild(new FakeNode('button'));
actionGrp.appendChild(new FakeNode('button'));
assert.strictEqual(api.syncSegmented(actionGrp), false);
assert.strictEqual(actionGrp.querySelector('.axSegThumb'), null, 'inactive btn-group must not get axSegThumb');

// Checkbox pop guard on role="switch" and .form-switch + nested drag depth tracking
const roleSwitch = new FakeNode('input');
roleSwitch.setAttribute('type', 'checkbox');
roleSwitch.setAttribute('role', 'switch');
roleSwitch.checked = true;
sandbox.document.dispatch('change', { type: 'change', target: roleSwitch });
assert.strictEqual(roleSwitch.classList.contains('axCheckPop'), false, 'role=switch must not get axCheckPop');
const bsSwitchWrap = new FakeNode('div');
bsSwitchWrap.className = 'form-switch';
const bsSwitch = new FakeNode('input');
bsSwitch.setAttribute('type', 'checkbox');
bsSwitch.checked = true;
bsSwitchWrap.appendChild(bsSwitch);
sandbox.document.dispatch('change', { type: 'change', target: bsSwitch });
assert.strictEqual(bsSwitch.classList.contains('axCheckPop'), false, '.form-switch checkbox must not get axCheckPop');
const plainCheck = new FakeNode('input');
plainCheck.setAttribute('type', 'checkbox');
plainCheck.checked = true;
sandbox.document.dispatch('change', { type: 'change', target: plainCheck });
assert.strictEqual(plainCheck.classList.contains('axCheckPop'), true, 'regular checkbox gets axCheckPop on change');

const dropZone = new FakeNode('div');
dropZone.className = 'axDropZone';
sandbox.document.dispatch('dragenter', { target: dropZone });
sandbox.document.dispatch('dragenter', { target: dropZone });
sandbox.document.dispatch('dragleave', { target: dropZone });
assert.strictEqual(dropZone.classList.contains('axDragOver'), true, 'nested dragleave must keep axDragOver while depth > 0');
sandbox.document.dispatch('dragleave', { target: dropZone });
assert.strictEqual(dropZone.classList.contains('axDragOver'), false, 'final dragleave clears axDragOver');

// 9. Visibility pause/resume disconnects main MutationObserver on document.hidden
const mainObs = observers.find((o) => o.target === mainEl);
assert(mainObs && mainObs.connected, 'main MutationObserver active while visible');
// Text-node addition on counter observed by mainObserver must update mirror
liveCounter.textContent = '42%';
mainObs.cb([{ type: 'childList', target: liveCounter, addedNodes: [{ nodeType: 3, textContent: '42%' }], removedNodes: [] }]);
assert.strictEqual(mirror.hidden, false, 'text-node childList mutation must sync counter mirror');
assert.strictEqual(mirror.textContent, '42%');
// init() must be idempotent (no duplicate document/window listeners)
const clickBefore = (docListeners.get('click') || []).length;
api.init();
assert.strictEqual((docListeners.get('click') || []).length, clickBefore, 'init must not attach duplicate listeners');

// Self-mutation guard: observer ignores .axSegThumb / .axOdoMirror mutations & both refresh() and cb drain takeRecords()
const beforeTake = mainObs.takeCount;
api.refresh();
assert(mainObs.takeCount > beforeTake, 'refresh must drain MutationObserver queue via takeRecords()');
const thumbStyleSpy = thumb.style._props;
let setCount = 0;
const origSetProp = thumb.style.setProperty;
thumb.style.setProperty = (k, v) => { setCount++; return origSetProp.call(thumb.style, k, v); };
api.syncSegmented(seg);
assert.strictEqual(setCount, 0, 'syncSegmented must not rewrite unchanged thumb geometry');
const beforeCbTake = mainObs.takeCount;
mainObs.cb([{ type: 'attributes', target: thumb }, { type: 'attributes', target: mirror.firstElementChild || mirror }]);
assert.strictEqual(setCount, 0, 'mainObserver must ignore internal micro-interaction nodes');
assert(mainObs.takeCount > beforeCbTake, 'observer callback must drain MutationObserver queue via takeRecords()');

// Unrelated class mutation inside segmented group must not trigger getBoundingClientRect()
let segRectReads = 0;
const origSegRect = seg.getBoundingClientRect.bind(seg);
seg.getBoundingClientRect = () => { segRectReads++; return origSegRect(); };
b2.classList.add('axStamping');
mainObs.cb([{ type: 'attributes', attributeName: 'class', target: b2 }]);
assert.strictEqual(segRectReads, 0, 'unrelated class mutation inside segmented group must skip layout read');
b2.classList.remove('active');
b1.classList.add('active');
mainObs.cb([{ type: 'attributes', attributeName: 'class', target: b1 }]);
assert.strictEqual(segRectReads, 1, 'active tab change inside segmented group must reposition thumb');

sandbox.document.hidden = true;
sandbox.document.dispatch('visibilitychange');
assert.strictEqual(api.isPaused(), true);
assert.strictEqual(mainObs.connected, false, 'observer paused when tab hidden');
const obsCountBeforeHidden = observers.length;
api.pause();
sandbox.document.hidden = true;
api.init();
// Calling refresh/startObservers while hidden must not attach a new active mainObserver
assert.strictEqual(observers.filter((o) => o.target === mainEl && o.connected).length, 0, 'hidden page must not connect mainObserver');
assert(observers.length >= obsCountBeforeHidden);
sandbox.document.hidden = false;
sandbox.document.dispatch('visibilitychange');
assert.strictEqual(api.isPaused(), false);
const reconnected = observers.filter((o) => o.target === mainEl && o.connected);
assert(reconnected.length === 1, 'observer resumed when tab visible');

process.exit(0);
"""
        proc = subprocess.run(
            ["node", "-e", script, str(JS_PATH)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(0, proc.returncode, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
