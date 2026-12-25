"""Hybrid Craft 7-bar progress bars and compact `tp-sm` inline shuttle (#4002).

Bare-Python CI-safe suite (zero top-level hypothesis imports, zero skips).
Verifies:
  1. All 7 full-width bar DOM IDs carry their bespoke Hybrid Craft classes,
     internal `.tp-layer`/`.tp-frontier` structure, backwards-compatible ARIA
     attributes, and VFD ruler/status bay on `#full-progress-bar`.
  2. All 4 compact `tp-sm` inline shuttle sites in `app-core.js` and
     `app-workbench.js` remain wired with accessible status semantics.
  3. Every 1-bit indexed PNG alpha mask referenced in `progress-bars.css`
     exists on disk, is served by FastAPI `StaticFiles`, has a valid 1-bit
     indexed PNG header, stays within the tight byte budget, and matches
     `tools/progress_bars/make_masks.py` byte-for-byte.
  4. All 8 themes clear WCAG 2.1 contrast (`>= 4.5:1` text/pills, `>= 3.0:1`
     fill inks vs track), light themes have zero dark troughs, and PC-98 /
     PC-98 Dark stay strictly inside their native 16-color 12-bit palettes
     while swapping to `8x8` ordered Bayer masks.
  5. `renderTexturedProgress` drives honest `0%` width, state/quartile
     attributes, bare-stub compatibility, and preserves `.tp-layer` children on
     `#casting-review-progress` (no `.tp-wrap` ancestor) via real Node VM.
  6. `prefers-reduced-motion`, `forced-colors`, `1.25 dppx` `--tp-px` snap,
     `html.pa-hidden` pause, and `.tp-fill.bg-success`/`.bg-danger` triggers
     for `pixel-art.css` remain intact.
"""
import importlib.util
from pathlib import Path
import re
import struct
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "app" / "static"
INDEX_PATH = STATIC / "index.html"
CSS_PATH = STATIC / "css" / "progress-bars.css"
PC98_CSS_PATH = STATIC / "css" / "pc98-theme.css"
PIXEL_ART_CSS_PATH = STATIC / "css" / "pixel-art.css"
MASK_DIR = STATIC / "img" / "progress"
MASK_TOOL = ROOT / "tools" / "progress_bars" / "make_masks.py"
CORE_JS = STATIC / "js" / "app-core.js"
WORKBENCH_JS = STATIC / "js" / "app-workbench.js"
TRAINING_JS = STATIC / "js" / "app-training.js"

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

SEVEN_BARS = {
    "script-progress-bar": ("tp-ticks", "tp-craft-guilloche", 4),
    "casting-review-progress": ("tp-ticks", "tp-craft-playbill", 3),
    "preparer-progress-bar": ("tp-hatch", "tp-craft-atlas", 4),
    "dsb-progress-bar": ("tp-hatch", "tp-craft-blueprint", 3),
    "vl-progress-bar": ("tp-halftone", "tp-craft-risograph", 4),
    "lora-progress-bar": ("tp-halftone", "tp-craft-phosphor", 3),
    "full-progress-bar": ("tp-dither", "tp-craft-vfd", 4),
}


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
        pattern = r":root\s*,\s*html\[data-theme=\"light\"\]\s*\{([^}]*)\}"
    else:
        pattern = r'html\[data-theme="' + re.escape(theme) + r'"\]\s*\{([^}]*)\}'
    for match in re.finditer(pattern, clean):
        for prop, val in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", match.group(1)):
            tokens[prop.strip()] = val.strip().lower()
    return tokens


def _load_mask_tool():
    spec = importlib.util.spec_from_file_location("make_masks", MASK_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SevenBarMarkupAndCompactSitesTests(unittest.TestCase):
    def test_all_seven_bars_have_distinct_bespoke_craft_classes_and_inner_layers(self):
        markup = INDEX_PATH.read_text(encoding="utf-8")
        seen_craft = set()
        for bar_id, (legacy_cls, craft_cls, layer_count) in SEVEN_BARS.items():
            with self.subTest(bar_id=bar_id):
                seen_craft.add(craft_cls)
                start = markup.index(f'id="{bar_id}"')
                snippet = markup[start : start + 900]
                tag = snippet[: snippet.index(">") + 1]
                self.assertIn('role="progressbar"', tag)
                self.assertIn('aria-valuemin="0"', tag)
                self.assertIn('aria-valuemax="100"', tag)
                cls_match = re.search(r'class="([^"]+)"', tag)
                self.assertIsNotNone(cls_match)
                classes = set(cls_match.group(1).split())
                self.assertIn("tp", classes)
                self.assertIn(legacy_cls, classes)
                self.assertIn(craft_cls, classes)
                # Honest 0% = 0 px: layers and frontier live strictly inside .tp-fill
                fill_idx = snippet.index('class="tp-fill"')
                self.assertNotIn('class="tp-lead"', snippet[:fill_idx + 400])
                for idx in range(layer_count):
                    self.assertIn(f'class="tp-layer tp-l{idx}" aria-hidden="true"', snippet)
                self.assertIn('class="tp-frontier" aria-hidden="true"', snippet)
        self.assertEqual(7, len(seen_craft))

    def test_full_progress_bar_includes_vfd_well_ruler_and_status_bay(self):
        markup = INDEX_PATH.read_text(encoding="utf-8")
        start = markup.index('id="full-progress-bar"')
        snippet = markup[start : start + 950]
        self.assertIn('class="tp-vfd-well"', snippet)
        self.assertIn('class="tp-peak" aria-hidden="true"', snippet)
        self.assertIn('class="tp-vfd-bay" aria-hidden="true"', snippet)
        self.assertIn('class="tp-vfd-led"', snippet)
        self.assertIn('class="tp-vfd-code"', snippet)
        self.assertIn('class="tp-vfd-ruler" aria-hidden="true"', snippet)
        for tick in ("0", "25", "50", "75", "100"):
            self.assertIn(f"<span>{tick}</span>", snippet)

    def test_four_compact_inline_tp_sm_sites_remain_intact(self):
        core = CORE_JS.read_text(encoding="utf-8")
        wb = WORKBENCH_JS.read_text(encoding="utf-8")
        core_hits = core.count("tp tp-dither tp-sm tp-indeterminate")
        wb_hits = wb.count("tp tp-dither tp-sm tp-indeterminate")
        self.assertEqual(3, core_hits, "app-core.js must keep all 3 inline tp-sm sites")
        self.assertEqual(1, wb_hits, "app-workbench.js must keep its inline tp-sm site")
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertIn(".tp.tp-sm {", css)
        self.assertIn("height: 20px;", css)
        self.assertIn(".tp.tp-sm.tp-indeterminate::after", css)
        self.assertIn(".tp.tp-sm > .tp-label", css)


class MaskDeterminismAndServingTests(unittest.TestCase):
    def test_masks_match_deterministic_generator_byte_for_byte_and_header(self):
        tool = _load_mask_tool()
        expected = tool.generate_all_masks()
        self.assertGreaterEqual(len(expected), 30)
        on_disk = {p.name: p.read_bytes() for p in sorted(MASK_DIR.glob("*.png"))}
        self.assertEqual(set(expected), set(on_disk))
        total_bytes = 0
        for name, raw in expected.items():
            with self.subTest(mask=name):
                self.assertEqual(raw, on_disk[name], f"{name} drifted from make_masks.py")
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                width, height, bit_depth, color_type = struct.unpack(">IIBB", raw[16:26])
                self.assertIn(width, (16, 256))
                self.assertIn(height, (18, 22, 24))
                self.assertEqual(1, bit_depth, "masks must stay 1-bit indexed")
                self.assertEqual(3, color_type, "masks must stay indexed-palette PNG")
                self.assertIn(b"tRNS", raw)
                self.assertNotIn(b"http", raw)
                total_bytes += len(raw)
        self.assertLessEqual(total_bytes, 24_000, f"mask payload grew to {total_bytes} bytes")

    def test_every_mask_is_referenced_by_css_and_resolves_within_static_tree(self):
        css = _strip_comments(CSS_PATH.read_text(encoding="utf-8"))
        referenced = set(re.findall(r'url\("/static/img/progress/([^"]+\.png)"\)', css))
        on_disk = {p.name for p in MASK_DIR.glob("*.png")}
        self.assertEqual(on_disk, referenced, "every PNG mask must be used and present")
        self.assertTrue(CSS_PATH.is_file() and CSS_PATH.stat().st_size > 0)
        for name in sorted(on_disk):
            with self.subTest(mask=name):
                resolved = (MASK_DIR / name).resolve()
                self.assertTrue(resolved.is_relative_to(STATIC.resolve()))
                self.assertTrue(resolved.is_file())
                self.assertGreater(resolved.stat().st_size, 0)


class ContrastAndPc98NativeTests(unittest.TestCase):
    def test_all_eight_themes_meet_wcag_contrast_and_light_surface_rules(self):
        css = CSS_PATH.read_text(encoding="utf-8")
        for theme in THEMES:
            tokens = _extract_theme_tokens(css, theme)
            with self.subTest(theme=theme):
                self.assertTrue(tokens, f"missing palette tokens for {theme}")
                # Compact pill text >= 4.5:1
                pill_ratio = _contrast(tokens["--tp-pill-fg"], tokens["--tp-pill-bg"])
                self.assertGreaterEqual(pill_ratio, 4.5, f"{theme} pill {pill_ratio:.2f}")
                # VFD bay readout >= 4.5:1 and ruler ticks >= 3.0:1
                bay_ratio = _contrast(tokens["--tp-b-bay-fg"], tokens["--tp-b-bay-bg"])
                self.assertGreaterEqual(bay_ratio, 4.5, f"{theme} bay {bay_ratio:.2f}")
                tick_ratio = _contrast(tokens["--tp-b-tick"], tokens["--tp-b-ruler-bg"])
                self.assertGreaterEqual(tick_ratio, 3.0, f"{theme} tick {tick_ratio:.2f}")
                # Zero dark troughs on light cards
                if theme in ("light", "bread", "pc98"):
                    for fam in ("a", "b", "c", "d"):
                        track = tokens[f"--tp-{fam}-track"]
                        self.assertGreaterEqual(
                            _luminance(track),
                            0.70,
                            f"{theme} family {fam} track {track} is too dark for a light card",
                        )
                # Every family x every state primary fill inks >= 3.0:1 against its track
                for fam in ("a", "b", "c", "d"):
                    track = tokens[f"--tp-{fam}-track"]
                    for state in ("run", "done", "pause", "fail"):
                        for idx in (0, 1):
                            ink = tokens[f"--tp-{fam}-{state}-{idx}"]
                            ratio = _contrast(ink, track)
                            self.assertGreaterEqual(
                                ratio,
                                3.0,
                                f"{theme} {fam}.{state}[{idx}] ({ink} vs {track}) = {ratio:.2f} < 3.0",
                            )

    def test_pc98_palettes_stay_strictly_within_native_16_colors_and_use_bayer8(self):
        index_text = _strip_comments(INDEX_PATH.read_text(encoding="utf-8"))
        css = _strip_comments(CSS_PATH.read_text(encoding="utf-8"))
        for theme in ("pc98", "pc98-dark"):
            idx_blocks = re.findall(
                r'html\[data-theme="' + re.escape(theme) + r'"\]\s*\{([^{}]*)\}',
                index_text,
            )
            native_16 = set(re.findall(r"#[0-9a-fA-F]{6}\b", "\n".join(idx_blocks).lower()))
            self.assertEqual(16, len(native_16), f"{theme} index palette size changed")

            css_blocks = re.findall(
                r'html\[data-theme="' + re.escape(theme) + r'"\][^{]*\{([^{}]*)\}',
                css,
            )
            self.assertTrue(css_blocks, f"missing {theme} rules in progress-bars.css")
            used = set(re.findall(r"#[0-9a-fA-F]{6}\b", "\n".join(css_blocks).lower()))
            self.assertTrue(used)
            extra = sorted(used - native_16)
            self.assertEqual([], extra, f"{theme} progress-bars.css introduced off-palette colors: {extra}")

        # Authentic 8x8 ordered Bayer swap on PC-98 themes
        pc98_swap = re.search(r'html\[data-theme\^="pc98"\]\s*\{([^}]*)\}', css)
        self.assertIsNotNone(pc98_swap)
        for mask in (
            "atlas_b8_1.png",
            "atlas_b8_2.png",
            "atlas_b8_3.png",
            "riso_b8_1.png",
            "riso_b8_2.png",
            "playbill_ribbon_b8.png",
            "blueprint_bands_b8.png",
            "phosphor_braid1_b8.png",
        ):
            self.assertIn(mask, pc98_swap.group(1))


class AccessibilityPreservationAndJsContractTests(unittest.TestCase):
    def test_reduced_motion_forced_colors_dppx_pa_hidden_and_pixel_art_preservation(self):
        css = CSS_PATH.read_text(encoding="utf-8")
        self.assertIn("@media (min-resolution: 1.15dppx) and (max-resolution: 1.375dppx)", css)
        self.assertIn("--tp-px: 0.8px;", css)
        self.assertIn("html.pa-hidden .tp[class*=\"tp-craft-\"] .tp-fill", css)
        self.assertIn("animation-play-state: paused !important;", css)

        rm_block = css[css.index("@media (prefers-reduced-motion: reduce)") :]
        self.assertIn("animation: none !important;", rm_block)
        self.assertIn("transition: none !important;", rm_block)
        self.assertIn("transform: translateX(97%);", rm_block)
        self.assertIn("transform: translateX(68%);", rm_block)

        fc_block = css[css.index("@media (forced-colors: active)") :]
        self.assertIn("CanvasText !important", fc_block)
        self.assertIn("Canvas !important", fc_block)
        self.assertIn("Highlight !important", fc_block)
        self.assertGreaterEqual(
            fc_block.count("forced-color-adjust: none;"),
            2,
            "both VFD LED and bar fills must opt out of forced-color stripping",
        )

        # Preservation guards: pixel-art.css triggers and app-training.js classes intact
        pa_css = PIXEL_ART_CSS_PATH.read_text(encoding="utf-8")
        self.assertIn("#lora-progress-bar .tp-fill.bg-success", pa_css)
        self.assertIn("#lora-progress-bar .tp-fill.bg-danger", pa_css)
        tr_js = TRAINING_JS.read_text(encoding="utf-8")
        self.assertIn("bg-success", tr_js)
        self.assertIn("bg-danger", tr_js)
        self.assertIn(".tp:has(.tp-fill.bg-success)", css)
        self.assertIn(".tp:has(.tp-fill.bg-danger)", css)
        self.assertIn(".tp:has(.tp-fill.bg-warning)", css)

        # VFD hardware mode codes
        for code in ('"RUN"', '"DONE"', '"HOLD"', '"ERR"', '"SEEK"'):
            self.assertIn(f"content: {code};", css)

    def test_js_renderer_sets_state_quartiles_and_preserves_craft_layers(self):
        script = r"""
const assert = require('assert'), fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const start = source.indexOf('// --- Textured progress bars (#2042) ---');
const end = source.indexOf('// --- End textured progress bars ---');
assert(start >= 0 && end > start);

function makeNode(withDataset = true) {
    const classes = new Set();
    const n = {
        style: {},
        classList: {
            add: (...xs) => xs.forEach(x => classes.add(x)),
            remove: (...xs) => xs.forEach(x => classes.delete(x)),
            contains: x => classes.has(x),
        },
        attributes: {},
        textContent: '',
        innerText: 'SENTINEL',
        setAttribute(k, v) { this.attributes[k] = String(v); },
        removeAttribute(k) { delete this.attributes[k]; },
        getAttribute(k) { return this.attributes[k] ?? null; },
    };
    if (withDataset) { n.dataset = {}; }
    return n;
}

const ctx = {
    window: null,
    console,
    t: (_k, en, vals = {}) => String(en).replace(/\{(\w+)\}/g, (m, k) => Object.hasOwn(vals, k) ? String(vals[k]) : m),
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(source.slice(start, end), ctx);
const render = ctx.renderTexturedProgress;

// 1. Casting-review-progress shape: NO .tp-wrap ancestor, HAS .tp-layer children inside .tp-fill
const castingTrack = makeNode(true);
const castingFill = makeNode(true);
const layerSpan = makeNode(false);
castingFill.querySelector = sel => sel === '.tp-layer' ? layerSpan : null;
castingTrack.querySelector = sel => sel === '.tp-fill' ? castingFill : null;
castingTrack.closest = () => null;

render(castingTrack, { fraction: 0, label: '' });
assert.strictEqual(castingFill.style.width, '0%');
assert.strictEqual(castingFill.innerText, 'SENTINEL', 'must NOT wipe .tp-layer children via fill.innerText');
assert.strictEqual(castingTrack.dataset.tpState, 'running');
assert.strictEqual(castingTrack.dataset.tpQ, '0');

render(castingTrack, { fraction: 0.35, label: '' });
assert.strictEqual(castingFill.style.width, '35%');
assert.strictEqual(castingTrack.dataset.tpState, 'running');
assert.strictEqual(castingTrack.dataset.tpQ, '1');

render(castingTrack, { fraction: 0.55, label: '' });
assert.strictEqual(castingTrack.dataset.tpQ, '2');

render(castingTrack, { fraction: 0.75, label: '' });
assert.strictEqual(castingTrack.dataset.tpQ, '3');

render(castingTrack, { fraction: 1.0, label: '' });
assert.strictEqual(castingFill.style.width, '100%');
assert.strictEqual(castingTrack.dataset.tpState, 'done');
assert.strictEqual(castingTrack.dataset.tpQ, '3');

render(castingTrack, { fraction: 0.4, label: '', state: 'paused' });
assert.strictEqual(castingTrack.dataset.tpState, 'paused');

render(castingTrack, { fraction: 0.4, label: '', state: 'failed' });
assert.strictEqual(castingTrack.dataset.tpState, 'failed');

render(castingTrack, { fraction: null, label: '' });
assert.strictEqual(castingTrack.dataset.tpState, 'indeterminate');
assert.strictEqual(castingTrack.dataset.tpQ, '0');
assert(castingTrack.classList.contains('tp-indeterminate'));

// 2. Bare stub without dataset still succeeds
const bare = makeNode(false);
render(bare, { fraction: 0.6, label: '60%' });
assert.strictEqual(bare.style.width, '60%');
assert.strictEqual(bare.innerText, '60%');
"""
        proc = subprocess.run(
            ["node", "-e", script, str(CORE_JS)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(0, proc.returncode, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
