"""The textured / Hybrid Craft progress component's CSS (#2042, upgraded in #4002).

Rules: every theme exposes its base `--tp-ink` / `--tp-ink-text` tokens in
`index.html`, the 7 bespoke Hybrid Craft progress bars and compact `tp-sm`
shuttle live in `app/static/css/progress-bars.css` with tiny local 1-bit PNG
alpha masks (no external CDN, no canvas, no JS animation loops), `0%` is
literally `0 px` (`padding-left: 0`), and nothing animates under
`prefers-reduced-motion`.
"""
import re
from pathlib import Path
import unittest

STATIC = Path(__file__).resolve().parent.parent / 'static'
INDEX = STATIC / 'index.html'
PROGRESS_CSS = STATIC / 'css/progress-bars.css'
BLOCK_START = '/* ── Textured progress bars (#2042'


def component_block():
    text = INDEX.read_text(encoding='utf-8')
    start = text.index(BLOCK_START)
    end = text.index('html:is([data-theme="bread"], [data-theme="leek"])', start)
    return text[start:end]


def declarations(rule_text):
    """A rule body as `{property: value}`, comments stripped, last value wins."""
    pairs = {}
    for chunk in re.sub(r'/\*.*?\*/', '', rule_text, flags=re.S).split(';'):
        if ':' in chunk:
            prop, value = chunk.split(':', 1)
            pairs[prop.strip()] = value.strip()
    return pairs


def rule(block, selector):
    """The declarations of the first rule whose selector list is exactly `selector`."""
    for match in re.finditer(r'([^{}]*)\{([^{}]*)\}', block):
        prelude = match.group(1)
        prelude = prelude[prelude.rfind('}') + 1:]
        prelude = re.sub(r'/\*.*?\*/', '', prelude, flags=re.S).strip()
        if prelude == selector:
            return match.group(2)
    raise AssertionError('no rule for %r' % selector)


class TexturedProgressCssTests(unittest.TestCase):
    def test_hybrid_craft_stylesheet_is_linked_and_defines_all_seven_bars(self):
        markup = INDEX.read_text(encoding='utf-8')
        self.assertIn('/static/css/progress-bars.css?v=__APP_BUILD__', markup)
        css = PROGRESS_CSS.read_text(encoding='utf-8')
        for craft in (
            'tp-craft-guilloche',
            'tp-craft-playbill',
            'tp-craft-atlas',
            'tp-craft-blueprint',
            'tp-craft-risograph',
            'tp-craft-phosphor',
            'tp-craft-vfd',
        ):
            with self.subTest(craft=craft):
                self.assertIn(f'.{craft} {{', css)

    def test_every_theme_defines_the_bar_ink_from_its_own_tokens(self):
        text = INDEX.read_text(encoding='utf-8')
        block = component_block()
        accents = {
            'light': '#0d6efd', 'night': '#6ea8fe', 'super-night': '#8ab4f8',
            'cyberpunk': '#00f0ff', 'bread': '#aa294d', 'leek': '#39c5bb',
            'pc98': '#0000cc', 'pc98-dark': '#66eeff',
        }
        for theme, accent in accents.items():
            with self.subTest(theme=theme):
                selector = (r'\n\s*html\[data-theme="%s"\]\s*\{([^{}]*)\}'
                            % theme) if theme != 'light' else r'\n\s*:root\s*\{([^{}]*)\}'
                bodies = re.findall(selector, text)
                self.assertTrue(bodies, theme)
                self.assertTrue(any(re.search(r'--accent:\s*%s;' % accent, body)
                                    for body in bodies),
                                'no %s --accent in %s' % (accent, bodies))

        self.assertIn('--tp-ink: var(--accent);', block)
        self.assertIn('--tp-ink: var(--cyber-cyan);', block)
        for texture, neon in (('dither', 'pink'), ('halftone', 'yellow'), ('hatch', 'cyan')):
            with self.subTest(texture=texture):
                self.assertIn('html[data-theme="cyberpunk"] .tp-%s { --tp-ink: var(--cyber-%s); }'
                              % (texture, neon), block)

    def test_pc98_themes_define_their_own_textured_progress_tokens(self):
        block = component_block()
        expected = {
            'pc98': {
                '--tp-ink': 'var(--accent)',
                '--tp-ink-text': '#ffffff',
                '--tp-dim': '.35',
                '--tp-dim-halftone': '.4',
            },
            'pc98-dark': {
                '--tp-ink': 'var(--accent)',
                '--tp-ink-text': '#000000',
                '--tp-dim': '.35',
                '--tp-dim-halftone': '.4',
            },
        }
        for theme, want in expected.items():
            with self.subTest(theme=theme):
                decls = declarations(rule(block, f'html[data-theme="{theme}"]'))
                for prop, value in want.items():
                    self.assertEqual(value, decls.get(prop), f'{theme} {prop}')

    def test_inline_component_block_names_no_literal_colour_outside_ink_text(self):
        in_comment = False
        for line in component_block().splitlines():
            stripped = line.strip()
            if in_comment:
                in_comment = '*/' not in stripped
                continue
            if stripped.startswith('/*'):
                in_comment = '*/' not in stripped
                continue
            for hexcode in re.findall(r'#[0-9a-fA-F]{3,8}\b', line):
                with self.subTest(line=line.strip(), colour=hexcode):
                    self.assertIn('--tp-ink-text:', line,
                                  'only the text colour on a solid fill may be literal')

    def test_honest_zero_width_and_square_corners(self):
        block = component_block()
        bar = rule(block, '.tp')
        self.assertIn('height: 28px;', bar)
        self.assertIn('border-radius: 0;', bar)
        self.assertIn('height: 20px;', rule(block, '.tp-sm'))
        self.assertIn('padding-left: 0;', rule(block, '.tp-fill'))
        css = PROGRESS_CSS.read_text(encoding='utf-8')
        self.assertIn('padding: 0;', css)
        self.assertIn('overflow: hidden;', css)

    def test_no_external_urls_or_canvas(self):
        css = PROGRESS_CSS.read_text(encoding='utf-8')
        stripped = re.sub(r'/\*.*?\*/', '', css, flags=re.S)
        self.assertNotRegex(stripped, r'https?:|//|@import')
        self.assertNotIn('<canvas', stripped)
        urls = re.findall(r'url\(["\']?([^)"\']+)["\']?\)', stripped)
        self.assertTrue(urls)
        for url in urls:
            self.assertTrue(url.startswith('/static/img/progress/'), url)
            self.assertTrue(url.endswith('.png'), url)

    def test_indeterminate_reduced_motion_and_forced_colors(self):
        block = component_block()
        self.assertIn('.tp-indeterminate::before { animation: tp-track-slide', block)
        self.assertIn('@keyframes tp-track-slide', block)
        reduced = block[block.index('@media (prefers-reduced-motion: reduce)'):]
        self.assertIn('.tp-fill { transition: none; }', reduced)
        self.assertIn('.tp-indeterminate::before { animation: none; }', reduced)
        css = PROGRESS_CSS.read_text(encoding='utf-8')
        self.assertIn('@media (prefers-reduced-motion: reduce)', css)
        self.assertIn('@media (forced-colors: active)', css)
        self.assertIn('@media (min-resolution: 1.15dppx) and (max-resolution: 1.375dppx)', css)

    def test_the_bootstrap_bar_styles_are_gone(self):
        text = INDEX.read_text(encoding='utf-8')
        self.assertNotIn('#full-progress-bar {', text)
        self.assertIsNone(re.search(r'\.progress(-\w+)?\s*[{,]', text),
                          'no Bootstrap progress selector may survive')
