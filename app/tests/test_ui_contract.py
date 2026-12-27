"""Static contracts for UI behavior that is easy to regress silently."""
import json
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path
from tests.test_support import HANG_SECONDS
from tests.frontend_source import build_frontend_js_dir


STATIC = Path(__file__).parent.parent / "static"


class _NavigationParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tabs = []
        self.nodes = []
        self.stack = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        self.nodes.append((tag, values, tuple(self.stack)))
        if tag == "a" and values.get("data-tab"):
            self.tabs.append(values)
        if tag not in {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.stack:
            self.stack = self.stack[:len(self.stack) - 1 - self.stack[::-1].index(tag)]


class UIContractTests(unittest.TestCase):
    def test_bread_navigation_label_uses_palette_color(self):
        source = (STATIC / 'index.html').read_text(encoding='utf-8')
        rule = re.search(r'html\[data-theme="bread"\] \.nav-section-label\s*\{([^}]+)', source)
        self.assertIsNotNone(rule)
        self.assertIn('color: var(--nav-accent)', rule[1])

    def test_secondary_text_uses_semantic_theme_color(self):
        source = (STATIC / 'index.html').read_text(encoding='utf-8')
        rule = re.search(r'(?m)^\s*\.text-secondary\s*\{([^}]+)', source)
        self.assertIsNotNone(rule)
        self.assertIn('color: var(--text-muted) !important', rule[1])

    def test_script_links_use_semantic_theme_text_in_every_state(self):
        source = (STATIC / 'index.html').read_text(encoding='utf-8')
        link_rule = re.search(r'\.script-ingest-steps-list \.btn\s*\{([^}]+)', source)[1]
        for state in ('color', 'hover-color', 'active-color'):
            self.assertIn('--bs-btn-' + state + ': var(--accent-strong)', link_rule)

    def test_keyboard_skip_link_targets_single_focusable_main(self):
        parser = _NavigationParser()
        parser.feed((STATIC / 'index.html').read_text(encoding='utf-8'))
        mains = [attrs for tag, attrs, _ in parser.nodes if tag == 'main']
        self.assertEqual(1, len(mains))
        self.assertEqual('-1', mains[0].get('tabindex'))
        self.assertEqual('app-main', mains[0].get('id'))
        skip = next(attrs for tag, attrs, _ in parser.nodes if tag == 'a' and attrs.get('href') == '#' + mains[0]['id'])
        self.assertIn('visually-hidden-focusable', skip.get('class', '').split())
        body_children = [(tag, attrs) for tag, attrs, parents in parser.nodes if parents and parents[-1] == 'body']
        first_tag, first_attrs = body_children[0]
        self.assertEqual('a', first_tag)
        self.assertEqual('skip-main-link', first_attrs.get('id'))
        self.assertEqual('#' + mains[0]['id'], first_attrs.get('href'))

    def test_tab_panels_are_labelled_regions_matching_nav_links(self):
        parser = _NavigationParser()
        parser.feed((STATIC / 'index.html').read_text(encoding='utf-8'))
        expected_tabs = {
            'home', 'setup', 'script', 'voices', 'editor', 'audio', 'designer',
            'preparer', 'dataset-builder', 'training', 'voicelab', 'reports', 'casting',
        }
        tab_links = {attrs['data-tab']: attrs for tag, attrs, _ in parser.nodes if tag == 'a' and attrs.get('data-tab')}
        self.assertEqual(expected_tabs, set(tab_links.keys()))

        tab_panels = {
            attrs['id'][:-4]: attrs
            for tag, attrs, _ in parser.nodes
            if attrs.get('id', '').endswith('-tab') and 'tab-content' in attrs.get('class', '').split()
        }
        self.assertEqual(expected_tabs, set(tab_panels.keys()))

        for tab_name, panel in tab_panels.items():
            with self.subTest(tab=tab_name):
                self.assertEqual('region', panel.get('role'), f'{tab_name}-tab must have role="region"')
                self.assertNotEqual('tabpanel', panel.get('role'), f'{tab_name}-tab must not have role="tabpanel"')
                labelled_by = panel.get('aria-labelledby')
                self.assertTrue(labelled_by, f'{tab_name}-tab must have aria-labelledby')
                nav_link = tab_links.get(tab_name)
                self.assertIsNotNone(nav_link)
                self.assertEqual(labelled_by, nav_link.get('id'), f'{tab_name}-tab aria-labelledby must match nav link id')
                self.assertNotEqual('tab', nav_link.get('role'), f'nav link for {tab_name} must not have role="tab"')

    def test_logs_are_explicitly_keyboard_focusable_named_regions(self):
        parser = _NavigationParser()
        parser.feed((STATIC / 'index.html').read_text(encoding='utf-8'))
        logs = [attrs for _, attrs, _ in parser.nodes if 'log-window' in attrs.get('class', '').split() or attrs.get('id') == 'dsb-logs']
        self.assertEqual(7, len(logs))
        for attrs in logs:
            with self.subTest(log=attrs['id']):
                self.assertEqual('0', attrs.get('tabindex'))
                self.assertEqual('region', attrs.get('role'))
                self.assertTrue(attrs.get('aria-label'))
                self.assertIn('aria-label:', attrs.get('data-i18n-attr', ''))
        self.assertEqual(7, len({attrs['aria-label'] for attrs in logs}))
        for catalog_path in sorted((STATIC / 'i18n').glob('ui.*.json')):
            catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
            with self.subTest(catalog=catalog_path.name):
                names = [catalog[attrs['data-i18n-attr'].split('aria-label:')[1]] for attrs in logs]
                self.assertTrue(all(names))
                self.assertEqual(7, len(set(names)))

    def test_render_progress_has_named_numeric_initial_state(self):
        parser = _NavigationParser()
        parser.feed((STATIC / 'index.html').read_text(encoding='utf-8'))
        progress = next(attrs for _, attrs, _ in parser.nodes if attrs.get('id') == 'full-progress-bar')
        self.assertEqual('progressbar', progress['role'])
        self.assertTrue(progress.get('aria-label'))
        self.assertEqual(('0', '100'), tuple(progress.get(name) for name in ('aria-valuemin', 'aria-valuemax')))
        self.assertNotIn('aria-valuenow', progress)
        self.assertEqual('true', progress.get('aria-busy'))

    def test_system_status_preserves_navigation_list_semantics(self):
        parser = _NavigationParser()
        parser.feed((STATIC / 'index.html').read_text(encoding='utf-8'))
        statuses = [(tag, attrs, parents) for tag, attrs, parents in parser.nodes if 'status-cluster' in attrs.get('class', '').split()]
        self.assertEqual(1, len(statuses))
        tag, status, parents = statuses[0]
        self.assertEqual('div', tag)
        self.assertNotIn('ul', parents)
        self.assertEqual(('status', 'polite', 'true'), tuple(status.get(name) for name in ('role', 'aria-live', 'aria-atomic')))
        self.assertTrue(status.get('aria-label'))

    def test_theme_text_and_input_border_contrast(self):
        source = (STATIC / 'index.html').read_text(encoding='utf-8')

        def luminance(color):
            channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
            linear = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4 for value in channels]
            return sum(value * weight for value, weight in zip(linear, (.2126, .7152, .0722)))

        def contrast(first, second):
            bright, dark = sorted((luminance(first), luminance(second)), reverse=True)
            return (bright + .05) / (dark + .05)

        base = dict(re.findall(r'(--[\w-]+):\s*(#[0-9a-fA-F]{6});', re.search(r':root\s*\{([^}]+)', source)[1]))
        for theme in ('light', 'night', 'super-night', 'cyberpunk', 'bread', 'leek', 'pc98', 'pc98-dark'):
            tokens = dict(base)
            if theme != 'light':
                for block in re.finditer(r'html\[data-theme="' + theme + r'"\]\s*\{([^}]+)', source):
                    tokens.update(re.findall(r'(--[\w-]+):\s*(#[0-9a-fA-F]{6});', block[1]))
            for foreground in ('--text-primary', '--text-muted', '--text-heading', '--accent-strong', '--border-input'):
                for background in ('--bg-page', '--bg-card', '--bg-card-header', '--bg-input', '--bg-modal'):
                    with self.subTest(theme=theme, foreground=foreground, background=background):
                        self.assertGreaterEqual(contrast(tokens[foreground], tokens[background]), 3 if foreground == '--border-input' else 4.5)
            self.assertIn('--progress-bg', tokens)
            self.assertIn('--progress-text', tokens)
            for foreground, background in (('--step-color', '--step-bg'), ('--log-color', '--log-bg'), ('--progress-text', '--progress-bg')):
                with self.subTest(theme=theme, foreground=foreground):
                    self.assertGreaterEqual(contrast(tokens[foreground], tokens[background]), 4.5)
            progress_channels = [int(tokens['--progress-bg'][index:index + 2], 16) for index in (1, 3, 5)]
            stripe = '#' + ''.join(f'{round(channel * .85 + 255 * .15):02x}' for channel in progress_channels)
            self.assertGreaterEqual(contrast(tokens['--progress-text'], stripe), 4.5)
            if theme == 'cyberpunk':
                # The neon accents are the tokens a contrast review specifically
                # flagged; pin them too. Missing tokens fail here, as above.
                for accent in ('--cyber-cyan', '--cyber-yellow', '--cyber-pink'):
                    with self.subTest(theme=theme, accent=accent):
                        self.assertGreaterEqual(contrast(tokens[accent], tokens['--bg-card']), 4.5)

    def test_light_surface_outline_buttons_use_aa_colors(self):
        # A real axe pass found these Bootstrap semantic outline colors failing
        # on light surfaces (warning yellow was 1.63:1 on white). Compute the
        # ratio from the declared colors so a future token change fails here.
        source = (STATIC / 'index.html').read_text(encoding='utf-8')

        def luminance(color):
            ch = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in ch]
            return sum(c * w for c, w in zip(linear, (.2126, .7152, .0722)))

        def contrast(a, b):
            light, dark = sorted((luminance(a), luminance(b)), reverse=True)
            return (light + .05) / (dark + .05)

        for color in ('#856404', '#146c43', '#b02a37'):
            self.assertIn('--bs-btn-color: ' + color, source)
            for background in ('#ffffff', '#f9f6f7'):
                with self.subTest(color=color, background=background):
                    self.assertGreaterEqual(contrast(color, background), 4.5)
        for color in ('#856404', '#146c43', '#b02a37'):
            # Hover/active fills use white text, also under the global 1.06 filter.
            with self.subTest(hover_fill=color):
                self.assertGreaterEqual(contrast('#ffffff', color), 4.5)
                self.assertIn('--bs-btn-hover-bg: ' + color, source)
                self.assertIn('--bs-btn-active-bg: ' + color, source)
        self.assertIn('html:not([data-theme]) .btn-outline-warning', source)
        self.assertIn('html[data-theme="bread"] .btn-outline-success', source)
        self.assertIn('html[data-theme="bread"] .btn-outline-danger', source)

    def test_casting_review_badges_override_bootstrap_utilities(self):
        # The populated casting-review audit found Bootstrap's !important text
        # utilities winning over the theme rules: .text-dark on a dark .bg-light
        # surface (dark-on-dark) and warning yellow on light surfaces (1.63:1).
        source = (STATIC / 'index.html').read_text(encoding='utf-8')
        self.assertIn('.bg-light.text-dark { color: var(--text-primary) !important; }', source)
        self.assertIn('html:not([data-theme]) .text-warning,\n        html[data-theme="bread"] .text-warning { color: #856404 !important; }', source)
        # The dark-navbar system-status text uses .text-warning too: without
        # this exception #sys-status-error drops to ~2.5:1 in light/bread.
        self.assertIn('html:not([data-theme]) .navbar .text-warning,\n        html[data-theme="bread"] .navbar .text-warning { color: #ffc107 !important; }', source)

    def test_hover_fill_colors_and_all_theme_audit_coverage(self):
        source = (STATIC / 'index.html').read_text(encoding='utf-8')

        def luminance(color):
            if len(color) == 4:
                color = '#' + ''.join(component * 2 for component in color[1:])
            ch = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in ch]
            return sum(c * w for c, w in zip(linear, (.2126, .7152, .0722)))

        def contrast(first, second):
            light, dark = sorted((luminance(first), luminance(second)), reverse=True)
            return (light + .05) / (dark + .05)

        # Every literal hover fill paired with a literal hover text color must
        # clear AA. This covers cyberpunk primary/info and the light-surface
        # warning/success/danger outline buttons.
        for match in re.finditer(
                r'--bs-btn-hover-bg:\s*(#[0-9a-fA-F]{6})', source):
            block_start = source.rfind('{', 0, match.start())
            block_end = source.find('}', match.start())
            block = source[block_start:block_end]
            text = re.search(r'--bs-btn-hover-color:\s*(#[0-9a-fA-F]{3,6}|#fff)\b', block)
            fill = match.group(1)
            with self.subTest(fill=fill):
                self.assertGreaterEqual(
                    contrast(text.group(1) if text else '#fff', fill), 4.5)

        # The rendered hover/active audit must not silently drop a theme: all
        # six token blocks are checked against the same control set.
        audit = (STATIC.parent.parent / 'tools/audit/theme-contrast/hover-audit.js').read_text(encoding='utf-8')
        theme_list = re.search(r'const THEMES = \[(.*?)\];', audit, re.S)
        self.assertIsNotNone(theme_list)
        self.assertEqual(
            {'light', 'night', 'super-night', 'cyberpunk', 'bread', 'leek', 'pc98', 'pc98-dark'},
            set(re.findall(r"'([^']+)'", theme_list[1])))
        # A truncation cap silently drops controls in dense panels.
        self.assertNotRegex(audit, r'out\.length\s*>=\s*\d+')

    def test_dark_navbar_focus_rings_use_a_light_outline(self):
        # The accent tokens are dark in some themes; the measured focus audit
        # found their rings under 3:1 on the dark navbar and green active tab.
        source = (STATIC / 'index.html').read_text(encoding='utf-8')
        self.assertIn('#theme-toggle:focus-visible { outline-color: #fff; }', source)
        self.assertIn('#navbarNav .nav-link.nav-pipeline.active:focus-visible { outline-color: #fff; }', source)

    def test_task_guide_and_help_disabled_focus_outlines_meet_contrast(self):
        """#3495: .task-guide-card and .help-disabled-control focus outlines need >=3:1 in all themes."""
        source = (STATIC / 'index.html').read_text(encoding='utf-8')

        def luminance(color):
            if len(color) == 4:
                color = '#' + ''.join(part * 2 for part in color[1:])
            channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
            linear = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4 for value in channels]
            return sum(value * weight for value, weight in zip(linear, (.2126, .7152, .0722), strict=True))

        def contrast(first, second):
            bright, dark = sorted((luminance(first), luminance(second)), reverse=True)
            return (bright + .05) / (dark + .05)

        def resolve_color(value, tokens):
            seen = set()
            while value.startswith('var('):
                match = re.fullmatch(r'var\(\s*(--[\w-]+)\s*\)', value)
                self.assertIsNotNone(match, 'unresolvable outline token: ' + value)
                name = match.group(1)
                self.assertNotIn(name, seen, 'cyclic CSS token: ' + name)
                seen.add(name)
                self.assertIn(name, tokens, f'token {name} missing from theme (Bootstrap cyan --bs-info fails Light contrast)')
                value = tokens[name]
            self.assertRegex(value, r'^#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?$', 'unexpected outline color: ' + value)
            return value

        base = dict(re.findall(r'(--[\w-]+):\s*(#[0-9a-fA-F]{3,6});', re.search(r':root\s*\{([^}]+)', source)[1]))
        rules = {
            '.task-guide-card:focus-visible': re.search(r'\.task-guide-card:hover,\s*\.task-guide-card:focus-visible\s*\{([^}]+)\}', source),
            '.help-disabled-control:focus-visible': re.search(r'\.help-disabled-control:focus-visible\s*\{([^}]+)\}', source),
        }
        themes = ('light', 'night', 'super-night', 'cyberpunk', 'bread', 'leek', 'pc98', 'pc98-dark')
        for selector, rule in rules.items():
            self.assertIsNotNone(rule, selector + ' rule not found')
            outline = re.search(r'outline:\s*[^;]*\s(var\(--[\w-]+\)|#[0-9a-fA-F]{3,6})\s*;', rule.group(1))
            self.assertIsNotNone(outline, selector + ' outline color not found')
            raw_color = outline.group(1)
            for theme in themes:
                tokens = dict(base)
                if theme != 'light':
                    for block in re.finditer(r'html\[data-theme="' + theme + r'"\]\s*\{([^}]+)', source):
                        tokens.update(re.findall(r'(--[\w-]+):\s*(#[0-9a-fA-F]{3,6});', block[1]))
                color = resolve_color(raw_color, tokens)
                for background in ('--bg-page', '--bg-card', '--bg-card-header', '--bg-input', '--bg-modal'):
                    with self.subTest(selector=selector, theme=theme, background=background):
                        self.assertGreaterEqual(contrast(color, tokens[background]), 3.0)

        focus_audit = (STATIC.parent.parent / 'tools/audit/theme-contrast/focus-audit.js').read_text(encoding='utf-8')
        theme_list = re.search(r'const THEMES = \[(.*?)\];', focus_audit, re.S)
        self.assertIsNotNone(theme_list)
        self.assertEqual(set(themes), set(re.findall(r"'([^']+)'", theme_list[1])))
        req_list = re.search(r'const REQUIRED_FOCUS_SELECTORS = \[(.*?)\];', focus_audit, re.S)
        self.assertIsNotNone(req_list)
        self.assertTrue({'.task-guide-card', '.help-disabled-control'} <= set(re.findall(r"'([^']+)'", req_list[1])))

    def test_focus_audit_fails_when_required_selector_matches_zero(self):
        """#3495 (Rule 8): focus-audit.js must fail non-zero if any required selector has 0 audited controls."""
        import os
        import subprocess
        import tempfile

        script = r"""
const assert = require('assert');
const fs = require('fs');
const Module = require('module');
const path = require('path');

const auditPath = process.env.FOCUS_AUDIT_PATH;
const outDir = process.env.FOCUS_OUT_DIR;

function makeElement(tag, id, options) {
  const attrs = new Map();
  const opts = options || {};
  const rect = { width: 24, height: 24, ...(opts.rect || {}) };
  const style = { visibility: 'visible', display: 'block', ...(opts.style || {}) };
  return {
    tagName: tag.toUpperCase(),
    id: id || '',
    textContent: id || tag,
    parentElement: null,
    _computedStyle: style,
    getBoundingClientRect: () => rect,
    removeAttribute: (k) => attrs.delete(k),
    setAttribute: (k, v) => attrs.set(k, v),
    getAttribute: (k) => attrs.get(k) || null,
  };
}

async function runScenario(name, scenario) {
  const outFile = path.join(outDir, name + '.json');
  process.env.AA2_FOCUS_OUT = outFile;
  process.exitCode = 0;
  let currentTheme = 'light';
  let currentTab = 'home';
  let lastFound = [];

  const origLoad = Module._load;
  const origDocument = global.document;
  const origGetComputedStyle = global.getComputedStyle;
  Module._load = function (request, parent, isMain) {
    if (request === 'puppeteer-core') {
      return {
        launch: async () => ({
          newPage: async () => ({
            setViewport: async () => {},
            goto: async () => ({ ok: () => true, status: () => 200 }),
            createCDPSession: async () => ({
              send: async (method, params) => {
                if (method === 'DOM.getDocument') return { root: { nodeId: 1 } };
                if (method === 'DOM.querySelector') {
                  const m = /data-focus-audit-id="(\d+)"/.exec(params.selector || '');
                  const idx = m ? Number(m[1]) : -1;
                  const ctrl = lastFound[idx];
                  if (ctrl && scenario.missingNodeId && scenario.missingNodeId(currentTheme, currentTab, ctrl)) {
                    return { nodeId: 0 };
                  }
                  return { nodeId: idx >= 0 ? idx + 10 : 0 };
                }
                return {};
              },
            }),
            evaluate: async (fn, arg) => {
              if (arg && typeof arg.timeoutMs === 'number') {
                return true;
              }
              if (typeof arg === 'string' && fn.toString().includes('data-theme')) {
                currentTheme = arg;
                return undefined;
              }
              if (typeof arg === 'string' && fn.toString().includes('.tab-content')) {
                currentTab = arg;
                return undefined;
              }
              if (Array.isArray(arg)) {
                global.document = {
                  documentElement: { removeAttribute() {}, setAttribute() {} },
                  querySelectorAll: (sel) => {
                    if (sel === '[data-focus-audit-id]') return [];
                    return scenario.elements(currentTheme, currentTab, sel);
                  },
                };
                global.getComputedStyle = (el) => (el && el._computedStyle) || { visibility: 'visible', display: 'block' };
                lastFound = fn(arg);
                return lastFound;
              }
              if (typeof arg === 'number') {
                return {
                  outlineStyle: 'solid',
                  outlineWidth: '2px',
                  outlineColor: 'rgb(10, 88, 202)',
                  outlineOffset: '2px',
                  boxShadow: 'none',
                  bg: 'rgb(255, 255, 255)',
                  surfaceBg: 'rgb(255, 255, 255)',
                  surfaceLayers: ['rgb(255, 255, 255)'],
                };
              }
              return undefined;
            },
          }),
          close: async () => {},
        }),
      };
    }
    return origLoad.call(this, request, parent, isMain);
  };

  try {
    const audit = require(auditPath);
    const report = await audit.runAudit();
    const written = JSON.parse(fs.readFileSync(outFile, 'utf8'));
    assert.deepStrictEqual(written.findings, report.findings);
    return { audit, exitCode: process.exitCode || 0, report: written };
  } finally {
    Module._load = origLoad;
    global.document = origDocument;
    global.getComputedStyle = origGetComputedStyle;
  }
}

(async () => {
  const missingHelper = require(auditPath).findMissingRequiredSelectors('light', ['.task-guide-card'], {});
  assert.strictEqual(missingHelper.length, 1);
  assert.match(missingHelper[0].reason, /matched 0 visible controls/);

  const zeroAll = await runScenario('zero_all', {
    elements: () => [],
  });
  assert.strictEqual(zeroAll.exitCode, 1);
  assert.strictEqual(zeroAll.report.findings.length, zeroAll.audit.THEMES.length * zeroAll.audit.REQUIRED_FOCUS_SELECTORS.length);
  assert.strictEqual(zeroAll.report.requiredChecked['.task-guide-card'], 0);
  assert.strictEqual(zeroAll.report.requiredChecked['.help-disabled-control'], 0);

  const missingOneTheme = await runScenario('missing_one_theme', {
    elements: (theme, tab, sel) => {
      if (tab !== 'home') return [];
      if (sel === '.task-guide-card') return [makeElement('a', 'guide-1')];
      if (sel === '.help-disabled-control' && theme !== 'bread') return [makeElement('span', 'help-1')];
      return [];
    },
  });
  assert.strictEqual(missingOneTheme.exitCode, 1);
  assert.strictEqual(missingOneTheme.report.findings.length, 1);
  assert.strictEqual(missingOneTheme.report.findings[0].theme, 'bread');
  assert.strictEqual(missingOneTheme.report.findings[0].control.selector, '.help-disabled-control');
  assert.strictEqual(missingOneTheme.report.requiredCheckedByTheme.bread['.help-disabled-control'], 0);

  const unauditedNode = await runScenario('unaudited_node', {
    elements: (_theme, tab, sel) => {
      if (tab !== 'home') return [];
      if (sel === '.task-guide-card' || sel === '.help-disabled-control') return [makeElement('div', sel)];
      return [];
    },
    missingNodeId: (_theme, _tab, ctrl) => ctrl.selector === '.task-guide-card',
  });
  assert.strictEqual(unauditedNode.exitCode, 1);
  assert.strictEqual(unauditedNode.report.checked, 0);
  for (const theme of unauditedNode.audit.THEMES) {
    const findings = unauditedNode.report.findings.filter((f) => f.theme === theme);
    assert(findings.some((f) => f.tab === 'home' && /3 attempts.*stale node ID/.test(f.reason)));
    for (const selector of unauditedNode.audit.REQUIRED_FOCUS_SELECTORS) {
      assert(findings.some((f) => f.control.selector === selector));
    }
  }

  const allPresent = await runScenario('all_present', {
    elements: (_theme, tab, sel) => {
      if (tab !== 'home') return [];
      if (sel === '.task-guide-card' || sel === '.help-disabled-control') return [makeElement('div', sel)];
      return [];
    },
  });
  assert.strictEqual(allPresent.exitCode, 0);
  assert.deepStrictEqual(allPresent.report.findings, []);
  for (const theme of allPresent.audit.THEMES) {
    for (const sel of allPresent.audit.REQUIRED_FOCUS_SELECTORS) {
      assert.strictEqual(allPresent.report.requiredCheckedByTheme[theme][sel], 1);
    }
  }

  for (const [name, options] of [
    ['hidden_display_none', { style: { display: 'none' } }],
    ['hidden_visibility_hidden', { style: { visibility: 'hidden' } }],
    ['hidden_zero_width', { rect: { width: 0, height: 24 } }],
    ['hidden_zero_height', { rect: { width: 24, height: 0 } }],
  ]) {
    const hidden = await runScenario(name, {
      elements: (_theme, tab, sel) => {
        if (tab !== 'home') return [];
        if (sel === '.task-guide-card' || sel === '.help-disabled-control') {
          return [makeElement('div', sel, options)];
        }
        return [];
      },
    });
    assert.strictEqual(hidden.exitCode, 1, name + ' must fail non-zero');
    assert.strictEqual(
      hidden.report.findings.length,
      hidden.audit.THEMES.length * hidden.audit.REQUIRED_FOCUS_SELECTORS.length,
      name + ' must report every hidden required selector'
    );
    for (const sel of hidden.audit.REQUIRED_FOCUS_SELECTORS) {
      assert.strictEqual(hidden.report.requiredChecked[sel], 0, name + ' checked hidden ' + sel);
    }
  }
  process.exitCode = 0;
})().catch((err) => { console.error(err); process.exit(1); });
"""
        focus_audit_path = STATIC.parent.parent / 'tools/audit/theme-contrast/focus-audit.js'
        with tempfile.TemporaryDirectory() as tmpdir:
            env = dict(os.environ)
            env['FOCUS_AUDIT_PATH'] = str(focus_audit_path)
            env['FOCUS_OUT_DIR'] = tmpdir
            result = subprocess.run(
                ['node', '-e', script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_focus_audit_checks_all_controls_and_surrounding_surface(self):
        """#3520: focus-audit.js must not cap at 10 controls and must check outlines against surrounding surfaces."""
        import os
        import subprocess
        import tempfile

        script = r"""
const assert = require('assert');
const fs = require('fs');
const Module = require('module');
const path = require('path');

const auditPath = process.env.FOCUS_AUDIT_PATH;
const seedPath = process.env.SEED_PROJECT_PATH;
const outDir = process.env.FOCUS_OUT_DIR;
const audit = require(auditPath);
const { REQUIRED_SEEDED_SELECTORS } = require(seedPath);

// Unit checks on pure contrast and surrounding-surface helpers.
assert.deepStrictEqual(audit.parseRgba('rgb(16 20 28 / 0.5)'), { r: 16, g: 20, b: 28, a: 0.5 });
assert.strictEqual(audit.flattenLayers(['rgba(0, 0, 0, 0.8)', 'rgb(255, 255, 255)']), 'rgb(51, 51, 51)');
assert.strictEqual(
  audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '2px',
    outlineColor: 'rgb(20, 24, 32)',
    boxShadow: 'none',
    bg: 'rgb(255, 255, 255)',
  }).reason,
  'surrounding surface color undeterminable'
);
const translucentFail = audit.evaluateFocusStyle({
  outlineStyle: 'solid',
  outlineWidth: '2px',
  outlineColor: 'rgb(20, 24, 32)',
  boxShadow: 'none',
  bg: 'rgb(255, 255, 255)',
  surfaceLayers: ['rgba(0, 0, 0, 0.8)', 'rgb(255, 255, 255)'],
});
assert.strictEqual(translucentFail.ok, false);
assert.strictEqual(translucentFail.surfaceBg, 'rgb(51, 51, 51)');
assert(translucentFail.ratio < 3);

function makeElement(tag, id, options) {
  const attrs = new Map();
  const opts = options || {};
  const rect = { width: 80, height: 32, ...(opts.rect || {}) };
  const style = {
    visibility: 'visible',
    display: 'block',
    backgroundColor: 'rgb(255, 255, 255)',
    outlineStyle: 'solid',
    outlineWidth: '2px',
    outlineColor: 'rgb(20, 24, 32)',
    outlineOffset: '2px',
    boxShadow: 'none',
    ...(opts.style || {}),
  };
  return {
    tagName: tag.toUpperCase(),
    id: id || '',
    textContent: id || tag,
    parentElement: opts.parentElement || null,
    _computedStyle: style,
    _closedDetails: Boolean(opts.closedDetails),
    getBoundingClientRect: () => rect,
    closest: (sel) => (sel === 'details:not([open])' && opts.closedDetails ? {} : null),
    removeAttribute: (k) => attrs.delete(k),
    setAttribute: (k, v) => attrs.set(k, v),
    getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
  };
}

async function runMockAudit(name, { elementsByTab, requireSeeded }) {
  const outFile = path.join(outDir, name + '.json');
  process.env.AA2_FOCUS_OUT = outFile;
  process.env.AA2_REQUIRE_SEEDED = requireSeeded ? '1' : '0';
  process.exitCode = 0;
  let currentTab = 'home';
  const tagged = new Map();
  const origLoad = Module._load;
  const origDocument = global.document;
  const origGetComputedStyle = global.getComputedStyle;
  Module._load = function (request, parent, isMain) {
    if (request === 'puppeteer-core') {
      return {
        launch: async () => ({
          newPage: async () => ({
            setViewport: async () => {},
            goto: async () => ({ ok: () => true, status: () => 200 }),
            createCDPSession: async () => ({
              send: async (method, params) => {
                if (method === 'DOM.getDocument') { return { root: { nodeId: 1 } }; }
                if (method === 'DOM.querySelector') {
                  const m = /data-focus-audit-id="(\d+)"/.exec(params.selector || '');
                  return { nodeId: m ? Number(m[1]) + 10 : 0 };
                }
                return {};
              },
            }),
            evaluate: async (fn, arg) => {
              if (arg && typeof arg.timeoutMs === 'number') {
                return true;
              }
              if (typeof arg === 'string' && fn.toString().includes('.tab-content')) {
                currentTab = arg;
                return undefined;
              }
              if (arg && typeof arg === 'object' && Array.isArray(arg.list)) {
                const out = {};
                for (const sel of arg.list) {
                  out[sel] = (elementsByTab(currentTab, sel) || []).length;
                }
                return out;
              }
              if (Array.isArray(arg)) {
                tagged.clear();
                global.document = {
                  documentElement: { removeAttribute() {}, setAttribute() {} },
                  querySelectorAll: (sel) => {
                    if (sel === '[data-focus-audit-id]') { return []; }
                    return elementsByTab(currentTab, sel) || [];
                  },
                };
                global.getComputedStyle = (el) => el._computedStyle;
                const found = fn(arg);
                for (const sel of [...arg, 'a[href], button, input, select, textarea, summary, [tabindex]']) {
                  for (const el of (elementsByTab(currentTab, sel) || [])) {
                    const id = el.getAttribute('data-focus-audit-id');
                    if (id !== null) { tagged.set(id, el); }
                  }
                }
                return found;
              }
              if (typeof arg === 'number') {
                global.document = {
                  querySelector: (sel) => {
                    const m = /data-focus-audit-id="(\d+)"/.exec(sel);
                    return m ? tagged.get(m[1]) || null : null;
                  },
                };
                global.getComputedStyle = (el) => el._computedStyle;
                return fn(arg);
              }
              return undefined;
            },
          }),
          close: async () => {},
        }),
      };
    }
    return origLoad.call(this, request, parent, isMain);
  };
  try {
    const report = await audit.runAudit();
    return { exitCode: process.exitCode || 0, report };
  } finally {
    Module._load = origLoad;
    global.document = origDocument;
    global.getComputedStyle = origGetComputedStyle;
  }
}

(async () => {
  const darkSurface = makeElement('div', 'dark-bar', { style: { backgroundColor: 'rgb(16, 20, 28)' } });
  const lightSurface = makeElement('div', 'light-bar', { style: { backgroundColor: 'rgb(255, 255, 255)' } });
  const controls = [
    makeElement('button', 'white-on-dark', { parentElement: darkSurface, style: { backgroundColor: 'rgb(255, 255, 255)', outlineOffset: '2px' } }),
    makeElement('button', 'white-on-dark-inset', { parentElement: darkSurface, style: { backgroundColor: 'rgb(255, 255, 255)', outlineOffset: '-2px' } }),
    makeElement('button', 'hidden-in-details', { parentElement: lightSurface, closedDetails: true }),
    makeElement('summary', 'visible-summary', { parentElement: lightSurface, closedDetails: true }),
  ];
  for (let i = 1; i <= 12; i++) {
    controls.push(makeElement('button', 'btn-' + i, { parentElement: lightSurface }));
  }
  const requiredHome = [
    makeElement('a', 'guide-1', { parentElement: lightSurface }),
    makeElement('span', 'help-1', { parentElement: lightSurface }),
  ];

  const mainRun = await runMockAudit('non_truncated_surface', {
    requireSeeded: false,
    elementsByTab: (tab, sel) => {
      if (tab !== 'home') { return []; }
      if (sel === '.task-guide-card') { return [requiredHome[0]]; }
      if (sel === '.help-disabled-control') { return [requiredHome[1]]; }
      if (sel.includes('a[href]')) { return controls; }
      return [];
    },
  });
  // 2 required + 15 visible regular controls (hidden-in-details excluded, visible-summary included) = 17 per theme.
  assert.strictEqual(mainRun.report.checked, 17 * audit.THEMES.length);
  assert.strictEqual(mainRun.report.checkedByTab.home, 17 * audit.THEMES.length);
  assert.strictEqual(mainRun.exitCode, 1);
  const badIds = mainRun.report.findings.map((f) => f.control.id);
  assert.strictEqual(badIds.filter((id) => id === 'white-on-dark').length, audit.THEMES.length);
  assert.strictEqual(badIds.filter((id) => id === 'white-on-dark-inset').length, 0);
  assert.strictEqual(badIds.filter((id) => id === 'hidden-in-details').length, 0);
  const sample = mainRun.report.findings.find((f) => f.control.id === 'white-on-dark');
  assert.strictEqual(sample.style.surfaceBg, 'rgb(16, 20, 28)');
  assert(sample.ratio < 3);

  const missingSeeded = await runMockAudit('missing_seeded', {
    requireSeeded: true,
    elementsByTab: (tab, sel) => {
      if (tab === 'home' && sel === '.task-guide-card') { return [requiredHome[0]]; }
      if (tab === 'home' && sel === '.help-disabled-control') { return [requiredHome[1]]; }
      return [];
    },
  });
  assert.strictEqual(missingSeeded.exitCode, 1);
  assert.strictEqual(missingSeeded.report.findings.length, REQUIRED_SEEDED_SELECTORS.length * audit.THEMES.length);
  process.exitCode = 0;
})().catch((err) => { console.error(err); process.exit(1); });
"""
        audit_dir = STATIC.parent.parent / 'tools/audit/theme-contrast'
        with tempfile.TemporaryDirectory() as tmpdir:
            env = dict(os.environ)
            env['FOCUS_AUDIT_PATH'] = str(audit_dir / 'focus-audit.js')
            env['SEED_PROJECT_PATH'] = str(audit_dir / 'seed-project.js')
            env['FOCUS_OUT_DIR'] = tmpdir
            result = subprocess.run(
                ['node', '-e', script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_theme_contrast_seed_helper_is_isolated_synthetic_and_accepted_by_api(self):
        """#3520: seed-project.js stays outside the repo and feeds populated FastAPI views."""
        import os
        import subprocess
        import sys
        import tempfile

        audit_dir = STATIC.parent.parent / 'tools/audit/theme-contrast'
        repo_root = STATIC.parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            seed_dir = Path(tmpdir) / 'seeded-data'
            non_empty = Path(tmpdir) / 'existing-data'
            non_empty.mkdir()
            (non_empty / 'keep.txt').write_text('preserve me', encoding='utf-8')
            symlink_path = Path(tmpdir) / 'repo-link'
            if os.name != 'nt':
                os.symlink(repo_root, symlink_path)

            node_check = r"""
const assert = require('assert');
const fs = require('fs');
const path = require('path');
const seeder = require(process.env.SEED_PROJECT_PATH);
const runner = require(process.env.RUN_SEEDED_PATH);
const repoRoot = process.env.REPO_ROOT;
const seedDir = process.env.SEED_DIR;
const nonEmptyDir = process.env.NON_EMPTY_DIR;

assert.throws(() => seeder.seedProject(repoRoot), /repository checkout/);
assert.throws(() => seeder.seedProject(path.join(repoRoot, 'tools', 'audit', 'nope')), /repository checkout/);
const fakeCheckout = path.resolve(path.sep, 'fictitious-checkout-root');
assert.strictEqual(seeder.isPathInside(path.join(fakeCheckout, '..foo'), fakeCheckout), true);
assert.strictEqual(seeder.isPathInside(path.join(fakeCheckout, '..foo', 'nested'), fakeCheckout), true);
assert.strictEqual(seeder.isPathInside(path.join(path.dirname(fakeCheckout), 'outside'), fakeCheckout), false);
assert.throws(() => seeder.assertOutsideRepo(path.join(fakeCheckout, '..foo'), fakeCheckout), /repository checkout/);
if (process.env.SYMLINK_PATH) {
  assert.throws(() => seeder.seedProject(path.join(process.env.SYMLINK_PATH, 'sub')), /repository checkout/);
}
assert.throws(() => seeder.seedProject(nonEmptyDir), /non-empty directory/);
assert.strictEqual(fs.readFileSync(path.join(nonEmptyDir, 'keep.txt'), 'utf8'), 'preserve me');
assert.strictEqual(runner.ALLOWED_SCRIPTS.has('../escape.js'), false);

const result = seeder.seedProject(seedDir);
assert.strictEqual(result.summary.voices, 3);
assert.strictEqual(result.summary.candidates, 4);
assert.strictEqual(result.summary.chunks, 3);
assert.strictEqual(result.summary.reports, 2);
assert(fs.existsSync(path.join(seedDir, seeder.SEED_MARKER_FILE)));
"""
            env = dict(os.environ)
            env['SEED_PROJECT_PATH'] = str(audit_dir / 'seed-project.js')
            env['RUN_SEEDED_PATH'] = str(audit_dir / 'run-seeded.js')
            env['REPO_ROOT'] = str(repo_root)
            env['SEED_DIR'] = str(seed_dir)
            env['NON_EMPTY_DIR'] = str(non_empty)
            if os.name != 'nt':
                env['SYMLINK_PATH'] = str(symlink_path)
            node_res = subprocess.run(
                ['node', '-e', node_check],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(0, node_res.returncode, node_res.stdout + node_res.stderr)

            api_check = (
                "from fastapi.testclient import TestClient\n"
                "import app as app_mod\n"
                "with TestClient(app_mod.app) as client:\n"
                "    script = client.get('/api/annotated_script')\n"
                "    assert script.status_code == 200 and len(script.json()) == 3, script.text\n"
                "    voices = client.get('/api/voices')\n"
                "    assert voices.status_code == 200 and len(voices.json()) == 3, voices.text\n"
                "    alice = next(row for row in voices.json() if row['name'] == 'ALICE')\n"
                "    assert len(alice['config']['candidates']) == 2, alice\n"
                "    snap = client.get('/api/voice_config/snapshot')\n"
                "    assert snap.status_code == 200, snap.text\n"
                "    chunks = client.get('/api/chunks')\n"
                "    assert chunks.status_code == 200 and len(chunks.json()) == 3, chunks.text\n"
                "    status = client.get('/api/chunks/status')\n"
                "    assert status.status_code == 200 and status.json()['total'] == 3, status.text\n"
                "    reports = client.get('/api/reports')\n"
                "    assert reports.status_code == 200, reports.text\n"
                "    report_types = {row['type'] for row in reports.json()}\n"
                "    assert report_types == {'review', 'pauses'}, report_types\n"
            )
            api_env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
            api_env['ALEXANDRIA_DATA_DIR'] = str(seed_dir)
            api_res = subprocess.run(
                [sys.executable, '-c', api_check],
                cwd=STATIC.parent,
                env=api_env,
                capture_output=True,
                text=True,
                timeout=HANG_SECONDS,
                check=False,
            )
            self.assertEqual(0, api_res.returncode, api_res.stdout + api_res.stderr)

            bad_spawn_tmp = Path(tmpdir) / 'bad-spawn-tmp'
            bad_spawn_tmp.mkdir()
            bad_env = dict(os.environ)
            bad_env['TMPDIR'] = str(bad_spawn_tmp)
            bad_env['TEMP'] = str(bad_spawn_tmp)
            bad_env['TMP'] = str(bad_spawn_tmp)
            bad_env['AA2_PYTHON'] = str(bad_spawn_tmp / 'missing-python-exe')
            bad_env.pop('AA2_SEED_DATA_DIR', None)
            bad_env.pop('AA2_KEEP_SEED_DIR', None)
            bad_res = subprocess.run(
                ['node', str(audit_dir / 'run-seeded.js'), 'focus-audit.js'],
                env=bad_env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(0, bad_res.returncode, bad_res.stdout + bad_res.stderr)
            self.assertEqual([], list(bad_spawn_tmp.iterdir()), 'run-seeded.js leaked temporary seed directory on spawn error')

    def test_focus_audit_evaluates_composite_halo_and_single_collector(self):
        """#3520: composite outer box-shadow halos are evaluated accurately and background collection has one source."""
        import os
        import subprocess
        import tempfile

        script = r"""
const assert = require('assert');
const vm = require('vm');
const audit = require(process.env.FOCUS_AUDIT_PATH);

// PC-98 dark #skip-main-link: black outline over yellow 6px zero-blur outer box-shadow on black page.
const pc98DarkSkip = audit.evaluateFocusStyle({
  outlineStyle: 'solid',
  outlineWidth: '3px',
  outlineOffset: '2px',
  outlineColor: 'rgb(0, 0, 0)',
  boxShadow: 'rgb(85, 136, 204) 1px 1px 0px 0px inset, rgb(0, 0, 0) -1px -1px 0px 0px inset, rgb(255, 238, 102) 0px 0px 0px 6px',
  bg: 'rgb(0, 0, 0)',
  surfaceLayers: ['rgb(0, 0, 0)'],
});
assert.strictEqual(pc98DarkSkip.ok, true);
assert.strictEqual(pc98DarkSkip.surfaceBg, 'rgb(255, 238, 102)');
assert(pc98DarkSkip.ratio > 17 && pc98DarkSkip.ratio < 18, `expected ~17.67, got ${pc98DarkSkip.ratio}`);

// PC-98 light #skip-main-link / active nav-link: gold outline over black 6px halo on light surface.
const pc98LightSkip = audit.evaluateFocusStyle({
  outlineStyle: 'solid',
  outlineWidth: '3px',
  outlineOffset: '2px',
  outlineColor: 'rgb(255, 204, 0)',
  boxShadow: 'rgb(0, 0, 0) 0px 0px 0px 6px',
  bg: 'rgb(221, 221, 221)',
  surfaceLayers: ['rgb(221, 221, 221)'],
});
assert.strictEqual(pc98LightSkip.ok, true);
assert.strictEqual(pc98LightSkip.surfaceBg, 'rgb(0, 0, 0)');
assert(pc98LightSkip.ratio > 13);

// Low-contrast single-color outline without halo must still fail.
const lowSingle = audit.evaluateFocusStyle({
  outlineStyle: 'solid',
  outlineWidth: '3px',
  outlineOffset: '2px',
  outlineColor: 'rgb(20, 24, 32)',
  boxShadow: 'none',
  bg: 'rgb(255, 255, 255)',
  surfaceLayers: ['rgb(16, 20, 28)'],
});
assert.strictEqual(lowSingle.ok, false);
assert(lowSingle.ratio < 3);

// Same-color dark halo on dark page must still fail.
const darkOnDarkHalo = audit.evaluateFocusStyle({
  outlineStyle: 'solid',
  outlineWidth: '3px',
  outlineOffset: '2px',
  outlineColor: 'rgb(0, 0, 0)',
  boxShadow: 'rgb(0, 0, 0) 0px 0px 0px 6px',
  bg: 'rgb(0, 0, 0)',
  surfaceLayers: ['rgb(0, 0, 0)'],
});
assert.strictEqual(darkOnDarkHalo.ok, false);
assert(darkOnDarkHalo.ratio < 3);

// Non-covering shadows (blurred, offset, narrow spread, inset) must not mask a low-contrast outline.
for (const badShadow of [
  'rgb(255, 238, 102) 0px 0px 4px 6px',
  'rgb(255, 238, 102) 2px 2px 0px 6px',
  'rgb(255, 238, 102) 0px 2px 0px 6px',
  'rgb(255, 238, 102) 0px 0px 0px 1px',
  'rgb(255, 238, 102) 0px 0px 0px 6px inset',
]) {
  const res = audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: 'rgb(0, 0, 0)',
    boxShadow: badShadow,
    bg: 'rgb(0, 0, 0)',
    surfaceLayers: ['rgb(0, 0, 0)'],
  });
  assert.strictEqual(res.ok, false, `expected failure for shadow: ${badShadow}`);
}

for (const color of ['oklch(0 0 0)', 'color(srgb 0 0 0)', 'lab(0 0 0)']) {
  for (const shadow of [`inset 0 0 0 4px ${color}`, `0 0 0 4px ${color} inset`]) {
    assert.strictEqual(audit.parseBoxShadows(shadow)[0]?.inset, true, shadow);
  }
}
assert.strictEqual(audit.parseBoxShadows('color(--inset 0 0 0) 0px 0px 0px 8px')[0]?.inset, false);

// Earlier offset, blurred, or unparseable outer shadows must fail closed against later collars.
for (const occludedStack of [
  'rgb(0, 0, 0) 1px 0px 0px 8px, rgb(255, 238, 102) 0px 0px 0px 2px',
  'rgb(0, 0, 0) 0px 1px 0px 8px, rgb(255, 238, 102) 0px 0px 0px 2px',
  'rgb(0, 0, 0) 0px 0px 4px 8px, rgb(255, 238, 102) 0px 0px 0px 2px',
  'rgb(0, 0, 0) 1px 0px 0px -10px, rgb(255, 238, 102) 0px 0px 0px 2px',
  'oklch(0 0 0) 0px 0px 0px 8px, rgb(255, 238, 102) 0px 0px 0px 2px',
  'oklch(0 0 0) 1px 0px 0px 8px, rgb(255, 238, 102) 0px 0px 0px 2px',
  '1px 0 0 8px black, rgb(255, 238, 102) 0px 0px 0px 2px',
  'rgb(0, 0, 0) 0px 0px 0px 1rem, rgb(255, 238, 102) 0px 0px 0px 2px',
  'rgb(0, 0, 0) 0px, rgb(255, 238, 102) 0px 0px 0px 2px',
  'rgb(bad) 0px 0px 0px 8px, rgb(255, 238, 102) 0px 0px 0px 2px',
]) {
  const res = audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: 'rgb(0, 0, 0)',
    boxShadow: occludedStack,
    bg: 'rgb(0, 0, 0)',
    surfaceLayers: ['rgb(0, 0, 0)'],
  });
  assert.strictEqual(res.ok, false, `expected failure for occluded stack: ${occludedStack}`);
  assert.strictEqual(res.surfaceBg, 'rgb(0, 0, 0)', `unexpected surfaceBg for ${occludedStack}`);
  assert(Math.abs(res.ratio - 1) < 0.01, `expected 1.00 ratio for ${occludedStack}, got ${res.ratio}`);
}

// Positive controls: collar in front of offset/unparseable shadow, or preceded only by inset, transparent, or non-reaching negative spread.
for (const visibleStack of [
  'rgb(255, 238, 102) 0px 0px 0px 2px, rgb(0, 0, 0) 1px 0px 0px 8px',
  'rgb(255, 238, 102) 0px 0px 0px 2px, oklch(0 0 0) 0px 0px 0px 8px',
  'rgb(0, 0, 0) 0px 0px 0px 4px inset, rgb(255, 238, 102) 0px 0px 0px 2px',
  'inset 0 0 0 4px oklch(0 0 0), rgb(255, 238, 102) 0px 0px 0px 2px',
  'oklch(0 0 0) 0px 0px 0px 4px inset, rgb(255, 238, 102) 0px 0px 0px 2px',
  'rgba(0, 0, 0, 0) 1px 0px 4px 8px, rgb(255, 238, 102) 0px 0px 0px 2px',
  'rgba(0, 0, 0, 0) 0px 0px 0px 2px, rgb(255, 238, 102) 0px 0px 0px 2px',
  'rgb(0, 0, 0) 0px 0px 0px -2px, rgb(255, 238, 102) 0px 0px 0px 2px',
]) {
  const res = audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: 'rgb(0, 0, 0)',
    boxShadow: visibleStack,
    bg: 'rgb(0, 0, 0)',
    surfaceLayers: ['rgb(0, 0, 0)'],
  });
  assert.strictEqual(res.ok, true, `expected pass for visible stack: ${visibleStack}`);
  assert.strictEqual(res.surfaceBg, 'rgb(255, 238, 102)', `unexpected surfaceBg for ${visibleStack}`);
  assert(res.ratio > 17 && res.ratio < 18, `expected ~17.67 for ${visibleStack}, got ${res.ratio}`);
}

// Translucent front collar over an offset, blurred, or unparseable back shadow fails closed instead of assuming surfaceBg behind it.
for (const uncertainBack of [
  'rgba(0, 0, 0, 0.6) 0px 0px 0px 2px, rgb(255, 255, 255) 1px 0px 0px 4px',
  'rgba(0, 0, 0, 0.6) 0px 0px 0px 2px, rgb(255, 255, 255) 0px 0px 4px 4px',
  'rgba(0, 0, 0, 0.6) 0px 0px 0px 2px, oklch(1 0 0) 0px 0px 0px 4px',
]) {
  const res = audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: 'rgb(128, 128, 128)',
    boxShadow: uncertainBack,
    bg: 'rgb(128, 128, 128)',
    surfaceLayers: ['rgb(128, 128, 128)'],
  });
  assert.strictEqual(res.ok, false, `expected failure for translucent over uncertain back: ${uncertainBack}`);
  assert(res.ratio < 3, `expected <3 contrast for ${uncertainBack}, got ${res.ratio}`);
}

// Sharp offset shadows that cover all four sides around the outline cannot hide behind a high-contrast page background.
for (const darkCover of [
  'rgb(0, 0, 0) 1px 0px 0px 8px',
  'rgb(0, 0, 0) 0px 1px 0px 8px',
  'rgb(0, 0, 0) 1px 0px 0px 1px, rgb(0, 0, 0) 0px 0px 0px 8px',
]) {
  const res = audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: 'rgb(0, 0, 0)',
    boxShadow: darkCover,
    bg: 'rgb(0, 0, 0)',
    surfaceLayers: ['rgb(255, 255, 255)'],
  });
  assert.strictEqual(res.ok, false, `expected failure on white surface for ${darkCover}`);
  assert.strictEqual(res.surfaceBg, 'rgb(0, 0, 0)');
  assert(Math.abs(res.ratio - 1) < 0.01);
}

// One-sided offset shadow or an opaque contrasting layer in front of a dark layer preserves contrast on a white surface.
for (const partialOrShielded of [
  'rgb(0, 0, 0) 8px 0px 0px 6px',
  'rgb(0, 0, 0) 0px 8px 0px 6px',
  'rgb(0, 0, 0) 1px 0px 0px 1px, rgb(255, 255, 255) 0px 0px 0px 8px, rgb(0, 0, 0) 0px 0px 0px 8px',
]) {
  const res = audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: 'rgb(0, 0, 0)',
    boxShadow: partialOrShielded,
    bg: 'rgb(0, 0, 0)',
    surfaceLayers: ['rgb(255, 255, 255)'],
  });
  assert.strictEqual(res.ok, true, `expected pass on white surface for ${partialOrShielded}`);
  assert(res.ratio > 20, `expected ~21 contrast for ${partialOrShielded}, got ${res.ratio}`);
}

// Verify the single injected browser helper script computes translucent layers identically.
const browserContext = { window: {} };
vm.runInNewContext([
  'window.__aa2FocusAuditHelpers = (() => {',
  audit.parseRgba.toString(),
  audit.collectBackgroundLayers.toString(),
  'return { parseRgba, collectBackgroundLayers };',
  '})();',
].join('\n'), browserContext);
const htmlNode = { tagName: 'HTML', parentElement: null, _bg: 'rgb(255, 255, 255)' };
const panelNode = { tagName: 'DIV', parentElement: htmlNode, _bg: 'rgba(0, 0, 0, 0.4)' };
const buttonNode = { tagName: 'BUTTON', parentElement: panelNode, _bg: 'rgb(255, 255, 255)' };
const layers = browserContext.window.__aa2FocusAuditHelpers.collectBackgroundLayers(
  buttonNode,
  (node) => ({ backgroundColor: node._bg }),
  { includeSelf: false }
);
assert.deepStrictEqual(Array.from(layers), ['rgba(0, 0, 0, 0.4)', 'rgb(255, 255, 255)']);
assert.strictEqual(audit.flattenLayers(Array.from(layers)), 'rgb(153, 153, 153)');
"""
        audit_dir = STATIC.parent.parent / 'tools/audit/theme-contrast'
        with tempfile.TemporaryDirectory() as tmpdir:
            env = dict(os.environ)
            env['FOCUS_AUDIT_PATH'] = str(audit_dir / 'focus-audit.js')
            env['FOCUS_OUT_DIR'] = tmpdir
            result = subprocess.run(
                ['node', '-e', script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_focus_collar_contrast_matches_chrome_pixels(self):
        """#3520: only shadow bands visible next to the outline can supply contrast."""
        import subprocess
        import tempfile

        from PIL import Image

        from tests.test_dropdown_layers import find_browser

        black = 'rgb(0, 0, 0)'
        yellow = 'rgb(255, 238, 102)'
        cases = [
            (0, f'{yellow} 0 0 0 3px', False),
            (1, f'{yellow} 0 0 0.5px 1px', True),
            (2, f'{yellow} 0 0 0.5px 4px', True),
            (2, f'{black} 0 0 0.5px 4px, {yellow} 0 0 0 4px', False),
            (0, f'{yellow} 0 0 0.5px 3px', False),
            (0, f'{yellow} 0 0 0 4px', True),
            (2, f'{yellow} 0 0 0 1px', False),  # stops before the inner edge
            (2, f'{yellow} 0 0 0 2px', True),
            (2, f'{yellow} 0 0 0 4px', True),
            (2, f'{yellow} 0 0 0 6px', True),
            (0, f'{black} 0 0 0 5px, {yellow} 0 0 0 4px', False),
            (2, f'{black} 0 0 0 5px, {yellow} 0 0 0 6px', True),
            (2, f'{yellow} 0 0 0 2px, {black} 0 0 0 6px', True),
            (2, f'{black} 1px 0 0 8px, {yellow} 0 0 0 2px', False),
            (2, f'{black} 0 0 4px 8px, {yellow} 0 0 0 2px', False),
            (2, f'{yellow} 0 0 0 2px, {black} 1px 0 0 8px', True),
            (2, f'inset 0 0 0 4px {black}, {yellow} 0 0 0 2px', True),
            (2, f'inset 0 0 0 4px oklch(0 0 0), {yellow} 0 0 0 2px', True),
            (2, f'0 0 0 4px oklch(0 0 0) inset, {yellow} 0 0 0 2px', True),
            (2, f'1px 0 0 8px oklch(0 0 0), {yellow} 0 0 0 2px', False),
            (2, f'rgba(0, 0, 0, 0) 1px 0 4px 8px, {yellow} 0 0 0 2px', True),
            (2, f'{black} 0 0 0 -2px, {yellow} 0 0 0 2px', True),
        ]
        styles = []
        markup = ['<style>body{background:black}button{position:absolute;top:40px;'
                  'width:94px;height:38px;background:black;border:0;border-radius:0;outline:3px solid black}</style>']
        for i, (offset, shadow, _) in enumerate(cases):
            markup.append(f'<button style="left:{20 + i * 124}px;outline-offset:{offset}px;box-shadow:{shadow}"></button>')
            styles.append(dict(outlineStyle='solid', outlineColor=black, outlineWidth='3px',
                               outlineOffset=f'{offset}px', boxShadow=shadow, surfaceBg=black, width=94, height=38))
        audit = STATIC.parent.parent / 'tools/audit/theme-contrast/focus-audit.js'
        result = subprocess.run(
            ['node', '-e', 'const audit = require(process.argv[1]);'
             'console.log(JSON.stringify(JSON.parse(process.argv[2]).map(audit.evaluateFocusStyle)));',
             str(audit), json.dumps(styles)], capture_output=True, text=True, check=True, timeout=15,
        )
        scores = json.loads(result.stdout)
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / 'collars.html'
            fixture.write_text(''.join(markup), encoding='utf-8')
            screenshot = Path(directory) / 'collars.png'
            subprocess.run([
                find_browser(), '--headless=new', '--disable-gpu', '--no-sandbox', '--disable-dev-shm-usage',
                '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
                f'--user-data-dir={directory}/profile', f'--window-size={40 + len(cases) * 124},300', '--force-device-scale-factor=1',
                f'--screenshot={screenshot}', fixture.as_uri(),
            ], capture_output=True, check=True, timeout=45)
            with Image.open(screenshot) as image:
                for i, (offset, shadow, visible) in enumerate(cases):
                    with self.subTest(offset=offset, shadow=shadow):
                        left = 20 + i * 124
                        right = left + 94
                        edges = [right + offset + 3]
                        if offset:
                            edges.append(right + offset - 1)
                        pixels = [image.getpixel((x, 60))[:3] for x in edges]
                        self.assertEqual(visible, (255, 238, 102) in pixels)
                        if 'oklch(' in shadow:
                            collar = image.crop((left - 2, 38, right + 2, 80)).convert('RGB')
                            # The 2px collar covers 98 * 42 - 94 * 38 pixels.
                            yellow_pixels = sum(n for n, rgb in collar.getcolors() if rgb == (255, 238, 102))
                            self.assertEqual(544 if visible else 0, yellow_pixels)
                        self.assertEqual(visible, scores[i]['ok'])
                        if offset == 1 and '0.5px' in shadow:
                            # Chrome saturates the inner pixel. The Gaussian
                            # at its center covers about 98 percent of it.
                            self.assertAlmostEqual(17.67, scores[i]['ratio'], delta=1)
                        elif offset == 0 and '0.5px' in shadow:
                            # The first pixel beyond the spread is faintly lit.
                            self.assertTrue(3 <= pixels[0][0] <= 9, pixels)
                            self.assertAlmostEqual(1.03, scores[i]['ratio'], places=2)
                        else:
                            self.assertAlmostEqual(17.67 if visible else 1, scores[i]['ratio'], places=2)

    def test_focus_audit_fails_closed_on_white_bg_blurred_and_modern_shadows(self):
        """#3621: blurred or unparseable outer shadows on white surfaces must fail closed instead of scoring 21.00:1."""
        import os
        import subprocess
        import tempfile

        script = r"""
const assert = require('assert');
const Module = require('module');
const path = require('path');
const audit = require(process.env.FOCUS_AUDIT_PATH);
const outDir = process.env.FOCUS_OUT_DIR;

const white = 'rgb(255, 255, 255)';
const black = 'rgb(0, 0, 0)';
const yellow = 'rgb(255, 238, 102)';

function evalWhite(boxShadow, extra = {}) {
  return audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: black,
    boxShadow,
    bg: black,
    surfaceLayers: [white],
    ...extra,
  });
}

// Unparseable reaching outer shadows on white must fail closed at 1.00:1 with obscured reason.
for (const unparseableShadow of [
  `${black} 1px 0px 0px 1px, oklch(0 0 0) 1px 0px 0px 8px`,
  'oklch(0 0 0) 1px 0px 0px 8px',
  'lab(0 0 0) 1px 0px 0px 8px',
  'oklab(0 0 0) 1px 0px 0px 8px',
  'lch(0 0 0) 1px 0px 0px 8px',
  'color(display-p3 0 0 0) 1px 0px 0px 8px',
  'oklch(0 0 0 / 0.5) 0px 0px 4px 16px',
  `${black} 0px 0px 0px 1rem`,
  'rgb(bad) 0px 0px 0px 8px',
  'rgba(255, 255, 255, 0.5) 0px 0px 0px 8px, oklch(0 0 0) 0px 0px 0px 8px',
  `${yellow} 0px 0px 0px 1px, oklch(0 0 0) 1px 0px 0px 8px`,
]) {
  const res = evalWhite(unparseableShadow);
  assert.strictEqual(res.ok, false, `expected fail on white for ${unparseableShadow}`);
  assert.strictEqual(res.ratio, 1, `expected 1.00 on white for ${unparseableShadow}, got ${res.ratio}`);
  assert.strictEqual(res.surfaceBg, white, `unexpected surfaceBg on white for ${unparseableShadow}`);
  assert(String(res.reason || '').includes('obscured'), `expected obscured reason for ${unparseableShadow}, got ${res.reason}`);
}

// Reaching blurred dark shadows on white whose worst-case composited contrast drops < 3:1 must fail.
for (const obscuredBlurShadow of [
  `${black} 0px 0px 4px 16px`,
  `${black} 0px 0px 4px 16px, ${yellow} 0px 0px 0px 2px`,
  `${black} 1px 0px 0px 1px, ${black} 0px 0px 4px 16px`,
  `rgba(255, 255, 255, 0.2) 0px 0px 0px 8px, ${black} 0px 0px 4px 16px`,
  `${yellow} 0px 0px 0px 1px, ${black} 0px 0px 4px 16px`,
  'rgba(0, 0, 0, 0.75) 0px 0px 4px 16px',
  `${black} 0px 0px 4px 6px`,
]) {
  const res = evalWhite(obscuredBlurShadow);
  assert.strictEqual(res.ok, false, `expected blurred fail on white for ${obscuredBlurShadow}`);
  assert(res.ratio < 3, `expected <3 on white for ${obscuredBlurShadow}, got ${res.ratio}`);
  assert(String(res.reason || '').includes('obscured'), `expected obscured reason for ${obscuredBlurShadow}, got ${res.reason}`);
}

// Sharp reaching color(srgb 0 0 0) parses to exact black and fails at 1.00:1 on white.
const srgbDark = evalWhite('color(srgb 0 0 0) 1px 0px 0px 8px');
assert.strictEqual(srgbDark.ok, false);
assert.strictEqual(srgbDark.ratio, 1);
assert.strictEqual(srgbDark.surfaceBg, black);

// Zero outline-offset still fails closed when blur reaches past the outer edge.
const zeroOffsetBlur = evalWhite(`${black} 0px 0px 4px 16px`, { outlineOffset: '0px' });
assert.strictEqual(zeroOffsetBlur.ok, false);
assert.strictEqual(zeroOffsetBlur.ratio, 1);
assert(String(zeroOffsetBlur.reason || '').includes('obscured'));

// Negative controls on white: unshadowed, inset modern/blurred, transparent outer, non-reaching blur,
// sharp offset shielded by opaque white, and one-sided sharp offset must keep passing at 21.00:1.
for (const safeWhiteShadow of [
  'none',
  'inset 0 0 0 4px oklch(0 0 0)',
  '0 0 0 4px oklch(0 0 0) inset',
  'inset 0 0 0 4px lab(0 0 0)',
  '0 0 0 4px color(srgb 0 0 0) inset',
  `inset 0 0 4px 16px ${black}`,
  'rgba(0, 0, 0, 0) 0px 0px 4px 16px',
  'rgba(0, 0, 0, 0) 1px 0px 0px 8px',
  `${black} 0px 0px 4px -20px`,
  `${black} 1px 0px 0px 1px, ${white} 0px 0px 0px 8px, oklch(0 0 0) 0px 0px 0px 8px`,
  `${black} 1px 0px 0px 1px, ${white} 0px 0px 0px 8px, ${black} 0px 0px 4px 16px`,
  `${black} 8px 0px 0px 6px`,
]) {
  const res = evalWhite(safeWhiteShadow);
  assert.strictEqual(res.ok, true, `expected pass on white for ${safeWhiteShadow}`);
  assert(res.ratio > 20.9, `expected ~21.00 on white for ${safeWhiteShadow}, got ${res.ratio}`);
}

const zeroOffsetNonReaching = evalWhite(`${black} 0px 0px 4px -20px`, { outlineOffset: '0px' });
assert.strictEqual(zeroOffsetNonReaching.ok, true);
assert(zeroOffsetNonReaching.ratio > 20.9);

// Opaque sharp yellow collar in front of blurred or modern outer shadows must pass at ~17.67:1 on both white and black.
for (const shieldedCollar of [
  `${yellow} 0px 0px 0px 2px, ${black} 0px 0px 4px 16px`,
  `${yellow} 0px 0px 0px 2px, oklch(0 0 0) 1px 0px 0px 8px`,
]) {
  for (const surface of [white, black]) {
    const res = audit.evaluateFocusStyle({
      outlineStyle: 'solid',
      outlineWidth: '3px',
      outlineOffset: '2px',
      outlineColor: black,
      boxShadow: shieldedCollar,
      bg: surface,
      surfaceLayers: [surface],
    });
    assert.strictEqual(res.ok, true, `expected pass on ${surface} for ${shieldedCollar}`);
    assert.strictEqual(res.surfaceBg, yellow);
    assert(res.ratio > 17 && res.ratio < 18, `expected ~17.67 for ${shieldedCollar}, got ${res.ratio}`);
  }
}

// Inset or transparent shadows before a 2px yellow collar must pass at ~17.67:1 on black (and 21.00:1 on white outer edge).
for (const ignoredBeforeCollar of [
  `inset 0 0 0 4px oklch(0 0 0), ${yellow} 0px 0px 0px 2px`,
  `0 0 0 4px oklch(0 0 0) inset, ${yellow} 0px 0px 0px 2px`,
  `inset 0 0 4px 16px ${black}, ${yellow} 0px 0px 0px 2px`,
  `rgba(0, 0, 0, 0) 0px 0px 4px 16px, ${yellow} 0px 0px 0px 2px`,
]) {
  const onBlack = audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: black,
    boxShadow: ignoredBeforeCollar,
    bg: black,
    surfaceLayers: [black],
  });
  assert.strictEqual(onBlack.ok, true, `expected pass on black for ${ignoredBeforeCollar}`);
  assert.strictEqual(onBlack.surfaceBg, yellow);
  assert(onBlack.ratio > 17 && onBlack.ratio < 18, `expected ~17.67 on black for ${ignoredBeforeCollar}, got ${onBlack.ratio}`);

  const onWhite = evalWhite(ignoredBeforeCollar);
  assert.strictEqual(onWhite.ok, true, `expected pass on white for ${ignoredBeforeCollar}`);
  assert.strictEqual(onWhite.surfaceBg, white);
  assert(onWhite.ratio > 20.9, `expected ~21.00 on white for ${ignoredBeforeCollar}, got ${onWhite.ratio}`);
}

function makeControl(id, boxShadow, parentElement) {
  const attrs = new Map();
  return {
    tagName: 'BUTTON',
    id,
    textContent: id,
    parentElement,
    _computedStyle: {
      visibility: 'visible',
      display: 'block',
      backgroundColor: black,
      outlineStyle: 'solid',
      outlineWidth: '3px',
      outlineOffset: '2px',
      outlineColor: black,
      boxShadow,
    },
    getBoundingClientRect: () => ({ width: 94, height: 38 }),
    closest: () => null,
    removeAttribute: (k) => attrs.delete(k),
    setAttribute: (k, v) => attrs.set(k, v),
    getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
  };
}

async function runMockAudit(name, controls, required) {
  process.env.AA2_FOCUS_OUT = path.join(outDir, name + '.json');
  process.env.AA2_REQUIRE_SEEDED = '0';
  process.exitCode = 0;
  audit.THEMES.splice(0, audit.THEMES.length, 'light');
  const tagged = new Map();
  let currentTab = 'home';
  const origLoad = Module._load;
  const origDocument = global.document;
  const origGetComputedStyle = global.getComputedStyle;
  Module._load = function (request, parent, isMain) {
    if (request === 'puppeteer-core') {
      return {
        launch: async () => ({
          newPage: async () => ({
            setViewport: async () => {},
            goto: async () => ({ ok: () => true, status: () => 200 }),
            createCDPSession: async () => ({
              send: async (method, params) => {
                if (method === 'DOM.getDocument') {
                  return { root: { nodeId: 1 } };
                }
                if (method === 'DOM.querySelector') {
                  const m = /data-focus-audit-id="(\d+)"/.exec(params.selector || '');
                  return { nodeId: m ? Number(m[1]) + 10 : 0 };
                }
                return {};
              },
            }),
            evaluate: async (fn, arg) => {
              if (arg && typeof arg.timeoutMs === 'number') {
                return true;
              }
              if (typeof arg === 'string' && fn.toString().includes('.tab-content')) {
                currentTab = arg;
                return undefined;
              }
              if (arg && typeof arg === 'object' && Array.isArray(arg.list)) {
                return Object.fromEntries(arg.list.map((sel) => [sel, 0]));
              }
              const elementsBySel = (tab, sel) => {
                if (tab !== 'home') {
                  return [];
                }
                if (sel === '.task-guide-card') {
                  return [required[0]];
                }
                if (sel === '.help-disabled-control') {
                  return [required[1]];
                }
                if (sel.includes('a[href]')) {
                  return controls;
                }
                return [];
              };
              if (Array.isArray(arg)) {
                tagged.clear();
                global.document = {
                  documentElement: { removeAttribute() {}, setAttribute() {} },
                  querySelectorAll: (sel) => {
                    if (sel === '[data-focus-audit-id]') {
                      return [];
                    }
                    return elementsBySel(currentTab, sel);
                  },
                };
                global.getComputedStyle = (el) => el._computedStyle;
                const found = fn(arg);
                for (const sel of [...arg, 'a[href], button, input, select, textarea, summary, [tabindex]']) {
                  for (const el of elementsBySel(currentTab, sel)) {
                    const id = el.getAttribute('data-focus-audit-id');
                    if (id !== null) {
                      tagged.set(id, el);
                    }
                  }
                }
                return found;
              }
              if (typeof arg === 'number') {
                global.document = {
                  querySelector: (sel) => {
                    const m = /data-focus-audit-id="(\d+)"/.exec(sel);
                    return m ? tagged.get(m[1]) || null : null;
                  },
                };
                global.getComputedStyle = (el) => el._computedStyle;
                return fn(arg);
              }
              return undefined;
            },
          }),
          close: async () => {},
        }),
      };
    }
    return origLoad.call(this, request, parent, isMain);
  };
  try {
    const report = await audit.runAudit();
    return { exitCode: process.exitCode || 0, report };
  } finally {
    Module._load = origLoad;
    global.document = origDocument;
    global.getComputedStyle = origGetComputedStyle;
  }
}

(async () => {
  const plate = { tagName: 'DIV', parentElement: null, _computedStyle: { backgroundColor: white } };
  const required = [
    makeControl('guide', 'none', plate),
    makeControl('help', 'none', plate),
  ];
  const failingRun = await runMockAudit('white_bg_fail', [
    makeControl('blur-white', `${black} 0px 0px 4px 16px`, plate),
    makeControl('modern-white', 'oklch(0 0 0) 1px 0px 0px 8px', plate),
    makeControl('lab-white', 'lab(0 0 0) 1px 0px 0px 8px', plate),
    makeControl('color-srgb-white', 'color(srgb 0 0 0) 1px 0px 0px 8px', plate),
    makeControl('offset-before-blur-white', `${black} 1px 0px 0px 1px, ${black} 0px 0px 4px 16px`, plate),
    makeControl('offset-before-modern-white', `${black} 1px 0px 0px 1px, oklch(0 0 0) 1px 0px 0px 8px`, plate),
    makeControl('blur-before-collar-white', `${black} 0px 0px 4px 16px, ${yellow} 0px 0px 0px 2px`, plate),
    makeControl('safe-white', 'none', plate),
  ], required);
  assert.strictEqual(failingRun.exitCode, 1);
  assert.deepStrictEqual(
    failingRun.report.findings.map((f) => f.control.id),
    [
      'blur-white',
      'modern-white',
      'lab-white',
      'color-srgb-white',
      'offset-before-blur-white',
      'offset-before-modern-white',
      'blur-before-collar-white',
    ]
  );

  const personaPlate = { tagName: 'DIV', parentElement: null, _computedStyle: { backgroundColor: 'rgb(248, 249, 250)' } };
  const personaApproved = makeControl(
    'persona-approved',
    'color(srgb 0.105882 0.433333 0.287255) 0px 0px 0px 1px inset, color(srgb 0.105882 0.433333 0.287255) 0px 0px 10px 0px',
    personaPlate
  );
  personaApproved._computedStyle.outlineColor = 'rgb(13, 110, 253)';
  personaApproved._computedStyle.outlineOffset = '3px';

  const passingRun = await runMockAudit('white_bg_pass', [
    makeControl('unshadowed-white', 'none', plate),
    makeControl('detached', `120px 0 0 8px ${black}, -120px 0 0 8px ${black}`, plate),
    makeControl('detached-vertical', `0 65px 0 8px ${black}, 0 -65px 0 8px ${black}`, plate),
    makeControl('inset-oklch', 'inset 0 0 0 4px oklch(0 0 0)', plate),
    makeControl('inset-blur', `inset 0 0 4px 16px ${black}`, plate),
    makeControl('collar-before-blur', `${yellow} 0px 0px 0px 2px, ${black} 0px 0px 4px 16px`, plate),
    makeControl('transparent-outer', 'rgba(0, 0, 0, 0) 0px 0px 4px 16px', plate),
    makeControl('transparent-modern', 'oklch(0 0 0 / 0) 0px 0px 4px 16px', plate),
    makeControl('zero-reach-srgb', 'color(srgb 0 0 0) 0px 0px 0px 0px', plate),
    makeControl('one-sided-blur', `${black} 18px 0px 4px 6px`, plate),
    makeControl('faint-rgb-blur', 'rgba(0, 0, 0, 0.01) 0px 0px 4px 16px', plate),
    personaApproved,
  ], required);
  assert.strictEqual(passingRun.exitCode, 0);
  assert.strictEqual(passingRun.report.findings.length, 0);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        audit_dir = STATIC.parent.parent / 'tools/audit/theme-contrast'
        with tempfile.TemporaryDirectory() as tmpdir:
            env = dict(os.environ)
            env['FOCUS_AUDIT_PATH'] = str(audit_dir / 'focus-audit.js')
            env['FOCUS_OUT_DIR'] = tmpdir
            result = subprocess.run(
                ['node', '-e', script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_focus_audit_preserves_geometry_alpha_per_side_and_blur_attenuation(self):
        """#3621 round 2: color(srgb), modern /alpha + geometry, per-side reach, and blur attenuation stay accurate."""
        import os
        import subprocess

        script = r"""
const assert = require('assert');
const audit = require(process.env.FOCUS_AUDIT_PATH);

const white = 'rgb(255, 255, 255)';
const black = 'rgb(0, 0, 0)';

function evalWhite(boxShadow, extra = {}) {
  return audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: black,
    boxShadow,
    bg: black,
    surfaceLayers: [white],
    ...extra,
  });
}

// 1. parseRgba supports color(srgb ...) numeric and percentage channels plus optional alpha, and rejects non-sRGB.
const srgbParsed = audit.parseRgba('color(srgb 0.105882 0.433333 0.287255)');
assert(srgbParsed && Math.abs(srgbParsed.r - 27) < 0.1 && Math.abs(srgbParsed.g - 110.5) < 0.1 && Math.abs(srgbParsed.b - 73.25) < 0.1 && srgbParsed.a === 1);
assert.deepStrictEqual(audit.parseRgba('color(srgb 100% 50% 0% / 50%)'), { r: 255, g: 127.5, b: 0, a: 0.5 });
assert.deepStrictEqual(audit.parseRgba('color(srgb 0 0 0 / 0)'), { r: 0, g: 0, b: 0, a: 0 });
assert.deepStrictEqual(audit.parseRgba('rgb(0 0 0 / 0.01)'), { r: 0, g: 0, b: 0, a: 0.01 });
assert.deepStrictEqual(audit.parseRgba('rgb(0 0 0 / 50%)'), { r: 0, g: 0, b: 0, a: 0.5 });
assert.strictEqual(audit.parseRgba('color(display-p3 0 0 0)'), null);
assert.strictEqual(audit.parseRgba('color(srgb-linear 0 0 0)'), null);
assert.strictEqual(audit.parseRgba('color(srgb 0 0 0 / )'), null);
assert.strictEqual(audit.parseRgba('rgb(0 0 0 / )'), null);

// 2. parseBoxShadows preserves geometry and alpha on modern color functions and fails closed on malformed syntax.
const zeroAlphaModern = audit.parseBoxShadows('0 0 4px 16px oklch(0 0 0 / 0)')[0];
assert.strictEqual(zeroAlphaModern.inset, false);
assert.strictEqual(zeroAlphaModern.hasGeometry, true);
assert.strictEqual(zeroAlphaModern.alpha, 0);
assert.strictEqual(zeroAlphaModern.blur, 4);
assert.strictEqual(zeroAlphaModern.spread, 16);

const zeroReachSrgb = audit.parseBoxShadows('0 0 0 0 color(srgb 0 0 0)')[0];
assert.strictEqual(zeroReachSrgb.unparseable, false);
assert.strictEqual(zeroReachSrgb.hasGeometry, true);
assert.deepStrictEqual(zeroReachSrgb.color, { r: 0, g: 0, b: 0, a: 1 });
assert.strictEqual(zeroReachSrgb.spread, 0);

for (const malformed of [
  'rgb(0, 0, 0) 0px 0px -4px 8px',
  'rgb(0, 0, 0) 0px 0px 0px 1rem',
  '0px 0px rgb(0, 0, 0) 0px 8px',
  'inset inset 0px 0px 0px 8px rgb(0, 0, 0)',
  'oklch(0 0 0 0px 0px 0px 8px',
  '0px 0px 0px 0px oklch(0 0 0',
]) {
  const parsed = audit.parseBoxShadows(malformed)[0];
  assert.strictEqual(parsed.hasGeometry, false, `expected hasGeometry=false for ${malformed}`);
}

// 3. All four Round 1 review visible false-failure cases must pass (both raw CSS and Chrome serialized forms).
for (const visibleCase of [
  '0 0 4px 16px oklch(0 0 0 / 0)',
  'oklch(0 0 0 / 0) 0px 0px 4px 16px',
  '0 0 4px 16px oklch(0 0 0 / 0%)',
  '0 0 4px 16px lab(0 0 0 / 0)',
  '0 0 4px 16px oklab(0 0 0 / 0)',
  '0 0 4px 16px lch(0 0 0 / 0)',
  '0 0 4px 16px color(display-p3 0 0 0 / 0)',
  '0 0 0 0 color(srgb 0 0 0)',
  'color(srgb 0 0 0) 0px 0px 0px 0px',
  '0 0 0 0 oklch(0 0 0)',
  'oklch(0 0 0) 0px 0px 0px 0px',
  '18px 0 4px 6px black',
  'rgb(0, 0, 0) 18px 0px 4px 6px',
  'rgb(0, 0, 0) -18px 0px 4px 6px',
  'rgb(0, 0, 0) 0px 18px 4px 6px',
  'rgb(0, 0, 0) 0px -18px 4px 6px',
  '18px 0 4px 6px oklch(0 0 0)',
]) {
  const res = evalWhite(visibleCase);
  assert.strictEqual(res.ok, true, `expected pass for ${visibleCase}`);
  assert(res.ratio > 20.9, `expected ~21.00 for ${visibleCase}, got ${res.ratio}`);
}

for (const faintBlur of [
  '0 0 4px 16px rgb(0 0 0 / 0.01)',
  'rgba(0, 0, 0, 0.01) 0px 0px 4px 16px',
  'color(srgb 0 0 0 / 0.01) 0px 0px 4px 16px',
]) {
  const res = evalWhite(faintBlur);
  assert.strictEqual(res.ok, true, `expected pass for ${faintBlur}`);
  assert(res.ratio > 20.3 && res.ratio < 20.6, `expected ~20.47 for ${faintBlur}, got ${res.ratio}`);
  assert.strictEqual(res.surfaceBg, 'rgb(252, 252, 252)');
}

// Paired negative control: opposing one-sided shadows covering all four sides must fail closed.
const allFourCovered = evalWhite(`${black} 18px 0px 4px 6px, ${black} -18px 0px 4px 6px`);
assert.strictEqual(allFourCovered.ok, false);
assert(allFourCovered.ratio < 3, `expected <3 when all four sides covered, got ${allFourCovered.ratio}`);

// A displaced rectangle can miss the band along either axis. Moving the
// same pair back across the control must still obscure all four sides.
const box = { width: 32, height: 24 };
const detached = `65px 0 0 8px ${black}, -65px 0 0 8px ${black}`;
for (const pair of [
  detached,
  `50px 40px 0 12px ${black}, -50px -40px 0 12px ${black}`,
  `${detached}, 0 65px 0 8px ${black}, 0 -65px 0 8px ${black}`,
  '65px 0 4px 8px oklch(0 0 0), -65px 0 4px 8px oklch(0 0 0)',
  `0 0 58px -18px ${black}`,
]) {
  assert.strictEqual(evalWhite(pair, box).ratio, 21, pair);
}
assert.strictEqual(evalWhite(`9px 0 0 6px ${black}, -9px 0 0 6px ${black}`, box).ratio, 1);
assert.strictEqual(evalWhite(`0 0 4px 6px ${black}`, box).surfaceBg, 'rgb(79, 79, 79)');

// Chrome 159 measured at most 1.36 on the gray ring and at least 5.46
// on the black one. Both dimensions matter at these blur radii.
const gray = 'rgb(136, 136, 136)';
const wide = `0 0 96px 43px ${black}`;
const hidden = evalWhite(wide, { width: 28, height: 14, outlineColor: gray });
assert.strictEqual(hidden.ok, false);
assert(hidden.ratio > 1.2 && hidden.ratio < 1.4);
const visible = evalWhite(`0 0 180px 82px ${black}`, { width: 20, height: 14 });
assert.strictEqual(visible.ok, true);
assert(visible.ratio > 5.4 && visible.ratio < 6);
// Without measurements the opacity interval crosses gray, although
// white and the darkest possible blend both contrast with the outline.
assert.strictEqual(evalWhite(wide, { outlineColor: gray }).ratio, 1);

assert.deepStrictEqual(audit.parseRgba('color(srgb 0 0 0 / none)'), { r: 0, g: 0, b: 0, a: 0 });
assert.strictEqual(audit.parseRgba('rgb(0 0 0 / none)').a, 0);
for (const color of ['color(srgb 0 0 0 / none)', 'oklch(0 0 0 / none)']) {
  assert.strictEqual(evalWhite(`0 0 0 10px ${color}`, box).ratio, 21);
}
assert.strictEqual(evalWhite('0 0 0 10px color(srgb 0 0 0)', box).ratio, 1);
const half = '0 0 0 10px color(srgb 0 0 0 / 0.5)';
assert.strictEqual(evalWhite(half, { ...box, outlineColor: gray }).ok, false);
assert.strictEqual(evalWhite(half, box).surfaceBg, 'rgb(128, 128, 128)');

// The first pixel beyond a 0.5px blur still gets a little color.
// Treating the blur as a sharp shadow would leave it completely black.
const tail = evalWhite('0 0 0.5px 3px rgb(255, 238, 102)', {
  ...box, outlineOffset: '0px', surfaceLayers: [black],
});
assert.strictEqual(tail.surfaceBg, 'rgb(6, 5, 2)');
const collar = evalWhite('0 0 0.5px 1px rgb(255, 238, 102)', {
  ...box, outlineOffset: '1px', surfaceLayers: [black],
});
assert.strictEqual(collar.surfaceBg, 'rgb(249, 233, 100)');

// 4. casting.css:35 Persona approved button (color(srgb ...) blurred glow) passes on all 6 themes.
const personaThemes = [
  ['light', 'rgb(13, 110, 253)', 'color(srgb 0.105882 0.433333 0.287255)', 'rgb(248, 249, 250)', 3.5],
  ['night', 'rgb(110, 168, 254)', 'color(srgb 0.290196 0.619608 0.479412)', 'rgb(44, 48, 64)', 4.5],
  ['super-night', 'rgb(138, 180, 248)', 'color(srgb 0.308824 0.636275 0.493137)', 'rgb(24, 24, 24)', 7.0],
  ['cyberpunk', 'rgb(0, 240, 255)', 'color(srgb 0.298039 0.639216 0.497059)', 'rgb(23, 29, 44)', 10.0],
  ['bread', 'rgb(170, 41, 77)', 'color(srgb 0.12451 0.445098 0.302941)', 'rgb(228, 221, 225)', 4.2],
  ['leek', 'rgb(57, 197, 187)', 'color(srgb 0.295098 0.633333 0.482353)', 'rgb(36, 54, 61)', 4.9],
];
for (const [theme, outlineColor, glowColor, surfaceBg, minRatio] of personaThemes) {
  const res = audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '3px',
    outlineColor,
    boxShadow: `${glowColor} 0px 0px 0px 1px inset, ${glowColor} 0px 0px 10px 0px`,
    bg: surfaceBg,
    surfaceLayers: ['rgba(0, 0, 0, 0)', surfaceBg],
  });
  assert.strictEqual(res.ok, true, `expected Persona approved pass in ${theme}`);
  assert(res.ratio >= minRatio, `expected >=${minRatio} in ${theme}, got ${res.ratio}`);
}

// Paired negative control: wide-spread blurred color(srgb ...) matching outline color obscures both edges and fails.
const obscuredSrgbGlow = audit.evaluateFocusStyle({
  outlineStyle: 'solid',
  outlineWidth: '3px',
  outlineOffset: '3px',
  outlineColor: 'rgb(13, 110, 253)',
  boxShadow: 'color(srgb 0.05098 0.431373 0.992157) 0px 0px 10px 16px',
  bg: 'rgb(248, 249, 250)',
  surfaceLayers: ['rgb(248, 249, 250)'],
});
assert.strictEqual(obscuredSrgbGlow.ok, false);
assert(obscuredSrgbGlow.ratio < 1.1, `expected ~1.00 obscured srgb glow, got ${obscuredSrgbGlow.ratio}`);
"""
        audit_dir = STATIC.parent.parent / 'tools/audit/theme-contrast'
        env = dict(os.environ)
        env['FOCUS_AUDIT_PATH'] = str(audit_dir / 'focus-audit.js')
        result = subprocess.run(
            ['node', '-e', script],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_focus_audit_bounds_fractional_shadow_pixels_and_layer_blends(self):
        """#3621: check both adjacent pixels and attainable blends across the layer cutoff."""
        import os
        import subprocess

        script = r"""
const assert = require('node:assert/strict');
const audit = require(process.env.FOCUS_AUDIT_PATH);
const black = 'rgb(0,0,0)';
const white = 'rgb(255,255,255)';
const red = 'rgb(255,0,0)';
const lime = 'rgb(0,255,0)';
function score(boxShadow, extra = {}) {
  return audit.evaluateFocusStyle({
    outlineStyle: 'solid', outlineWidth: '3px', outlineOffset: '2px',
    outlineColor: black, surfaceBg: white, boxShadow, ...extra,
  }).ratio;
}
for (const [gap, expected] of [[0, 1], [0.1, 1.21], [0.25, 2.03], [0.4, 3.66], [1, 21]]) {
  const y = 40 + gap;
  const x = 60 + gap;
  for (const pair of [
    `0 ${y}px 0 10px ${black}, 0 -${y}px 0 10px ${black}`,
    `-${x}px 0 0 10px ${black}, ${x}px 0 0 10px ${black}`,
  ]) {
    const actual = score(pair, { width: 100, height: 60 });
    assert(Math.abs(actual - expected) < 0.02, `${pair} gave ${actual}`);
  }
}
const seam = (y, other) => `0 ${y}px 0 10px ${black}, 0 -${other}px 0 10px ${black}`;
const box = { width: 100, height: 60 };
assert.equal(score(seam(40.1, 41), box), score(seam(41, 40.1), box));
assert(score(seam(40.25, 40.25), { ...box, scaleX: 2, scaleY: 1 }) < 3);
assert(score(seam(40.25, 40.25), { ...box, scaleX: 1, scaleY: 2 }) > 5);
assert(score(seam(40.4, 40.4), { ...box, scaleY: 0.5 }) < 2);
// A detached white layer starts halfway through the outer pixel.
// It must not hide the underlying black layer at the near sample.
assert.equal(score(`45.5px 0 0 8px ${white}, -45.5px 0 0 8px ${white}, 0 0 0 9px ${black}`,
  { width: 32, height: 24, outlineOffset: '0px', outlineWidth: '5px' }), 1);

const far = ['45.5px 0', '-45.5px 0', '0 37.5px', '0 -37.5px']
  .map((offset) => `${offset} 0 8px ${black}`).join(', ');
assert.equal(score(far, { width: 32, height: 24, outlineOffset: '0px', outlineWidth: '5px' }), 1);
// An unknown blur off the tangent cannot obscure the midpoint pixel.
assert.equal(score('0 65px 2px 10px oklch(0 0 0), 0 -65px 2px 10px oklch(0 0 0)', box), 21);
// Unparseable blur between 1.5x and 3x blur away must not trigger the tail guard.
const farUnparseableBlur = ['100px 0', '-100px 0', '0 100px', '0 -100px']
  .map((offset) => `${offset} 20px 0 oklch(0 0 0)`).join(', ');
assert.equal(score(farUnparseableBlur, { width: 60, height: 60 }), 21);
// Unparseable sharp pairs fail when the gap is narrower than one pixel, pass when clear.
assert.equal(score('0 40.65px 0 10px oklch(0 0 0), 0 -40.15px 0 10px oklch(0 0 0)', box), 1);
assert.equal(score('0 41.5px 0 10px oklch(0 0 0), 0 -41.5px 0 10px oklch(0 0 0)', box), 21);
// Off-center visible 0.80px sharp gaps pass at their actual gap, shifted subpixel seams still fail.
for (const [top, bottom, expected] of [
  [40.65, 40.15, 3.66],
  [40.75, 40.05, 3.66],
  [40.85, 39.95, 3.66],
  [40.6, 40.3, 4.43],
  [40.8, 40.4, 7.37],
  [40.5, 39.75, 1.29],
  [40.35, 40.15, 2.03],
]) {
  const actual = score(seam(top, bottom), box);
  assert(Math.abs(actual - expected) < 0.02, `seam(${top}, ${bottom}) gave ${actual}, expected ${expected}`);
}
// Shifted sharp gap with a translucent full-width third sharp layer.
const midCov = `${seam(40.65, 40.15)}, 0 0 0 10px rgba(0,0,0,0.4)`;
const midCovRatio = score(midCov, box);
assert(midCovRatio > 1.9 && midCovRatio < 2.0, `expected ~1.93, got ${midCovRatio}`);
const midVis = `${seam(40.65, 40.15)}, 0 0 0 10px rgba(0,0,0,0.1)`;
assert(score(midVis, box) > 3.1, `expected >3.1 for faint third layer`);
// Shifted sharp gap evaluates off-center blur at the actual gap coordinate, not the layout midpoint.
const gapPair = `0 35px 0 10px ${black}, 0 -55px 0 10px ${black}`;
assert.equal(score(gapPair, box), 21);
const blurAtGap = `${gapPair}, 30px -10px 4px -24px ${black}, -30px -10px 4px -24px ${black}`;
const blurAtZero = `${gapPair}, 30px 0px 4px -24px ${black}, -30px 0px 4px -24px ${black}`;
const gapBlurRatio = score(blurAtGap, box);
assert(gapBlurRatio > 2.55 && gapBlurRatio < 2.58, `expected ~2.56 at gap blur, got ${gapBlurRatio}`);
assert(score(blurAtZero, box) > 20, 'blur centered away from gap must not hide gap');
const gapBlurScaled = score(blurAtGap, { ...box, scaleX: 1, scaleY: 0.5 });
assert(gapBlurScaled > 2.55 && gapBlurScaled < 2.58, `expected ~2.56 when scaled, got ${gapBlurScaled}`);
// Sharp gap with side length 0 (inline element) falls back cleanly to midpoint 0.
assert.equal(score(`0 0 0 10px ${black}`, { width: 100, height: 0 }), 1);
// Direct unit checks for non-affine projective fallback (unshadowed/faint pass; blur/sharp fail).
assert.equal(score('none', { width: 24, height: 16, projective: true }), 21);
assert.equal(score('0 0 0 0 ' + black, { width: 24, height: 16, projective: true }), 21);
assert.equal(score(`0 0 160px 90px ${black}`, { width: 24, height: 16, projective: true }), 1);
assert.equal(score(`0 0 160px 90px ${black}`, { width: 24, height: 16, projective: true, outlineColor: 'rgb(136,136,136)' }), 1);
assert.equal(score(`0 100px 10px 0 ${black}`, { width: 24, height: 16, projective: true }), 1);
assert(score(`0 0 0 10px ${black}`, { width: 24, height: 16, projective: true, outlineColor: 'rgb(136,136,136)' }) > 5.9);
assert(score('0 0 160px 90px rgba(0,0,0,0.3)', { width: 24, height: 16, projective: true }) > 9);
assert.equal(score(seam(40.4, 40.4), { ...box, projective: true }), 1);
// Half-scale side extent must not peek past the scaled border-box corners.
assert.equal(score(`0 0 0 6px ${black}`, { width: 100, height: 60, scaleX: 0.5, scaleY: 0.5 }), 1);
// Blur-only shadow centered at midpoint must not split sharp-gap candidates to uncovered ends.
assert(score(`30px 0px 4px -20px ${black}, -30px 0px 4px -20px ${black}, 0 60px 0 10px ${black}, 0 -60px 0 10px ${black}`, box) < 1.1);
// Check both straddling pixels when opposite sides of a sharp gap have different colors.
assert(Math.abs(score(`0 40.4px 0 10px rgb(68,68,68), 0 -40.4px 0 10px ${black}`, box) - 3.66) < 0.02);
assert(Math.abs(score(`0 40.4px 0 10px ${black}, 0 -40.4px 0 10px rgb(68,68,68)`, box) - 3.66) < 0.02);
// Zero-height inline side falls back to [0] even when top/bottom sides are covered (no inner edge).
assert.equal(
  score(`0 10px 0 5px ${black}, 0 -10px 0 5px ${black}`, { width: 100, height: 0, outlineOffset: '0px', outlineWidth: '5px' }),
  21
);
// Staggered distance coverage: every tangent position is covered at near or mid/far.
assert.equal(
  score(
    `5.2px -29px 0 0 ${black}, 105.5px 29px 0 0 ${black}, 0 6px 0 0 ${black}, -6px 0 0 0 ${black}, 0 -6px 0 0 ${black}`,
    { width: 100, height: 60, outlineOffset: '0px', outlineWidth: '5px' }
  ),
  1
);
assert.equal(
  score(
    `5.2px -29px 0 0 ${black}, 0 6px 0 0 ${black}, -6px 0 0 0 ${black}, 0 -6px 0 0 ${black}`,
    { width: 100, height: 60, outlineOffset: '0px', outlineWidth: '5px' }
  ),
  21
);
// Neither endpoint matches the gray ink, but an intermediate opacity does.
assert.equal(score(`0 0 160px 90px ${black}`, {
  width: 24, height: 16, scaleX: 2, outlineColor: 'rgb(136,136,136)',
}), 1);

const blur = (color) => `0 0 24px 500px ${color}`;
const mix = [blur('rgb(250,25,40)'), blur('rgb(30,190,50)')].join(', ');
const bound = score(mix, { surfaceBg: 'rgb(176,81,73)', outlineColor: 'rgb(36,36,36)' });
// A fully opaque back layer with front opacity 0.65149 is attainable.
assert(bound > 2.96 && bound <= 2.987873334, `uncertified contrast ${bound}`);
// Non-monotonic Frank-Wolfe dual bound peaks before the last iteration; keep the best plane.
const nonMono = [blur('rgb(132,253,79)'), blur('rgb(222,70,197)'), blur('rgb(204,182,195)')].join(', ');
const nonMonoBound = score(nonMono, { surfaceBg: 'rgb(244,8,224)', outlineColor: black });
assert(nonMonoBound > 5.45 && nonMonoBound < 5.46, `expected best dual plane ~5.455, got ${nonMonoBound}`);
// Nearly opaque paint still transmits the layer beneath it.
const faint = score(blur(lime), { surfaceBg: red, outlineColor: 'rgba(0,0,0,0.999)' });
assert(faint > 3.934 && faint < 3.935);
const backing = score(`0 0 0 10px rgba(255,255,255,0.999), ${blur(black)}`);
assert(backing > 20.95 && backing < 20.96);
const four = Array(4).fill(blur(lime)).join(', ');
for (const stack of [four, `${four}, 0 0 0 10px ${red}`]) {
  const actual = score(stack, { surfaceBg: red });
  assert(actual > 3.9388 && actual <= 3.938903, `four bounded layers gave ${actual}`);
}
assert.equal(score(`${four}, ${blur(lime)}`, { surfaceBg: red }), 1);
// Five-layer independent channel fallback must track the blue channel.
const blue5 = score(
  `0 0 160px 90px rgba(0,0,0,0.5), ${Array(4).fill('0 0 160px 90px rgba(0,0,255,0.5)').join(', ')}`,
  {
    width: 24,
    height: 16,
    scaleX: 2,
    surfaceBg: black,
    outlineColor: white,
  }
);
assert(blue5 > 9.3 && blue5 < 9.4, `expected blue-bounded ~9.35, got ${blue5}`);
// A fixed backing behind a variable blur must be painted first.
const whiteBacking = `0 0 0 10px ${white}`;
assert.equal(score(`${blur(black)}, ${whiteBacking}`), 1);
assert.equal(score(`${whiteBacking}, ${blur(black)}`), 21);
"""
        result = subprocess.run(
            ['node', '-e', script],
            env={**os.environ, 'FOCUS_AUDIT_PATH': str(STATIC.parent.parent / 'tools/audit/theme-contrast/focus-audit.js')},
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_focus_audit_handles_transforms_sharp_midpoints_and_blend_curve(self):
        """#3621 round 4: layout box for transforms, sampled midpoint for sharp shadows, and 1D blend curve."""
        import os
        import subprocess
        import tempfile

        script = r"""
const assert = require('assert');
const Module = require('module');
const path = require('path');

const audit = require(process.env.FOCUS_AUDIT_PATH);
const outDir = process.env.AUDIT_OUT_DIR;

const white = 'rgb(255, 255, 255)';
const black = 'rgb(0, 0, 0)';
const gray = 'rgb(136, 136, 136)';
const red = 'rgb(255, 0, 0)';
const lime = 'rgb(0, 255, 0)';
const yellow = 'rgb(255, 255, 0)';
const blue = 'rgb(0, 0, 255)';

function evalStyle(boxShadow, extra = {}) {
  return audit.evaluateFocusStyle({
    outlineStyle: 'solid',
    outlineWidth: '3px',
    outlineOffset: '2px',
    outlineColor: black,
    boxShadow,
    bg: white,
    surfaceLayers: [white],
    ...extra,
  });
}

// 1. Sharp shadows test coverage at the sampled side midpoint, not any corner along the side.
const cornerOnly = `65px 35px 0 -20px ${black}, -65px -35px 0 -20px ${black}`;
assert.strictEqual(evalStyle(cornerOnly, { width: 100, height: 60 }).ratio, 21);
assert.strictEqual(
  evalStyle('65px 35px 0 -20px oklch(0 0 0), -65px -35px 0 -20px oklch(0 0 0)', { width: 100, height: 60 }).ratio,
  21
);
assert.strictEqual(
  evalStyle(`0 41px 0 10px ${black}, 0 -41px 0 10px ${black}`, { width: 100, height: 60 }).ratio,
  21
);
// Negative controls: covering pair, seam-touching pair at the midpoint, and asymmetric sharp pair still fail.
assert.strictEqual(
  evalStyle(`9px 0 0 6px ${black}, -9px 0 0 6px ${black}`, { width: 32, height: 24 }).ratio,
  1
);
assert.strictEqual(
  evalStyle(`0 40px 0 10px ${black}, 0 -40px 0 10px ${black}`, { width: 100, height: 60 }).ratio,
  1
);
// Chrome renders the top-right outline corner of this asymmetric pair uncovered (122/636 px at 21:1).
const asymSharpOpen = evalStyle(`34px 11px 0 7px ${black}, -26px -3px 0 7px rgb(68, 68, 68)`, { width: 64, height: 28 });
assert.strictEqual(asymSharpOpen.ok, true);
assert.strictEqual(asymSharpOpen.ratio, 21);
// Full-coverage asymmetric sharp pair still fails at the lower-contrast covering layer (~2.16:1).
const asymSharp = evalStyle(`34px 0 0 7px ${black}, -26px 0 0 7px rgb(68, 68, 68)`, { width: 64, height: 28 });
assert.strictEqual(asymSharp.ok, false);
assert(asymSharp.ratio > 2.1 && asymSharp.ratio < 2.2, `expected ~2.16, got ${asymSharp.ratio}`);
// A sharp collar ending halfway through the outer adjacent pixel must not get full 1px credit.
assert.strictEqual(
  evalStyle(`0 0 0 3.5px ${yellow}`, { width: 32, height: 24, outlineOffset: '0px', surfaceLayers: [black] }).ratio,
  1
);

// 2. Dimensionless contrast bound preserves shared opacity along the RGB blend curve.
const redLimeMeasured = evalStyle(`0 0 24px 22px ${lime}`, { width: 64, height: 32, bg: red, surfaceLayers: [red] });
assert.strictEqual(redLimeMeasured.ok, true);
assert(redLimeMeasured.ratio > 13.8 && redLimeMeasured.ratio < 13.9, `expected ~13.84, got ${redLimeMeasured.ratio}`);

const redLimeDimless = evalStyle(`0 0 24px 22px ${lime}`, { bg: red, surfaceLayers: [red] });
assert.strictEqual(redLimeDimless.ok, true);
assert(redLimeDimless.ratio > 3.93 && redLimeDimless.ratio < 3.95, `expected ~3.94, got ${redLimeDimless.ratio}`);

const redLimeYellowDimless = evalStyle(`0 0 24px 22px ${lime}, 0 0 24px 22px ${yellow}`, { bg: red, surfaceLayers: [red] });
assert.strictEqual(redLimeYellowDimless.ok, true);
assert(redLimeYellowDimless.ratio > 3.93 && redLimeYellowDimless.ratio < 3.95, `expected ~3.94, got ${redLimeYellowDimless.ratio}`);

// Negative dimensionless controls: gray over black blur crosses ink; red+blue passes through dark purple; white ink over lime fails.
assert.strictEqual(evalStyle(`0 0 96px 43px ${black}`, { outlineColor: gray }).ratio, 1);
const redBlueDimless = evalStyle(`0 0 24px 22px ${blue}`, { bg: red, surfaceLayers: [red] });
assert.strictEqual(redBlueDimless.ok, false);
assert(redBlueDimless.ratio > 1.9 && redBlueDimless.ratio < 2.1, `expected ~1.96, got ${redBlueDimless.ratio}`);
const redLimeWhiteInk = evalStyle(`0 0 24px 22px ${lime}`, { bg: red, surfaceLayers: [red], outlineColor: white });
assert.strictEqual(redLimeWhiteInk.ok, false);
assert(redLimeWhiteInk.ratio < 2, `expected <2 for white outline over lime blur, got ${redLimeWhiteInk.ratio}`);
// Two blurred layers where a back bright blur can appear without the front dark blur must still fail against white ink.
const darkOverLightBlur = evalStyle(`0 0 24px 22px ${black}, 0 0 24px 22px ${white}`, {
  bg: black,
  surfaceLayers: [black],
  outlineColor: white,
});
assert.strictEqual(darkOverLightBlur.ok, false);
assert(darkOverLightBlur.ratio < 1.5, `expected <1.5 when back white blur reaches white outline, got ${darkOverLightBlur.ratio}`);
// >4 bounded layers fall back conservatively and still catch gray crossing.
const fiveLayers = Array(5).fill(`0 0 96px 43px ${black}`).join(', ');
assert.strictEqual(evalStyle(fiveLayers, { outlineColor: gray }).ratio, 1);

// 3. runAudit measures layout before projecting blur into device pixels.
function makeControl(id, boxShadow, parent, dims) {
  const attrs = new Map();
  const control = {
    tagName: 'BUTTON',
    id,
    textContent: id,
    parentElement: parent,
    _computedStyle: {
      visibility: 'visible',
      display: 'block',
      backgroundColor: white,
      outlineStyle: 'solid',
      outlineWidth: '3px',
      outlineColor: black,
      outlineOffset: '2px',
      boxShadow,
      ...dims.css,
    },
    getBoundingClientRect: () => ({ width: dims.rectW, height: dims.rectH }),
    closest: () => null,
    removeAttribute: (k) => attrs.delete(k),
    setAttribute: (k, v) => attrs.set(k, v),
    getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
  };
  if (dims.offsetW !== undefined) {
    control.offsetWidth = dims.offsetW;
  }
  if (dims.offsetH !== undefined) {
    control.offsetHeight = dims.offsetH;
  }
  return control;
}

async function runMockAudit(controls, required) {
  process.env.AA2_FOCUS_OUT = path.join(outDir, 'transforms.json');
  process.env.AA2_REQUIRE_SEEDED = '0';
  process.exitCode = 0;
  audit.THEMES.splice(0, audit.THEMES.length, 'light');
  const tagged = new Map();
  let currentTab = 'home';
  const origLoad = Module._load;
  const origDocument = global.document;
  const origGetComputedStyle = global.getComputedStyle;
  Module._load = function (request, parent, isMain) {
    if (request === 'puppeteer-core') {
      return {
        launch: async () => ({
          newPage: async () => ({
            setViewport: async () => {},
            goto: async () => ({ ok: () => true, status: () => 200 }),
            createCDPSession: async () => ({
              send: async (method, params) => {
                if (method === 'DOM.getDocument') {
                  return { root: { nodeId: 1 } };
                }
                if (method === 'DOM.querySelector') {
                  const m = /data-focus-audit-id="(\d+)"/.exec(params.selector || '');
                  return { nodeId: m ? Number(m[1]) + 10 : 0 };
                }
                return {};
              },
            }),
            evaluate: async (fn, arg) => {
              if (arg && typeof arg.timeoutMs === 'number') {
                return true;
              }
              if (typeof arg === 'string' && fn.toString().includes('.tab-content')) {
                currentTab = arg;
                return undefined;
              }
              if (arg && typeof arg === 'object' && Array.isArray(arg.list)) {
                return Object.fromEntries(arg.list.map((sel) => [sel, 0]));
              }
              const elementsBySel = (tab, sel) => {
                if (tab !== 'home') {
                  return [];
                }
                if (sel === '.task-guide-card') {
                  return [required[0]];
                }
                if (sel === '.help-disabled-control') {
                  return [required[1]];
                }
                if (sel.includes('a[href]')) {
                  return controls;
                }
                return [];
              };
              if (Array.isArray(arg)) {
                tagged.clear();
                global.document = {
                  documentElement: { removeAttribute() {}, setAttribute() {} },
                  querySelectorAll: (sel) => {
                    if (sel === '[data-focus-audit-id]') {
                      return [];
                    }
                    return elementsBySel(currentTab, sel);
                  },
                };
                global.getComputedStyle = (el) => el._computedStyle;
                const found = fn(arg);
                for (const sel of [...arg, 'a[href], button, input, select, textarea, summary, [tabindex]']) {
                  for (const el of elementsBySel(currentTab, sel)) {
                    const id = el.getAttribute('data-focus-audit-id');
                    if (id !== null) {
                      tagged.set(id, el);
                    }
                  }
                }
                return found;
              }
              if (typeof arg === 'number') {
                global.document = {
                  querySelector: (sel) => {
                    const m = /data-focus-audit-id="(\d+)"/.exec(sel);
                    return m ? tagged.get(m[1]) || null : null;
                  },
                };
                global.getComputedStyle = (el) => el._computedStyle;
                return fn(arg);
              }
              return undefined;
            },
          }),
          close: async () => {},
        }),
      };
    }
    return origLoad.call(this, request, parent, isMain);
  };
  try {
    const report = await audit.runAudit();
    return { exitCode: process.exitCode || 0, report };
  } finally {
    Module._load = origLoad;
    global.document = origDocument;
    global.getComputedStyle = origGetComputedStyle;
  }
}

(async () => {
  const plate = { tagName: 'DIV', parentElement: null, _computedStyle: { backgroundColor: white } };
  const required = [
    makeControl('guide', 'none', plate, { rectW: 80, rectH: 32, offsetW: 80, offsetH: 32 }),
    makeControl('help', 'none', plate, { rectW: 80, rectH: 32, offsetW: 80, offsetH: 32 }),
  ];
  const wideBlur = `${black} 0px 0px 160px 80px`;
  const narrowVisible = `${black} 0px 0px 180px 82px`;
  global.DOMMatrixReadOnly = class {
    constructor(text) {
      if (text.startsWith('matrix3d(')) {
        const vals = text.slice(9, -1).split(',').map(Number);
        Object.assign(this, {
          a: vals[0], b: vals[1], c: vals[4], d: vals[5], e: vals[12], f: vals[13],
          m11: vals[0], m12: vals[1], m13: vals[2], m14: vals[3],
          m21: vals[4], m22: vals[5], m23: vals[6], m24: vals[7],
          m31: vals[8], m32: vals[9], m33: vals[10], m34: vals[11],
          m41: vals[12], m42: vals[13], m43: vals[14], m44: vals[15],
        });
      } else {
        const [a, b, c, d, e = 0, f = 0] = text.slice(7, -1).split(',').map(Number);
        Object.assign(this, { a, b, c, d, e, f });
      }
    }
  };
  const small = { rectW: 48, rectH: 32, offsetW: 24, offsetH: 16 };
  const scaled = { ...small, css: { scale: '2' } };
  const parent = { ...plate, _computedStyle: { backgroundColor: white, scale: '2' } };
  const halfScaleParent = {
    ...plate, _computedStyle: { backgroundColor: white, transform: 'matrix(0.5,0,0,1,0,0)' },
  };
  const anisoParent = {
    ...plate, _computedStyle: { backgroundColor: white, transform: 'matrix(0.4,0,0,2,0,0)' },
  };
  const shearParent = {
    ...plate, _computedStyle: { backgroundColor: white, transform: 'matrix(1,-1,1,1,0,0)' },
  };
  const skewXNegParent = {
    ...plate, _computedStyle: { backgroundColor: white, transform: 'matrix(1,0,-1,1,0,0)' },
  };
  const perspParent = {
    ...plate, _computedStyle: { backgroundColor: white, perspective: '160px' },
  };
  const badPerspParent = {
    ...plate, _computedStyle: { backgroundColor: white, perspective: '-100px' },
  };
  const m3dPerspParent = {
    ...plate, _computedStyle: {
      backgroundColor: white,
      transformStyle: 'preserve-3d',
      transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,-0.00625,0,0,0,1)',
    },
  };
  const perspTerminalParent = {
    tagName: 'DIV', parentElement: null,
    _computedStyle: { backgroundColor: white, perspective: '160px', transformStyle: 'preserve-3d' },
  };
  const flatMid = {
    tagName: 'DIV', parentElement: perspParent, _computedStyle: { backgroundColor: white, transformStyle: 'flat' },
  };
  const p3dMid = {
    tagName: 'DIV', parentElement: perspParent, _computedStyle: { backgroundColor: white, transformStyle: 'preserve-3d' },
  };
  const makeP3dMid = (extraStyle, parentNode = perspParent) => ({
    tagName: 'DIV',
    parentElement: parentNode,
    _computedStyle: { backgroundColor: white, transformStyle: 'preserve-3d', ...extraStyle },
  });
  const p3dDefaultMid = makeP3dMid({
    opacity: '1', isolation: 'auto', mixBlendMode: 'normal', filter: 'none', backdropFilter: 'none',
    clipPath: 'none', clip: 'auto', position: 'static', maskImage: 'none', webkitMaskImage: 'none',
    webkitMaskBoxImageSource: 'none', overflowX: 'visible', overflowY: 'visible', overflow: 'visible',
    viewTransitionName: 'none', willChange: 'auto', contain: 'paint',
  });
  const p3dScaleZParent = makeP3dMid({ scale: '1 1 0.5', transformOrigin: '12px 8px 160px' });
  const p3dTiltXParent = makeP3dMid({ rotate: 'y -45deg' });
  const p3dTiltYParent = makeP3dMid({ rotate: 'x -45deg' });
  const p3dTiltFlatParent = makeP3dMid({ rotate: 'y -45deg' }, flatMid);
  const p3dCancelXParent = makeP3dMid({ transform: 'matrix3d(1,0,0,0.00625,0,1,0,0,0,0,1,0,0,0,0,1)' }, plate);
  const p3dCancelYParent = makeP3dMid({ transform: 'matrix3d(1,0,0,0,0,1,0,0.00625,0,0,1,0,0,0,0,1)' }, plate);
  const p3dNegCancelXParent = makeP3dMid({ transform: 'matrix3d(1,0,0,-0.00625,0,1,0,0,0,0,1,0,0,0,0,1)' }, plate);
  const p3dNegTiltXParent = makeP3dMid({ transform: 'matrix3d(1,0,-0.5,0,0,1,0,0,0,0,1,0,0,0,0,1)' });
  const p3dSmallTiltXParent = makeP3dMid({ rotate: 'y -10deg' });
  const makeContentsMid = (extraStyle, parentNode = perspParent) => ({
    tagName: 'DIV',
    parentElement: parentNode,
    _computedStyle: { backgroundColor: white, display: 'contents', transformStyle: 'preserve-3d', ...extraStyle },
  });
  const contentsNestedInner = makeContentsMid(
    { filter: 'brightness(1)', overflow: 'hidden', transformStyle: 'flat', transform: 'matrix(0.5,0,0,0.5,0,0)' },
    makeContentsMid({ opacity: '0.99', perspective: '800px' })
  );
  const contentsInsideBlockGroup = makeContentsMid({}, makeP3dMid({ display: 'block', opacity: '0.99' }));
  const blockInsideContents = makeP3dMid({ display: 'block', opacity: '0.99' }, makeContentsMid({}));
  const contentsBeforeScale2 = makeContentsMid({}, parent);
  const subpixelPerspParent = {
    ...plate, _computedStyle: { backgroundColor: white, display: 'block', perspective: '0.5px' },
  };
  const persp1Parent = {
    ...plate, _computedStyle: { backgroundColor: white, display: 'block', perspective: '1px' },
  };
  const persp2Parent = {
    ...plate, _computedStyle: { backgroundColor: white, display: 'block', perspective: '2px' },
  };
  const zeroPerspParent = {
    ...plate, _computedStyle: { backgroundColor: white, display: 'block', perspective: '0px' },
  };
  const zoom2SubpixelPerspParent = {
    ...subpixelPerspParent, currentCSSZoom: 2,
  };
  const zoom2Persp1Parent = {
    ...persp1Parent, currentCSSZoom: 2,
  };
  const zoom2ZeroPerspParent = {
    ...zeroPerspParent, currentCSSZoom: 2,
  };
  const m3dPerspZoom2Parent = {
    ...m3dPerspParent, currentCSSZoom: 2,
  };
  const fracZoomPersp2Parent = {
    ...persp2Parent, currentCSSZoom: 0.5,
  };
  const fracZoomPersp4Parent = {
    ...plate, currentCSSZoom: 0.5, _computedStyle: { backgroundColor: white, display: 'block', perspective: '4px' },
  };
  const m3dPerspZoom05Parent = {
    ...m3dPerspParent, currentCSSZoom: 0.5,
  };
  const makeTiltChain = (gpZoom, axis, midAngle, shift, shiftAxis, shiftZoom = gpZoom) => {
    const gp = {
      tagName: 'DIV',
      parentElement: null,
      currentCSSZoom: gpZoom,
      _computedStyle: {
        backgroundColor: white,
        transformStyle: 'preserve-3d',
        transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,-0.00625,0,0,0,1)',
      },
    };
    const mid = {
      tagName: 'DIV',
      parentElement: gp,
      currentCSSZoom: gpZoom,
      _computedStyle: {
        backgroundColor: white,
        transformStyle: 'preserve-3d',
        rotate: `${axis} ${midAngle}`,
      },
    };
    const tx = shiftAxis === 'x' ? shift : 0;
    const ty = shiftAxis === 'y' ? shift : 0;
    const shiftStyle = shiftAxis === 'css-x'
      ? { translate: `${shift}px 0px` }
      : shiftAxis === 'css-y'
        ? { translate: `0px ${shift}px` }
        : { transform: `matrix(1,0,0,1,${tx},${ty})` };
    return {
      tagName: 'DIV',
      parentElement: mid,
      currentCSSZoom: shiftZoom,
      _computedStyle: {
        backgroundColor: white,
        transformStyle: 'preserve-3d',
        ...shiftStyle,
      },
    };
  };
  const makeDirectDepthParent = (gpZoom) => ({
    tagName: 'DIV',
    parentElement: {
      tagName: 'DIV',
      parentElement: null,
      currentCSSZoom: gpZoom,
      _computedStyle: {
        backgroundColor: white,
        transformStyle: 'preserve-3d',
        transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,-0.00625,0,0,0,1)',
      },
    },
    currentCSSZoom: gpZoom,
    _computedStyle: { backgroundColor: white, transformStyle: 'preserve-3d' },
  });
  const m3dZoom2Parent = {
    tagName: 'DIV',
    parentElement: null,
    currentCSSZoom: 2,
    _computedStyle: { backgroundColor: white, transformStyle: 'preserve-3d' },
  };
  const m3dZoom05Parent = {
    tagName: 'DIV',
    parentElement: null,
    currentCSSZoom: 0.5,
    _computedStyle: { backgroundColor: white, transformStyle: 'preserve-3d' },
  };
  const withZoom = (ctrl, z) => Object.assign(ctrl, { currentCSSZoom: z });
  const wide320 = `0 0 320px 190px ${black}`;
  const fracOriginShadow = `0 0 128.5px 74px ${black}`;
  const svg = makeControl('scaled-svg', wideBlur, plate, {
    rectW: 50, rectH: 36, css: { width: '100px', height: '72px' },
  });
  svg.tagName = 'svg';
  const svgUpper = makeControl('svg-upper', wideBlur, plate, {
    rectW: 50, rectH: 36, css: { width: '100px', height: '72px' },
  });
  svgUpper.tagName = 'SVG';
  const svgZero = makeControl('svg-zero', `55px 0 0 5px ${black}, -55px 0 0 5px ${black}, 0 41px 0 5px ${black}, 0 -41px 0 5px ${black}`, plate, {
    rectW: 100, rectH: 72, css: { width: '0px', height: '72px' },
  });
  svgZero.tagName = 'svg';
  const svgFrac = makeControl('svg-frac', `40.4px 0 0 10px ${black}, -40.4px 0 0 10px ${black}`, plate, {
    rectW: 60.8, rectH: 100, css: { width: '60.8px', height: '100px' },
  });
  svgFrac.tagName = 'svg';
  const zoom = makeControl('zoom', narrowVisible, plate, small);
  zoom.currentCSSZoom = 2;
  const projection = (id, transform) => makeControl(id, narrowVisible, plate,
    { ...small, css: { transform } });
  const rotSeam = `0 40.4px 0 10px ${black}, 0 -40.4px 0 10px ${black}`;
  const run = await runMockAudit([
    zoom,
    projection('matrix-x', 'matrix(2,0,0,1,0,0)'),
    projection('matrix-y', 'matrix(1,0,0,2,0,0)'),
    projection('matrix-rotate', 'matrix(0,1,-1,0,0,0)'),
    projection('rotate-x', 'matrix(0,2,-1,0,0,0)'),
    projection('rotate-y', 'matrix(0,1,-2,0,0,0)'),
    makeControl('shear-compose', narrowVisible, shearParent, {
      ...small, css: { transform: 'matrix(1,1,-1,1,0,0)' },
    }),
    makeControl('separate-rotate-40.4', rotSeam, halfScaleParent, {
      rectW: 30, rectH: 100, offsetW: 100, offsetH: 60, css: { rotate: '90deg' },
    }),
    makeControl('matrix-rotate-40.4', rotSeam, halfScaleParent, {
      rectW: 30, rectH: 100, offsetW: 100, offsetH: 60, css: { transform: 'matrix(0,1,-1,0,0,0)' },
    }),
    makeControl('unrotated-40.4', rotSeam, halfScaleParent, {
      rectW: 50, rectH: 60, offsetW: 100, offsetH: 60,
    }),
    makeControl('rotate-turn', rotSeam, halfScaleParent, {
      rectW: 30, rectH: 100, offsetW: 100, offsetH: 60, css: { rotate: '0.25turn' },
    }),
    makeControl('rotate-grad', rotSeam, halfScaleParent, {
      rectW: 30, rectH: 100, offsetW: 100, offsetH: 60, css: { rotate: '100grad' },
    }),
    makeControl('rotate-rad', rotSeam, halfScaleParent, {
      rectW: 30, rectH: 100, offsetW: 100, offsetH: 60, css: { rotate: `${Math.PI / 2}rad` },
    }),
    makeControl('rotate-z-axis', rotSeam, halfScaleParent, {
      rectW: 30, rectH: 100, offsetW: 100, offsetH: 60, css: { rotate: 'z 90deg' },
    }),
    makeControl('rotate-4part', rotSeam, halfScaleParent, {
      rectW: 30, rectH: 100, offsetW: 100, offsetH: 60, css: { rotate: '0 0 1 90deg' },
    }),
    makeControl('rotate-bad-len', `0 0 160px 90px ${black}`, plate, {
      ...small, css: { rotate: '90deg extra 1' },
    }),
    makeControl('independent-rotate-aniso', `0 0 160px 90px ${black}`, anisoParent, {
      rectW: 3.2, rectH: 96, offsetW: 24, offsetH: 16,
      css: { rotate: '90deg', transform: 'matrix(2,0,0,0.5,0,0)' },
    }),
    makeControl('transform-rotate-aniso', `0 0 160px 90px ${black}`, anisoParent, {
      rectW: 3.2, rectH: 96, offsetW: 24, offsetH: 16,
      css: { transform: 'matrix(0,2,-0.5,0,0,0)' },
    }),
    makeControl('scale-percent', `0 0 160px 90px ${black}`, plate, {
      ...small, css: { scale: '200%' },
    }),
    makeControl('scale-half-percent', `0 0 160px 90px ${black}`, plate, {
      rectW: 12, rectH: 8, offsetW: 24, offsetH: 16, css: { scale: '50%' },
    }),
    makeControl('translate-z-persp', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('translate-z-terminal', `0 0 160px 90px ${black}`, perspTerminalParent, {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('translate-z-behind', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { translate: '0px 0px 320px' },
    }),
    makeControl('translate-z-singular', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { translate: '0px 0px 160px' },
    }),
    makeControl('matrix3d-persp-z', `0 0 160px 90px ${black}`, plate, {
      ...small, css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,-0.00625,0,0,80,0.5)' },
    }),
    makeControl('matrix3d-m34', `0 0 160px 90px ${black}`, m3dPerspParent, {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('matrix3d-asym', `0 40.25px 0 10px ${black}, 0 -40.25px 0 10px ${black}`, plate, {
      rectW: 100, rectH: 60, offsetW: 100, offsetH: 60,
      css: { transform: 'matrix3d(1,1,0,0,0,1,0,0,0,0,1,0,0,0,0,1)' },
    }),
    makeControl('rotate-y-persp', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { rotate: 'y 45deg' },
    }),
    makeControl('rotate-x-persp', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { rotate: 'x 45deg' },
    }),
    makeControl('rotate-axis-persp', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { rotate: '1 1 0 45deg' },
    }),
    makeControl('flat-gp-persp', `0 0 160px 90px ${black}`, flatMid, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 80px' },
    }),
    makeControl('p3d-gp-persp', `0 0 160px 90px ${black}`, p3dMid, {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('scalez-origin-160', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,0.5,0,0,0,0,1)', transformOrigin: '12px 8px 160px' },
    }),
    makeControl('scalez-origin-zero', `0 0 160px 90px ${black}`, perspParent, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16,
      css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,0.5,0,0,0,0,1)', transformOrigin: '12px 8px 0px' },
    }),
    makeControl('scalez-origin-zero-bare', `0 0 160px 90px ${black}`, perspParent, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16,
      css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,0.5,0,0,0,0,1)', transformOrigin: '12px 8px 0' },
    }),
    makeControl('scalez-origin-2tok', `0 0 160px 90px ${black}`, perspParent, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16,
      css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,0.5,0,0,0,0,1)', transformOrigin: '12px 8px' },
    }),
    makeControl('scalez-origin-2tok-tight', `0 0 160px 90px ${black}`, perspParent, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16,
      css: { scale: '1 1 0.5', transformOrigin: '160px 8px' },
    }),
    makeControl('scalez-origin-159', fracOriginShadow, perspParent, {
      rectW: 47.7, rectH: 31.8, offsetW: 24, offsetH: 16,
      css: { scale: '1 1 0.5', transformOrigin: '12px 8px 159px' },
    }),
    makeControl('scalez-origin-159.5', fracOriginShadow, perspParent, {
      rectW: 47.85, rectH: 31.9, offsetW: 24, offsetH: 16,
      css: { scale: '1 1 0.5', transformOrigin: '12px 8px 159.5px' },
    }),
    makeControl('scalez-origin-neg160', wide320, perspParent, {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16,
      css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,0.5,0,0,0,0,1)', transformOrigin: '12px 8px -160px' },
    }),
    makeControl('ind-scalez-origin-160', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { scale: '1 1 0.5', transformOrigin: '12px 8px 160px' },
    }),
    makeControl('roty180-origin-40', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { rotate: 'y 180deg', transformOrigin: '12px 8px 40px' },
    }),
    makeControl('self-persp-origin-80', wide320, plate, {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16,
      css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,-0.00625,0,0,0,1)', transformOrigin: '12px 8px 80px' },
    }),
    makeControl('self-persp-origin-neg80', `0 0 160px 90px ${black}`, plate, {
      ...small,
      css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,-0.00625,0,0,0,1)', transformOrigin: '12px 8px -80px' },
    }),
    makeControl('origin-bad-unit', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { scale: '1 1 0.5', transformOrigin: '12px 8px 10%' },
    }),
    makeControl('origin-bad-count-1', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { scale: '1 1 0.5', transformOrigin: '12px' },
    }),
    makeControl('origin-bad-count-4', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { scale: '1 1 0.5', transformOrigin: '12px 8px 0px 0px' },
    }),
    makeControl('origin-bad-nan', `0 0 160px 90px ${black}`, perspParent, {
      ...small, css: { scale: '1 1 0.5', transformOrigin: '12px 8px badpx' },
    }),
    makeControl('origin-bad-notransform', `0 0 160px 90px ${black}`, perspParent, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { transformOrigin: 'bad' },
    }),
    makeControl('parent-scalez-origin', `0 0 160px 90px ${black}`, p3dScaleZParent, small),
    makeControl('ancestor-tilt-cancel-x', `0 0 160px 90px ${black}`, p3dTiltXParent, {
      ...small, css: { rotate: 'y 45deg' },
    }),
    makeControl('ancestor-tilt-cancel-y', `0 0 160px 90px ${black}`, p3dTiltYParent, {
      ...small, css: { rotate: 'x 45deg' },
    }),
    makeControl('ancestor-tilt-flattened', `0 0 160px 90px ${black}`, p3dTiltFlatParent, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { rotate: 'y 45deg' },
    }),
    makeControl('local-proj-cancel-x', `0 0 160px 90px ${black}`, p3dCancelXParent, {
      ...small, css: { transform: 'matrix3d(1,0,0,-0.00625,0,1,0,0,0,0,1,0,0,0,0,1)' },
    }),
    makeControl('local-proj-cancel-y', `0 0 160px 90px ${black}`, p3dCancelYParent, {
      ...small, css: { transform: 'matrix3d(1,0,0,0,0,1,0,-0.00625,0,0,1,0,0,0,0,1)' },
    }),
    makeControl('local-proj-neg-cancel-x', `0 0 160px 90px ${black}`, p3dNegCancelXParent, {
      ...small, css: { transform: 'matrix3d(-1,0,0,-0.00625,0,1,0,0,0,0,1,0,0,0,0,1)' },
    }),
    makeControl('ancestor-tilt-neg-cancel-x', `0 0 160px 90px ${black}`, p3dNegTiltXParent, {
      ...small, css: { transform: 'matrix3d(-1,0,-0.5,0,0,1,0,0,0,0,1,0,0,0,0,1)' },
    }),
    makeControl('ancestor-tilt-small-cancel-x', `0 0 160px 90px ${black}`, p3dSmallTiltXParent, {
      ...small, css: { rotate: 'y 10deg' },
    }),
    makeControl('contents-opacity', `0 0 160px 90px ${black}`, makeContentsMid({ opacity: '0.99' }), {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('contents-filter', `0 0 160px 90px ${black}`, makeContentsMid({ filter: 'brightness(1)' }), {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('contents-overflow', `0 0 160px 90px ${black}`, makeContentsMid({ overflow: 'hidden', overflowX: 'hidden', overflowY: 'hidden' }), {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('contents-isolation', `0 0 160px 90px ${black}`, makeContentsMid({ isolation: 'isolate' }), {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('contents-flat', `0 0 160px 90px ${black}`, makeContentsMid({ transformStyle: 'flat' }), {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('contents-nested-two', `0 0 160px 90px ${black}`, contentsNestedInner, {
      ...small, css: { translate: '0px 0px 80px' },
    }),
    makeControl('contents-persp-only', `0 0 160px 90px ${black}`, makeContentsMid({ perspective: '160px' }, plate), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 80px' },
    }),
    makeControl('contents-scale-only', `0 0 160px 90px ${black}`, makeContentsMid({ transform: 'matrix(2,0,0,2,0,0)' }, plate), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16,
    }),
    makeControl('contents-inside-block-group', `0 0 160px 90px ${black}`, contentsInsideBlockGroup, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 80px' },
    }),
    makeControl('block-inside-contents', `0 0 160px 90px ${black}`, blockInsideContents, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 80px' },
    }),
    makeControl('contents-before-scale2', `0 0 80px 45px ${black}`, contentsBeforeScale2, {
      rectW: 24, rectH: 16, offsetW: 12, offsetH: 8,
    }),
    makeControl('block-grouped-opacity', `0 0 160px 90px ${black}`, makeP3dMid({ display: 'block', opacity: '0.99' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 80px' },
    }),
    makeControl('block-grouped-filter', `0 0 160px 90px ${black}`, makeP3dMid({ display: 'block', filter: 'brightness(1)' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 80px' },
    }),
    makeControl('block-grouped-overflow', `0 0 160px 90px ${black}`, makeP3dMid({ display: 'block', overflow: 'hidden', overflowX: 'hidden', overflowY: 'hidden' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 80px' },
    }),
    makeControl('clamp-subpixel-persp-negz', `0 0 460px 280px ${black}`, subpixelPerspParent, {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -0.5px' },
    }),
    makeControl('clamp-boundary-0.5-negz', `0 0 400px 236px ${black}`, subpixelPerspParent, {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -0.5px' },
    }),
    makeControl('clamp-subpixel-persp-posz', `0 0 160px 90px ${black}`, subpixelPerspParent, {
      ...small, css: { translate: '0px 0px 0.5px' },
    }),
    makeControl('clamp-persp-above-1', `0 0 160px 90px ${black}`, persp2Parent, {
      rectW: 32, rectH: 21.33, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 0.5px' },
    }),
    withZoom(makeControl('zoom2-persp-0.5-posz', `0 0 75px 41px ${black}`, zoom2SubpixelPerspParent, {
      rectW: 133.33, rectH: 88.89, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 0.32px' },
    }), 2),
    withZoom(makeControl('zoom2-persp-1-posz', `0 0 75px 41px ${black}`, zoom2Persp1Parent, {
      rectW: 70.59, rectH: 47.06, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 0.32px' },
    }), 2),
    withZoom(makeControl('czoom2-persp-1-posz', `0 0 75px 41px ${black}`, persp1Parent, {
      rectW: 133.33, rectH: 88.89, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 0.32px' },
    }), 2),
    withZoom(makeControl('czoom2-m3d-anc-z1', `0 0 75px 41px ${black}`, m3dPerspParent, {
      rectW: 96, rectH: 64, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 40px' },
    }), 2),
    withZoom(makeControl('m3d-anc-zoom2', `0 0 75px 41px ${black}`, m3dPerspZoom2Parent, {
      rectW: 64, rectH: 42.67, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 40px' },
    }), 2),
    makeControl('persp-zero-visible', `0 0 160px 90px ${black}`, zeroPerspParent, {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16,
    }),
    makeControl('persp-zero-negz', `0 0 400px 236px ${black}`, zeroPerspParent, {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -0.5px' },
    }),
    withZoom(makeControl('persp-zero-zoom2-visible', `0 0 75px 41px ${black}`, zoom2ZeroPerspParent, {
      rectW: 48, rectH: 32, offsetW: 24, offsetH: 16,
    }), 2),
    withZoom(makeControl('persp-zero-zoom2-posz', `0 0 75px 41px ${black}`, zoom2ZeroPerspParent, {
      rectW: 133.33, rectH: 88.89, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 0.32px' },
    }), 2),
    withZoom(makeControl('zoom0.5-persp2-czoom4-posz', `0 0 75px 41px ${black}`, fracZoomPersp2Parent, {
      rectW: 133.33, rectH: 88.89, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 0.32px' },
    }), 2),
    withZoom(makeControl('zoom0.5-persp4-czoom4-posz', `0 0 75px 41px ${black}`, fracZoomPersp4Parent, {
      rectW: 70.59, rectH: 47.06, offsetW: 24, offsetH: 16, css: { translate: '0px 0px 0.32px' },
    }), 2),
    withZoom(makeControl('cancelled-ry-tx-fail', `0 0 75px 41px ${black}`,
      makeTiltChain(2, 'y', '45deg', -113.137085, 'x'), {
        rectW: 96, rectH: 64, offsetW: 24, offsetH: 16, css: { rotate: 'y -45deg' },
      }), 2),
    withZoom(makeControl('cancelled-ry-d3-fail', `0 0 75px 41px ${black}`,
      makeDirectDepthParent(2), {
        rectW: 96, rectH: 64, offsetW: 24, offsetH: 16,
        css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,0,-80,0,80,1)' },
      }), 2),
    withZoom(makeControl('cancelled-ry-tx-visible', `0 0 75px 41px ${black}`,
      makeTiltChain(2, 'y', '45deg', -84.852814, 'x'), {
        rectW: 76.8, rectH: 51.2, offsetW: 24, offsetH: 16, css: { rotate: 'y -45deg' },
      }), 2),
    withZoom(makeControl('cancelled-ry-d3-visible', `0 0 75px 41px ${black}`,
      makeDirectDepthParent(2), {
        rectW: 76.8, rectH: 51.2, offsetW: 24, offsetH: 16,
        css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,0,-60,0,60,1)' },
      }), 2),
    withZoom(makeControl('cancelled-ry-tx-pos-visible', `0 0 75px 41px ${black}`,
      makeTiltChain(2, 'y', '45deg', 113.137085, 'x'), {
        rectW: 32, rectH: 21.33, offsetW: 24, offsetH: 16, css: { rotate: 'y -45deg' },
      }), 2),
    withZoom(makeControl('cancelled-ry-tx-z05', `0 0 75px 41px ${black}`,
      makeTiltChain(0.5, 'y', '45deg', -113.137085, 'x'), {
        rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { outlineWidth: '2px', rotate: 'y -45deg' },
      }), 0.5),
    withZoom(makeControl('cancelled-ry-d3-z05', `0 0 75px 41px ${black}`,
      makeDirectDepthParent(0.5), {
        rectW: 24, rectH: 16, offsetW: 24, offsetH: 16,
        css: { outlineWidth: '2px', transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,0,-80,0,80,1)' },
      }), 0.5),
    withZoom(makeControl('cancelled-rx-ty-fail', `0 0 75px 41px ${black}`,
      makeTiltChain(2, 'x', '45deg', 113.137085, 'y'), {
        rectW: 96, rectH: 64, offsetW: 24, offsetH: 16, css: { rotate: 'x -45deg' },
      }), 2),
    withZoom(makeControl('cancelled-rx-d3-fail', `0 0 75px 41px ${black}`,
      makeDirectDepthParent(2), {
        rectW: 96, rectH: 64, offsetW: 24, offsetH: 16,
        css: { transform: 'matrix3d(1,0,0,0,0,1,0,0,0,0,1,0,0,80,80,1)' },
      }), 2),
    withZoom(makeControl('cancelled-rx-ty-visible', `0 0 75px 41px ${black}`,
      makeTiltChain(2, 'x', '45deg', 84.852814, 'y'), {
        rectW: 76.8, rectH: 51.2, offsetW: 24, offsetH: 16, css: { rotate: 'x -45deg' },
      }), 2),
    withZoom(makeControl('cancelled-rx-ty-neg-visible', `0 0 75px 41px ${black}`,
      makeTiltChain(2, 'x', '45deg', -113.137085, 'y'), {
        rectW: 32, rectH: 21.33, offsetW: 24, offsetH: 16, css: { rotate: 'x -45deg' },
      }), 2),
    withZoom(makeControl('cancelled-rx-ty-z05', `0 0 75px 41px ${black}`,
      makeTiltChain(0.5, 'x', '45deg', 113.137085, 'y'), {
        rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { outlineWidth: '2px', rotate: 'x -45deg' },
      }), 0.5),
    withZoom(makeControl('cancelled-ry-css-tx-fail', `0 0 75px 41px ${black}`,
      makeTiltChain(2, 'y', '45deg', -113.137085, 'css-x'), {
        rectW: 96, rectH: 64, offsetW: 24, offsetH: 16, css: { rotate: 'y -45deg' },
      }), 2),
    withZoom(makeControl('cancelled-rx-css-ty-fail', `0 0 75px 41px ${black}`,
      makeTiltChain(2, 'x', '45deg', 113.137085, 'css-y'), {
        rectW: 96, rectH: 64, offsetW: 24, offsetH: 16, css: { rotate: 'x -45deg' },
      }), 2),
    withZoom(makeControl('cancelled-ry-crosszoom-tx-fail', `0 0 75px 41px ${black}`,
      makeTiltChain(1, 'y', '45deg', -84.852814, 'x', 2), {
        rectW: 96, rectH: 64, offsetW: 24, offsetH: 16, css: { rotate: 'y -45deg' },
      }), 1),
    withZoom(makeControl('m3d-z2-m14-fail', `0 0 75px 41px ${black}`, m3dZoom2Parent, {
      rectW: 48.27, rectH: 34.59, offsetW: 24, offsetH: 16,
      css: { transform: 'matrix3d(1,0,0,0.00625,0,1,0,0,0,0,1,0,0,0,0,1)' },
    }), 2),
    withZoom(makeControl('m3d-z05-m24-fail', `0 0 75px 41px ${black}`, m3dZoom05Parent, {
      rectW: 12.63, rectH: 8.02, offsetW: 24, offsetH: 16,
      css: { transform: 'matrix3d(1,0,0,0,0,1,0,0.00625,0,0,1,0,0,0,0,1)' },
    }), 0.5),
    withZoom(makeControl('m3d-anc-zoom05-tz40', `0 0 75px 41px ${black}`, m3dPerspZoom05Parent, {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16, css: { outlineWidth: '2px', translate: '0px 0px 40px' },
    }), 0.5),
    makeControl('grp-p3d-unmodified', wide320, p3dDefaultMid, {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-clip-static', wide320, makeP3dMid({ clip: 'rect(0px, 100px, 100px, 0px)', position: 'static' }), {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-clip-relative', wide320, makeP3dMid({ clip: 'rect(0px, 100px, 100px, 0px)', position: 'relative' }), {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-wc-transform', wide320, makeP3dMid({ willChange: 'transform' }), {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-opacity', wide320, makeP3dMid({ opacity: '0.99' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-isolation', wide320, makeP3dMid({ isolation: 'isolate' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-mix-blend', wide320, makeP3dMid({ mixBlendMode: 'multiply' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-filter', wide320, makeP3dMid({ filter: 'brightness(1)' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-backdrop-filter', wide320, makeP3dMid({ backdropFilter: 'blur(1px)' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-clip-path', wide320, makeP3dMid({ clipPath: 'inset(0px)' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-clip-abs', wide320, makeP3dMid({ clip: 'rect(0px, 100px, 100px, 0px)', position: 'absolute' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-clip-fixed', wide320, makeP3dMid({ clip: 'rect(0px, 100px, 100px, 0px)', position: 'fixed' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-mask', wide320, makeP3dMid({ maskImage: 'linear-gradient(black, black)' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-webkit-mask', wide320, makeP3dMid({ webkitMaskImage: 'linear-gradient(black, black)' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-webkit-mask-box', wide320, makeP3dMid({ webkitMaskBoxImageSource: 'linear-gradient(black, black)' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-overflow-x', wide320, makeP3dMid({ overflowX: 'hidden' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-overflow-x-clip', wide320, makeP3dMid({ overflowX: 'clip', overflowY: 'visible', overflow: 'visible' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-overflow-y', wide320, makeP3dMid({ overflowY: 'clip' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-overflow-shorthand', wide320, makeP3dMid({ overflow: 'auto' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-vtn', wide320, makeP3dMid({ viewTransitionName: 'card' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-wc-opacity', wide320, makeP3dMid({ willChange: 'transform, opacity' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-wc-filter', wide320, makeP3dMid({ willChange: 'filter' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('grp-wc-backdrop', wide320, makeP3dMid({ willChange: 'backdrop-filter' }), {
      rectW: 24, rectH: 16, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('rot-z-sign-shear', narrowVisible, skewXNegParent, {
      ...small, css: { rotate: '45deg' },
    }),
    makeControl('m3d-yx-transpose', narrowVisible, plate, {
      ...small, css: { transform: 'matrix3d(1,2,0,0,0,1,0,0,0,0,1,0,0,0,0,1)' },
    }),
    makeControl('m3d-xy-transpose', narrowVisible, plate, {
      ...small, css: { transform: 'matrix3d(1,0,0,0,2,1,0,0,0,0,1,0,0,0,0,1)' },
    }),
    makeControl('translate-z-neg', wide320, perspParent, {
      rectW: 16, rectH: 10.67, offsetW: 24, offsetH: 16, css: { translate: '0px 0px -80px' },
    }),
    makeControl('diag-hypot-x', narrowVisible, plate, {
      ...small, css: { transform: 'matrix(1.1,1.1,0,1,0,0)' },
    }),
    makeControl('diag-hypot-y', narrowVisible, plate, {
      ...small, css: { transform: 'matrix(1,0,1.1,1.1,0,0)' },
    }),
    makeControl('bad-persp', `0 0 160px 90px ${black}`, badPerspParent, small),
    makeControl('bad-rotate', `0 0 160px 90px ${black}`, plate, {
      ...small, css: { rotate: 'bad 1 2' },
    }),
    makeControl('bad-scale', `0 0 160px 90px ${black}`, plate, {
      ...small, css: { scale: 'bad' },
    }),
    makeControl('bad-translate', `0 0 160px 90px ${black}`, plate, {
      ...small, css: { translate: '0px 0px bad' },
    }),
    makeControl('scaled-down-hidden', wideBlur, plate, { rectW: 50, rectH: 36, offsetW: 100, offsetH: 72 }),
    makeControl('unscaled-hidden', wideBlur, plate, { rectW: 100, rectH: 72, offsetW: 100, offsetH: 72 }),
    makeControl('rotated-visible', narrowVisible, plate, { rectW: 24.04, rectH: 24.04, offsetW: 20, offsetH: 14 }),
    makeControl('svg-fallback-visible', wideBlur, plate, { rectW: 20, rectH: 14 }),
    makeControl('zero-offset-fallback-hidden', wideBlur, plate, { rectW: 100, rectH: 72, offsetW: 0, offsetH: 0 }),
    svg,
    svgUpper,
    svgZero,
    svgFrac,
    makeControl('mixed-width', wideBlur, plate, { rectW: 100, rectH: 72, offsetW: 20, offsetH: 0 }),
    makeControl('mixed-height', wideBlur, plate, { rectW: 100, rectH: 72, offsetW: 0, offsetH: 14 }),
    makeControl('inline', wideBlur, plate, {
      rectW: 82, rectH: 57, offsetW: 100, offsetH: 0, css: { display: 'inline' },
    }),
    makeControl('unscaled', `0 0 160px 90px ${black}`, plate, { ...small, rectW: 24, rectH: 16 }),
    makeControl('upscaled', `0 0 160px 90px ${black}`, plate, scaled),
    makeControl('scale-x', narrowVisible, plate, { ...small, css: { scale: '2 1' } }),
    makeControl('scale-y', narrowVisible, plate, { ...small, css: { scale: '1 2' } }),
    makeControl('scaled-seam', `0 40.25px 0 10px ${black}, 0 -40.25px 0 10px ${black}`, plate,
      { ...scaled, rectW: 200, rectH: 120, offsetW: 100, offsetH: 60 }),
    makeControl('ancestor', `0 0 180px 90px ${black}`, parent, small),
    makeControl('boundary', `0 0 128px 72px ${black}`, plate, { ...scaled, offsetW: 20, offsetH: 14 }),
    makeControl('moderate', `0 0 96px 50px ${black}`, plate, scaled),
    makeControl('horizontal', `0 50px 0 10px ${black}, 0 -50px 0 10px ${black}`, plate,
      { rectW: 50, rectH: 30, offsetW: 100, offsetH: 60 }),
  ], required);
  assert.strictEqual(run.exitCode, 1);
  const byId = new Map(run.report.findings.map((f) => [f.control.id, f]));
  assert.deepStrictEqual(
    [...byId.keys()],
    ['zoom', 'matrix-x', 'matrix-y', 'rotate-x', 'rotate-y', 'shear-compose',
      'separate-rotate-40.4', 'matrix-rotate-40.4', 'rotate-turn', 'rotate-grad', 'rotate-rad', 'rotate-z-axis',
      'rotate-4part', 'rotate-bad-len',
      'independent-rotate-aniso', 'transform-rotate-aniso', 'scale-percent',
      'translate-z-persp', 'translate-z-terminal', 'translate-z-behind', 'translate-z-singular',
      'matrix3d-persp-z', 'matrix3d-m34', 'matrix3d-asym',
      'rotate-y-persp', 'rotate-x-persp', 'rotate-axis-persp', 'p3d-gp-persp',
      'scalez-origin-160', 'scalez-origin-159.5', 'ind-scalez-origin-160', 'roty180-origin-40',
      'self-persp-origin-neg80',
      'origin-bad-unit', 'origin-bad-count-1', 'origin-bad-count-4', 'origin-bad-nan',
      'parent-scalez-origin', 'ancestor-tilt-cancel-x', 'ancestor-tilt-cancel-y',
      'local-proj-cancel-x', 'local-proj-cancel-y',
      'local-proj-neg-cancel-x', 'ancestor-tilt-neg-cancel-x', 'ancestor-tilt-small-cancel-x',
      'contents-opacity', 'contents-filter', 'contents-overflow', 'contents-isolation',
      'contents-flat', 'contents-nested-two',
      'clamp-subpixel-persp-negz', 'clamp-boundary-0.5-negz', 'clamp-subpixel-persp-posz',
      'zoom2-persp-0.5-posz', 'czoom2-persp-1-posz', 'czoom2-m3d-anc-z1',
      'persp-zero-negz', 'persp-zero-zoom2-posz',
      'zoom0.5-persp2-czoom4-posz',
      'cancelled-ry-tx-fail', 'cancelled-ry-d3-fail',
      'cancelled-ry-tx-z05', 'cancelled-ry-d3-z05',
      'cancelled-rx-ty-fail', 'cancelled-rx-d3-fail', 'cancelled-rx-ty-z05',
      'cancelled-ry-css-tx-fail', 'cancelled-rx-css-ty-fail',
      'cancelled-ry-crosszoom-tx-fail',
      'm3d-z2-m14-fail', 'm3d-z05-m24-fail', 'm3d-anc-zoom05-tz40',
      'grp-opacity', 'grp-isolation', 'grp-mix-blend', 'grp-filter', 'grp-backdrop-filter',
      'grp-clip-path', 'grp-clip-abs', 'grp-clip-fixed',
      'grp-mask', 'grp-webkit-mask', 'grp-webkit-mask-box',
      'grp-overflow-x', 'grp-overflow-x-clip', 'grp-overflow-y', 'grp-overflow-shorthand', 'grp-vtn',
      'grp-wc-opacity', 'grp-wc-filter', 'grp-wc-backdrop',
      'rot-z-sign-shear', 'm3d-yx-transpose', 'm3d-xy-transpose', 'diag-hypot-x', 'diag-hypot-y',
      'bad-persp', 'bad-rotate', 'bad-scale', 'bad-translate',
      'scaled-down-hidden', 'unscaled-hidden', 'zero-offset-fallback-hidden',
      'scaled-svg', 'svg-upper', 'svg-zero', 'svg-frac',
      'mixed-width', 'mixed-height', 'upscaled', 'scale-x', 'scale-y', 'ancestor']
  );
  for (const finding of byId.values()) {
    for (const key of ['width', 'height', 'scaleX', 'scaleY', 'projective']) {
      assert(!(key in finding.style), `internal geometry leaked: ${key}`);
    }
  }
  for (const id of ['separate-rotate-40.4', 'matrix-rotate-40.4', 'rotate-turn', 'rotate-grad', 'rotate-rad', 'rotate-z-axis', 'rotate-4part']) {
    const ratio = byId.get(id).ratio;
    assert(ratio > 1.65 && ratio < 1.67, `expected ~1.66 for ${id}, got ${ratio}`);
  }
  const m3dRatio = byId.get('matrix3d-asym').ratio;
  assert(m3dRatio > 2.02 && m3dRatio < 2.04, `expected ~2.03 for matrix3d-asym, got ${m3dRatio}`);
  assert.strictEqual(byId.get('svg-frac').ratio, 1);
  assert.strictEqual(byId.get('svg-zero').ratio, 1);
  for (const id of ['zoom0.5-persp2-czoom4-posz', 'cancelled-ry-tx-fail', 'cancelled-ry-d3-fail',
      'cancelled-rx-ty-fail', 'cancelled-rx-d3-fail', 'cancelled-ry-css-tx-fail',
      'cancelled-rx-css-ty-fail', 'cancelled-ry-crosszoom-tx-fail',
      'm3d-z2-m14-fail', 'm3d-z05-m24-fail']) {
    assert.strictEqual(byId.get(id).ratio, 1, `expected projective fail 1 for ${id}`);
  }
  for (const id of ['cancelled-ry-tx-z05', 'cancelled-ry-d3-z05', 'cancelled-rx-ty-z05', 'm3d-anc-zoom05-tz40']) {
    const ratio = byId.get(id).ratio;
    assert(ratio > 2.99 && ratio < 3, `expected ~2.998 for ${id}, got ${ratio}`);
  }
  for (const id of ['scaled-down-hidden', 'unscaled-hidden', 'zero-offset-fallback-hidden',
      'scaled-svg', 'svg-upper', 'mixed-width', 'mixed-height']) {
    const ratio = byId.get(id).ratio;
    assert(ratio > 2.50 && ratio < 2.55, `expected ~2.52 for ${id}, got ${ratio}`);
  }
  process.exitCode = 0;
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        audit_dir = STATIC.parent.parent / 'tools/audit/theme-contrast'
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ)
            env['FOCUS_AUDIT_PATH'] = str(audit_dir / 'focus-audit.js')
            env['AUDIT_OUT_DIR'] = tmp
            result = subprocess.run(
                ['node', '-e', script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)


    def test_theme_contrast_tab_revisit_and_stale_node_recovery(self):
        """#3520: prepareSeededTab waits for delayed revisits and focus/hover audits recover or report stale nodes."""
        import os
        import subprocess
        import tempfile

        script = r"""
const assert = require('assert');
const fs = require('fs');
const Module = require('module');
const path = require('path');

const seeder = require(process.env.SEED_PROJECT_PATH);
const focusAudit = require(process.env.FOCUS_AUDIT_PATH);
const hoverAudit = require(process.env.HOVER_AUDIT_PATH);
const outDir = process.env.AUDIT_OUT_DIR;

async function testDelayedTabRevisit() {
  let cards = [{ isConnected: true, id: 'old-1' }, { isConnected: true, id: 'old-2' }];
  const originalCard = cards[0];
  let refreshFinished = false;
  const origWindow = global.window;
  const origDocument = global.document;
  try {
    global.window = {
      fetch: async () => ({ ok: true }),
      loadReports: () => new Promise((resolve) => {
        setTimeout(() => {
          for (const c of cards) {
            c.isConnected = false;
          }
          cards = [{ isConnected: true, id: 'new-1' }, { isConnected: true, id: 'new-2' }];
          refreshFinished = true;
          resolve();
        }, 80);
      }),
    };
    global.document = {
      querySelector: (sel) => {
        if (sel === '[data-tab="reports"]') {
          return {
            click: () => {
              global.window.loadReports();
            },
          };
        }
        return null;
      },
      querySelectorAll: (sel) => {
        if (sel === '#reports-list .report-list-item') {
          return cards;
        }
        return [];
      },
    };
    const fakePage = {
      evaluate: async (fn, arg) => fn(arg),
    };
    await seeder.activateAuditTab(fakePage, 'reports');
    assert.strictEqual(refreshFinished, false, 'delayed refresh should still be pending immediately after click');
    await seeder.prepareSeededTab(fakePage, 'reports', { timeoutMs: 2000, quietMs: 20 });
    assert.strictEqual(refreshFinished, true, 'prepareSeededTab must wait for delayed refresh to finish');
    assert.strictEqual(originalCard.isConnected, false, 'pre-existing stale card must be replaced before returning');
    assert.strictEqual(cards[0].id, 'new-1');
    window.loadReports = () => new Promise(() => {});
    await seeder.activateAuditTab(fakePage, 'reports');
    await assert.rejects(seeder.prepareSeededTab(fakePage, 'reports', { timeoutMs: 25, quietMs: 0 }),
      /Timed out waiting for reports/);
    window.__aa2AuditTabState.pendingLoads.clear();
    window.fetch = () => new Promise(() => {});
    await seeder.activateAuditTab(fakePage, 'home');
    window.fetch();
    await assert.rejects(seeder.waitForTabSettle(fakePage, { timeoutMs: 25, quietMs: 0 }), /Timed out/);
    window.__aa2AuditTabState.inFlightFetches = 0;
    await assert.rejects(seeder.waitForTabSettle(fakePage, { timeoutMs: 25, quietMs: 1000 }), /Timed out/);
    cards = [];
    process.env.AA2_REQUIRE_SEEDED = '1';
    await assert.rejects(seeder.prepareSeededTab(fakePage, 'reports', { timeoutMs: 25, quietMs: 0 }), /Timed out/);
    process.env.AA2_REQUIRE_SEEDED = '0';
    await seeder.prepareSeededTab(fakePage, 'reports', { timeoutMs: 25, quietMs: 0 });
  } finally {
    global.window = origWindow;
    global.document = origDocument;
  }
}

function makeControl(tag, id) {
  const attrs = new Map();
  const parent = {
    tagName: 'DIV',
    parentElement: null,
    _computedStyle: { backgroundColor: 'rgb(255, 255, 255)', display: 'block', visibility: 'visible' },
  };
  return {
    tagName: tag.toUpperCase(),
    id,
    textContent: id,
    parentElement: parent,
    _computedStyle: {
      visibility: 'visible',
      display: 'block',
      backgroundColor: 'rgb(255, 255, 255)',
      color: 'rgb(10, 10, 10)',
      outlineStyle: 'solid',
      outlineWidth: '2px',
      outlineColor: 'rgb(10, 88, 202)',
      outlineOffset: '2px',
      boxShadow: 'none',
    },
    getBoundingClientRect: () => ({ width: 80, height: 32 }),
    closest: () => null,
    matches: () => false,
    hasAttribute: (k) => k === 'href',
    removeAttribute: (k) => attrs.delete(k),
    setAttribute: (k, v) => attrs.set(k, v),
    getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
  };
}

async function testFocusStaleNode(mode) {
  const outFile = path.join(outDir, `focus_${mode}.json`);
  process.env.AA2_FOCUS_OUT = outFile;
  process.env.AA2_REQUIRE_SEEDED = '0';
  process.exitCode = 0;
  let currentTab = 'home';
  let staleCount = 0;
  const guide = makeControl('a', 'guide-1');
  const help = makeControl('button', 'help-1');
  const tagged = new Map();
  const origLoad = Module._load;
  const origDocument = global.document;
  const origGetComputedStyle = global.getComputedStyle;
  Module._load = function (request, parent, isMain) {
    if (request === 'puppeteer-core') {
      return {
        launch: async () => ({
          newPage: async () => ({
            setViewport: async () => {},
            goto: async () => ({ ok: () => true, status: () => 200 }),
            createCDPSession: async () => ({
              send: async (method, params) => {
                if (method === 'DOM.getDocument') {
                  return { root: { nodeId: 1 } };
                }
                if (method === 'DOM.querySelector') {
                  const m = /data-focus-audit-id="(\d+)"/.exec(params.selector || '');
                  if (currentTab === 'reports' && m && m[1] === '1' &&
                      (mode === 'zero' || (mode === 'replace' && staleCount === 0))) {
                    staleCount++;
                    return { nodeId: 0 };
                  }
                  return { nodeId: m ? Number(m[1]) + 10 : 0 };
                }
                if (method === 'CSS.forcePseudoState' && currentTab === 'reports') {
                  const isClear = Array.isArray(params.forcedPseudoClasses) && params.forcedPseudoClasses.length === 0;
                  if (mode === 'transient' && isClear && staleCount === 0) {
                    staleCount += 1;
                    throw new Error('Protocol error (CSS.forcePseudoState): Could not find node with given id');
                  }
                  if (mode === 'persistent' && !isClear) {
                    throw new Error('Protocol error (CSS.forcePseudoState): Could not find node with given id');
                  }
                }
                return {};
              },
            }),
            evaluate: async (fn, arg) => {
              if (arg && typeof arg.timeoutMs === 'number') {
                if (mode === 'error') {
                  throw new Error('browser disconnected');
                }
                return mode !== 'deadline' || currentTab !== 'reports';
              }
              if (arg && arg.list && currentTab === 'reports') {
                return { '#reports-list .report-list-item': 1 };
              }
              if (typeof arg === 'string' && fn.toString().includes('.tab-content')) {
                currentTab = arg;
                return undefined;
              }
              if (Array.isArray(arg)) {
                tagged.clear();
                global.document = {
                  querySelectorAll: (sel) => {
                    if (currentTab !== 'reports') {
                      return [];
                    }
                    if (sel === '.task-guide-card') {
                      return [guide];
                    }
                    if (sel === '.help-disabled-control') {
                      return [help];
                    }
                    return [];
                  },
                };
                global.getComputedStyle = (el) => el._computedStyle;
                const found = fn(arg);
                for (const el of [guide, help]) {
                  const id = el.getAttribute('data-focus-audit-id');
                  if (id !== null) {
                    tagged.set(id, el);
                  }
                }
                return found;
              }
              if (typeof arg === 'number') {
                global.document = {
                  querySelector: (sel) => {
                    const m = /data-focus-audit-id="(\d+)"/.exec(sel);
                    return m ? tagged.get(m[1]) || null : null;
                  },
                };
                global.getComputedStyle = (el) => el._computedStyle;
                return fn(arg);
              }
              return undefined;
            },
          }),
          close: async () => {},
        }),
      };
    }
    return origLoad.call(this, request, parent, isMain);
  };
  try {
    const report = await focusAudit.runAudit();
    assert(fs.existsSync(outFile), `focus report must be written for ${mode}`);
    if (mode === 'deadline') {
      assert.strictEqual(process.exitCode, 1);
      assert(report.findings.some((f) => /Timed out waiting for reports/.test(f.reason)));
      assert.strictEqual(report.seededCoverage['#reports-list .report-list-item'], 0);
    } else if (mode === 'transient' || mode === 'replace') {
      assert.strictEqual(process.exitCode, 0);
      assert.strictEqual(report.checked, 2 * focusAudit.THEMES.length);
      assert.strictEqual(report.seededCoverage['#reports-list .report-list-item'], focusAudit.THEMES.length);
      assert.strictEqual(report.findings.length, 0);
    } else {
      assert.strictEqual(process.exitCode, 1);
      assert(report.findings.some((f) => /stale node ID/.test(f.reason)));
      assert.strictEqual(report.seededCoverage['#reports-list .report-list-item'], 0);
      if (mode === 'zero') {
        assert.strictEqual(staleCount, 3 * focusAudit.THEMES.length);
        assert.strictEqual(report.checked, 0);
      }
    }
  } finally {
    Module._load = origLoad;
    global.document = origDocument;
    global.getComputedStyle = origGetComputedStyle;
  }
}

async function testHoverStaleNode(mode) {
  const outFile = path.join(outDir, `hover_${mode}.json`);
  process.env.AA2_HOVER_OUT = outFile;
  process.env.AA2_REQUIRE_SEEDED = '0';
  process.exitCode = 0;
  let currentTab = 'home';
  let staleCount = 0;
  const origLoad = Module._load;
  Module._load = function (request, parent, isMain) {
    if (request === 'puppeteer-core') {
      return {
        launch: async () => ({
          newPage: async () => ({
            setViewport: async () => {},
            goto: async () => ({ ok: () => true, status: () => 200 }),
            createCDPSession: async () => ({
              send: async (method, params) => {
                if (method === 'DOM.getDocument') {
                  return { root: { nodeId: 1 } };
                }
                if (method === 'DOM.querySelector') {
                  const m = /data-hover-audit-id="(\d+)"/.exec(params.selector || '');
                  if (mode === 'zero') {
                    staleCount++;
                    return { nodeId: 0 };
                  }
                  return { nodeId: m ? Number(m[1]) + 20 : 0 };
                }
                if (method === 'CSS.forcePseudoState' && currentTab === 'reports') {
                  const isClear = Array.isArray(params.forcedPseudoClasses) && params.forcedPseudoClasses.length === 0;
                  if (mode === 'transient' && isClear && staleCount === 0) {
                    staleCount += 1;
                    throw new Error('Protocol error (CSS.forcePseudoState): Could not find node with given id');
                  }
                  if (mode === 'persistent' && !isClear) {
                    throw new Error('Protocol error (CSS.forcePseudoState): Could not find node with given id');
                  }
                }
                return {};
              },
            }),
            evaluate: async (fn, arg) => {
              if (arg && typeof arg.timeoutMs === 'number') {
                if (mode === 'error') {
                  throw new Error('browser disconnected');
                }
                return mode !== 'deadline' || currentTab !== 'reports';
              }
              if (arg && arg.list && currentTab === 'reports') {
                return { '#reports-list .report-list-item': 1 };
              }
              const src = fn.toString();
              if (typeof arg === 'string' && src.includes('.tab-content')) {
                currentTab = arg;
                return undefined;
              }
              if (src.includes('data-hover-audit-id') && !src.includes('createTreeWalker')) {
                if (currentTab === 'reports' && mode === 'partial') {
                  return [{ id: 'missing' }, { id: 'later' }];
                }
                return currentTab === 'reports' ? [{ id: 'rep-1', tag: 'button', text: 'Open report' }] : [];
              }
              if (src.includes("new Set(['A', 'BUTTON', 'SUMMARY'])")) {
                return currentTab === 'reports' ? (['partial', 'untagged'].includes(mode) ? 2 : 1) : 0;
              }
              if (typeof arg === 'number' && src.includes('createTreeWalker')) {
                return arg > 0 ? [{ colors: ['rgb(0, 0, 0)'], layers: ['rgb(255, 255, 255)'] }] : [];
              }
              return undefined;
            },
          }),
          close: async () => {},
        }),
      };
    }
    return origLoad.call(this, request, parent, isMain);
  };
  try {
    const report = await hoverAudit.runAudit();
    assert(fs.existsSync(outFile), `hover report must be written for ${mode}`);
    if (mode === 'transient') {
      assert.strictEqual(process.exitCode, 0);
      assert.strictEqual(report.summary.failures, 0);
      assert.strictEqual(report.summary.controls_measured, 2 * hoverAudit.THEMES.length);
    } else {
      assert.strictEqual(process.exitCode, 1);
      const expected = mode === 'partial' ? /1 measured . 2 tagged . 2 eligible/
        : mode === 'untagged' ? /1 measured . 1 tagged . 2 eligible/
        : mode === 'deadline' ? /Timed out waiting for reports/ : /stale node ID/;
      assert(report.results.some((r) => !r.pass && expected.test(r.completeness_error || '')));
      assert.strictEqual(report.summary.controls_measured, 0);
      assert.strictEqual(report.seededCoverage['#reports-list .report-list-item'], 0);
      if (mode === 'zero') {
        assert.strictEqual(staleCount, 3 * hoverAudit.THEMES.length);
      }
    }
  } finally {
    Module._load = origLoad;
  }
}

(async () => {
  await testDelayedTabRevisit();
  await assert.doesNotReject(testFocusStaleNode('transient'));
  await testFocusStaleNode('persistent');
  await assert.doesNotReject(testFocusStaleNode('replace'));
  await testFocusStaleNode('zero');
  await testFocusStaleNode('deadline');
  await assert.doesNotReject(testHoverStaleNode('transient'));
  await testHoverStaleNode('persistent');
  await testHoverStaleNode('partial');
  await testHoverStaleNode('untagged');
  await testHoverStaleNode('zero');
  await testHoverStaleNode('deadline');
  await assert.rejects(testFocusStaleNode('error'), /browser disconnected/);
  await assert.rejects(testHoverStaleNode('error'), /browser disconnected/);
  process.exitCode = 0;
})().catch((err) => { console.error(err); process.exit(1); });
"""
        audit_dir = STATIC.parent.parent / 'tools/audit/theme-contrast'
        with tempfile.TemporaryDirectory() as tmpdir:
            env = dict(os.environ)
            env['SEED_PROJECT_PATH'] = str(audit_dir / 'seed-project.js')
            env['FOCUS_AUDIT_PATH'] = str(audit_dir / 'focus-audit.js')
            env['HOVER_AUDIT_PATH'] = str(audit_dir / 'hover-audit.js')
            env['AUDIT_OUT_DIR'] = tmpdir
            result = subprocess.run(
                ['node', '-e', script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_theme_contrast_scripts_use_shared_seeding_and_syntax_check(self):
        """#3520: tab-walking contrast audits wire shared seeding and parse cleanly under node --check."""
        import subprocess

        audit_dir = STATIC.parent.parent / 'tools/audit/theme-contrast'
        for name in ('audit.js', 'focus-audit.js', 'hover-audit.js', 'dynamic-audit.js', 'incomplete-audit.js', 'incomplete-pixel-audit.js'):
            text = (audit_dir / name).read_text(encoding='utf-8')
            with self.subTest(script=name):
                self.assertIn("require('./seed-project')", text)
                self.assertIn('activateAuditTab(', text)
                self.assertIn('prepareSeededTab(', text)
                self.assertIn('collectSeededCoverage(', text)
        focus_text = (audit_dir / 'focus-audit.js').read_text(encoding='utf-8')
        self.assertNotRegex(focus_text, r'sampled\s*>=\s*\d+')
        self.assertNotIn('const collectLayers =', focus_text)
        self.assertIn('__aa2FocusAuditHelpers', focus_text)
        for js_file in sorted(audit_dir.glob('*.js')):
            with self.subTest(syntax=js_file.name):
                check = subprocess.run(
                    ['node', '--check', str(js_file)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(0, check.returncode, check.stderr)

    def test_primary_navigation_is_keyboard_addressable(self):
        parser = _NavigationParser()
        parser.feed((STATIC / "index.html").read_text(encoding="utf-8"))
        expected = {'home', 'setup', 'script', 'voices', 'editor', 'audio', 'designer',
                    'preparer', 'dataset-builder', 'training', 'voicelab', 'reports', 'casting'}
        self.assertEqual(expected, {tab['data-tab'] for tab in parser.tabs})
        self.assertEqual(len(expected), len(parser.tabs))
        self.assertTrue(all(tab.get("href", "").startswith("#") for tab in parser.tabs))
        self.assertEqual(1, sum(tab.get("aria-current") == "page" for tab in parser.tabs))

    def test_pass_prompt_defaults_have_a_server_and_browser_path(self):
        import json
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import system
        app = FastAPI(); app.include_router(system.router)
        with TestClient(app) as client:
            response = client.get('/api/default_prompts')
            self.assertEqual(200, response.status_code, response.text)
            defaults = response.json()
        from tests import test_prompt_preset_transactions_js as fixtures
        fixtures.PromptPresetTransactionTests.run_case(self, "const defaults=" + json.dumps(defaults) + ";" + r"""
const a=source.indexOf('let promptDefaultsLoadPending =');
assert(a>=0);run(source.slice(a,source.indexOf('async function loadConfig()',a)));
context.API.get=async()=>defaults;await context.loadMissingPromptDefaults();
for(const pass of ['pass1','pass3','cast','pass1_compact','pass3_gaps','pass3_directed']){
 const isCast=pass==='cast';
 const systemId=isCast?'cast-whole-book-prompt':pass+'-system-prompt';
 const userId=isCast?'cast-incremental-prompt':pass+'-user-prompt';
 const systemKey=isCast?'whole_book_prompt':'system_prompt';
 const userKey=isCast?'incremental_prompt':'user_prompt';
 const presets=[{name:'custom',[systemKey]:'custom instruction',[userKey]:'custom context'}];
 context.renderPassPromptPresets(pass,presets,'default');
 assert.strictEqual(element(systemId).value,run('passPromptDefaults.'+pass)[systemKey]);
 assert.strictEqual(element(userId).value,run('passPromptDefaults.'+pass)[userKey]);
 context.renderPassPromptPresets(pass,presets,'custom');
 assert.strictEqual(element(systemId).value,'custom instruction');
 assert.strictEqual(element(userId).value,'custom context');
 context.renderPassPromptPresets(pass,[{name:'partial',[systemKey]:'partial instruction'}],'partial');
 assert.strictEqual(element(systemId).value,'partial instruction');
 assert.strictEqual(element(userId).value,run('passPromptDefaults.'+pass)[userKey]);
}
""")

    def test_reset_preserves_numbered_prompt_presets(self):
        import json
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from routers import system
        from tests import test_prompt_preset_transactions_js as fixtures
        app = FastAPI(); app.include_router(system.router)
        with TestClient(app) as client:
            response = client.get('/api/default_prompts')
            self.assertEqual(200, response.status_code, response.text)
            defaults = response.json()
        fixtures.PromptPresetTransactionTests.run_case(self, "const defaults=" + json.dumps(defaults) + ";" + r"""
const helper=source.indexOf('const generationControlFields =');assert(helper>=0);
run(source.slice(helper,source.indexOf('async function loadConfig()',helper)));
const a=source.indexOf('window.resetPrompts ='),b=source.indexOf('function buildConfigPayload(',a);
assert(a>=0&&b>a);run(source.slice(a,b));
const families=['pass1','pass3','pass1_compact','pass3_gaps','pass3_directed'];
for(const pass of families){context.renderPassPromptPresets(pass,[{name:'saved',system_prompt:'custom S',user_prompt:'custom U'}],'saved');}
const before=run('JSON.stringify(passPromptPresets)');context.API.get=async()=>defaults;
await context.window.resetPrompts();assert.strictEqual(run('JSON.stringify(passPromptPresets)'),before);
for(const pass of families){
 assert.strictEqual(run('activePassPromptPreset.'+pass),'default');
 assert.strictEqual(element(pass+'-system-prompt').value,defaults[pass+'_system_prompt']);
 assert.strictEqual(element(pass+'-user-prompt').value,defaults[pass+'_user_prompt']);
}
""")

    def test_error_toasts_are_assertive_but_other_toasts_are_polite(self):
        script = ((build_frontend_js_dir() / 'app-core.js')).read_text(encoding="utf-8")
        self.assertIn("const liveRole = type === 'error' ? 'alert' : 'status';", script)
        self.assertIn("const livePriority = type === 'error' ? 'assertive' : 'polite';", script)

    def test_ui_docs_cover_required_review_dimensions(self):
        guide = (STATIC.parent.parent / "docs" / "UI_GUIDELINES.md").read_text(encoding="utf-8")
        checklist = (STATIC.parent.parent / "docs" / "UI_TEST_CHECKLIST.md").read_text(encoding="utf-8")
        for text in ("focus-visible", "reduced-motion", "Cyberpunk", "loading", "error"):
            self.assertIn(text, guide)
        for text in ("320px", "375px", "414px", "768px", "Pass 1", "Pass 3"):
            self.assertIn(text, checklist)


if __name__ == "__main__":
    unittest.main()
