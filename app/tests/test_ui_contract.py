"""Static contracts for UI behavior that is easy to regress silently."""
import json
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path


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
                  boxShadow: 'none',
                  bg: 'rgb(255, 255, 255)',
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
  assert.strictEqual(unauditedNode.report.findings.length, unauditedNode.audit.THEMES.length);
  assert(unauditedNode.report.findings.every((f) => f.control.selector === '.task-guide-card'));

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
        script = (STATIC / "js" / "app-core.js").read_text(encoding="utf-8")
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
