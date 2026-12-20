// Focus-visible audit of the real app: force :focus-visible on interactive
// controls via CDP and require a visible indicator with >=3:1 against the
// surrounding surface (parent/ancestor background for non-negative
// outline-offset). Run with `npm run focus` while the app is served at AA2_URL
// (default http://127.0.0.1:8765/), or `npm run focus:seeded` to seed a
// synthetic project first.
const fs = require('fs');
const path = require('path');
const {
  REQUIRED_SEEDED_SELECTORS,
  SEEDED_TABS,
  activateAuditTab,
  collectSeededCoverage,
  findMissingSeededSelectors,
  prepareSeededTab,
} = require('./seed-project');

const THEMES = ['light', 'night', 'super-night', 'cyberpunk', 'bread', 'leek', 'pc98', 'pc98-dark'];
const TABS = ['home', 'setup', 'script', 'voices', 'audio', 'designer', 'casting',
  'preparer', 'dataset-builder', 'training', 'voicelab', 'editor', 'reports'];
const REQUIRED_FOCUS_SELECTORS = ['.task-guide-card', '.help-disabled-control'];

function parseRgba(color) {
  const m = String(color || '').match(/rgba?\(([^)]+)\)/i);
  if (!m) {
    return null;
  }
  const parts = m[1].split(/[,\s/]+/).filter(Boolean).map((x) => parseFloat(x));
  if (parts.length < 3 || parts.slice(0, 3).some((v) => Number.isNaN(v))) {
    return null;
  }
  const alpha = parts.length > 3 && !Number.isNaN(parts[3]) ? parts[3] : 1;
  return { r: parts[0], g: parts[1], b: parts[2], a: alpha };
}

function compositeColor(fgColor, bgColor) {
  const fg = typeof fgColor === 'string' ? parseRgba(fgColor) : fgColor;
  const bg = typeof bgColor === 'string' ? parseRgba(bgColor) : bgColor;
  if (!fg || !bg) {
    return null;
  }
  const r = fg.r * fg.a + bg.r * (1 - fg.a);
  const g = fg.g * fg.a + bg.g * (1 - fg.a);
  const b = fg.b * fg.a + bg.b * (1 - fg.a);
  return { r, g, b, a: 1 };
}

function flattenLayers(layers) {
  if (!Array.isArray(layers) || layers.length === 0) {
    return null;
  }
  const parsed = [];
  for (const layer of layers) {
    const rgba = typeof layer === 'string' ? parseRgba(layer) : layer;
    if (rgba && rgba.a > 0) {
      parsed.push(rgba);
      if (rgba.a >= 0.999) {
        break;
      }
    }
  }
  if (parsed.length === 0) {
    return null;
  }
  const outermost = parsed[parsed.length - 1];
  let acc = outermost.a >= 0.999
    ? { r: outermost.r, g: outermost.g, b: outermost.b, a: 1 }
    : compositeColor(outermost, { r: 255, g: 255, b: 255, a: 1 });
  for (let i = parsed.length - 2; i >= 0; i--) {
    acc = compositeColor(parsed[i], acc);
  }
  return `rgb(${Math.round(acc.r)}, ${Math.round(acc.g)}, ${Math.round(acc.b)})`;
}

function luminance(color) {
  const rgba = typeof color === 'string' ? parseRgba(color) : color;
  if (!rgba) {
    return null;
  }
  if (rgba.a < 0.5) {
    return null;             // translucent: cannot pin a ratio
  }
  const ch = [rgba.r, rgba.g, rgba.b].map((v) => v / 255);
  const lin = ch.map((c) => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
}

function ratio(a, b) {
  const la = luminance(a);
  const lb = luminance(b);
  if (la == null || lb == null) {
    return null;
  }
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

function collectBackgroundLayers(el, getStyle, options = {}) {
  const layers = [];
  let node = options.includeSelf ? el : el && el.parentElement;
  let reachedRoot = false;
  while (node) {
    if (String(node.tagName || '').toUpperCase() === 'HTML') {
      reachedRoot = true;
    }
    const bg = getStyle(node).backgroundColor;
    const rgba = parseRgba(bg);
    if (rgba && rgba.a > 0) {
      layers.push(bg);
      if (rgba.a >= 0.999) {
        return layers;
      }
    }
    node = node.parentElement || null;
  }
  if (layers.length === 0 && (reachedRoot || options.canvasFallback)) {
    layers.push('rgb(255, 255, 255)');
  }
  return layers;
}

function evaluateFocusStyle(style) {
  const hasOutline = style.outlineStyle !== 'none' && parseFloat(style.outlineWidth) > 0;
  const hasShadow = Boolean(style.boxShadow && style.boxShadow !== 'none');
  if (!hasOutline && !hasShadow) {
    return { ok: false, reason: 'no visible focus indicator', surfaceBg: null, ratio: null };
  }
  if (!hasOutline) {
    return { ok: true, reason: null, surfaceBg: null, ratio: null };
  }
  const surfaceBg = Array.isArray(style.surfaceLayers) && style.surfaceLayers.length > 0
    ? flattenLayers(style.surfaceLayers)
    : (style.surfaceBg || null);
  if (!surfaceBg) {
    return { ok: false, reason: 'surrounding surface color undeterminable', surfaceBg: null, ratio: null };
  }
  const outlineRgba = parseRgba(style.outlineColor);
  if (!outlineRgba || outlineRgba.a < 0.5) {
    return { ok: false, reason: 'translucent outline color (ratio undeterminable)', surfaceBg, ratio: null };
  }
  const effectiveOutline = compositeColor(outlineRgba, surfaceBg);
  const r = ratio(effectiveOutline, surfaceBg);
  if (r == null) {
    return { ok: false, reason: 'translucent outline color (ratio undeterminable)', surfaceBg, ratio: null };
  }
  if (r < 3) {
    return {
      ok: false,
      reason: `outline contrast ${r.toFixed(2)} < 3 against surrounding surface`,
      surfaceBg,
      ratio: r,
    };
  }
  return { ok: true, reason: null, surfaceBg, ratio: r };
}

function findMissingRequiredSelectors(theme, requiredSelectors, themeRequiredChecked) {
  const missing = [];
  for (const selector of requiredSelectors) {
    const count = Object.prototype.hasOwnProperty.call(themeRequiredChecked || {}, selector)
      ? themeRequiredChecked[selector]
      : 0;
    if (!(count >= 1)) {
      missing.push({
        theme,
        tab: null,
        control: { tag: 'selector', id: null, selector, text: '' },
        reason: `required selector ${selector} matched 0 visible controls`,
      });
    }
  }
  return missing;
}

async function runAudit() {
  const puppeteer = require('puppeteer-core');
  const URL = process.env.AA2_URL || 'http://127.0.0.1:8765/';
  const BROWSER = process.env.AA2_BROWSER ||
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
  const OUT = process.env.AA2_FOCUS_OUT || path.join(__dirname, 'focus-results.json');
  const requireSeeded = process.env.AA2_REQUIRE_SEEDED === '1';
  const browser = await puppeteer.launch({
    executablePath: BROWSER, headless: true, args: ['--no-sandbox', '--disable-gpu'],
  });
  const page = await browser.newPage();
  await page.setViewport({ width: 1600, height: 1200 });
  const response = await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
  if (!response.ok()) {
    throw new Error(`app returned ${response.status()}`);
  }
  const cdp = await page.createCDPSession();
  await cdp.send('DOM.enable');
  await cdp.send('CSS.enable');
  const settle = () => page.evaluate(() => new Promise((resolve) => {
    if (typeof CSSTransition !== 'undefined') {
      document.getAnimations().forEach((a) => {
        const p = a.transitionProperty;
        if (a instanceof CSSTransition && (p === 'color' || p.endsWith('-color') || p === 'box-shadow')) {
          a.finish();
        }
      });
    }
    setTimeout(resolve, 350);
  }));
  const findings = [];
  const requiredChecked = Object.fromEntries(REQUIRED_FOCUS_SELECTORS.map((s) => [s, 0]));
  const requiredCheckedByTheme = {};
  const checkedByTab = Object.fromEntries(TABS.map((t) => [t, 0]));
  const seededCoverage = Object.fromEntries(REQUIRED_SEEDED_SELECTORS.map((s) => [s, 0]));
  const seededCoverageByTheme = {};
  let checked = 0;

  for (const theme of THEMES) {
    const themeRequiredChecked = Object.fromEntries(REQUIRED_FOCUS_SELECTORS.map((s) => [s, 0]));
    const themeSeededCoverage = Object.fromEntries(REQUIRED_SEEDED_SELECTORS.map((s) => [s, 0]));
    await page.evaluate((t) => {
      const root = document.documentElement;
      if (t === 'light') {
        root.removeAttribute('data-theme');
      } else {
        root.setAttribute('data-theme', t);
      }
    }, theme);
    await settle();
    for (const tab of TABS) {
      await activateAuditTab(page, tab);
      if (Object.prototype.hasOwnProperty.call(SEEDED_TABS, tab)) {
        const waitMs = theme === THEMES[0] ? 5000 : 1000;
        await prepareSeededTab(page, tab, { timeoutMs: waitMs });
        const tabCoverage = await collectSeededCoverage(page, tab);
        for (const [sel, count] of Object.entries(tabCoverage)) {
          themeSeededCoverage[sel] = (themeSeededCoverage[sel] || 0) + count;
          seededCoverage[sel] = (seededCoverage[sel] || 0) + count;
        }
      }
      const controls = await page.evaluate((requiredSelectors) => {
        for (const el of document.querySelectorAll('[data-focus-audit-id]')) {
          el.removeAttribute('data-focus-audit-id');
        }
        const found = [];
        const seen = new Set();
        const add = (el, selector) => {
          if (seen.has(el)) {
            return;
          }
          const rect = el.getBoundingClientRect();
          const style = getComputedStyle(el);
          if (rect.width < 1 || rect.height < 1 || style.visibility === 'hidden' || style.display === 'none') {
            return;
          }
          if (String(el.tagName || '').toUpperCase() !== 'SUMMARY'
              && typeof el.closest === 'function'
              && el.closest('details:not([open])')) {
            return;
          }
          seen.add(el);
          el.setAttribute('data-focus-audit-id', String(found.length));
          found.push({
            tag: el.tagName.toLowerCase(),
            id: el.id || null,
            selector: selector || null,
            text: (el.textContent || '').trim().slice(0, 50),
          });
        };
        for (const selector of requiredSelectors) {
          for (const el of document.querySelectorAll(selector)) {
            add(el, selector);
          }
        }
        for (const el of document.querySelectorAll('a[href], button, input, select, textarea, summary, [tabindex]')) {
          if (seen.has(el)) {
            continue;
          }
          add(el, null);
        }
        return found;
      }, REQUIRED_FOCUS_SELECTORS);
      const { root } = await cdp.send('DOM.getDocument');
      for (let i = 0; i < controls.length; i++) {
        const { nodeId } = await cdp.send('DOM.querySelector', {
          nodeId: root.nodeId, selector: `[data-focus-audit-id="${i}"]`,
        });
        if (!nodeId) {
          continue;
        }
        await cdp.send('CSS.forcePseudoState', { nodeId, forcedPseudoClasses: ['focus-visible'] });
        const style = await page.evaluate((i) => {
          const el = document.querySelector(`[data-focus-audit-id="${i}"]`);
          const s = getComputedStyle(el);
          const parseAlpha = (value) => {
            const match = String(value || '').match(/rgba?\(([^)]+)\)/i);
            if (!match) {
              return 0;
            }
            const parts = match[1].split(/[,\s/]+/).filter(Boolean).map((x) => parseFloat(x));
            if (parts.length < 3 || parts.slice(0, 3).some((v) => Number.isNaN(v))) {
              return 0;
            }
            return parts.length > 3 && !Number.isNaN(parts[3]) ? parts[3] : 1;
          };
          const collectLayers = (startNode) => {
            const layers = [];
            let node = startNode;
            let reachedRoot = false;
            while (node) {
              if (String(node.tagName || '').toUpperCase() === 'HTML') {
                reachedRoot = true;
              }
              const bgValue = getComputedStyle(node).backgroundColor;
              const alpha = parseAlpha(bgValue);
              if (alpha > 0) {
                layers.push(bgValue);
                if (alpha >= 0.999) {
                  return layers;
                }
              }
              node = node.parentElement || null;
            }
            if (layers.length === 0 && reachedRoot) {
              layers.push('rgb(255, 255, 255)');
            }
            return layers;
          };
          const outlineOffsetValue = parseFloat(s.outlineOffset) || 0;
          const ownLayers = collectLayers(el);
          const surfaceLayers = collectLayers(outlineOffsetValue < 0 ? el : el.parentElement);
          return {
            outlineStyle: s.outlineStyle,
            outlineWidth: s.outlineWidth,
            outlineOffset: s.outlineOffset,
            outlineColor: s.outlineColor,
            boxShadow: s.boxShadow,
            bg: ownLayers[0] || s.backgroundColor,
            surfaceLayers,
          };
        }, i);
        checked++;
        checkedByTab[tab]++;
        if (controls[i].selector) {
          requiredChecked[controls[i].selector]++;
          themeRequiredChecked[controls[i].selector]++;
        }
        const evaluation = evaluateFocusStyle(style);
        if (!evaluation.ok) {
          const finding = {
            theme,
            tab,
            control: controls[i],
            reason: evaluation.reason,
            style: { ...style, surfaceBg: evaluation.surfaceBg },
          };
          if (evaluation.ratio != null) {
            finding.ratio = evaluation.ratio;
          }
          findings.push(finding);
        }
        await cdp.send('CSS.forcePseudoState', { nodeId, forcedPseudoClasses: [] });
      }
    }
    requiredCheckedByTheme[theme] = themeRequiredChecked;
    seededCoverageByTheme[theme] = themeSeededCoverage;
    findings.push(...findMissingRequiredSelectors(theme, REQUIRED_FOCUS_SELECTORS, themeRequiredChecked));
    if (requireSeeded) {
      findings.push(...findMissingSeededSelectors(theme, REQUIRED_SEEDED_SELECTORS, themeSeededCoverage));
    }
  }
  await browser.close();
  const report = {
    tool: 'CDP forced :focus-visible on headless browser, live app; all visible controls, surrounding-surface outline contrast',
    url: URL,
    date: new Date().toISOString(),
    checked,
    checkedByTab,
    requiredSelectors: REQUIRED_FOCUS_SELECTORS,
    requiredChecked,
    requiredCheckedByTheme,
    requireSeeded,
    seededCoverage,
    seededCoverageByTheme,
    findings,
  };
  fs.writeFileSync(OUT, JSON.stringify(report, null, 2));
  console.log(`checked=${checked} findings=${findings.length} required=${JSON.stringify(requiredChecked)} seeded=${JSON.stringify(seededCoverage)}; report: ${OUT}`);
  if (!requireSeeded) {
    const emptySeeded = REQUIRED_SEEDED_SELECTORS.filter((sel) => !(seededCoverage[sel] >= 1));
    if (emptySeeded.length > 0) {
      console.log(`WARNING: unseeded selectors with 0 elements: ${emptySeeded.join(', ')} (run npm run focus:seeded)`);
    }
  }
  for (const f of findings.slice(0, 20)) {
    console.log(` ${f.theme}/${f.tab || '*'} ${f.control.selector || f.control.tag}${f.control.id ? '#' + f.control.id : ''} :: ${f.reason}`);
  }
  process.exitCode = findings.length === 0 ? 0 : 1;
  return report;
}

if (require.main === module) {
  runAudit().catch((error) => {
    console.error(error);
    process.exit(1);
  });
}

module.exports = {
  THEMES,
  REQUIRED_FOCUS_SELECTORS,
  findMissingRequiredSelectors,
  parseRgba,
  compositeColor,
  flattenLayers,
  luminance,
  ratio,
  collectBackgroundLayers,
  evaluateFocusStyle,
  runAudit,
};
